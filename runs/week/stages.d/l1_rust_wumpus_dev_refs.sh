#!/bin/bash
# Rust migration, phase 7: the Wumpus references and diagnostics of the held-out design, run once on DEVELOPMENT data
# before the held-out rerun (PROTOCOL C-v, drafted in reports/2026-12-02_rust_migration/wumpus_heldout_C-v_DRAFT.md) is
# registered. Nothing here touches a held-out training seed or the held-out analysis seed 20261019: every play uses
# the development analysis seed 12345 and the development runs of stage l0 (runs/sweeps/rust_wumpus_dev, seeds 0-1),
# so its output may be read freely.
# What it is for: each tool the held-out stage will call runs once end to end on the migrated code, with its cost:
#   1. exact_model_play.py smoke (32 games): the hybrid search model with no exact parts plays the stock planner's
#      actions bit for bit on the Rust tree, and its exact P and R equal the per-node reference;
#   2. wumpus_median_constant.py: the constant predictors of the probes, with its check against both reports;
#   3. recurrent_dqn_baseline.py: the model-free baseline at its defaults on training seed 0 (first run on the
#      migrated simulator);
#   4. exact_planner_play.py on analysis seed 12345 (CPU, two Rayon threads on this stage's CPUs 0-1): the 512-game
#      reference play and its time;
#   5. exact_model_play.py learned (512 games; must reproduce seed 0's report.json) and EPR (512 games);
#   6. the pairing check of the aggregate (experiments/aggregate.py, game_metric_rows): the exact planner's games,
#      played on the CPU, and the baseline's must carry the same heuristic rows as the GPU-analysed sweep. The held-out
#      sweep's --exact-planner-games depends on it.
# - The code state is the reruns' (runs/week/rerun_guard.sh's commit and extension, the same checks as l0), blocking
#   kernel launches as in l0, the process tree pinned to CPUs 0-1, one GPU process at a time.
# - A failed step stops the stage; rerun by `rm runs/week/failed/l1_rust_wumpus_dev_refs` (finished steps are skipped).
# - 2026-12-11: the first attempt (12-10) failed at step 6 only: the CPU-played heuristic rows of the exact planner's
#   games.npz equalled the GPU-analysed ones to 3.4e-13, not bit for bit (discounted_returns is a float64 matmul on the
#   rewards' device), and the aggregate pairs with np.array_equal. exact_planner_play.py now plays those rows on the
#   CUDA device (its header, section 3), so step 4 is a GPU step (gstep, the GPU visible; the planner itself still on
#   two CPU threads at nice 19). Re-armed by deleting runs/references/wumpus_exact_planner_rust/seed12345/games.npz and
#   $O/exact_planner.done: the four chunk files stay, so only the games.npz is rebuilt, then step 6 runs.
# TIMEOUT_HOURS=8
# EXPECTED_HOURS=2.5
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
[ -e runs/week/done/l0_rust_wumpus_dev ] || { echo "stage l0_rust_wumpus_dev has not passed: not started"; exit 1; }
source runs/week/rerun_guard.sh
git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
  || { echo "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
[ -z "$(git status --porcelain -- src conf rust)" ] || { echo "untracked or changed files under src, conf or rust: not started"; exit 1; }
[ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { echo "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
export CUDA_LAUNCH_BLOCKING=1
taskset -cp 0-1 $$ > /dev/null
O=runs/wumpus/rust_dev_refs
DEV=runs/sweeps/rust_wumpus_dev
PLAY=reports/2026-10-02_wumpus_diagnostics/exact_model_play.py
mkdir -p $O
echo "commit $(git log -1 --format=%H); code state $RERUN_COMMIT, extension $RERUN_EXTENSION, CPUs $(taskset -cp $$ | sed 's/.*: //'), CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"

# Host memory of this stage's Python processes, once every 30 s.
( while sleep 30; do
    ps -eo rss=,args= | awk -v t="$(date '+%F %T')" '/[.]venv\/bin\/python/ { printf "%s %d MB %s\n", t, $1 / 1024, $3 }'
  done >> $O/rss.log ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

step() {  # step <marker> <label> <command...>: a GPU step through the queue's gstep
  local name=$1 marker=$O/$1.done label=$2; shift 2
  [ -e $marker ] && return 0
  local start=$(date +%s)
  OMP_NUM_THREADS=2 gstep "l1 $label" $O/$name.log "$@" || { echo "step $label failed: read $O/$name.log"; exit 1; }
  echo "$label: $(( $(date +%s) - start )) s" >> $O/cost.log
  touch $marker
}

step epr_smoke "EPR smoke seed 0" .venv/bin/python $PLAY $DEV/seed0 smoke
step constants "median constant" .venv/bin/python reports/2026-12-02_rust_migration/wumpus_median_constant.py \
  12345 analysis $O/median_constant.json $DEV/seed0 $DEV/seed1
step baseline "baseline seed 0" .venv/bin/python reports/2026-10-19_eval_protocol/recurrent_dqn_baseline.py r2d2_rust_dev 0

# The exact-belief planner on two CPU threads, and its pairing rows on the GPU (since 2026-12-11; header): a GPU step.
if [ ! -e $O/exact_planner.done ]; then
  start=$(date +%s)
  gstep "l1 exact planner" $O/exact_planner.log env OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 nice -n 19 .venv/bin/python \
    reports/2026-10-19_eval_protocol/exact_planner_play.py 12345 \
    || { echo "the exact planner's play failed: read $O/exact_planner.log"; exit 1; }
  echo "exact planner, 512 games, 2 threads (chunks on file are skipped): $(( $(date +%s) - start )) s" >> $O/cost.log
  touch $O/exact_planner.done
fi

step epr_learned "learned replay seed 0" .venv/bin/python $PLAY $DEV/seed0 learned
step epr "EPR seed 0" .venv/bin/python $PLAY $DEV/seed0 EPR

if [ ! -e $O/pairing.done ]; then
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python - > $O/pairing.log 2>&1 <<'PY' \
    || { echo "the pairing check failed: read $O/pairing.log"; exit 1; }
import numpy as np
from ipomdp.experiments import game_metric_rows
load = lambda p: dict(np.load(p))
games = [load(f"runs/sweeps/rust_wumpus_dev/seed{s}/analysis/games.npz") for s in (0, 1)]
exact = load("runs/references/wumpus_exact_planner_rust/seed12345/games.npz")
baseline = load("runs/baselines/r2d2_rust_dev/seed0/analysis/games.npz")
game_metric_rows(games, exact)                 # raises unless both seeds carry the exact planner's heuristic rows
print("exact planner (CPU play) pairs with both GPU-analysed seeds: heuristic rows equal")
game_metric_rows(games[:1], exact, [baseline])
print("baseline seed 0 pairs with seed 0: heuristic rows equal")
PY
  touch $O/pairing.done
fi
echo "Wumpus development references complete $(date '+%F %T'): $O (cost.log, rss.log, one log per step)"
