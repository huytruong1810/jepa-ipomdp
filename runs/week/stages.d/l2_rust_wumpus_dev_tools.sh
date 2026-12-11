#!/bin/bash
# DRAFT, 2026-12-11. NOT A STAGE YET: it lives outside runs/week/stages.d/ and does not end in .sh, so the queue cannot
# start it. To launch: syntax-check it and commit it (`git add -f`: runs/ is gitignored), re-arm l1
# (`rm runs/week/failed/l1_rust_wumpus_dev_refs` FIRST, so the queue takes l1 before this stage), then move it into
# stages.d and commit in ONE command line, `git mv <this> runs/week/stages.d/l2_rust_wumpus_dev_tools.sh && git commit`:
# the queue starts a stage at its next poll once the gate passes, and PINNED refuses a stage file absent from HEAD.
#
# Rust migration, phase 7: the tools that PROTOCOL C-v adds to the held-out design (the crossed design of the
# ruling of 2026-12-09 and the rulings of 2026-12-11; draft reports/2026-12-02_rust_migration/wumpus_heldout_C-v_DRAFT.md),
# run once end to end on DEVELOPMENT data before C-v is registered: stage l0's runs/sweeps/rust_wumpus_dev seed 0, the
# development analysis set 12345 and a second development set, 54321. No held-out training seed or analysis set is
# touched, so every output may be read freely.
# What each step checks (the C-v stage that relies on it in brackets):
#   1. wumpus_returns_play.py --check analysis: the returns-only play (C-v's analysis on sets 2-5) equals seed 0's full
#      analysis by sweep.py (analyze_wumpus_run, stage l0) on every games.npz key, bit for bit [m1].
#   2. final_retrain_checkpoint.py (CPU): seed 0's checkpoints/final_retrain.pt, latest.pt's networks in the payload of
#      a selected checkpoint [m1, the latest.pt arm].
#   3. wumpus_analyze_checkpoint.py at final_retrain.pt into analysis_latest/: the full analysis, probes included, of
#      the last checkpoint [m1, latest.pt on set 1].
#   4. wumpus_returns_play.py --checkpoint final_retrain.pt --check analysis_latest: the returns-only play at that
#      checkpoint equals its full analysis [m1, latest.pt on sets 2-5].
#   5. (CPU) On seed 0 best.pt is collection 100, the last, and nothing trains after the last collection's retrain and
#      evaluation, so final_retrain.pt holds best.pt's networks: analysis_latest's games must equal analysis's on every
#      key (the check C-v's readout makes on every seed where the two collections coincide). The probe values of the
#      two reports are compared and printed, not required equal (the probe fit runs on the GPU).
#   6. wumpus_returns_play.py --seed 54321 --output analysis_54321, then exact_model_play.py learned
#      --analysis-seed=54321 --output=analysis_54321, whose replay check must reproduce that report.json (C-v plays EPR
#      and the low budgets on sets 2-5 against the returns play's report.json) [m1]; then the baseline of l1 (training
#      seed 0, r2d2_rust_dev) analysed on set 54321 with its training skipped, a path not yet run on the migrated code,
#      and (CPU) its pairing with the returns play on that set; the two sets must give different games [m1].
#   7. exact_planner_play.py 12345 --sims 50 (the equal-budget reference) into its own directory
#      runs/references/wumpus_exact_planner_rust_sims50/, then (CPU) the pairing of its games with both development
#      seeds' games by the aggregate's own check [m0].
#   8. exact_model_play.py learned --sims=1 and --sims=10 on seed 0 (C-v's search-budget rows): they run, with their
#      time [m1].
# - The code state is the reruns' (runs/week/rerun_guard.sh's commit and extension, checked inline as in l0 and l1),
#   blocking kernel launches as in l0 and l1, the process tree pinned to CPUs 0-1, one GPU process at a time.
# - Needs l0 and l1 to have passed (l1: the exact planner's GPU-played pairing rows of 2026-12-11).
# - A failed step stops the stage; rerun by `rm runs/week/failed/l2_rust_wumpus_dev_tools` (finished steps are skipped).
#   Steps 2, 3 and 6 never overwrite their files: a step that failed after writing them needs them removed first (its
#   log names the file).
# TIMEOUT_HOURS=8
# EXPECTED_HOURS=1.0
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
for s in l0_rust_wumpus_dev l1_rust_wumpus_dev_refs; do
  [ -e runs/week/done/$s ] || { echo "stage $s has not passed: not started"; exit 1; }
done
source runs/week/rerun_guard.sh
git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
  || { echo "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
[ -z "$(git status --porcelain -- src conf rust)" ] || { echo "untracked or changed files under src, conf or rust: not started"; exit 1; }
[ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { echo "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
export CUDA_LAUNCH_BLOCKING=1
taskset -cp 0-1 $$ > /dev/null
O=runs/wumpus/rust_dev_tools
R0=runs/sweeps/rust_wumpus_dev/seed0
RET=reports/2026-12-02_rust_migration/wumpus_returns_play.py
PLAY=reports/2026-10-02_wumpus_diagnostics/exact_model_play.py
# The tools tested here are C-v's: they, and this stage itself, must be committed and unchanged (a review of 2026-12-11).
PINNED="$0 runs/week/rerun_guard.sh $RET $PLAY reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py
  reports/2026-12-02_rust_migration/wumpus_analyze_checkpoint.py reports/2026-10-19_eval_protocol/exact_planner_play.py
  reports/2026-10-19_eval_protocol/recurrent_dqn_baseline.py"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a script this stage calls has uncommitted changes: not started"; exit 1; }
SET2=54321
mkdir -p $O
echo "commit $(git log -1 --format=%H); code state $RERUN_COMMIT, extension $RERUN_EXTENSION, CPUs $(taskset -cp $$ | sed 's/.*: //'), CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"

# Host memory of this stage's Python processes (its session only: the queue starts each stage with setsid), every 30 s.
SID=$(ps -o sess= -p $$ | tr -d ' ')
( while sleep 30; do
    ps -eo rss=,sess=,args= | awk -v t="$(date '+%F %T')" -v sid="$SID" \
      '$2 == sid && /[.]venv\/bin\/python/ { printf "%s %d MB %s\n", t, $1 / 1024, $4 }'
  done >> $O/rss.log ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

step() {  # step <marker> <label> <command...>: a GPU step through the queue's gstep, one log per step
  local name=$1 marker=$O/$1.done label=$2; shift 2
  [ -e $marker ] && return 0
  local start=$(date +%s)
  OMP_NUM_THREADS=2 gstep "l2 $label" $O/$name.log "$@" || { echo "step $label failed: read $O/$name.log"; exit 1; }
  echo "$label: $(( $(date +%s) - start )) s" >> $O/cost.log
  touch $marker
}

cstep() {  # cstep <marker> <label> <command...>: a CPU step (no device, nice 19, one thread) after the queue's gate
  local name=$1 marker=$O/$1.done label=$2; shift 2
  [ -e $marker ] && return 0
  gate < /dev/null                      # a heredoc on this function's stdin is the command's, not the gate's
  local start=$(date +%s)
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 "$@" >> $O/$name.log 2>&1 \
    || { echo "step $label failed: read $O/$name.log"; exit 1; }
  echo "$label: $(( $(date +%s) - start )) s" >> $O/cost.log
  touch $marker
}

# 1-4: the returns-only play, the last checkpoint, its full analysis and its returns-only play.
step returns_check "returns-only play = sweep analysis, seed 0" .venv/bin/python $RET $R0 --seed 12345 --check analysis
cstep final_retrain "final_retrain.pt, seed 0" .venv/bin/python reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py $R0
step analysis_latest "full analysis at final_retrain.pt, seed 0" .venv/bin/python \
  reports/2026-12-02_rust_migration/wumpus_analyze_checkpoint.py $R0 --seed 12345 --output analysis_latest \
  --checkpoint final_retrain.pt
step returns_check_latest "returns-only play at final_retrain.pt = its analysis, seed 0" .venv/bin/python $RET $R0 \
  --seed 12345 --checkpoint final_retrain.pt --check analysis_latest

# 5: best.pt and final_retrain.pt are the same collection on seed 0: equal games.
cstep latest_equals_best "final_retrain.pt = best.pt where the collections coincide" .venv/bin/python - <<'PY'
import json
from pathlib import Path

import numpy as np

run = Path("runs/sweeps/rust_wumpus_dev/seed0")
best, latest = (json.loads((run / d / "report.json").read_text()) for d in ("analysis", "analysis_latest"))
print(f"best.pt collection {best['checkpoint_collection']}, final_retrain.pt collection {latest['checkpoint_collection']}")
if best["checkpoint"] != "best.pt" or latest["checkpoint"] != "final_retrain.pt":
    raise SystemExit(f"unexpected checkpoints: {best['checkpoint']}, {latest['checkpoint']}")
if best["checkpoint_collection"] != latest["checkpoint_collection"]:
    raise SystemExit("the collections differ on seed 0: this check needs them equal")
with np.load(run / "analysis" / "games.npz") as a, np.load(run / "analysis_latest" / "games.npz") as b:
    if sorted(a.files) != sorted(b.files):
        raise SystemExit(f"the keys differ: {sorted(a.files)} vs {sorted(b.files)}")
    unequal = [key for key in a.files if not np.array_equal(a[key], b[key])]
if unequal:
    raise SystemExit(f"CHECK FAILED: the rows {unequal} differ between best.pt and final_retrain.pt")
print(f"CHECK PASSED: all {len(a.files)} games.npz keys equal")
for name in sorted(best["probes"]):
    pb, pl = best["probes"][name], latest["probes"][name]
    numbers = [key for key in pb if isinstance(pb[key], (int, float))]
    worst = max((abs(pb[key] - pl[key]) for key in numbers), default=0.0)
    print(f"  probe {name}: {'equal' if pb == pl else f'largest scalar difference {worst:.3g}'}")
PY

# 6: a returns play on a second development set, and the EPR script's learned replay reproducing it.
step returns_set2 "returns-only play, set $SET2, seed 0" .venv/bin/python $RET $R0 --seed $SET2 --output analysis_$SET2
step learned_set2 "learned replay, set $SET2, seed 0" .venv/bin/python $PLAY $R0 learned \
  --analysis-seed=$SET2 --output=analysis_$SET2
step baseline_set2 "baseline seed 0, set $SET2 (training skipped)" .venv/bin/python \
  reports/2026-10-19_eval_protocol/recurrent_dqn_baseline.py r2d2_rust_dev 0 --analysis-seed $SET2 --output analysis_$SET2
cstep pairing_set2 "pairing on set $SET2" .venv/bin/python - <<'PY'
import numpy as np

from ipomdp.experiments import game_metric_rows

load = lambda p: dict(np.load(p))  # noqa: E731
games = load("runs/sweeps/rust_wumpus_dev/seed0/analysis_54321/games.npz")
baseline = load("runs/baselines/r2d2_rust_dev/seed0/analysis_54321/games.npz")
if int(baseline["analysis_seed"]) != 54321:
    raise SystemExit(f"the baseline's games are of set {int(baseline['analysis_seed'])}")
game_metric_rows([games], None, [baseline])   # raises unless the heuristic rows are equal
print("baseline seed 0 on set 54321 (training skipped) pairs with the returns play of seed 0 on set 54321")
first = load("runs/sweeps/rust_wumpus_dev/seed0/analysis/games.npz")
if np.array_equal(games["reference_risk0.4.return"], first["reference_risk0.4.return"]):
    raise SystemExit("sets 54321 and 12345 gave the same heuristic rows: the analysis seed did not change the games")
print("sets 54321 and 12345 are different games (the heuristic's rows differ)")
PY

# 7: the exact-belief planner at the learned planner's budget (50), and the pairing of its games.
step exact_planner_sims50 "exact planner, 50 simulations, set 12345" env OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 \
  nice -n 19 .venv/bin/python reports/2026-10-19_eval_protocol/exact_planner_play.py 12345 --sims 50
cstep pairing_sims50 "pairing of the 50-simulation planner" .venv/bin/python - <<'PY'
import numpy as np

from ipomdp.experiments import game_metric_rows

load = lambda p: dict(np.load(p))  # noqa: E731
games = [load(f"runs/sweeps/rust_wumpus_dev/seed{s}/analysis/games.npz") for s in (0, 1)]
exact50 = load("runs/references/wumpus_exact_planner_rust_sims50/seed12345/games.npz")
if int(exact50["simulations"]) != 50 or int(exact50["analysis_seed"]) != 12345:
    raise SystemExit(f"the file holds {int(exact50['simulations'])} simulations on set {int(exact50['analysis_seed'])}")
rows = game_metric_rows(games, exact50)       # raises unless both seeds carry the planner's heuristic rows
print("exact planner at 50 simulations pairs with both development seeds: heuristic rows equal")
for key in ("return/exact_planner", "gap/learned_planner - exact_planner"):
    print(f"  {key}: mean {rows[key].mean():+.2f} (development set 12345)")
PY

# 8: the learned planner at 1 and 10 simulations (outputs exact_play_learned_sims<N>.npz in analysis/).
step learned_sims1 "learned planner, 1 simulation, seed 0" .venv/bin/python $PLAY $R0 learned --sims=1
step learned_sims10 "learned planner, 10 simulations, seed 0" .venv/bin/python $PLAY $R0 learned --sims=10
echo "C-v tools on development data complete $(date '+%F %T'): $O (cost.log, rss.log, one log per step)"
