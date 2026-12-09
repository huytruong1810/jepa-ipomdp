#!/bin/bash
# Rust migration, phase 7: the Wumpus recipe's first full runs on the migrated code, on DEVELOPMENT seeds 0 and 1
# (the smoke that precedes the registration of the held-out rerun). Nothing here touches a held-out training seed
# or a held-out analysis seed: the sweep is analysed with the development settings of runs/sweeps/wumpus_retrain
# (analysis seed 12345, 512 games, checkpoint best.pt), so its output may be read freely and compared with that
# sweep's seeds 0 and 1.
# What it is for: (a) the recipe trains, retrains twice and is analysed end to end on the Rust tree, simulator and
# exact belief; (b) the cost of a seed (training, analysis, host and GPU memory) for the registration's cost line;
# (c) development returns beside the stored Python-code ones, before any held-out seed is spent.
# - Blocking kernel launches: a seed is about 2.6 hours and blocking costs 16% (reports/2026-12-02_rust_migration,
#   phase 6), while one driver fault restarts the seed from scratch.
# - The code state is the reruns' (f89acab; runs/week/rerun_guard.sh checks the same paths), the process tree is
#   pinned to CPUs 0-1, one GPU process, under 3 GB of host memory in the stored runs (2.7 to 2.8 GB).
# - A seed is not interrupted: the queue's gate (PAUSE, memory, GPU) is checked before each seed only, and a seed
#   with its analysis may take 3.5 hours beside another project's CPU workers. A project that needs the machine
#   quiet writes its PAUSE that long ahead, or the seed in progress ends first.
# TIMEOUT_HOURS=12
# EXPECTED_HOURS=5.8
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/sweep_retry.sh
source runs/week/rerun_guard.sh
git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
  || { echo "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
[ -z "$(git status --porcelain -- src conf rust)" ] || { echo "untracked or changed files under src, conf or rust: not started"; exit 1; }
[ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { echo "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
export CUDA_LAUNCH_BLOCKING=1
taskset -cp 0-1 $$ > /dev/null
O=runs/wumpus/rust_dev
mkdir -p $O
echo "commit $(git log -1 --format=%H); code state $RERUN_COMMIT, extension $RERUN_EXTENSION, CPUs $(taskset -cp $$ | sed 's/.*: //'), CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"

# The frozen recipe (PROTOCOL.md, "Frozen choices"; runs/sweeps/wumpus_retrain/sweep.json holds the same list).
RECIPE="env=wumpus model.representation=decoder model.observation_horizon=5 training.updates_per_collection=64 training.total_episodes=6400 training.store_eval_episodes=true agent.epsilon=0.25 agent.epsilon_min=0.1 model.value_estimator=double training.retrain_every=50 training.retrain_updates=6400"
SWEEP=rust_wumpus_dev

# Host memory of the sweep's processes, once every 30 s (the run's own monitor covers training only, not the analysis).
( while sleep 30; do
    ps -eo rss=,args= | awk -v t="$(date '+%F %T')" '/[s]weep.py|[m]ain.py/ { printf "%s %d MB %s\n", t, $1 / 1024, ($0 ~ /main.py/ ? "main.py" : "sweep.py") }'
  done >> $O/rss.log ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

prefix=""
for seed in 0 1; do
  prefix=${prefix:+$prefix,}$seed
  echo "seed $seed start $(date '+%F %T')" >> $O/cost.log
  sweep_retry $SWEEP --seeds $prefix $RECIPE >> $O/sweep.log 2>&1 \
    || { failure_excerpt $O/failure.err; echo "the sweep failed at seed $seed: read $O/failure.err"; exit 1; }
  [ -e runs/sweeps/$SWEEP/seed$seed/analysis/report.json ] || { echo "seed $seed has no report"; exit 1; }
  echo "seed $seed end $(date '+%F %T'); training seconds $(cut -d' ' -f1 runs/sweeps/$SWEEP/seed$seed/TRAINED); peak host memory so far $(awk '{ if ($3 > m) m = $3 } END { print m }' $O/rss.log) MB" >> $O/cost.log
done
echo "Wumpus development smoke complete $(date '+%F %T'): runs/sweeps/$SWEEP, $O/cost.log, $O/rss.log"
