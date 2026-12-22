#!/bin/bash
# PROTOCOL.md C-v.6 (post hoc, registered before this stage): the ten stored held-out Wumpus networks of the Python code
# (C-o: runs/sweeps/wumpus_retrain_heldout seeds 5-9, runs/sweeps/wumpus_retrain_heldout_w11 seeds 10-14) played by the
# migrated code on the rerun's five analysis sets. It separates the analysis side (the games, the simulator, the search
# streams) from the networks, as C-u.4 and C-u.5 did on Tiger and Interactive Tiger.
#
# - Steps: 1. (CPU) the last checkpoint of each stored run as final_retrain.pt; 2. (CPU) the training seeds where it is
#   not best.pt; 3. best.pt on set 1, returns and probes; 4. best.pt's returns on sets 2-5; 5. the last checkpoint of the
#   seeds of step 2, set 1 and then sets 2-5. 70 GPU steps of 4 to 6 minutes.
# - Nothing is written into a stored run. Each is played through runs/wumpus/stored_on_rust/seed<k>: .hydra and main.log
#   are links, checkpoints/ is a directory of its own with links to best.pt and latest.pt, so that
#   final_retrain_checkpoint.py writes its file there. The stored reports' and game files' SHA-256 and the stored
#   checkpoints' sizes and times are taken before and checked after.
# - It runs only in a GPU slot agreed with the ipomcp project (slot.sh; the slot's terms are in slot.conf). A closed slot
#   kills the running step and ends the stage with exit 75; in the next slot `rm runs/week/failed/n1_wumpus_stored_on_rust`
#   and it goes on after the last finished step. What a killed step left behind is removed before it runs again.
# - Launches are blocking, as in C-v's stages. The bits do not depend on it (gpu_checks.log).
# - Single read: no step prints a return. On a failure read runs/wumpus/stored_on_rust/failure.err only.
# TIMEOUT_HOURS=120
# EXPECTED_HOURS=5.7
# Test hook: STAGE_PYTHON (a stand-in for the interpreter, to try the order of the steps without a device).
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
V=${STAGE_OUTPUT:-runs/wumpus/stored_on_rust}
PY=${STAGE_PYTHON:-.venv/bin/python}
source runs/week/rerun_guard.sh || { echo "rerun_guard.sh cannot be sourced: not started"; exit 1; }
source runs/week/gate.sh || { echo "gate.sh cannot be sourced: not started"; exit 1; }
source runs/week/slot.sh || { echo "slot.sh cannot be sourced: not started"; exit 1; }
slot_begin C-v.6 $V
rerun_guard || exit 1
taskset -cp "$(slot_value cpus)" $$ > /dev/null || exit 1                    # rerun_guard pins to 0-1; the slot's CPUs count
export CUDA_LAUNCH_BLOCKING=1

M=reports/2026-12-02_rust_migration
RETURNS=$M/wumpus_returns_play.py FULL=$M/wumpus_analyze_checkpoint.py READOUT=$M/wumpus_stored_on_rust_readout.py
LAST=reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py
grep -q '\*\*C-v.6 (' reports/2026-10-19_eval_protocol/PROTOCOL.md || { echo "C-v.6 is not registered in PROTOCOL.md: not started"; exit 1; }
PINNED="$RETURNS $FULL $READOUT $LAST $M/wumpus_rerun_readout.py runs/week/rerun_guard.sh runs/week/gate.sh runs/week/slot.sh
  runs/week/slot.conf runs/week/slot_end.sh"
[ -n "$STAGE_PYTHON" ] || PINNED="$PINNED $0"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a file this stage uses has uncommitted changes: not started"; exit 1; }

SEEDS="5 6 7 8 9 10 11 12 13 14"
SET1=20261019
OTHER_SETS="20261210 20261211 20261212 20261213"
stored() { if [ $1 -le 9 ]; then echo $PWD/runs/sweeps/wumpus_retrain_heldout/seed$1; else echo $PWD/runs/sweeps/wumpus_retrain_heldout_w11/seed$1; fi; }
out() {  # out <set> [latest]: the analysis directory under a run (wumpus_rerun_readout.py output_name)
  local base=analysis_heldout; [ $1 = $SET1 ] || base=analysis_heldout_$1
  echo $base${2:+_latest}
}
fresh() {  # fresh <marker> <path under $V>: removes what a killed step left behind
  [ -e $V/$1.done ] || rm -rf "${V:?}/$2"
}
record() {  # the stored files, to compare before and after
  local seed
  for seed in $SEEDS; do sha256sum $(stored $seed)/analysis_heldout/report.json $(stored $seed)/analysis_heldout/games.npz; done
  for seed in $SEEDS; do stat -c '%n %s %Y' $(stored $seed)/checkpoints/*.pt; done
}

for seed in $SEEDS; do
  S=$(stored $seed) R=$V/seed$seed
  for f in .hydra/config.yaml main.log checkpoints/best.pt checkpoints/latest.pt analysis_heldout/report.json analysis_heldout/games.npz; do
    [ -e $S/$f ] || { echo "$S/$f is missing: not started"; exit 1; }
  done
  mkdir -p $R/checkpoints
  ln -sfn $S/.hydra $R/.hydra
  ln -sfn $S/main.log $R/main.log
  for f in best.pt latest.pt; do ln -sfn $S/checkpoints/$f $R/checkpoints/$f; done
done
[ -e $V/stored_before.txt ] || record > $V/stored_before.txt

# 1 and 2. The last checkpoint of each run, and the seeds where it is not best.pt.
for seed in $SEEDS; do
  fresh final_retrain_seed$seed seed$seed/checkpoints/final_retrain.pt
  slot_cpu_step final_retrain_seed$seed "final_retrain.pt, seed $seed" $PY $LAST $V/seed$seed
done
slot_cpu_step differs "the last checkpoints that differ" $PY $READOUT --checkpoints --root $V
DIFFERENT=$(python3 -c 'import json, sys; print(*json.load(open(sys.argv[1])))' $V/last_checkpoint_differs.json) || exit 1
echo "the last checkpoint is not best.pt on seeds: $DIFFERENT"

# 3 and 4. best.pt: the full analysis on set 1, the returns on sets 2-5.
for seed in $SEEDS; do
  fresh best_seed$seed seed$seed/$(out $SET1)
  slot_step best_seed$seed "best.pt analysis, seed $seed, set $SET1" $PY $FULL $V/seed$seed --seed $SET1 \
    --output $(out $SET1) --checkpoint best.pt
done
for set in $OTHER_SETS; do
  for seed in $SEEDS; do
    fresh best_returns_seed${seed}_$set seed$seed/$(out $set)
    slot_step best_returns_seed${seed}_$set "best.pt returns, seed $seed, set $set" $PY $RETURNS $V/seed$seed --seed $set \
      --output $(out $set)
  done
done

# 5. The last checkpoint where it is not best.pt.
for seed in $DIFFERENT; do
  fresh last_seed$seed seed$seed/$(out $SET1 latest)
  slot_step last_seed$seed "last checkpoint analysis, seed $seed, set $SET1" $PY $FULL $V/seed$seed --seed $SET1 \
    --output $(out $SET1 latest) --checkpoint final_retrain.pt
done
for set in $OTHER_SETS; do
  for seed in $DIFFERENT; do
    fresh last_returns_seed${seed}_$set seed$seed/$(out $set latest)
    slot_step last_returns_seed${seed}_$set "last checkpoint returns, seed $seed, set $set" $PY $RETURNS $V/seed$seed --seed $set \
      --checkpoint final_retrain.pt --output $(out $set latest)
  done
done

record | cmp -s - $V/stored_before.txt || { echo "A STORED FILE CHANGED: compare the stored runs with $V/stored_before.txt"; exit 1; }
echo "C-v.6 complete $(date '+%F %T'); the stored files are unchanged. Read once: $READOUT"
