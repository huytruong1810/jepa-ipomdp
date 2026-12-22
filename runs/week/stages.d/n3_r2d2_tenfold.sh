#!/bin/bash
# PROTOCOL.md C-ad: the model-free baseline (R2D2-lite) at ten times C-v's interaction, held-out training seeds 5-14, on
# C-v's five analysis sets.
#
# - Per seed: training with total_episodes=64000, every other setting C-v's, and the set-1 analysis in one step (at most
#   1.7 h: ten times C-v's 612 s, which was measured under blocking launches), then the analyses of sets 2-5 (under a
#   minute each; the script skips a finished training).
# - A training cannot be resumed: the script starts it again from the beginning when final.pt is missing. A step that
#   could not end inside the slot is not started (SLOT_STEP_MINUTES).
# - Launches are asynchronous, the queue's default (ruling of 2026-12-06): they shorten a training, the bits do not depend on
#   them, and a driver fault costs one seed, which the queue runs again.
# - It runs only in a GPU slot agreed with the ipomcp project (slot.sh, slot.conf). A closed slot kills the running step and
#   ends the stage with exit 75; in the next slot `rm runs/week/failed/n3_r2d2_tenfold` and it goes on after the last
#   finished step.
# - Single read. The step logs hold the training's own evaluations (128 games): on a failure read failure.err only.
# TIMEOUT_HOURS=120
# EXPECTED_HOURS=17
# Test hooks: STAGE_PYTHON and STAGE_OUTPUT, as in n1_wumpus_stored_on_rust.sh.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
V=${STAGE_OUTPUT:-runs/baselines/r2d2_tenfold_stage}
PY=${STAGE_PYTHON:-.venv/bin/python}
source runs/week/rerun_guard.sh || { echo "rerun_guard.sh cannot be sourced: not started"; exit 1; }
source runs/week/gate.sh || { echo "gate.sh cannot be sourced: not started"; exit 1; }
source runs/week/slot.sh || { echo "slot.sh cannot be sourced: not started"; exit 1; }
slot_begin C-ad $V
rerun_guard || exit 1
taskset -cp "$(slot_value cpus)" $$ > /dev/null || exit 1                    # rerun_guard pins to 0-1; the slot's CPUs count

RUNNER=reports/2026-10-19_eval_protocol/recurrent_dqn_baseline.py
grep -q '^- \*\*C-ad (' reports/2026-10-19_eval_protocol/PROTOCOL.md || { echo "C-ad is not registered in PROTOCOL.md: not started"; exit 1; }
PINNED="$RUNNER reports/2026-12-10_review_checks/r2d2_tenfold_readout.py reports/2026-12-02_rust_migration/wumpus_rerun_readout.py
  runs/week/rerun_guard.sh runs/week/gate.sh runs/week/slot.sh runs/week/slot.conf runs/week/slot_end.sh"
[ -n "$STAGE_PYTHON" ] || PINNED="$PINNED $0"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a file this stage uses has uncommitted changes: not started"; exit 1; }

SEEDS="5 6 7 8 9 10 11 12 13 14"
NAME=r2d2_tenfold_heldout
play() {  # play <marker> <label> <seed> <analysis seed> <output>
  slot_step $1 "$2" $PY $RUNNER $NAME $3 --analysis-seed $4 --output $5 --set total_episodes=64000
}

for seed in $SEEDS; do
  SLOT_STEP_MINUTES=105
  play seed$seed "baseline x10, seed $seed, trained, set 20261019" $seed 20261019 analysis_heldout
  SLOT_STEP_MINUTES=5
  for set in 20261210 20261211 20261212 20261213; do
    play seed${seed}_$set "baseline x10, seed $seed, set $set" $seed $set analysis_heldout_$set
  done
done
echo "C-ad complete $(date '+%F %T'). Read once: reports/2026-12-10_review_checks/r2d2_tenfold_readout.py"
