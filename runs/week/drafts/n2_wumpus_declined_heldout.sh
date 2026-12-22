#!/bin/bash
# PROTOCOL.md C-ac: the declined-decision analysis (the glitter ratio, the flip shares, the probes at the turned latents) on
# the ten held-out Wumpus runs of C-v, best.pt, analysis seed 20261019. One replay of 512 games per run.
#
# - Step 1 runs the whole path at full size on the development run runs/sweeps/rust_wumpus_dev/seed0 (analysis seed 12345),
#   into a folder of its own. It is the rehearsal of the saved-file checks and the timing; if it fails, no held-out run
#   has been touched. Then training seeds 5-14.
# - The script reads the run directories and writes only into runs/interpretability/review_checks/declined_heldout. It prints progress, timings, state counts and check
#   results, no quantity.
# - It runs only in a GPU slot agreed with the ipomcp project (slot.sh, slot.conf). A closed slot kills the running step and
#   ends the stage with exit 75; in the next slot `rm runs/week/failed/n2_wumpus_declined_heldout` and it goes on after
#   the last finished step. What a killed step left behind is removed before it runs again.
# - Launches are blocking, as in C-v's stages. The bits do not depend on it (gpu_checks.log).
# TIMEOUT_HOURS=120
# EXPECTED_HOURS=3.5
# Test hooks: STAGE_PYTHON and STAGE_OUTPUT, as in n1_wumpus_stored_on_rust.sh.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
V=${STAGE_OUTPUT:-runs/interpretability/review_checks/declined_heldout}
PY=${STAGE_PYTHON:-.venv/bin/python}
source runs/week/rerun_guard.sh || { echo "rerun_guard.sh cannot be sourced: not started"; exit 1; }
source runs/week/gate.sh || { echo "gate.sh cannot be sourced: not started"; exit 1; }
source runs/week/slot.sh || { echo "slot.sh cannot be sourced: not started"; exit 1; }
slot_begin C-ac $V
rerun_guard || exit 1
taskset -cp "$(slot_value cpus)" $$ > /dev/null || exit 1                    # rerun_guard pins to 0-1; the slot's CPUs count
export CUDA_LAUNCH_BLOCKING=1

SCRIPT=reports/2026-12-10_review_checks/wumpus_declined_heldout.py
grep -q '^- \*\*C-ac (' reports/2026-10-19_eval_protocol/PROTOCOL.md || { echo "C-ac is not registered in PROTOCOL.md: not started"; exit 1; }
PINNED="$SCRIPT reports/2026-11-15_interpretability/tiger_reanalysis.py
  runs/week/rerun_guard.sh runs/week/gate.sh runs/week/slot.sh runs/week/slot.conf runs/week/slot_end.sh"
[ -n "$STAGE_PYTHON" ] || PINNED="$PINNED $0"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a file this stage uses has uncommitted changes: not started"; exit 1; }

SEEDS="5 6 7 8 9 10 11 12 13 14"
SWEEP=runs/sweeps/rust_wumpus_heldout
SET1=20261019
fresh() {  # fresh <marker> <path under $V without its extension>: removes what a killed step left behind
  local ext
  [ -e $V/$1.done ] && return 0
  for ext in json npz partial.json partial.npz; do rm -f "$V/$2.$ext"; done
}

for seed in $SEEDS; do
  for f in .hydra/config.yaml checkpoints/best.pt checkpoints/latest.pt analysis_heldout/report.json analysis_heldout/games.npz; do
    [ -e $SWEEP/seed$seed/$f ] || { echo "$SWEEP/seed$seed/$f is missing: not started"; exit 1; }
  done
done

fresh development development/rust_wumpus_dev_seed0_a12345
slot_step development "the whole path on the development run" $PY $SCRIPT run runs/sweeps/rust_wumpus_dev/seed0 \
  --analysis-seed 12345 --analysis-output analysis --out $V/development
for seed in $SEEDS; do
  fresh seed$seed rust_wumpus_heldout_seed${seed}_a$SET1
  slot_step seed$seed "seed $seed, set $SET1" $PY $SCRIPT run $SWEEP/seed$seed --analysis-seed $SET1 \
    --analysis-output analysis_heldout --out $V
done
echo "C-ac complete $(date '+%F %T'). Read once: $SCRIPT readout $SWEEP/seed{5..14}"
