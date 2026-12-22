#!/bin/bash
# PROTOCOL.md C-ae: the whole agent on a recurrent filter that is never trained, canonical Tiger and Interactive Tiger
# level 1, training seeds 0-9 each.
#
# - First three checks of the patched code; nothing else starts if one fails:
#     1. the tests of the two test files the patch changes;
#     2. the golden fingerprints (the two new options have golden files of their own, recorded when the patch is applied);
#     3. C-u.1's JEPA seed 0, trained and analysed again: its final state, best.pt and report must equal the stored ones
#        bit for bit (controls_checks.py).
# - Then a training (at most 17 min) and an analysis (at most 5 min) per seed, the Tiger arm first (controls_arm.sh).
# - Last, on the CPU: the filters of all twenty runs against their initial ones, and sweep.py over the finished runs. It
#   trains and analyses nothing there: it checks the settings of every report and writes sweep.json and aggregate.json.
# - It runs only in a GPU slot agreed with the ipomcp project (slot.sh, slot.conf). A closed slot kills the running step
#   and ends the stage with exit 75; in the next slot `rm runs/week/failed/n4_frozen_filter` and it goes on after the
#   last finished step.
# - Launches are asynchronous, the queue's default, as in C-u.
# - Read once. The step logs hold the trainings' own evaluations and the analyses' summaries: on a failure read
#   failure.err only. The logs of the tests, the fingerprints and the checks hold no quantity and may be read.
# TIMEOUT_HOURS=120
# EXPECTED_HOURS=7
# Test hooks: STAGE_PYTHON and STAGE_OUTPUT, as in n1_wumpus_stored_on_rust.sh.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
V=${STAGE_OUTPUT:-runs/interpretability/representation_controls/frozen_stage}
PY=${STAGE_PYTHON:-.venv/bin/python}
for library in rerun_guard gate slot controls_arm; do
  source runs/week/$library.sh || { echo "$library.sh cannot be sourced: not started"; exit 1; }
done
slot_begin C-ae $V
controls_guard C-ae || exit 1
taskset -cp "$(slot_value cpus)" $$ > /dev/null || exit 1                    # rerun_guard pins to 0-1; the slot's CPUs count
CHECKS=reports/2026-12-21_representation_controls/controls_checks.py
controls_pinned $CHECKS runs/week/{rerun_guard,gate,slot,slot_end,controls_arm,train_seed}.sh runs/week/slot.conf \
  runs/week/controls_commit $([ -n "$STAGE_PYTHON" ] || echo "$0") || exit 1

SLOT_STEP_MINUTES=40
slot_cpu_step tests "the tests of the patch" $PY -m pytest -q -p no:cacheprovider tests/test_training_run.py tests/test_wumpus.py
slot_cpu_step golden "the golden fingerprints" $PY -m pytest -q -p no:cacheprovider -m golden
controls_seed rust_tiger_jepa_patched 0 12345
slot_cpu_step reproduction "C-u.1 JEPA seed 0 reproduced on the patched code" \
  $PY $CHECKS reproduction runs/sweeps/rust_tiger_jepa_patched/seed0 runs/sweeps/rust_tiger_jepa/seed0

SEEDS="0 1 2 3 4 5 6 7 8 9"
FROZEN="model.representation=decoder model.frozen_filter=true"
for seed in $SEEDS; do controls_seed rust_tiger_frozen $seed 12345 $FROZEN; done
for seed in $SEEDS; do controls_seed rust_itiger_l1_frozen $seed 20261124 env=itiger env.level=1 $FROZEN; done

slot_cpu_step filters "the frozen filters are the initial ones" $PY $CHECKS frozen rust_tiger_frozen rust_itiger_l1_frozen
slot_cpu_step aggregate_tiger "sweep.json and aggregate.json, Tiger" \
  $PY sweep.py rust_tiger_frozen --seeds ${SEEDS// /,} --analysis-seed 12345 $FROZEN
slot_cpu_step aggregate_fold "sweep.json and aggregate.json, the fold" \
  $PY sweep.py rust_itiger_l1_frozen --seeds ${SEEDS// /,} --analysis-seed 20261124 \
  --benchmark runs/benchmarks/rust/itiger_level1.pt env=itiger env.level=1 $FROZEN
echo "C-ae's GPU runs complete $(date '+%F %T'). Read once: controls_readout.py frozen reports"
