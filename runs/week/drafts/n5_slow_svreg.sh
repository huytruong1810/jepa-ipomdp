#!/bin/bash
# PROTOCOL.md C-af: self-prediction without a stop-gradient (Slow SVReg) on Interactive Tiger level 1.
#
# - First the choice of lambda on the development seeds 100 and 101 (analysis seed 20261222). slow_svreg_choice.py reads
#   the reports that exist and names the next run, until it names the chosen value; an interrupted choice goes on where
#   it stopped. Its table goes to choice.log and may be read: these are development runs.
# - Then training seeds 0-9 at the chosen value, analysed as C-u.2.
# - A training that ends in a non-finite loss stops the stage (failure.err says "Non-finite loss"). The registered rule:
#   `touch <run directory>/DIVERGED`, then `rm runs/week/failed/n5_slow_svreg`. The choice counts that run as the
#   worst; one of the ten seeds is left out and not replaced.
# - The slot's rules, the launches and the read-once rule: as in n4_frozen_filter.sh, which must have ended before (it
#   holds the check that the patched code reproduces the old one).
# TIMEOUT_HOURS=120
# EXPECTED_HOURS=6
# Test hooks: STAGE_PYTHON and STAGE_OUTPUT, as in n1_wumpus_stored_on_rust.sh.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
V=${STAGE_OUTPUT:-runs/interpretability/representation_controls/slow_svreg_stage}
PY=${STAGE_PYTHON:-.venv/bin/python}
for library in rerun_guard gate slot controls_arm; do
  source runs/week/$library.sh || { echo "$library.sh cannot be sourced: not started"; exit 1; }
done
slot_begin C-af $V
controls_guard C-af || exit 1
taskset -cp "$(slot_value cpus)" $$ > /dev/null || exit 1                    # rerun_guard pins to 0-1; the slot's CPUs count
[ -e $W/done/n4_frozen_filter ] || { echo "n4_frozen_filter has not ended: not started"; exit 1; }
CHOICE=reports/2026-12-21_representation_controls/slow_svreg_choice.py
controls_pinned $CHOICE runs/week/{rerun_guard,gate,slot,slot_end,controls_arm,train_seed}.sh runs/week/slot.conf \
  runs/week/controls_commit $([ -n "$STAGE_PYTHON" ] || echo "$0") || exit 1

SWEEP=rust_itiger_l1_slow_svreg
arm() {  # arm <sweep> <seed> <analysis seed> <lambda>
  [ -e runs/sweeps/$1/seed$2/DIVERGED ] && return 0
  controls_seed $1 $2 $3 env=itiger env.level=1 model.slow_svreg_weight=$4
}

while :; do
  next=$(python3 -I $CHOICE 2>> $V/choice.log) || { echo "the choice of lambda failed: read $V/choice.log"; exit 1; }
  read -r what weight seed <<< "$next"
  [ "$what" = chosen ] && break
  run=runs/sweeps/${SWEEP}_dev_w$weight/seed$seed
  arm ${SWEEP}_dev_w$weight $seed 20261222 $weight
  [ -e $run/analysis/report.json ] || { echo "$run has no report although its steps are done: not going on"; exit 1; }
done
echo "chosen lambda: $weight" | tee -a $V/choice.log

SEEDS="0 1 2 3 4 5 6 7 8 9" ended=""
for seed in $SEEDS; do
  arm $SWEEP $seed 20261124 $weight
  [ -e runs/sweeps/$SWEEP/seed$seed/DIVERGED ] || ended="$ended${ended:+,}$seed"
done
slot_cpu_step aggregate "sweep.json and aggregate.json" $PY sweep.py $SWEEP --seeds $ended --analysis-seed 20261124 \
  --benchmark runs/benchmarks/rust/itiger_level1.pt env=itiger env.level=1 model.slow_svreg_weight=$weight
echo "C-af's GPU runs complete $(date '+%F %T'). Read once: controls_readout.py slow-svreg reports"
