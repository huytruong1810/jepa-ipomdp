#!/bin/bash
# PROTOCOL.md C-u.1: the canonical Tiger on the migrated code. Two sweeps of training seeds 0-9 at the default
# configuration, as the stored sweeps `polyak` and `decoder`: the JEPA representation and the decoder representation,
# with the default analysis (512 episodes, analysis seed 12345).
# Nothing of an arm is read before reports/2026-12-02_rust_migration/tiger_rerun_readout.py, once, after all twenty
# seeds: the sweeps' output goes to files that are not read, and a failure names an excerpt without results.
# A failure means the rerun is incomplete: the stage is resumable (sweep.py skips analysed seeds).
# TIMEOUT_HOURS=14
# EXPECTED_HOURS=5.5
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/sweep_retry.sh
source runs/week/rerun_guard.sh
rerun_guard || exit 1
O=runs/tiger/rerun
mkdir -p $O
SEEDS=0,1,2,3,4,5,6,7,8,9

arm() {  # arm <sweep name> [hydra overrides...]
  local name=$1 seed; shift
  [ -e $O/$name.done ] && return 0
  sweep_retry $name --seeds $SEEDS "$@" > $O/$name.sweep.log 2>&1 \
    || { failure_excerpt $O/$name.failure.err
         echo "the sweep $name failed: read $O/$name.failure.err, not $O/$name.sweep.log and not sweep_retry_last.err"; exit 1; }
  for seed in ${SEEDS//,/ }; do
    [ -e runs/sweeps/$name/seed$seed/analysis/report.json ] || { echo "seed $seed of $name has no report"; exit 1; }
  done
  touch $O/$name.done
  echo "$name complete $(date '+%F %T')"
}
arm rust_tiger_jepa
arm rust_tiger_decoder model.representation=decoder
echo "C-u.1 complete. Read once: reports/2026-12-02_rust_migration/tiger_rerun_readout.py runs/sweeps/rust_tiger_jepa runs/sweeps/rust_tiger_decoder"
