#!/bin/bash
# PROTOCOL.md C-u.5 (post hoc, registered before this stage): the stored level-1 arms of E1 (runs/sweeps/itiger_l1_jepa
# and runs/sweeps/itiger_l1_decoder, seeds 0-9, best.pt, trained by the Python code) analysed by the migrated code's
# analysis against the rebuilt benchmark file, on the rerun's 512 episodes (analysis seed 20261124). It separates the
# episode set and the benchmark file from the networks' training in C-u.3's flag on the learned planner's gap.
# Nothing is written into a stored run: analyze.py writes <run>/analysis/, so each stored run is analysed through a
# directory that links to its .hydra and checkpoints (runs/itiger/e1/stored_on_rust/<arm>/seed<k>). The stored
# reports' SHA-256 are taken before and checked after.
# Nothing is read before the readouts: analyze.py prints a summary, which goes to files that are not read.
# TIMEOUT_HOURS=8
# EXPECTED_HOURS=1.5
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/rerun_guard.sh
rerun_guard || exit 1
grep -q '\*\*C-u.5 (' reports/2026-10-19_eval_protocol/PROTOCOL.md || { echo "C-u.5 is not registered in PROTOCOL.md: not started"; exit 1; }
BENCH=runs/benchmarks/rust/itiger_level1.pt
V=runs/itiger/e1/stored_on_rust
mkdir -p $V
[ -e $V/stored_reports.sha256 ] || sha256sum runs/sweeps/itiger_l1_jepa/seed?/analysis/report.json runs/sweeps/itiger_l1_decoder/seed?/analysis/report.json > $V/stored_reports.sha256
for arm in itiger_l1_jepa itiger_l1_decoder; do
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    S=$PWD/runs/sweeps/$arm/seed$seed
    R=$V/$arm/seed$seed
    [ -e $R/analysed.done ] && continue
    [ -e $S/checkpoints/best.pt ] && [ -e $S/.hydra/config.yaml ] && [ -e $S/TRAINED ] && [ -d $S/tensorboard ] || { echo "$S is not a complete run"; exit 1; }
    mkdir -p $R
    ln -sfn $S/.hydra $R/.hydra
    ln -sfn $S/checkpoints $R/checkpoints
    ln -sfn $S/TRAINED $R/TRAINED          # e1_readout.py prints C-s.6 from these two: the STORED run's training cost
    ln -sfn $S/tensorboard $R/tensorboard
    gstep "C-u.5 $arm seed $seed" $V/${arm}_seed$seed.analysis.log .venv/bin/python analyze.py $R --benchmark $BENCH --seed 20261124 || exit 1
    [ -e $R/analysis/report.json ] || { echo "$R has no report"; exit 1; }
    touch $R/analysed.done
  done
done
sha256sum -c --quiet $V/stored_reports.sha256 || { echo "A STORED REPORT CHANGED: see the lines above"; exit 1; }
echo "C-u.5 complete $(date '+%F %T'); the stored reports are unchanged. Read once per arm: e1_readout.py arm $V/<arm> --benchmark $BENCH"
