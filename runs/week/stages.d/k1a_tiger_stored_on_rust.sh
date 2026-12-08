#!/bin/bash
# PROTOCOL.md C-u.4 (post hoc, registered before this stage): the twenty stored canonical Tiger runs of the Python code
# (runs/sweeps/polyak and runs/sweeps/decoder, best.pt) analysed by the migrated code's own analysis, which plays
# them on the same 512 episodes as the reruns of C-u.1 (analysis seed 12345). It separates the analysis side (the
# Rust simulator's episodes, the Rust tree in the evaluation play) from the reruns' trained networks.
# Nothing is written into a stored run: analyze.py writes <run>/analysis/, so each stored run is analysed through a
# directory that links to its .hydra and checkpoints (runs/tiger/rerun/stored_on_rust/<sweep>/seed<k>). The stored
# reports' SHA-256 are taken before and checked after.
# Nothing is read before the readout, once, after all twenty: analyze.py prints a summary, which goes to files that
# are not read.
# TIMEOUT_HOURS=6
# EXPECTED_HOURS=0.6
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/rerun_guard.sh
rerun_guard || exit 1
grep -q '\*\*C-u.4 (' reports/2026-10-19_eval_protocol/PROTOCOL.md || { echo "C-u.4 is not registered in PROTOCOL.md: not started"; exit 1; }
V=runs/tiger/rerun/stored_on_rust
mkdir -p $V
[ -e $V/stored_reports.sha256 ] || sha256sum runs/sweeps/polyak/seed?/analysis/report.json runs/sweeps/decoder/seed?/analysis/report.json > $V/stored_reports.sha256
for sweep in polyak decoder; do
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    S=$PWD/runs/sweeps/$sweep/seed$seed
    R=$V/$sweep/seed$seed
    [ -e $R/analysed.done ] && continue
    [ -e $S/checkpoints/best.pt ] && [ -e $S/.hydra/config.yaml ] || { echo "$S is not a complete run"; exit 1; }
    mkdir -p $R
    ln -sfn $S/.hydra $R/.hydra
    ln -sfn $S/checkpoints $R/checkpoints
    gstep "C-u.4 $sweep seed $seed" $V/${sweep}_seed$seed.analysis.log .venv/bin/python analyze.py $R || exit 1
    [ -e $R/analysis/report.json ] || { echo "$R has no report"; exit 1; }
    touch $R/analysed.done
  done
done
sha256sum -c --quiet $V/stored_reports.sha256 || { echo "A STORED REPORT CHANGED: see the lines above"; exit 1; }
echo "C-u.4 complete $(date '+%F %T'); the stored reports are unchanged. Read once:"
echo "  tiger_rerun_readout.py $V/polyak $V/decoder; rerun_against_stored.py tiger runs/sweeps/rust_tiger_<rep> $V/<sweep>"
