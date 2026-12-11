#!/bin/bash
# A stage of the week queue since 2026-12-11: PROTOCOL C-w's check A3 (it was a draft until C-w was registered).
#
# PROTOCOL.md C-w, check A3 (ordered 2026-12-09; review item M3): every canonical Tiger run at its last
# checkpoint, beside best.pt. For each of the 40 runs (runs/sweeps/rust_tiger_jepa and rust_tiger_decoder, the reruns of
# C-u.1; runs/sweeps/polyak and decoder, the stored runs of the Python code), reports/2026-12-10_review_checks/
# tiger_latest_checkpoint.py convert writes a scratch run runs/tiger/rerun/latest/<sweep>/seed<k> whose best.pt holds
# the run's latest.pt networks (CPU), then analyze.py analyses it on the GPU with its default settings (analysis seed
# 12345, as C-u.1 and C-u.4). Nothing is written into a run directory; the reports of C-u.1 and C-u.4 are SHA-256'd
# before and checked after.
# - Read once, after all 40, by `tiger_latest_checkpoint.py readout`: analyze.py prints a summary into the step's log,
#   which is not read.
# - The reruns' code state and launches (rerun_guard: f89acab, the extension, asynchronous launches, CPUs 0-1), as k1a.
# - About 2 min per analysis (k1a: 20 in 0.6 h), so about 1.3 h with the conversions.
# TIMEOUT_HOURS=8
# EXPECTED_HOURS=1.3
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/rerun_guard.sh
rerun_guard || exit 1
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
grep -q '^- \*\*C-w (' $P || { echo "C-w is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { echo "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
T=reports/2026-12-10_review_checks/tiger_latest_checkpoint.py
# The check's script, and this stage itself, must be committed and unchanged (C-w registers them).
PINNED="$0 runs/week/rerun_guard.sh $T"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a script this stage calls has uncommitted changes: not started"; exit 1; }
V=runs/tiger/rerun/latest
mkdir -p $V
excerpt() {  # excerpt <log>: its last lines without any line that may carry a result -> $V/failure.err (C-w: read once)
  tr '\r' '\n' < "$1" | grep -v -i -e 'return' -e 'gain' -e 'regret' -e 'probe' -e 'kl' -e 'bound' -e 'optimal' \
    -e 'gap' -e '[0-9]%|' | awk '!/[0-9][.][0-9]/ || /^ *File "/' | tail -n 80 > $V/failure.err
}
[ -e $V/best_reports.sha256 ] || sha256sum runs/sweeps/rust_tiger_jepa/seed?/analysis/report.json \
  runs/sweeps/rust_tiger_decoder/seed?/analysis/report.json runs/tiger/rerun/stored_on_rust/polyak/seed?/analysis/report.json \
  runs/tiger/rerun/stored_on_rust/decoder/seed?/analysis/report.json > $V/best_reports.sha256
[ "$(wc -l < $V/best_reports.sha256)" = 40 ] || { echo "expected the 40 best.pt reports of C-u.1 and C-u.4"; exit 1; }
for sweep in rust_tiger_jepa rust_tiger_decoder polyak decoder; do
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    S=runs/sweeps/$sweep/seed$seed
    R=$V/$sweep/seed$seed
    [ -e $R/analysed.done ] && continue
    [ -e $S/checkpoints/latest.pt ] && [ -e $S/.hydra/config.yaml ] || { echo "$S is not a complete run"; exit 1; }
    if [ ! -e $R/checkpoints/best.pt ]; then
      gate < /dev/null
      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python $T convert $S $R >> $V/convert.log 2>&1 \
        || { echo "convert failed for $S: read $V/convert.log"; exit 1; }
    fi
    gstep "A3 $sweep seed $seed" $V/${sweep}_seed$seed.analysis.log .venv/bin/python analyze.py $R \
      || { excerpt $V/${sweep}_seed$seed.analysis.log; echo "the analysis of $R failed: read $V/failure.err only"; exit 1; }
    [ -e $R/analysis/report.json ] || { echo "$R has no report"; exit 1; }
    touch $R/analysed.done
  done
done
sha256sum -c --quiet $V/best_reports.sha256 || { echo "A best.pt REPORT CHANGED: see the lines above"; exit 1; }
echo "A3 complete $(date '+%F %T'); the best.pt reports are unchanged. Read once: $T readout"
