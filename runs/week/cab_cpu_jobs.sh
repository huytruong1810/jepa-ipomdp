#!/bin/bash
# ABSOLUTE PATH: runs/week/cab_cpu_jobs.sh
# The CPU runs of PROTOCOL C-ab: the canonical Tiger's decoded-belief agent with a probe fitted on random and planner
# histories. One job at a time beside the GPU queue, after the C-aa runner.
# Launch (detached; it survives the shell that started it; it waits for the C-aa runner by itself):
#   (setsid nohup bash runs/week/cab_cpu_jobs.sh > runs/interpretability/review_checks/cab_cpu_jobs_stdout.log 2>&1 < /dev/null &)
# Design decisions:
# - One jepa CPU job at a time (agreed with the ipomcp project, 2026-12-11: one GPU process and one CPU job).
#   - Before every job this runner waits while the C-aa runner lives. The pgrep pattern is anchored, so a shell whose
#     own command line merely contains the text, such as a watcher running pgrep, does not match.
#   - runs/week/cpu_job.sh refuses a second job with exit 75.
# - Every job goes through runs/week/cpu_job.sh --resumable:
#   - it waits while runs/week/PAUSE exists, and names itself in runs/week/CPU_BUSY;
#   - it runs at nice 19 on CPUs 0-1, with one thread and the GPU hidden;
#   - a PAUSE that appears while it runs stops it, and it starts again after the PAUSE.
#   - The script writes one file per run, atomically, and skips a run whose file exists, so a stop costs at most one
#     run (about 10 minutes).
# - Order: rust_tiger_jepa, then rust_tiger_decoder, seeds 0-9 each.
# - The runner refuses to start unless:
#   - C-ab is committed in PROTOCOL.md;
#   - the code state is the reruns' (as the queue stages check);
#   - the C-ab script and the four sibling scripts it loads are committed unchanged;
#   - its inputs exist: the 20 runs' best.pt, A2's 100 files and C-z.1's 20 files.
#   The code state is checked again before every job.
# - Read-once: the plays print timings and whether their checks passed, nothing else, and nothing here runs the
#   readout. A failed job stops the runner, and its log's last lines are the failure excerpt.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
R=reports/2026-12-10_review_checks
F=$R/tiger_mixed_probe.py
O=runs/interpretability/review_checks
LOG=$O/cab_cpu_jobs.log
mkdir -p $O
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
grep -q '^- \*\*C-ab (' $P || { say "C-ab is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { say "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
source runs/week/rerun_guard.sh
code_state() {
  git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
    || { say "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
  [ -z "$(git status --porcelain -- src conf rust)" ] || { say "untracked or changed files under src, conf or rust: not started"; exit 1; }
  [ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { say "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
  for f in tiger_mixed_probe tiger_untrained_control tiger_regret_sum tiger_decoded_decisions tiger_regret_sum_latest; do
    git ls-files --error-unmatch $R/$f.py > /dev/null 2>&1 && git diff --quiet HEAD -- $R/$f.py \
      || { say "$R/$f.py is not committed as it is: not started"; exit 1; }
  done
}
code_state
for sweep in rust_tiger_jepa rust_tiger_decoder; do
  for k in 0 1 2 3 4 5 6 7 8 9; do
    [ -e runs/sweeps/$sweep/seed$k/checkpoints/best.pt ] || { say "runs/sweeps/$sweep/seed$k lacks best.pt: not started"; exit 1; }
    [ -e $O/decoded_decisions/$sweep/seed$k.json ] || { say "C-z.1's $sweep seed $k file is missing: not started"; exit 1; }
    for e in 12345 20261127 20261128 20261129 20261130; do
      [ -e $O/regret_sum/$sweep/seed${k}_set$e.json ] || { say "A2's $sweep seed $k set $e file is missing: not started"; exit 1; }
    done
  done
done
PY=.venv/bin/python
wait_turn() {   # one jepa CPU job at a time: wait while the C-aa runner lives
  local said=0
  while pgrep -f "^bash runs/week/caa_cpu_jobs\.sh$" > /dev/null; do
    [ $said = 0 ] && { say "waiting for the C-aa runner to end"; said=1; }
    sleep 60
  done
}
job() {   # job <label> <log> <command...>; a failure stops the runner
  local label=$1 logf=$2 rc
  wait_turn
  code_state
  runs/week/cpu_job.sh --resumable "$@"
  rc=$?
  if [ $rc = 75 ]; then say "$label: another jepa CPU job runs; stopped (start this runner again when it has ended)"; exit 1; fi
  if [ $rc != 0 ]; then say "$label FAILED (exit $rc); the last lines of $logf are the failure excerpt"; exit 1; fi
  say "$label done"
}
say "C-ab CPU runs start: commit $(git log -1 --format=%h)"
SEEDS=0,1,2,3,4,5,6,7,8,9
for sweep in rust_tiger_jepa rust_tiger_decoder; do
  job "C-ab $sweep" $O/cab_play.log $PY $F play --sweep $sweep --seeds $SEEDS
done
say "C-ab CPU runs complete: run the readout once (C-ab)"
