#!/bin/bash
# ABSOLUTE PATH: runs/week/caa_cpu_jobs.sh
# The CPU runs of PROTOCOL C-aa (A13: the Interactive Tiger agents' value by a regret sum against the best growl
# counter), one job at a time beside the GPU queue, after the C-z runner.
# Launch (detached; it survives the shell that started it; it waits for the C-z runner by itself):
#   (setsid nohup bash runs/week/caa_cpu_jobs.sh > runs/interpretability/review_checks/caa_cpu_jobs_stdout.log 2>&1 < /dev/null &)
# Design decisions:
# - One jepa CPU job at a time (agreed with the ipomcp project, 2026-12-11: one GPU process and one CPU job). Before
#   every job this runner waits while the C-z runner lives (anchored pattern: a shell whose own command line merely
#   contains the text, such as a watcher running pgrep, must not match). runs/week/cpu_job.sh refuses a second job
#   with exit 75.
# - Every job goes through runs/week/cpu_job.sh --resumable: it waits while runs/week/PAUSE exists, names itself in
#   runs/week/CPU_BUSY, runs at nice 19 on CPUs 0-1 with one thread and the GPU hidden, and a PAUSE that appears while
#   it runs stops it; it starts again after the PAUSE. The script writes one file per unit atomically (a level and set
#   of the references; a run of an arm) and skips a unit whose file exists, so a stop costs at most one unit (one run,
#   about 6 to 12 minutes).
# - Order: the references (both levels: the reference agent and the counter, with every reproduction check), then the
#   four arms, level 1 before level 2, JEPA before the decoder, seeds 0-9 each.
# - Refuses to start unless C-aa is committed in PROTOCOL.md, the code state is the reruns' (as the queue stages
#   check), the A13 script is committed unchanged, and its inputs exist: A8's two level files, the forty runs' best.pt
#   and analysis reports, and the twenty level-1 paired files of C-x. The code state is checked again before every job.
# - Read-once: the script's plays print timings and whether their checks passed, nothing else; nothing here runs the
#   readout. A failed job stops the runner, and its log's last lines are the failure excerpt.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
F=reports/2026-12-10_review_checks/itiger_counter_regret_sum.py
O=runs/interpretability/review_checks
LOG=$O/caa_cpu_jobs.log
mkdir -p $O
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
grep -q '^- \*\*C-aa (' $P || { say "C-aa is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { say "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
source runs/week/rerun_guard.sh
code_state() {
  git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
    || { say "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
  [ -z "$(git status --porcelain -- src conf rust)" ] || { say "untracked or changed files under src, conf or rust: not started"; exit 1; }
  [ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { say "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
  git ls-files --error-unmatch $F > /dev/null 2>&1 && git diff --quiet HEAD -- $F \
    || { say "$F is not committed as it is: not started"; exit 1; }
}
code_state
for level in 1 2; do
  [ -e $O/no_tom_reference/level$level.json ] || { say "A8's level-$level file is missing: not started"; exit 1; }
  for rep in jepa decoder; do
    for k in 0 1 2 3 4 5 6 7 8 9; do
      run=runs/sweeps/rust_itiger_l${level}_$rep/seed$k
      [ -e $run/checkpoints/best.pt ] && [ -e $run/analysis/report.json ] || { say "$run lacks best.pt or its report: not started"; exit 1; }
      [ $level = 2 ] || [ -e $run/paired_seed11.npz ] || { say "$run lacks C-x's paired file: not started"; exit 1; }
    done
  done
done
PY=.venv/bin/python
wait_turn() {   # one jepa CPU job at a time: wait while the C-z runner lives
  local said=0
  while pgrep -f "^bash runs/week/cz_cpu_jobs\.sh$" > /dev/null; do
    [ $said = 0 ] && { say "waiting for the C-z runner to end"; said=1; }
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
say "C-aa CPU runs start: commit $(git log -1 --format=%h)"
job "C-aa references" $O/caa_references.log $PY $F references
SEEDS=0,1,2,3,4,5,6,7,8,9
for level in 1 2; do
  for rep in jepa decoder; do
    job "C-aa level $level $rep" $O/caa_play.log $PY $F play --level $level --representation $rep --seeds $SEEDS
  done
done
say "C-aa CPU runs complete: run the readout once (C-aa)"
