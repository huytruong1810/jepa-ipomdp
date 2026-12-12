#!/bin/bash
# ABSOLUTE PATH: runs/week/cz_cpu_jobs.sh
# The CPU runs of PROTOCOL C-z (two follow-ups of C-w on the canonical Tiger: C-z.1, the decoded-belief agent's
# decisions on its own histories; C-z.2, A2's regret sum at the last checkpoint), one job at a time beside the GPU
# queue, after the C-x runner.
# Launch (detached; it survives the shell that started it; it waits for the C-x runner by itself):
#   (setsid nohup bash runs/week/cz_cpu_jobs.sh > runs/interpretability/review_checks/cz_cpu_jobs_stdout.log 2>&1 < /dev/null &)
# Design decisions:
# - One jepa CPU job at a time (agreed with the ipomcp project, 2026-12-11: one GPU process and one CPU job). Before
#   every job this runner waits while the C-w or the C-x runner lives (anchored patterns: a shell whose own command
#   line merely contains the text, such as a watcher running pgrep, must not match). runs/week/cpu_job.sh refuses a
#   second job with exit 75, and a job of this runner that took the lock between two C-x jobs would stop the C-x
#   runner.
# - Every job goes through runs/week/cpu_job.sh --resumable: it waits while runs/week/PAUSE exists, names itself in
#   runs/week/CPU_BUSY, runs at nice 19 on CPUs 0-1 with one thread and the GPU hidden, and a PAUSE that appears while
#   it runs stops it; it starts again after the PAUSE. Both scripts write one file per unit atomically and skip a unit
#   whose file exists, so a stop costs at most one unit: one run of C-z.1 (about 5 to 9 minutes) or one run and set of
#   C-z.2 (about 2 minutes, plus a probe fit when a run starts again).
# - Order: C-z.1 on C-u.1's two sweeps, then C-z.2 on them (one job per sweep and part, seeds 0-9).
# - Refuses to start unless C-z is committed in PROTOCOL.md, the code state is the reruns' (as the queue stages check),
#   the two C-z scripts and the two C-w scripts they load are committed unchanged, and A1's 20 files, A2's 100 files
#   and A3's 20 last-checkpoint runs exist; the code state is checked again before every job.
# - Read-once: the plays print timings and whether their checks passed, nothing else; nothing here runs a readout. A
#   failed job stops the runner, and its log's last lines are the failure excerpt.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
R=reports/2026-12-10_review_checks
O=runs/interpretability/review_checks
LOG=$O/cz_cpu_jobs.log
mkdir -p $O
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
grep -q '^- \*\*C-z (' $P || { say "C-z is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { say "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
source runs/week/rerun_guard.sh
code_state() {
  git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
    || { say "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
  [ -z "$(git status --porcelain -- src conf rust)" ] || { say "untracked or changed files under src, conf or rust: not started"; exit 1; }
  [ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { say "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
  for f in tiger_decoded_decisions tiger_regret_sum_latest tiger_untrained_control tiger_regret_sum; do
    git ls-files --error-unmatch $R/$f.py > /dev/null 2>&1 && git diff --quiet HEAD -- $R/$f.py \
      || { say "$R/$f.py is not committed as it is: not started"; exit 1; }
  done
}
code_state
for sweep in rust_tiger_jepa rust_tiger_decoder; do
  for k in 0 1 2 3 4 5 6 7 8 9; do
    [ -e $O/untrained_control/$sweep/seed$k.json ] || { say "A1's $sweep seed $k file is missing: not started"; exit 1; }
    [ -e runs/tiger/rerun/latest/$sweep/seed$k/checkpoints/best.pt ] || { say "A3's last-checkpoint run $sweep seed $k is missing: not started"; exit 1; }
    for e in 12345 20261127 20261128 20261129 20261130; do
      [ -e $O/regret_sum/$sweep/seed${k}_set$e.json ] || { say "A2's $sweep seed $k set $e file is missing: not started"; exit 1; }
    done
  done
done
PY=.venv/bin/python
wait_turn() {   # one jepa CPU job at a time: wait while the C-w or the C-x runner lives
  local said=0
  while pgrep -f "^bash runs/week/cx_cpu_jobs\.sh$" > /dev/null || pgrep -f "^bash runs/week/cw_cpu_checks\.sh$" > /dev/null; do
    [ $said = 0 ] && { say "waiting for the C-x runner to end"; said=1; }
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
say "C-z CPU runs start: commit $(git log -1 --format=%h)"
SEEDS=0,1,2,3,4,5,6,7,8,9
for sweep in rust_tiger_jepa rust_tiger_decoder; do
  job "C-z.1 $sweep" $O/cz1_play.log $PY $R/tiger_decoded_decisions.py play --sweep $sweep --seeds $SEEDS
done
for sweep in rust_tiger_jepa rust_tiger_decoder; do
  job "C-z.2 $sweep" $O/cz2_play.log $PY $R/tiger_regret_sum_latest.py play --sweep $sweep --seeds $SEEDS
done
say "C-z CPU runs complete: run the two readouts once (C-z)"
