#!/bin/bash
# ABSOLUTE PATH: runs/week/cw_cpu_checks.sh
# The CPU checks of PROTOCOL C-w (A8, A1, A2) at their registered size, one job at a time beside the GPU queue.
# Launch (detached; it survives the shell that started it):
#   mkdir -p runs/interpretability/review_checks && (setsid nohup bash runs/week/cw_cpu_checks.sh > runs/interpretability/review_checks/cpu_checks_stdout.log 2>&1 < /dev/null &)
#   (the folder first: the redirect is opened before the script runs, and the subshell returns 0 even when it fails)
# Design decisions:
# - Every job goes through runs/week/cpu_job.sh: it waits while runs/week/PAUSE exists, names itself in
#   runs/week/CPU_BUSY (so the queue's PAUSED_ACK stays honest), and runs at nice 19, one thread, on CPUs 0-1, the GPU
#   hidden. One job is one run (A1: one Tiger run, about 20 to 40 min; A2: one run on its five evaluation sets, the
#   probes fitted once; A8: its two references at both levels, minutes, then one arm's ten runs of decisions, by
#   estimate 10 to 20 min), so a PAUSE written with its usual lead time (1 h or more) is honoured
#   between jobs. Every job is --resumable (cpu_job.sh): a PAUSE that appears while one runs stops it and it
#   starts again after the PAUSE (the per-level, per-run and per-set files are written atomically and skipped when
#   present), so no job holds back a PAUSE.
# - Order: A8 (about an hour; its references' first full run is its rehearsal: a check that fails stops the
#   runner, and C-w's tolerance rule is applied and committed before it is started again), A1, A2. A job whose output
#   file exists is skipped (the scripts skip it as well), so the runner can be started again after a stop and
#   continues.
# - A2's scope rule of C-w: the first registered A2 job (rust_tiger_jepa seed 0 on set 12345, full size, run by hand
#   through cpu_job.sh before this runner) is timed; above 10 minutes on one thread A2 covers rust_tiger_jepa only. Set
#   A2_SWEEPS="rust_tiger_jepa" in the environment then; the default is both sweeps. The A2 readout names the same
#   scope (tiger_regret_sum.py readout --sweeps ...).
# - Refuses to start unless C-w is committed and the code state is the reruns' (as the queue stages check), and
#   unless the three scripts are committed unchanged: their rows record the commit, and C-w registers them as
#   committed with it.
# - Read-once: the play steps print timings and check statistics only (no result); nothing here runs a readout. A
#   failed job stops the runner, and its log's last lines are the failure excerpt.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
D=reports/2026-12-10_review_checks
L=runs/interpretability/review_checks
LOG=$L/cpu_checks.log
mkdir -p $L
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
grep -q '^- \*\*C-w (' $P || { say "C-w is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { say "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
source runs/week/rerun_guard.sh
git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
  || { say "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
[ -z "$(git status --porcelain -- src conf rust)" ] || { say "untracked or changed files under src, conf or rust: not started"; exit 1; }
[ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { say "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
for f in itiger_no_tom_reference tiger_untrained_control tiger_regret_sum; do
  git ls-files --error-unmatch $D/$f.py > /dev/null 2>&1 && git diff --quiet HEAD -- $D/$f.py \
    || { say "$D/$f.py is not committed as it is: not started"; exit 1; }
done
PY=.venv/bin/python
A2_SWEEPS=${A2_SWEEPS:-"rust_tiger_jepa rust_tiger_decoder"}
say "C-w CPU checks start: commit $(git log -1 --format=%h), A2 sweeps: $A2_SWEEPS"
job() {   # job [--resumable] <label> <log> <command...>; a failure stops the runner
  local flag="" label logf rc
  [ "$1" = "--resumable" ] && { flag=$1; shift; }
  label=$1 logf=$2
  runs/week/cpu_job.sh $flag "$@"
  rc=$?
  if [ $rc = 75 ]; then say "$label: another jepa CPU job runs; stopped (start this runner again when it has ended)"; exit 1; fi
  if [ $rc != 0 ]; then say "$label FAILED (exit $rc); the last lines of $logf are the failure excerpt"; exit 1; fi
  say "$label done"
}

# A8: the two references at both levels (minutes), then the decisions, one job per arm (its ten runs)
if [ -e $L/no_tom_reference/level1.json ] && [ -e $L/no_tom_reference/level2.json ]; then say "A8 references done before"
else job --resumable "C-w A8 references" $L/a8_play.log $PY $D/itiger_no_tom_reference.py play
fi
for level in 1 2; do
  for rep in jepa decoder; do
    n=0
    for k in 0 1 2 3 4 5 6 7 8 9; do [ -e $L/no_tom_reference/decisions/l${level}_${rep}_seed$k.json ] && n=$((n + 1)); done
    [ $n = 10 ] && continue
    job --resumable "C-w A8 decisions level $level $rep" $L/a8_decide.log $PY $D/itiger_no_tom_reference.py decide \
      --level $level --representation $rep --seeds 0,1,2,3,4,5,6,7,8,9
  done
done

# A1 (one run per job)
for sweep in rust_tiger_jepa rust_tiger_decoder; do
  for k in 0 1 2 3 4 5 6 7 8 9; do
    [ -e $L/untrained_control/$sweep/seed$k.json ] && continue
    job --resumable "C-w A1 $sweep seed $k" $L/a1_play.log $PY $D/tiger_untrained_control.py play --sweep $sweep --seeds $k
  done
done

# A2 (one run per job, its five evaluation sets)
for sweep in $A2_SWEEPS; do
  for k in 0 1 2 3 4 5 6 7 8 9; do
    n=0
    for e in 12345 20261127 20261128 20261129 20261130; do [ -e $L/regret_sum/$sweep/seed${k}_set$e.json ] && n=$((n + 1)); done
    [ $n = 5 ] && continue
    job --resumable "C-w A2 $sweep seed $k" $L/a2_play.log $PY $D/tiger_regret_sum.py play --sweep $sweep --seeds $k
  done
done
say "C-w CPU checks complete: run the three readouts once (C-w, Rules); A2's with --sweeps ${A2_SWEEPS// /,}"
