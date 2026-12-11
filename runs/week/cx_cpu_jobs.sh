#!/bin/bash
# ABSOLUTE PATH: runs/week/cx_cpu_jobs.sh
# The CPU runs of PROTOCOL C-x (the BA-POMCP campaign of C-r on the migrated code, with its published settings, and
# ours on Tiger for the paired comparison), one job at a time beside the GPU queue, after the C-w runner.
# Launch (detached; it survives the shell that started it; it waits for the C-w runner by itself):
#   mkdir -p runs/baselines/ba_pomcp_rust && (setsid nohup bash runs/week/cx_cpu_jobs.sh > runs/baselines/ba_pomcp_rust/cpu_jobs_stdout.log 2>&1 < /dev/null &)
#   (the folder first: the redirect is opened before the script runs, and the subshell returns 0 even when it fails)
# Design decisions:
# - One jepa CPU job at a time (agreed with the ipomcp project, 2026-12-11: one GPU process and one CPU job). Before
#   every job this runner waits while the C-w runner (runs/week/cw_cpu_checks.sh) lives: runs/week/cpu_job.sh refuses
#   a second job with exit 75, and a job of this runner that took the lock between two C-w jobs would stop the C-w
#   runner. If the C-w runner is started again while a job of this one runs, the C-w runner stops at its first job
#   (exit 75) and is started again once this runner has ended.
# - Every job goes through runs/week/cpu_job.sh --resumable: it waits while runs/week/PAUSE exists, names itself in
#   runs/week/CPU_BUSY (the queue's PAUSED_ACK stays honest), runs at nice 19 on CPUs 0-1 with one thread and the GPU
#   hidden, and a PAUSE that appears while it runs stops it; it starts again after the PAUSE. Both scripts write one
#   file per unit atomically and skip a unit whose file exists, so a stop costs at most one unit: one Tiger seed of
#   paired episodes (about a minute), or one BA-POMCP part (one run's learning period or one chunk of its paired
#   episodes).
# - Order (C-x): ours on Tiger first (paired_episodes.py play on C-u.1's two sweeps, seeds 0-9, best.pt, N = 50; about
#   a minute a seed), then BA-POMCP on Tiger (0.0 to 0.4 CPU-hours per arm, the migration's smoke) and on the
#   Interactive Tiger (1.5 to 1.6 per arm), each by `ba_pomcp_baseline.py parallel --workers 1` (one worker on one
#   thread; the pool's parent process waits). The level-1 Interactive Tiger arms' paired files were written by C-u.2's
#   stages; they are checked here, not played.
# - Refuses to start unless C-x is committed in PROTOCOL.md, the code state is the reruns' (as the queue stages check)
#   and the two scripts are committed unchanged; the code state is checked again after the wait.
# - Read-once: the play steps print timings only (paired_episodes.py play: seconds and peak RSS per seed;
#   ba_pomcp_baseline.py parallel: one line per finished part with its seconds); nothing here runs a readout. A failed
#   job stops the runner, and its log's last lines are the failure excerpt.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
E=reports/2026-10-19_eval_protocol
O=runs/baselines/ba_pomcp_rust
LOG=$O/cpu_jobs.log
mkdir -p $O
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
grep -q '^- \*\*C-x (' $P || { say "C-x is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { say "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
source runs/week/rerun_guard.sh
code_state() {
  git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
    || { say "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
  [ -z "$(git status --porcelain -- src conf rust)" ] || { say "untracked or changed files under src, conf or rust: not started"; exit 1; }
  [ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { say "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
  for f in paired_episodes ba_pomcp_baseline; do
    git ls-files --error-unmatch $E/$f.py > /dev/null 2>&1 && git diff --quiet HEAD -- $E/$f.py \
      || { say "$E/$f.py is not committed as it is: not started"; exit 1; }
  done
}
code_state
[ -e $O/itiger_fold.pt ] || { say "$O/itiger_fold.pt is missing (ba_pomcp_baseline.py prepare): not started"; exit 1; }
for sweep in rust_itiger_l1_jepa rust_itiger_l1_decoder; do
  for k in 0 1 2 3 4 5 6 7 8 9; do
    [ -e runs/sweeps/$sweep/seed$k/paired_seed11.npz ] || { say "runs/sweeps/$sweep/seed$k/paired_seed11.npz is missing (C-u.2's stage writes it): not started"; exit 1; }
  done
done
PY=.venv/bin/python
wait_turn() {   # one jepa CPU job at a time: wait while the C-w runner lives
  # Anchored: the runner's command line is exactly this; an unanchored pattern also matches any shell whose own
  # command line merely contains the text (a watcher that runs pgrep with it, for one), and would wait on that.
  local said=0
  while pgrep -f "^bash runs/week/cw_cpu_checks\.sh$" > /dev/null; do
    [ $said = 0 ] && { say "waiting for the C-w runner to end"; said=1; }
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
say "C-x CPU runs start: commit $(git log -1 --format=%h)"

# Ours on Tiger: the paired episodes of simulator seed 11 for C-u.1's two sweeps (one job per sweep, its missing seeds)
for sweep in rust_tiger_jepa rust_tiger_decoder; do
  missing=""
  for k in 0 1 2 3 4 5 6 7 8 9; do [ -e runs/sweeps/$sweep/seed$k/paired_seed11.npz ] || missing="$missing${missing:+,}$k"; done
  [ -z "$missing" ] && { say "C-x ours $sweep: done before"; continue; }
  job "C-x ours $sweep (seeds $missing)" $O/paired_play.log $PY $E/paired_episodes.py play runs/sweeps/$sweep --seeds $missing
done

# BA-POMCP, the published settings, one worker: Tiger, then the Interactive Tiger
for domain in tiger itiger; do
  job "C-x BA-POMCP $domain" $O/$domain.log $PY $E/ba_pomcp_baseline.py parallel --domain $domain --workers 1
done
say "C-x CPU runs complete: run the six readouts once (C-x, Readouts)"
