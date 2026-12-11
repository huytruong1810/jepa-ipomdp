#!/bin/bash
# ABSOLUTE PATH: runs/week/cpu_job.sh
# One jepa CPU job outside the week queue, under the machine contract (runs/week/queue.sh, header):
#   runs/week/cpu_job.sh [--resumable] <label> <logfile> <command...>
# Design decisions:
# - The GPU queue runs one GPU step at a time; CPU-only work (the checks of PROTOCOL C-w, the BA-POMCP campaign of C-x)
#   runs beside it, ONE job at a time, within the allowance agreed with the ipomcp project: CPUs 0-1, one thread,
#   nice 19, the GPU hidden. Running it as a queue stage would hold the GPU queue for the whole CPU run.
# - One job at a time: an exclusive lock on runs/week/cpu_job.lock (flock), held by this script and inherited by the
#   command, so it holds while either lives (even if this script is killed outright). A second job is refused with
#   exit status 75.
# - A PAUSE (another project's quiet window) stops new jepa CPU jobs as it stops new GPU steps: the job waits while
#   runs/week/PAUSE exists. The claim is race-free (a review of 2026-12-11): the job writes its marker
#   runs/week/CPU_BUSY first (atomically), withdraws a PAUSED_ACK that was written before the marker, and only then
#   looks for a PAUSE once more; if one appeared meanwhile it removes its marker and waits. The queue writes
#   PAUSED_ACK ("no jepa process is running") only while no live CPU_BUSY exists (queue.sh, cpu_busy and ack_pause),
#   so once the claim holds no acknowledgement can be written until the job ends.
# - The marker names this script's pid and, once the command runs, its process group (the command runs under setsid:
#   the background child of this non-interactive script is no group leader, so setsid does not fork and $! is the
#   group's id). The queue counts the job as running while either is alive, so a command orphaned by a killed wrapper
#   still holds back the acknowledgement. The marker is removed when the job ends, only if it is this job's, and only
#   after the whole group has gone (pool workers can outlive their parent for a moment; SIGKILL after 60 s).
# - --resumable, for a command that skips the work it finished before and writes every output atomically (the
#   BA-POMCP campaign's job files, the checks' per-seed and per-set files): a PAUSE that appears while it runs stops it
#   (SIGTERM to its process group), the marker is removed so the PAUSE can be acknowledged, and the command starts
#   again, by a new claim, once the PAUSE is gone. A long run (the campaign: about 4 CPU-hours) then never holds back a
#   PAUSE; at most the unfinished piece of work is played again. Without the flag a job runs to its end (short jobs;
#   the queue withholds the acknowledgement meanwhile).
# - The command's output is appended to <logfile>, framed by start and exit lines; the exit status is the command's.
#   The log may hold results: a caller of a registered run reads only its exit status and, on a failure, the log's
#   last lines (the read-once rule).
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
W=runs/week
resumable=0
[ "$1" = "--resumable" ] && { resumable=1; shift; }
[ $# -ge 3 ] || { echo "usage: runs/week/cpu_job.sh [--resumable] <label> <logfile> <command...>" >&2; exit 2; }
label=$1 logf=$2
shift 2
mkdir -p "$(dirname "$logf")"
child=""
since=$(date '+%F %T')

say() { echo "[$(date '+%F %T')] $label: $*" >> "$logf"; }

wait_for_pause() {   # wait while a PAUSE exists, saying so once in the log
  local said=0
  while [ -e $W/PAUSE ]; do
    [ $said = 0 ] && { say "waiting while $W/PAUSE exists ($(head -1 $W/PAUSE))"; said=1; }
    sleep 60
  done
  [ $said = 1 ] && say "PAUSE gone"
  return 0
}

mark() {             # mark [group]: (re)write this job's marker atomically
  echo "$label pid=$$${1:+ group=$1} since=$since" > $W/CPU_BUSY.$$ && mv -f $W/CPU_BUSY.$$ $W/CPU_BUSY
}

release() {          # remove the marker if it is this job's
  [ -e $W/CPU_BUSY ] && command grep -q " pid=$$ " $W/CPU_BUSY && rm -f $W/CPU_BUSY
  return 0
}

claim() {            # hold the marker with no PAUSE present (design decisions, the claim)
  while :; do
    wait_for_pause
    mark
    rm -f $W/PAUSED_ACK
    [ -e $W/PAUSE ] || return 0
    release
  done
}

drain() {            # drain <group>: wait until no process of the group is left, SIGKILL after 60 s
  local i
  for i in $(seq 60); do
    kill -0 -- -"$1" 2>/dev/null || return 0
    sleep 1
  done
  kill -KILL -- -"$1" 2>/dev/null
  sleep 1
  return 0
}

cleanup() {          # on any exit: stop a command still running, then remove this job's marker
  if [ -n "$child" ]; then
    kill -TERM -- -"$child" 2>/dev/null
    drain "$child"
  fi
  release
}

exec 9>> $W/cpu_job.lock
if ! flock -n 9; then
  echo "another jepa CPU job runs ($(head -1 $W/CPU_BUSY 2>/dev/null)): $label not started" >&2
  exit 75
fi
trap cleanup EXIT
trap 'exit 143' TERM INT
claim
say "start$([ $resumable = 1 ] && echo ' (resumable)')"
while :; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
    setsid nice -n 19 taskset -c 0-1 "$@" >> "$logf" 2>&1 < /dev/null &
  child=$!
  mark "$child"
  stopped=0
  if [ $resumable = 1 ]; then
    while kill -0 "$child" 2>/dev/null; do
      if [ -e $W/PAUSE ]; then
        kill -TERM -- -"$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null
        stopped=1
        break
      fi
      sleep 5
    done
  fi
  wait "$child"
  rc=$?
  drain "$child"
  child=""
  [ $stopped = 1 ] || break
  say "stopped for a PAUSE (exit $rc); it starts again when the PAUSE is gone"
  release
  claim
  say "restarted after the PAUSE"
done
say "exit $rc"
exit $rc
