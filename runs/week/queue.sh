#!/bin/bash
# Week queue: runs the stage scripts in runs/week/stages.d/ in lexical order, ONE at a time.
# Launch (detached, survives a reaped shell):
#   (setsid nohup bash runs/week/queue.sh > runs/week/queue_stdout.log 2>&1 < /dev/null &)
#
# Design decisions:
# - The directory is re-scanned after every stage, so stages can be added while the queue runs. A stage is done when
#   runs/week/done/<stage> exists; a failed stage is logged and retried only after its marker runs/week/failed/<stage>
#   is deleted by hand (fail loudly). The ONE exception is the intermittent WSL driver fault: a stage, or a gstep
#   step, that fails with one of its two texts (DRIVER_FAULT below) is rerun once after the gate. The rerun is the
#   same command under the same conditions, so no result can differ from a clean first run.
#     "CUDA error: unknown error": three times on 2026-11-14, with asynchronous launches.
#     "CUDA error: an illegal memory access was encountered": 2026-12-07 05:31, with asynchronous launches, in the
#       last evaluation play of an Interactive Tiger run (stage j0_gap_smoke). It is the device's fault and not the
#       run's: this queue's own once-a-minute nvidia-smi query, another process, stalled for the same 7 min 45 s
#       before the error (runs/week/machine.log has no line from 05:23:27 to 05:31:12), and the same play had run
#       eight times in that training.
#   No such fault has been seen with CUDA_LAUNCH_BLOCKING=1 (every GPU stage from 2026-11-14 to 2026-12-05).
# - One queue only: an flock on runs/week/queue.lock (two queues once wrote into queue.log on 2026-10-31).
# - Gate (before every stage, and before every step through gate / gstep / sweep_retry). It lives in gate.sh beside
#   this script, which is sourced below and whose header lists what it waits for: runs/week/PAUSE (another project
#   asks for a quiet machine; its one line says owner, since, until), WSL's and the Windows host's available memory
#   (thresholds in runs/week/gate.conf, read at every poll), a foreign GPU job, and a hand-run jepa GPU step
#   (runs/week/GPU_BUSY with a live pid other than the calling stage). It is a file of its own since 2026-12-12 so
#   that it can change without a restart of the queue, which would kill the running stage: a stage that sources
#   gate.sh itself gets the file's current gate even when this queue is older.
#   While the gate waits on PAUSE, or the queue is idle under PAUSE, runs/week/PAUSED_ACK exists: no queue step is
#   running, so the owner of PAUSE can start its timing run. (PAUSE alone only stops NEW steps; a running seed can
#   take ~3 h.) The gate logs when a wait starts and how long it lasted.
# - jepa CPU jobs outside the queue (added 2026-12-11; the CPU checks of PROTOCOL C-w and the BA-POMCP campaign run
#   beside the GPU queue on CPUs 0-1) go through runs/week/cpu_job.sh. It claims runs/week/CPU_BUSY (label, its pid,
#   then its command's process group, start) before it looks for a PAUSE a last time, and holds it while its command
#   runs. PAUSED_ACK promises that NO jepa process is running, so it is written only while no live CPU_BUSY exists
#   (its pid or its group alive) and no GPU_BUSY names a live process other than the caller (ack_pause; a step run by
#   hand outside the queue counts, a review of 2026-12-11), and STATUS names the job. The gate does not wait on
#   CPU_BUSY: GPU steps and one CPU job run side by side within the agreed allowance. A CPU_BUSY whose pid and group
#   are both gone is stale and ignored.
# - Polling is 60 s (it was 30 min idle and 5 min in the gate: a new or re-armed stage started up to 33 min late).
# - Status for people and for the other projects' sessions: runs/week/STATUS is rewritten every minute (state,
#   stage, stage pid, since, expected end, the GPU step, PAUSE, memory, GPU, load). runs/week/machine.log gets one
#   line per minute for post-mortems (a crash on 2026-10-16 left no evidence). A "STALL?" line is logged when a
#   running stage has changed no file for 60 minutes: neither its own log nor a file under the folders it names, one a
#   line, in runs/week/.activity (slot.sh does so for a slot's stage; the queue removes the file before each stage).
#   Until 2026-12-21 the check walked all of runs/ and reports/ every ten minutes. WSL's file cache takes the memory of
#   such a walk from Windows, and the workstation's shared rules count it as heavy work.
# - A stage runs in its own session with SIGINT at its default disposition (a background job of a non-interactive
#   shell otherwise ignores SIGINT, and so would main.py). After TIMEOUT_HOURS (stage header, default 48) the queue
#   sends SIGINT to the stage's process group, so main.py writes latest.pt, then SIGTERM 10 minutes later.
# - Stage output is APPENDED to runs/week/logs_<stage>.out with a header per attempt (date, commit, clean or dirty
#   tree); the old truncation lost the evidence of failed attempts.
# - Every stage inherits CUDA_LAUNCH_BLOCKING=0, asynchronous kernel launches (since 2026-12-06). From 2026-11-14 the
#   queue exported 1, the workaround of the driver fault. Measured on 2026-12-05
#   (reports/2026-12-02_rust_migration/README.md, phase 6): blocking launches make a Tiger-size seed 2.3 to 2.6 times
#   slower and a Wumpus recipe seed 16% slower, and a run ends in the same bytes under either setting, so only the
#   fault's rate can differ. A step or a seed that hits the fault is rerun (gstep here, sweep_retry.sh). The value is
#   exported, not left unset, so no stage depends on the environment the queue was started from. A stage that needs
#   synchronous launches (a cProfile of GPU calls, or a fault that keeps coming back) exports
#   CUDA_LAUNCH_BLOCKING=1 itself and says why.
# - Every stage inherits JEPA_GPU_NICE=5 (a training run is bound by the one Python thread that launches its
#   kernels; under CPU contention a seed took 9 h instead of 2.5 h; agreed with the ipomcp session on 2026-11-15,
#   whose non-timing workers run at nice 10).
# - After every stage the audit manifest is verified (sha256sum -c), so an overwritten pinned artifact is seen at once.
#
# Stage header lines the queue reads (optional):  # TIMEOUT_HOURS=<int>   # EXPECTED_HOURS=<number>
# Test hooks (environment): WEEK_DIR, QUEUE_POLL_SECONDS, QUEUE_HEARTBEAT_SECONDS, QUEUE_TIMEOUT_UNIT_SECONDS; gate.sh
# has GATE_SETTLE_SECONDS. With WEEK_DIR set, gate.conf is read from that directory.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
W=${WEEK_DIR:-runs/week}
mkdir -p $W/done $W/failed $W/stages.d
exec 9> $W/queue.lock
flock -n 9 || { echo "[$(date '+%F %T')] another queue holds $W/queue.lock; not starting" >&2; exit 1; }
POLL=${QUEUE_POLL_SECONDS:-60}
export W POLL OMP_NUM_THREADS=2 CUDA_LAUNCH_BLOCKING=0 JEPA_GPU_NICE=5
export DRIVER_FAULT='CUDA error: unknown error\|CUDA error: an illegal memory access'   # a grep pattern; see the header
MANIFEST=reports/2026-11-14_submission_audit/MANIFEST.sha256

qlog() { echo "[$(date '+%F %T')] $*" >> $W/queue.log; }

# cpu_busy: true while runs/week/CPU_BUSY names a live pid or a process group with a live member (a jepa CPU job of
# runs/week/cpu_job.sh, or the command it started; header).
cpu_busy() {
  local cpid cgid
  [ -e $W/CPU_BUSY ] || return 1
  cpid=$(sed -n 's/.* pid=\([0-9][0-9]*\).*/\1/p' $W/CPU_BUSY | head -1)
  cgid=$(sed -n 's/.* group=\([0-9][0-9]*\).*/\1/p' $W/CPU_BUSY | head -1)
  { [ -n "$cpid" ] && kill -0 "$cpid" 2>/dev/null; } || { [ -n "$cgid" ] && kill -0 -- -"$cgid" 2>/dev/null; }
}

# gpu_busy_other: true while runs/week/GPU_BUSY names a live process other than the caller (a GPU step run by hand,
# or another stage's), or holds no pid and is younger than 6 h (as the gate reads it).
gpu_busy_other() {
  local bpid
  [ -e $W/GPU_BUSY ] || return 1
  bpid=$(sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' $W/GPU_BUSY | head -1)
  if [ -n "$bpid" ]; then
    [ "$bpid" != "$$" ] && kill -0 "$bpid" 2>/dev/null
  else
    [ -n "$(find $W/GPU_BUSY -mmin -360 2>/dev/null)" ]
  fi
}

# ack_pause: PAUSED_ACK exists exactly while PAUSE does and no jepa process runs (the caller runs no step; header).
ack_pause() {
  if [ -e $W/PAUSE ] && ! cpu_busy && ! gpu_busy_other; then
    [ -e $W/PAUSED_ACK ] || echo "no jepa queue step or CPU job is running since $(date '+%F %T')" > $W/PAUSED_ACK
  else
    rm -f $W/PAUSED_ACK
  fi
}

# The gate: gate, host_mb and gate_value come from gate.sh beside this script (its header has the design). Without the
# file the queue does not start: no step may run ungated.
source "$(dirname "$0")/gate.sh" \
  || { echo "[$(date '+%F %T')] $(dirname "$0")/gate.sh cannot be sourced; not starting" >&2; exit 1; }
declare -F gate gate_value host_mb > /dev/null \
  || { echo "[$(date '+%F %T')] gate.sh does not define gate, gate_value and host_mb; not starting" >&2; exit 1; }

# gstep <label> <logfile> <command...>: one GPU step of a stage. Gate, GPU_BUSY (label, the stage's pid, start time),
# the command at JEPA_GPU_NICE with its output appended to <logfile>, and one rerun if it failed with the driver fault.
gstep() {
  local label=$1 logf=$2 rc try
  shift 2
  for try in 1 2; do
    gate
    echo "$label pid=$$ since=$(date '+%F %T')" > $W/GPU_BUSY
    nice -n $JEPA_GPU_NICE "$@" >> "$logf" 2>&1
    rc=$?
    rm -f $W/GPU_BUSY
    qlog "step $label exit $rc (try $try)"
    [ $rc = 0 ] && return 0
    { [ $try = 1 ] && tail -c 20000 "$logf" | grep -q "$DRIVER_FAULT"; } || return $rc
    qlog "step $label: $(tail -c 20000 "$logf" | grep -o "$DRIVER_FAULT" | tail -1) (driver fault), one rerun"
  done
  return $rc
}
export -f gate gate_value host_mb gstep qlog cpu_busy gpu_busy_other ack_pause

heartbeat() {
  local qpid=$1 n=0 stalled=0 st stage since exp spid mem gpu util load end busy cpu
  exec 9>&-   # the heartbeat must not hold the queue's lock: a killed queue frees it at once
  while kill -0 $qpid 2>/dev/null; do
    mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    IFS=', ' read -r gpu util < <(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
    load=$(cut -d' ' -f1-3 /proc/loadavg)
    echo "$(date '+%F %T') mem_avail_mb=$mem gpu_used_mib=$gpu gpu_util_pct=$util load=$load" >> $W/machine.log
    IFS='|' read -r st stage since exp spid < $W/.state
    end=""
    # Epoch arithmetic: GNU date reads "<time> + 42 minutes" as a time-zone offset and fails.
    [ -n "$exp" ] && [ -n "$since" ] && end=$(date -d "@$(( $(date -d "$since" +%s) + $(awk -v h="$exp" 'BEGIN {print int(h * 3600)}') ))" '+%F %T' 2>/dev/null)
    busy=none; [ -e $W/GPU_BUSY ] && busy=$(head -1 $W/GPU_BUSY)
    cpu=none; cpu_busy && cpu=$(head -1 $W/CPU_BUSY)
    {
      echo "project=jepa_ipomdp"
      echo "updated=$(date '+%F %T')"
      echo "queue_pid=$qpid"
      echo "state=$st"
      echo "stage=${stage:-none}"
      echo "stage_pid=${spid:-none}"
      echo "since=${since:-none}"
      echo "expected_end=${end:-unknown}"
      echo "gate_waiting_on=$([ -e $W/.gate ] && head -1 $W/.gate || echo nothing)"
      echo "gpu_step=$busy"
      echo "cpu_job=$cpu"
      echo "pause=$([ -e $W/PAUSE ] && echo "yes ($(head -1 $W/PAUSE))" || echo no)"
      echo "paused_ack=$([ -e $W/PAUSED_ACK ] && echo yes || echo no)"
      echo "mem_available_mb=$mem"
      echo "gpu_used_mib=$gpu"
      echo "gpu_util_pct=$util"
      echo "load=$load"
      echo "contract=PAUSE stops new jepa steps and CPU jobs; PAUSED_ACK means none is running; GPU_BUSY names the jepa GPU step, CPU_BUSY the jepa CPU job; only jepa writes STATUS, GPU_BUSY, CPU_BUSY, PAUSED_ACK"
    } > $W/STATUS.tmp && mv $W/STATUS.tmp $W/STATUS
    n=$((n + 1))
    if [ "$st" = running ] && [ $((n % 10)) = 0 ] && [ ! -e $W/.gate ]; then
      if [ -z "$(find $W/logs_$stage.out $(cat $W/.activity 2>/dev/null) -type f -mmin -60 -print -quit 2>/dev/null)" ]; then
        [ $stalled = 0 ] && { qlog "STALL? stage $stage has changed no file for 60 min (its log, the folders in .activity)"; stalled=1; }
      else
        stalled=0
      fi
    fi
    sleep ${QUEUE_HEARTBEAT_SECONDS:-60}
  done
}

set_state() { echo "$1" > $W/.state; }

set_state "idle||||"
rm -f $W/.gate
heartbeat $$ &
qlog "queue start, pid $$, commit $(git log -1 --format=%h), poll ${POLL}s"
idle_said=0
while :; do
  next=""
  for f in $(ls $W/stages.d/*.sh 2>/dev/null | sort); do
    s=$(basename $f .sh)
    [ -e $W/done/$s ] || [ -e $W/failed/$s ] || { next=$f; break; }
  done
  if [ -z "$next" ]; then
    [ $idle_said = 0 ] && { qlog "no pending stage; idle"; idle_said=1; }
    set_state "idle||||"
    ack_pause
    sleep $POLL 9>&-
    continue
  fi
  idle_said=0
  s=$(basename $next .sh)
  tmo=$(sed -n 's/^# TIMEOUT_HOURS=\([0-9][0-9]*\).*/\1/p' $next | head -1); tmo=${tmo:-48}
  exp=$(sed -n 's/^# EXPECTED_HOURS=\([0-9.][0-9.]*\).*/\1/p' $next | head -1)
  for attempt in 1 2; do
    set_state "gate_wait|$s|$(date '+%F %T')||"
    gate
    head=$(git log -1 --format=%h)
    dirty=$(git diff --quiet HEAD -- src conf reports main.py sweep.py analyze.py && echo clean || echo dirty)
    off=$(stat -c %s $W/logs_$s.out 2>/dev/null || echo 0)
    rm -f $W/.activity                                          # the stage names its own folders (header, STALL?)
    echo "===== $s attempt $attempt, $(date '+%F %T'), commit $head ($dirty tree) =====" >> $W/logs_$s.out
    qlog "stage $s START attempt $attempt (commit $head, $dirty tree, timeout ${tmo} h)"
    setsid env --default-signal=INT bash $next >> $W/logs_$s.out 2>&1 &
    spid=$!
    set_state "running|$s|$(date '+%F %T')|$exp|$spid"
    deadline=$(( $(date +%s) + tmo * ${QUEUE_TIMEOUT_UNIT_SECONDS:-3600} ))
    timed_out=0
    while kill -0 $spid 2>/dev/null; do
      sleep 5 9>&-
      now=$(date +%s)
      if [ $timed_out = 0 ] && [ $now -ge $deadline ]; then
        timed_out=1; kill_at=$((now + 600))
        qlog "stage $s TIMEOUT after ${tmo} h: SIGINT to its process group"
        kill -INT -- -$spid 2>/dev/null
      elif [ $timed_out = 1 ] && [ $now -ge $kill_at ]; then
        timed_out=2
        qlog "stage $s still alive 10 min after SIGINT: SIGTERM"
        kill -TERM -- -$spid 2>/dev/null
      fi
    done
    wait $spid
    rc=$?
    if [ -e $W/GPU_BUSY ]; then
      bpid=$(sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' $W/GPU_BUSY | head -1)
      { [ -n "$bpid" ] && kill -0 "$bpid" 2>/dev/null; } || { qlog "removing the GPU_BUSY that stage $s left behind"; rm -f $W/GPU_BUSY; }
    fi
    if [ $rc = 0 ]; then touch $W/done/$s; qlog "stage $s DONE"; break; fi
    if [ $attempt = 1 ] && [ $timed_out = 0 ] && tail -c +$((off + 1)) $W/logs_$s.out | grep -q "$DRIVER_FAULT"; then
      qlog "stage $s failed rc=$rc with a CUDA driver fault: one automatic rerun"
      continue
    fi
    touch $W/failed/$s
    qlog "stage $s FAILED rc=$rc$([ $timed_out != 0 ] && echo ' (timeout)')"
    break
  done
  if [ -f $MANIFEST ]; then
    bad=$(sha256sum -c --quiet $MANIFEST 2>&1 | grep -c -v '^sha256sum: WARNING')
    [ "$bad" = 0 ] && qlog "manifest OK after $s" || qlog "MANIFEST MISMATCH after $s: $bad lines (sha256sum -c --quiet $MANIFEST)"
  fi
done
