#!/bin/bash
# The week queue's gate: what a step of jepa's waits for before it starts. This file is sourced, never executed:
#   - by runs/week/queue.sh, which exports its functions to every stage (gstep calls gate before each GPU step);
#   - by a stage itself (`source runs/week/gate.sh || exit 1`) when the queue that started it may be older than this
#     file. A function defined in the stage's shell replaces the exported one of the same name, and the exported
#     gstep calls the gate it finds there.
# It needs the queue's environment: W (the week directory), POLL, and the functions qlog and ack_pause.
#
# Design decisions:
# - A file of its own (2026-12-12). The gate used to live in queue.sh, whose functions are fixed when the queue starts,
#   and a restart of the queue kills the running stage. On that day the gate had to gain a wait on the Windows host's
#   memory while a stage of two GPU-days was queued behind a running one. A sourced file changes for the next stage
#   that starts, and the thresholds (next point) change at the next poll.
# - Thresholds are read from runs/week/gate.conf at EVERY poll (gate_value), one "<key>=<integer>" line per key. A
#   missing, repeated or malformed key makes the gate wait and say so: it never falls back to a built-in number.
# - The gate waits while any of these holds, tested in this order:
#     1. runs/week/PAUSE exists (another project asks for a quiet machine; queue.sh's header has the contract). The
#        host is read only after this test, so no Windows process is started during a PAUSE.
#     2. gate.conf lacks a threshold.
#     3. WSL's MemAvailable is below wsl_available_min_mb.
#     4. The Windows host's available memory cannot be read, or is below host_available_min_mb (next point).
#     5. nvidia-smi gives no number, or GPU memory in use is 4000 MiB or more (a foreign GPU job; one jepa training
#        uses 2.2 to 3.6 GB, so a hand-run jepa step is caught by the next rule instead).
#     6. runs/week/GPU_BUSY names a live pid other than the calling stage (a hand-run jepa GPU step), or holds no pid
#        and is younger than 6 h. A GPU_BUSY whose pid is dead is stale and ignored.
#   In a stage that runs in a GPU slot agreed with another project (slot.sh, since 2026-12-21) the slot's own
#   conditions come before these (slot_wait), and a closed slot ends the stage instead of waiting.
#   ack_pause (queue.sh) keeps PAUSED_ACK in step at every poll. The gate logs when a wait starts and how long it
#   lasted, and writes the current reason to runs/week/.gate at every poll (STATUS shows it as gate_waiting_on).
# - The host's memory (host_mb, 2026-12-12). The GPU of a WSL guest is paravirtualised and needs memory on the Windows
#   host. GPU work on a host short of memory preceded the blue screens of 2026-10-26 and 2026-11-16, and on 2026-12-12
#   the host fell to 0.6 GB available while a training ran. WSL's own MemAvailable cannot see this: the VM may grow
#   to 24 of the host's 31.4 GB, and Windows held 6 to 10 GB itself that day.
#   The step's own memory counts, because the VM takes it from the host. Measured on 2026-12-12 at one sample a second:
#   a process that took 1.5 GB inside WSL lowered Windows' available memory by 0.7 to 0.9 GB within 12 s, and its exit
#   gave about 0.9 GB back within 10 s (the VM grows with its contents and reports freed pages back within seconds).
#   So host_available_min_mb is what must remain while the step runs plus the step's resident memory; gate.conf says
#   which numbers. A reading that fails makes the gate wait: it never guesses.
#   The reading is a performance counter read through PowerShell (2 to 7 s). It works from a systemd user unit, which
#   has no WSL_INTEROP in its environment (checked with a throwaway unit on 2026-12-12).
# - Settle re-reads. A step that follows another is gated a few seconds after its predecessor exits, before the VM has
#   returned all of that process's memory, so the first reading can be low by up to the step's size. The first three
#   host shortfalls of one gate call are therefore read again after GATE_SETTLE_SECONDS (15 s) each, without a log
#   line or a .gate file; only then is the wait declared, logged, and polled every POLL seconds.
# - Every function here returns 0, so a stage that runs under `set -e` is not ended by a reading that failed.
#
# Test hook (environment): GATE_SETTLE_SECONDS.

# gate_value <key>: the integer of the one "<key>=<integer>" line in $W/gate.conf; nothing when the key is missing,
# repeated or malformed.
gate_value() {
  local v
  v=$(sed -n "s/^$1=\([0-9][0-9]*\)[[:space:]]*\$/\1/p" $W/gate.conf 2>/dev/null)
  [[ "$v" =~ ^[0-9]+$ ]] && echo "$v"
  return 0
}

# host_mb: the Windows host's available memory in MB; nothing when the reading fails. Its stdin is /dev/null (a stage
# may call the gate inside a loop that reads its own stdin) and it does not inherit the queue's lock (descriptor 9).
host_mb() {
  local h
  h=$(timeout 30 /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command \
      '(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes' 2>/dev/null < /dev/null 9>&- \
      | tr -d '\r ')
  [[ "$h" =~ ^[0-9]+$ ]] && echo "$h"
  return 0
}

gate() {
  local t0 said=0 settle=0 mem gpu why bpid host need_mem need_host
  t0=$(date +%s)
  while :; do
    mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    need_mem=$(gate_value wsl_available_min_mb)
    need_host=$(gate_value host_available_min_mb)
    why=""
    if declare -F slot_wait > /dev/null; then slot_wait; why=$SLOT_WHY; fi      # a slot's stage; may end the stage
    if [ -n "$why" ]; then :
    elif [ -e $W/PAUSE ]; then why="PAUSE"
    elif [ -z "$need_mem" ] || [ -z "$need_host" ]; then why="gate.conf lacks a threshold"
    elif [ "$mem" -lt "$need_mem" ]; then why="mem=${mem}MB"
    elif host=$(host_mb); [ -z "$host" ]; then why="host memory unreadable"
    elif [ "$host" -lt "$need_host" ]; then why="host=${host}MB"
    elif ! [[ "$gpu" =~ ^[0-9]+$ ]]; then why="nvidia-smi gave no number"
    elif [ "$gpu" -ge 4000 ]; then why="gpu=${gpu}MiB"
    elif [ -e $W/GPU_BUSY ]; then
      bpid=$(sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' $W/GPU_BUSY | head -1)
      if [ -n "$bpid" ]; then
        if [ "$bpid" != "$$" ] && kill -0 "$bpid" 2>/dev/null; then why="GPU_BUSY pid=$bpid"; fi
      elif [ -n "$(find $W/GPU_BUSY -mmin -360 2>/dev/null)" ]; then why="GPU_BUSY without a pid, younger than 6 h"
      fi
    fi
    ack_pause
    if [ -z "$why" ]; then
      rm -f $W/.gate
      [ $said = 1 ] && qlog "gate passed after $(( ($(date +%s) - t0) / 60 )) min"
      return 0
    fi
    if [[ "$why" == host=* ]] && [ $settle -lt 3 ]; then
      settle=$((settle + 1))
      sleep ${GATE_SETTLE_SECONDS:-15} 9>&-
      continue
    fi
    [ $said = 0 ] && { qlog "gate waiting ($why)"; said=1; }
    echo "$why" > $W/.gate
    sleep $POLL 9>&-
  done
}
