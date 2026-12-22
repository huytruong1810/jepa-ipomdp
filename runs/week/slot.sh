#!/bin/bash
# Stage library for the GPU slots agreed with the ipomcp project (since 2026-12-21). Sourced by a stage, never executed.
#
# Why it exists:
# - Ruling of 2026-12-21: this project may use the idle GPU only where that does not affect the ipomcp project, which
#   works towards its paper. Its owner session agreed to time slots with a start signal, an end and limits
#   (runs/week/slot.conf). A GPU step holds 2 to 2.6 GB of memory, ipomcp picks its thread counts from the host's free
#   memory, and it has a timing window that cannot be repeated. So the stage itself checks the limits: they hold
#   although nobody watches it.
# - PAUSE alone does not protect the closed period between two slots. The queue's gate waits while PAUSE exists and
#   starts the next step when it is gone, and ipomcp lifts PAUSE between its rehearsal, its window and its follow-up
#   rounds. In a slot PAUSE therefore ENDS the slot: the running step is killed, and nothing starts again until a
#   person opens a slot again.
#
# The slot's state is one file, runs/week/SLOT_OPEN:
# - A person creates it (touch) after the start signal has been checked, then starts the queue. The watcher below keeps
#   it fresh. The slot is open while the file exists and is younger than 15 minutes, so a slot that nobody confirms
#   lapses by itself (a queue held at its own gate during a PAUSE, a restart of the machine).
# - Removing it ends the slot within about 10 s: by hand (rm runs/week/SLOT_OPEN), or by the watcher when PAUSE exists,
#   when ipomcp's MACHINE file says WINDOW, at the agreed end, or when a step holds more memory than agreed.
#
# Functions for a stage:
# - slot_begin <stage label> <output directory>: checks slot.conf and the start signal, pins the stage to the agreed
#   CPUs, sets nice 19, starts the watcher. Exit 75 when the slot is not open. It sets the stage's EXIT trap, so a
#   stage sets none of its own.
# - slot_step <marker> <label> <command...>: one GPU step through the queue's gstep. slot_cpu_step: the same for a CPU
#   step (no device, one thread). Both skip a step whose marker <output directory>/<marker>.done exists, write one log
#   per step, and end the stage with exit 75 when the slot has ended. A killed step leaves no marker and runs again in
#   the next slot: rm runs/week/failed/<stage>.
# - slot_wait: called by the gate at every poll (the hook in gate.sh). A step starts only while MACHINE is fresh, says
#   FREE and shows enough memory, no reading of the last ten minutes was low, and the last start time has not passed.
#   The first step waits until the watcher has ten minutes of readings.
#   A stage with long steps sets SLOT_STEP_MINUTES: a step that could not end inside the slot is not started.
# - When the stage ends, for whatever reason, slot_finish hands over to slot_end.sh in a unit of its own, which stops the
#   queue and writes STATUS state=stopped: what ipomcp's scripts look for.
#
# It needs the queue's environment (W, POLL, qlog, gstep) and gate.sh. Test hooks: the paths and times in slot.conf,
# SLOT_WATCH_SECONDS, and the queue's WEEK_DIR.

SLOT_PYTHON='^[^ ]*[.]venv/bin/python'          # the processes a slot's stage starts (matched inside its own session only)

# slot_value <key>: the text after "<key>=" of its one line in slot.conf; nothing when it is missing or repeated.
slot_value() {
  [ "$(grep -c "^$1=" $W/slot.conf 2>/dev/null)" = 1 ] && sed -n "s/^$1=//p" $W/slot.conf
  return 0
}

slot_is_open() { [ -n "$(find $W/SLOT_OPEN -mmin -15 2>/dev/null)" ]; }

# slot_close <reason>: ends the slot; the first caller's reason is logged.
slot_close() {
  [ -e $W/SLOT_OPEN ] || return 0
  rm -f $W/SLOT_OPEN
  qlog "SLOT CLOSED: $1"
  echo "slot closed $(date '+%F %T'): $1"
}

slot_exit() {
  slot_close "$1"
  echo "$SLOT_STAGE ends here, the slot is closed ($1). Finished steps keep their markers."
  exit 75
}

slot_kill() {
  local i
  pkill -TERM -s $SLOT_SID -f "$SLOT_PYTHON" || return 0
  for i in 1 2 3 4 5; do sleep 1; pgrep -s $SLOT_SID -f "$SLOT_PYTHON" > /dev/null || return 0; done
  pkill -KILL -s $SLOT_SID -f "$SLOT_PYTHON"
  return 0
}

slot_watch() {
  local now next=0 machine why rss
  while sleep ${SLOT_WATCH_SECONDS:-10}; do
    now=$(date +%s); why=""
    machine=$(head -c 400 "$SLOT_MACHINE" 2>/dev/null)
    if [ ! -e $W/SLOT_OPEN ]; then why="SLOT_OPEN was removed"
    elif [ -e $W/PAUSE ]; then why="PAUSE ($(head -c 150 $W/PAUSE | tr '\n' ' '))"
    elif [[ "$machine" == WINDOW* ]]; then why="MACHINE says ${machine%%$'\n'*}"
    elif [ $now -ge $SLOT_CLOSES ]; then why="the agreed end, $(date -d @$SLOT_CLOSES '+%F %H:%M')"
    fi
    [[ "$machine" =~ host_mb=([0-9]+) ]] && [ "${BASH_REMATCH[1]}" -lt $SLOT_LOW_MB ] && echo $now > $W/.host_low
    if [ $now -ge $next ]; then                                       # the memory of this stage's processes, every 30 s
      next=$((now + 30))
      rss=$(ps -eo rss=,sess=,args= | awk -v sid="$SLOT_SID" '$2 == sid && $3 ~ /[.]venv\/bin\/python/ {s += $1} END {print int(s / 1024)}')
      [ "$rss" -gt 0 ] && echo "$(date '+%F %T') $rss MB" >> $SLOT_DIR/rss.log
      [ "$rss" -gt $SLOT_RSS_MB ] && [ -z "$why" ] && why="a step held $rss MB, more than the agreed $SLOT_RSS_MB MB"
    fi
    if [ -n "$why" ]; then
      [ -e $W/SLOT_OPEN ] && slot_close "$why"
      slot_kill
      return
    fi
    touch -c $W/SLOT_OPEN                                            # -c: a file removed meanwhile is not created again
  done
}

slot_begin() {
  local key value cpus closes last file pattern
  SLOT_STAGE=$1 SLOT_DIR=$2 SLOT_WATCHER=""
  mkdir -p $SLOT_DIR/logs
  echo "$SLOT_DIR/logs" > $W/.activity          # the queue's STALL check; not $SLOT_DIR, where the watcher writes rss.log
  SLOT_SID=$(ps -o sess= -p $$ | tr -d ' ')
  [ "$SLOT_SID" = $$ ] || { echo "a slot's stage is started by the queue, in a session of its own (slot_kill relies on it)"; exit 1; }
  trap slot_finish EXIT                                             # also when the slot is refused below
  slot_is_open || slot_exit "SLOT_OPEN is missing or older than 15 minutes"
  for key in cpus closes last_start opens_file opens_pattern machine_file host_min_mb host_low_mb host_low_wait_s rss_max_mb; do
    value=$(slot_value $key)
    [ -n "$value" ] || slot_exit "slot.conf lacks $key"
  done
  for key in host_min_mb host_low_mb host_low_wait_s rss_max_mb; do
    [[ "$(slot_value $key)" =~ ^[0-9]+$ ]] || slot_exit "slot.conf: $key is no integer"
  done
  SLOT_CLOSES=$(date -d "$(slot_value closes)" +%s) || slot_exit "slot.conf: closes is no date"
  SLOT_LAST_START=$(date -d "$(slot_value last_start)" +%s) || slot_exit "slot.conf: last_start is no date"
  SLOT_MACHINE=$(slot_value machine_file)
  SLOT_MIN_MB=$(slot_value host_min_mb) SLOT_LOW_MB=$(slot_value host_low_mb)
  SLOT_LOW_WAIT=$(slot_value host_low_wait_s) SLOT_RSS_MB=$(slot_value rss_max_mb)
  grep -qE -- "$(slot_value opens_pattern)" "$(slot_value opens_file)" || slot_exit "the start signal is not there yet"
  taskset -cp "$(slot_value cpus)" $$ > /dev/null || slot_exit "cannot pin the stage to CPUs $(slot_value cpus)"
  export JEPA_GPU_NICE=19
  SLOT_STARTED=$(date +%s)
  slot_watch &
  SLOT_WATCHER=$!
  qlog "$SLOT_STAGE runs in slot $(slot_value slot), which ends $(date -d @$SLOT_CLOSES '+%F %H:%M') at the latest"
  echo "slot $(slot_value slot) until $(date -d @$SLOT_CLOSES '+%F %H:%M'), last start $(date -d @$SLOT_LAST_START '+%F %H:%M'); CPUs $(taskset -cp $$ | sed 's/.*: //'), nice 19"
}

slot_finish() {
  [ -n "$SLOT_WATCHER" ] && kill $SLOT_WATCHER 2>/dev/null
  systemd-run --user --quiet --collect --on-active=20 --timer-property=AccuracySec=1s --unit=jepa-slot-end-$(date +%s) --setenv=WEEK_DIR="$W" \
    --working-directory="$PWD" /bin/bash runs/week/slot_end.sh \
    || qlog "slot_end.sh could not be scheduled: stop the queue by hand (systemctl --user stop jepa-week-queue)"
}

# Sets SLOT_WHY to what a step waits for, empty when it may start; ends the stage when the slot is closed. Never call it in
# a subshell: exit must reach the stage.
slot_wait() {
  local now machine low
  SLOT_WHY=""
  now=$(date +%s)
  slot_is_open || slot_exit "SLOT_OPEN is missing or older than 15 minutes"
  [ -e $W/PAUSE ] && slot_exit "PAUSE ($(head -c 150 $W/PAUSE | tr '\n' ' '))"
  [ $now -lt $SLOT_LAST_START ] || slot_exit "no step starts after $(date -d @$SLOT_LAST_START '+%F %H:%M')"
  [ $((now + 60 * ${SLOT_STEP_MINUTES:-0})) -lt $SLOT_CLOSES ] \
    || slot_exit "a step of $SLOT_STEP_MINUTES min does not end before $(date -d @$SLOT_CLOSES '+%F %H:%M')"
  machine=$(head -c 400 "$SLOT_MACHINE" 2>/dev/null)
  low=$(cat $W/.host_low 2>/dev/null); [[ "$low" =~ ^[0-9]+$ ]] || low=0
  if [ $((now - $(stat -c %Y "$SLOT_MACHINE" 2>/dev/null || echo 0))) -gt 180 ]; then SLOT_WHY="MACHINE is older than 3 min"
  elif [[ "$machine" != FREE* ]]; then SLOT_WHY="MACHINE is not FREE"
  elif ! [[ "$machine" =~ host_mb=([0-9]+) ]]; then SLOT_WHY="MACHINE shows no host_mb"
  elif [ "${BASH_REMATCH[1]}" -lt $SLOT_MIN_MB ]; then SLOT_WHY="MACHINE host_mb=${BASH_REMATCH[1]}"
  elif [ $((now - low)) -lt $SLOT_LOW_WAIT ]; then SLOT_WHY="host_mb was under $SLOT_LOW_MB less than $SLOT_LOW_WAIT s ago"
  elif [ $((now - SLOT_STARTED)) -lt $SLOT_LOW_WAIT ]; then SLOT_WHY="the first $SLOT_LOW_WAIT s of memory readings"
  fi
  return 0
}

# slot_excerpt <log>: its last lines without any that may carry a result -> failure.err (as stage m1 did: a stage whose
# numbers are read once prints no result word, no progress bar and no decimal number outside a traceback's File line).
slot_excerpt() {
  tr '\r' '\n' < "$1" | grep -v -i -e 'return' -e 'gain' -e 'rate' -e 'probe' -e 'constant' -e 'accuracy' -e 'eval' \
    -e 'reward' -e 'kl' -e '[0-9]%|' | awk '!/[0-9][.][0-9]/ || /^ *File "/' | tail -n 80 > $SLOT_DIR/failure.err
}

# slot_after <marker> <label> <exit code> <start>: the common end of a step.
slot_after() {
  if [ $3 = 0 ]; then
    echo "$2: $(( $(date +%s) - $4 )) s" >> $SLOT_DIR/cost.log                                    # its wait at the gate included
    touch $SLOT_DIR/$1.done
  fi
  slot_is_open || slot_exit "found closed after: $2"
  [ $3 = 0 ] || { slot_excerpt $SLOT_DIR/logs/$1.log; echo "step $2 failed (exit $3): read $SLOT_DIR/failure.err only"; exit 1; }
}

slot_step() {
  local marker=$1 label=$2 start rc
  shift 2
  [ -e $SLOT_DIR/$marker.done ] && return 0
  start=$(date +%s)
  OMP_NUM_THREADS=2 gstep "$SLOT_STAGE $label" $SLOT_DIR/logs/$marker.log "$@"
  rc=$?
  slot_after $marker "$label" $rc $start
}

slot_cpu_step() {
  local marker=$1 label=$2 start rc
  shift 2
  [ -e $SLOT_DIR/$marker.done ] && return 0
  start=$(date +%s)
  gate < /dev/null
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 "$@" >> $SLOT_DIR/logs/$marker.log 2>&1
  rc=$?
  qlog "step $SLOT_STAGE $label (CPU) exit $rc"
  slot_after $marker "$label" $rc $start
}
