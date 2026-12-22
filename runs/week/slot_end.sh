#!/bin/bash
# Ends this project's side of a GPU slot (runs/week/slot.sh): stops the week queue and writes STATUS state=stopped.
#
# - Why: ipomcp's scripts take this project as off only when STATUS says state=stopped, the service jepa-week-queue is
#   inactive and none of its processes runs. After a slot that must hold although no session is open.
# - Started by slot_finish 20 s after a slot's stage has ended, in a transient unit of its own (a process of the queue's
#   unit would be killed by the stop).
# - While the slot is still open and another stage is pending, the queue goes on: that stage's end calls this again.
# Test hook: WEEK_DIR (the queue's).
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
W=${WEEK_DIR:-runs/week}
say() { echo "[$(date '+%F %T')] slot_end: $*" >> $W/queue.log; }

if [ -n "$(find $W/SLOT_OPEN -mmin -15 2>/dev/null)" ]; then
  for f in $W/stages.d/*.sh; do
    s=$(basename "$f" .sh)
    [ -e $W/done/$s ] || [ -e $W/failed/$s ] || { say "stage $s is pending and the slot is open: the queue goes on"; exit 0; }
  done
fi
rm -f $W/SLOT_OPEN
for i in $(seq 24); do                                    # the queue writes its marker and checks the manifest first
  case "$(cat $W/.state 2>/dev/null)" in idle*) break ;; esac
  sleep 5
done
systemctl --user stop jepa-week-queue || { say "the queue could not be stopped: do it by hand"; exit 1; }
rm -f $W/.host_low $W/.gate
sed -e "s/^updated=.*/updated=$(date '+%F %T')/" \
    -e "s/^state=.*/state=stopped (a GPU slot has ended; this project runs only in slots agreed with ipomcp, runs\/week\/slot.conf)/" \
    -e 's/^stage=.*/stage=none/' -e 's/^stage_pid=.*/stage_pid=none/' -e 's/^since=.*/since=none/' \
    -e 's/^expected_end=.*/expected_end=unknown/' -e 's/^gate_waiting_on=.*/gate_waiting_on=nothing/' \
    -e 's/^gpu_step=.*/gpu_step=none/' -e 's/^cpu_job=.*/cpu_job=none/' $W/STATUS > $W/STATUS.tmp && mv $W/STATUS.tmp $W/STATUS
say "queue stopped, STATUS state=stopped"
