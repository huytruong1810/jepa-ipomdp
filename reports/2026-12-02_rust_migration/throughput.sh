#!/bin/bash
# ABSOLUTE PATH: reports/2026-12-02_rust_migration/throughput.sh
# The runs of throughput.py (its header has the design) behind throughput.log, in the order they were made:
#   1. asynchronous kernel launches: Tiger, Interactive Tiger and the Wumpus recipe at 1, 2 and 4 processes;
#   2. CUDA_LAUNCH_BLOCKING=1 (the week queue's setting): the three cases at 1 process, the Wumpus recipe at 2
#      (concurrent processes lose throughput under blocking launches, so 4 were not run);
#   3. follow-up, asynchronous: Tiger at 1 and 2 processes again (the first 2-process run was an outlier), then the
#      workers as threads of one process (Tiger at 2 and 4, the Wumpus recipe at 2).
# Each run goes through tools/fingerprint/gpu_run.sh, so runs/week/GPU_BUSY names it and the queue's gate applies; a
# refused or failed run is logged and the list goes on. Output: throughput.log beside this file. About 2.8 h.
cd "$(dirname "$0")/../.." || exit 1
LOG=reports/2026-12-02_rust_migration/throughput.log
: > $LOG
one() {  # one <blocking> <case> <k> [threads]
  JEPA_LAUNCH_BLOCKING=$1 bash tools/fingerprint/gpu_run.sh "throughput $2 k=$3 blocking=$1 $4" \
      .venv/bin/python reports/2026-12-02_rust_migration/throughput.py $2 $3 5 $4 >> $LOG 2>&1 \
    || echo "FAILED: $2 k=$3 blocking=$1 $4 (exit $?)" >> $LOG
}
for k in 1 2 4; do for case in tiger itiger wumpus; do one 0 $case $k; done; done
for case in wumpus tiger itiger; do one 1 $case 1; done
one 1 wumpus 2
echo "FOLLOW-UP RUNS $(date '+%Y-%m-%d %H:%M')" >> $LOG
one 0 tiger 1
one 0 tiger 2
one 0 tiger 2 threads
one 0 tiger 4 threads
one 0 wumpus 2 threads
echo "FOLLOW-UP DONE $(date '+%Y-%m-%d %H:%M')" >> $LOG
