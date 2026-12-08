#!/bin/bash
# The GPU smoke of the migrated code under the queue's new launch setting (asynchronous kernel launches since
# 2026-12-06, commit ef5df47), run in the gap between the ipomcp project's two timing windows (about 2026-12-07 04:00).
# It belongs to no PROTOCOL registration: it runs development seeds outside every rerun's seed set (100 and 102, the
# seeds of the Python-tree smoke h0_itiger_smoke), with the default analysis seed, so its returns may be read.
#
# What it answers, before the reruns of the migration's phase 7 are queued:
#   1. Does a sweep through sweep_retry (canonical Tiger, one seed, training and analysis) run to the end with
#      asynchronous launches? This is the path every rerun takes.
#   2. Do Interactive Tiger level 1 and level 2 train and analyse against the rebuilt benchmark files
#      (runs/benchmarks/rust/) through gstep?
#   3. Minutes for training and for analysis, peak resident memory and peak GPU memory of each, with the process tree
#      pinned to CPUs 0-1. These are the figures of the standing footprint agreed with the ipomcp project (two
#      processes, one core and 3 GB each): the Python analysis of level 1 peaked at 4.9 GB, the Rust one is unmeasured.
# A failure here means the reruns are not queued until it is understood.
#
# The gap is borrowed, so the stage is bounded and always gives it back:
#   - the body runs under `timeout -s INT 150m`; main.py writes latest.pt on SIGINT;
#   - no step starts later than 100 minutes after the start (a step is at most about 45 minutes); a skipped step is
#     reported, not failed;
#   - a cool-down of 20 minutes follows a body that ran for more than 5 minutes (the other project's request: its
#     next window starts with a calibration, its quiet check sees CPU load and not temperature, and the machine is
#     a laptop). A body that failed within 5 minutes has heated nothing, and the gap goes back at once;
#   - then, and on every other exit, the stage deletes the gap request it was started under, which tells the other
#     project's chain that the machine is quiet again. Body, kill grace and cool-down are 175 minutes at most, inside
#     the 3 hours of the queue's own timeout and of the gap.
# TIMEOUT_HOURS=3
# EXPECTED_HOURS=2
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
GAP=/home/andyj1810/projects/ipomcp/results/final_20261108/cluster_mechanism_20261205/timing_b/GAP_REQUEST
O=runs/itiger/gap_smoke
mkdir -p $O

if [ "$1" != body ]; then
  trap 'rm -f "$GAP"; echo "gap released $(date "+%F %T")"' EXIT
  gap=$([ -e "$GAP" ] && echo yes || echo no)       # no: a rerun outside the gap, which needs no cool-down
  echo "commit $(git log -1 --format=%H); gap request present: $gap"
  taskset -cp 0-1 $$ > /dev/null || exit 1          # the whole process tree inherits CPUs 0-1
  t0=$(date +%s)
  timeout -s INT -k 5m 150m bash "$0" body
  rc=$?
  [ $rc = 124 ] && echo "TIMED OUT after 150 minutes"
  [ -e $O/cost.log ] && cat $O/cost.log
  if [ $gap = yes ] && [ $(( $(date +%s) - t0 )) -gt 300 ]; then
    echo "body ended $(date '+%F %T') with exit $rc; cool-down of 20 minutes before the gap is released"
    sleep 20m
  fi
  exit $rc
fi

source runs/week/sweep_retry.sh
START=$(date +%s)
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2
echo "CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING, CPUs $(taskset -cp $$ | sed 's/.*: //')"
[ "$CUDA_LAUNCH_BLOCKING" = 0 ] || { echo "the queue did not export asynchronous launches"; exit 1; }

# Peak GPU memory and lowest MemAvailable between two times, from the queue's one-minute machine log.
machine() {  # machine <from 'YYYY-MM-DD HH:MM:SS'> <to>
  awk -v a="$1" -v b="$2" '{t = $1 " " $2} t >= a && t <= b {split($3, m, "="); split($4, g, "=");
       if (lo == "" || m[2] + 0 < lo) lo = m[2] + 0; if (g[2] + 0 > hi) hi = g[2] + 0}
       END {printf "peak GPU %d MiB, lowest MemAvailable %d MB", hi, lo}' runs/week/machine.log
}
rss() { grep "Maximum resident set size" "$1" | tail -1 | awk '{printf "%d MB", $NF / 1024}'; }
in_time() {  # in_time <label>: false, with a line in the log, when the step would start after minute 100
  local minutes=$(( ($(date +%s) - START) / 60 ))
  [ $minutes -le 100 ] && return 0
  echo "SKIPPED $1: minute $minutes of the gap" | tee -a $O/cost.log
  return 1
}

# 1. Canonical Tiger through sweep_retry, one seed (sweep.py refuses an aggregate over one seed after the seed is
#    trained and analysed; sweep_retry accepts exactly that).
if [ ! -e $O/tiger.done ] && in_time "tiger sweep"; then
  t0=$(date +%s); from=$(date '+%F %T')
  sweep_retry gap_smoke_tiger --seeds 100 > $O/tiger_sweep.log 2>&1 \
    || { failure_excerpt $O/tiger_failure.err; echo "the Tiger sweep failed: $O/tiger_failure.err"; exit 1; }
  [ -e runs/sweeps/gap_smoke_tiger/seed100/analysis/report.json ] || { echo "the Tiger sweep wrote no report"; exit 1; }
  echo "tiger seed 100 sweep (training and analysis): $(( ($(date +%s) - t0) / 60 )) min, $(machine "$from" "$(date '+%F %T')")" >> $O/cost.log
  touch $O/tiger.done
fi

# 2. Interactive Tiger, one arm per level, as in h0_itiger_smoke: training, then the analysis against the benchmark.
arm() {  # arm <name> <seed> <benchmark> [hydra overrides...]
  local name=$1 seed=$2 bench=$3; shift 3
  local R=$O/$name/seed$seed t0 from
  mkdir -p $O/$name
  [ -e "$bench" ] || { echo "no benchmark file $bench"; exit 1; }
  if [ ! -e $O/$name.trained ]; then
    in_time "$name training" || return 0
    t0=$(date +%s); from=$(date '+%F %T')
    # Every try starts from an empty run directory (training is deterministic per seed; gstep reruns once on the
    # driver fault).
    gstep "gap smoke $name train" $O/${name}_train.log bash -c \
      "rm -rf $R && exec /usr/bin/time -v .venv/bin/python main.py seed=$seed hydra.run.dir=$R env=itiger $*" || exit 1
    echo "$name seed $seed training: $(( ($(date +%s) - t0) / 60 )) min, peak RSS $(rss $O/${name}_train.log), $(machine "$from" "$(date '+%F %T')")" >> $O/cost.log
    touch $O/$name.trained
  fi
  if [ ! -e $O/$name.analysed ]; then
    in_time "$name analysis" || return 0
    t0=$(date +%s); from=$(date '+%F %T')
    gstep "gap smoke $name analysis" $O/${name}_analysis.log /usr/bin/time -v .venv/bin/python \
      analyze.py $R --benchmark $bench || exit 1
    echo "$name seed $seed analysis: $(( ($(date +%s) - t0) / 60 )) min, peak RSS $(rss $O/${name}_analysis.log), $(machine "$from" "$(date '+%F %T')")" >> $O/cost.log
    touch $O/$name.analysed
  fi
}
arm l1_jepa 100 runs/benchmarks/rust/itiger_level1.pt
arm l2_jepa 102 runs/benchmarks/rust/itiger_level2.pt env.level=2
echo "gap smoke body ended $(date '+%F %T'), $(( ($(date +%s) - START) / 60 )) min"
