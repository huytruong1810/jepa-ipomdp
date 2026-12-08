#!/bin/bash
# Sourced by the E1 stages (PROTOCOL.md C-s; one stage per arm). NOT a stage: the queue runs runs/week/stages.d/*.sh only.
#   e1_arm <sweep name> <benchmark file> <analysis seed> <level> [hydra overrides...]
# - Trains and analyses training seeds 0-9 of one arm through sweep_retry (one seed at a time, the gate between seeds,
#   a rerun from scratch after a guardrail abort or the WSL driver fault), in a NEW sweep directory runs/sweeps/<name>.
# - Single read: nothing here prints a return into the stage's own log. sweep.py's output ends with the aggregate
#   table, so it goes to runs/itiger/e1/<name>/sweep.log, which is NOT read before the arm's readout
#   (reports/2026-10-19_eval_protocol/e1_readout.py, once, after all ten seeds). To diagnose a failure read
#   runs/itiger/e1/<name>/failure.err and the queue log only. failure.err is the wrapper's stderr without the progress
#   lines (sweep_retry.sh, failure_excerpt): runs/week/sweep_retry_last.err itself holds the progress bar, whose
#   postfix prints the seed's training evaluations, and a seed's main.log holds them too. Both stay unread.
# - Level 1 only: afterwards the greedy learned planner of every seed plays the 256 paired episodes of C-r on the CPU
#   (paired_episodes.py play, which replaced itiger_paired_episodes.py in the migration: one thread, 155 s and 1.0 GB
#   per seed on the migrated code, about 5 min and 1.1 GB before; it prints timings only). The GPU is
#   idle for that hour; it stays inside the stage so that the arm is complete, and resumable, as one unit.
# - Resumable: each part has a .done marker, sweep.py skips analysed seeds, the play skips played seeds.
e1_arm() {
  local name=$1 bench=$2 aseed=$3 level=$4; shift 4
  local seeds=${E1_SEEDS:-0,1,2,3,4,5,6,7,8,9} seed    # E1_SEEDS is for CPU rehearsals only; a stage never sets it
  local O=runs/itiger/e1/$name
  mkdir -p $O
  echo "commit $(git log -1 --format=%H); arm $name, level $level, benchmark $bench, analysis seed $aseed, overrides: env=itiger env.level=$level $*"
  [ -e "$bench" ] || { echo "no benchmark file $bench"; return 1; }
  if [ ! -e $O/sweep.done ]; then
    sweep_retry $name --seeds $seeds --benchmark $bench --analysis-seed $aseed env=itiger env.level=$level "$@" \
      > $O/sweep.log 2>&1 || { failure_excerpt $O/failure.err
                               echo "the sweep of $name failed: read $O/failure.err, not $O/sweep.log and not sweep_retry_last.err"; return 1; }
    for seed in ${seeds//,/ }; do
      [ -e runs/sweeps/$name/seed$seed/analysis/report.json ] || { echo "seed $seed of $name has no report"; return 1; }
    done
    touch $O/sweep.done
  fi
  if [ "$level" = 1 ] && [ ! -e $O/paired.done ]; then
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python \
      reports/2026-10-19_eval_protocol/paired_episodes.py play runs/sweeps/$name --seeds $seeds --benchmark $bench \
      > $O/paired_play.log 2>&1 || { echo "the paired-episode play of $name failed: see the END of $O/paired_play.log"; return 1; }
    touch $O/paired.done
  fi
  echo "E1 arm $name complete $(date '+%F %T'). Read once: reports/2026-10-19_eval_protocol/e1_readout.py"
}
