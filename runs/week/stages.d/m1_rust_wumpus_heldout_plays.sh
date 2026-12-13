#!/bin/bash
# A stage of the week queue since 2026-12-11, queued with m0 once C-v was registered (it was a draft until then).
#
# PROTOCOL.md C-v, part 2 of 2 (part 1: stage m0_rust_wumpus_heldout, which must have passed): every play of the crossed
# design beyond m0's training runs and set-1 analyses, in this order (what later steps rely on first, EPR last):
#   1. best.pt's returns on sets 2-5 (wumpus_returns_play.py: analyze_wumpus_run's agents and streams without the
#      probes) into each run's analysis_heldout_<set>/;
#   2. (CPU) each run's checkpoints/final_retrain.pt (final_retrain_checkpoint.py: latest.pt's networks after the last
#      whole-buffer retrain, in the payload of a selected checkpoint; it prints main.log's evaluation of the last
#      collection into its log);
#   3. latest.pt's full analysis on set 1, probes included (wumpus_analyze_checkpoint.py), into analysis_heldout_latest/
#      (ruling of 2026-12-11);
#   4. latest.pt's returns on sets 2-5 into analysis_heldout_<set>_latest/;
#   5. the constant predictors of the probes on set 1's random histories (checked against the ten best.pt reports);
#   6. the model-free baseline at its defaults (recurrent_dqn_baseline.py): trained and analysed on set 1, then analysed
#      on sets 2-5 (the script skips a finished training);
#   7. two learned replays of seed 5 (exact_model_play.py learned), on set 1 against sweep.py's report.json and on set 2
#      against the returns play's: each must reproduce it before steps 8 and 9 rely on the same replay;
#   8. the learned planner at 1 and 10 simulations on all five sets (exact_model_play.py learned --sims=N; the internal
#      review's item of 2026-12-11), outputs exact_play_learned_sims<N>.npz;
#   9. EPR, the exact one-step model in play, on all five sets (ruling of 2026-12-11), outputs exact_play_EPR.npz;
#      set by set, set 1 first, so that C-o.3's set-1 prediction is complete first.
#   The directory names are wumpus_rerun_readout.py's (output_name): analysis_heldout[_<set>][_latest], set 1 without
#   a set suffix.
# - Single read, code state, launches, pinning and logs as in m0 (its header). Every step is short (at most about
#   41 min, EPR), so a project that needs the machine quiet writes its PAUSE 1 h ahead (agreed with the ipomcp project,
#   2026-12-11).
# - A failed step stops the stage; rerun by `rm runs/week/failed/m1_rust_wumpus_heldout_plays` (finished steps are
#   skipped). Steps 1-4 never overwrite their files: one that failed after writing them needs them removed first.
# TIMEOUT_HOURS=120
# EXPECTED_HOURS=48
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/rerun_guard.sh
# The gate of 2026-12-12 (runs/week/gate.sh: it also waits on the Windows host's available memory; its thresholds are
# in runs/week/gate.conf). The queue that starts this stage was started before that file existed and exports the
# older gate; sourcing the file here replaces `gate` in this stage's shell, and the queue's gstep calls the gate it
# finds here (checked in a scratch queue with the running queue's script). It changes when a step may start, not
# what a step computes.
source runs/week/gate.sh || { echo "runs/week/gate.sh cannot be sourced: not started"; exit 1; }
declare -F gate gate_value host_mb > /dev/null || { echo "gate.sh does not define the gate: not started"; exit 1; }
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
grep -q '^- \*\*C-v (' $P || { echo "C-v is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { echo "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
[ -e runs/week/done/m0_rust_wumpus_heldout ] || { echo "stage m0_rust_wumpus_heldout has not passed: not started"; exit 1; }
git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
  || { echo "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
[ -z "$(git status --porcelain -- src conf rust)" ] || { echo "untracked or changed files under src, conf or rust: not started"; exit 1; }
[ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { echo "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
export CUDA_LAUNCH_BLOCKING=1
taskset -cp 0-1 $$ > /dev/null
O=runs/wumpus/rust_heldout
L=$O/logs
mkdir -p $L
echo "commit $(git log -1 --format=%H); code state $RERUN_COMMIT, extension $RERUN_EXTENSION, CPUs $(taskset -cp $$ | sed 's/.*: //'), CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"

SEEDS="5 6 7 8 9 10 11 12 13 14"
SET1=20261019
OTHER_SETS="20261210 20261211 20261212 20261213"
SETS="$SET1 $OTHER_SETS"
SWEEP=rust_wumpus_heldout
RET=reports/2026-12-02_rust_migration/wumpus_returns_play.py
PLAY=reports/2026-10-02_wumpus_diagnostics/exact_model_play.py
BASE=reports/2026-10-19_eval_protocol/recurrent_dqn_baseline.py
# The scripts that make C-v's numbers, this stage itself and the gate it sources must be committed and unchanged (a
# review of 2026-12-11).
PINNED="$0 runs/week/rerun_guard.sh runs/week/gate.sh $RET $PLAY $BASE
  reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py
  reports/2026-12-02_rust_migration/wumpus_analyze_checkpoint.py reports/2026-12-02_rust_migration/wumpus_median_constant.py"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a script this stage calls has uncommitted changes: not started"; exit 1; }
run() { echo runs/sweeps/$SWEEP/seed$1; }
out() {  # out <set> [latest]: the analysis directory under a run (wumpus_rerun_readout.py output_name)
  local base=analysis_heldout; [ $1 = $SET1 ] || base=analysis_heldout_$1
  echo $base${2:+_latest}
}
for seed in $SEEDS; do
  [ -e $(run $seed)/$(out $SET1)/report.json ] || { echo "seed $seed has no set-1 analysis from m0: not started"; exit 1; }
done

# Host memory of this stage's Python processes (its session only: the queue starts each stage with setsid), every 30 s.
SID=$(ps -o sess= -p $$ | tr -d ' ')
( while sleep 30; do
    ps -eo rss=,sess=,args= | awk -v t="$(date '+%F %T')" -v sid="$SID" \
      '$2 == sid && /[.]venv\/bin\/python/ { printf "%s %d MB %s\n", t, $1 / 1024, $4 }'
  done >> $O/rss.log ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

excerpt() {  # excerpt <log>: its last lines without any line that may carry a result -> $O/failure.err (read once rule)
  # Dropped: a result word, a progress bar, or any decimal number outside a traceback's File line (a review of
  # 2026-12-11 found an exception message that carried a return).
  tr '\r' '\n' < "$1" | grep -v -i -e 'return' -e 'gain' -e 'rate' -e 'probe' -e 'constant' -e 'accuracy' -e 'eval' \
    -e 'reward' -e 'kl' -e '[0-9]%|' | awk '!/[0-9][.][0-9]/ || /^ *File "/' | tail -n 80 > $O/failure.err
}

step() {  # step <marker> <label> <command...>: a GPU step through the queue's gstep, one log per step under $L
  local name=$1 marker=$O/$1.done label=$2; shift 2
  [ -e $marker ] && return 0
  local start=$(date +%s)
  OMP_NUM_THREADS=2 gstep "m1 $label" $L/$name.log "$@" \
    || { excerpt $L/$name.log; echo "step $label failed: read $O/failure.err only"; exit 1; }
  echo "$label: $(( $(date +%s) - start )) s" >> $O/cost.log
  touch $marker
}

cstep() {  # cstep <marker> <label> <command...>: a CPU step (no device, nice 19, one thread) after the queue's gate
  local name=$1 marker=$O/$1.done label=$2; shift 2
  [ -e $marker ] && return 0
  gate < /dev/null
  local start=$(date +%s)
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 "$@" >> $L/$name.log 2>&1 \
    || { excerpt $L/$name.log; echo "step $label failed: read $O/failure.err only"; exit 1; }
  echo "$label: $(( $(date +%s) - start )) s" >> $O/cost.log
  touch $marker
}

# 1. best.pt's returns on sets 2-5.
for set in $OTHER_SETS; do
  for seed in $SEEDS; do
    step returns_seed${seed}_$set "best.pt returns, seed $seed, set $set" .venv/bin/python $RET $(run $seed) \
      --seed $set --output $(out $set)
  done
done

# 2. The last checkpoint of each run as checkpoints/final_retrain.pt.
for seed in $SEEDS; do
  cstep final_retrain_seed$seed "final_retrain.pt, seed $seed" .venv/bin/python \
    reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py $(run $seed)
done

# 3. latest.pt's full analysis on set 1 (returns and probes).
for seed in $SEEDS; do
  step latest_seed$seed "latest.pt analysis, seed $seed, set $SET1" .venv/bin/python \
    reports/2026-12-02_rust_migration/wumpus_analyze_checkpoint.py $(run $seed) --seed $SET1 \
    --output $(out $SET1 latest) --checkpoint final_retrain.pt
done

# 4. latest.pt's returns on sets 2-5.
for set in $OTHER_SETS; do
  for seed in $SEEDS; do
    step latest_returns_seed${seed}_$set "latest.pt returns, seed $seed, set $set" .venv/bin/python $RET $(run $seed) \
      --seed $set --checkpoint final_retrain.pt --output $(out $set latest)
  done
done

# 5. The constant predictors of the probes on set 1's random histories.
step constants "median constant, set $SET1" .venv/bin/python reports/2026-12-02_rust_migration/wumpus_median_constant.py \
  $SET1 $(out $SET1) $O/median_constant.json $(for seed in $SEEDS; do run $seed; done)

# 6. The model-free baseline: trained and analysed on set 1, then analysed on sets 2-5.
for seed in $SEEDS; do
  step baseline_seed$seed "baseline seed $seed, trained, set $SET1" .venv/bin/python $BASE r2d2_rust_heldout $seed \
    --analysis-seed $SET1 --output $(out $SET1)
done
for set in $OTHER_SETS; do
  for seed in $SEEDS; do
    step baseline_seed${seed}_$set "baseline seed $seed, set $set" .venv/bin/python $BASE r2d2_rust_heldout $seed \
      --analysis-seed $set --output $(out $set)
  done
done

# 7. The learned replays of seed 5 on sets 1 and 2 (each must reproduce its report.json).
for set in $SET1 20261210; do
  step learned_seed5_$set "learned replay, seed 5, set $set" .venv/bin/python $PLAY $(run 5) learned \
    --analysis-seed=$set --output=$(out $set)
done

# 8. The learned planner at 1 and 10 simulations on the five sets.
for sims in 1 10; do
  for set in $SETS; do
    for seed in $SEEDS; do
      step sims${sims}_seed${seed}_$set "learned planner, $sims simulations, seed $seed, set $set" .venv/bin/python $PLAY \
        $(run $seed) learned --sims=$sims --analysis-seed=$set --output=$(out $set)
    done
  done
done

# 9. EPR on the five sets, set 1 first.
for set in $SETS; do
  for seed in $SEEDS; do
    step epr_seed${seed}_$set "EPR, seed $seed, set $set" .venv/bin/python $PLAY $(run $seed) EPR \
      --analysis-seed=$set --output=$(out $set)
  done
done
echo "C-v runs complete $(date '+%F %T'). Read once: reports/2026-12-02_rust_migration/wumpus_rerun_readout.py"
