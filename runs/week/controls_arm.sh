#!/bin/bash
# Stage library of the representation controls (PROTOCOL.md C-ae and C-af): sourced by n4_frozen_filter.sh and
# n5_slow_svreg.sh after rerun_guard.sh and slot.sh, never executed.
#
# - The code state. Both arms run on f89acab plus the patch of the two registered options, which is applied after C-v.6,
#   C-ac and C-ad have run. Its commit is named in runs/week/controls_commit. controls_guard refuses any other state:
#   rerun_guard's checks with that commit in the place of f89acab, and a patch that touches other code files than the
#   seven registered ones. n4_frozen_filter.sh tests the patched code before the first run of a new arm.
# - Training and analysis are two steps, main.py and analyze.py, not one sweep.py. A sweep.py process stays beside the
#   training it starts, and the slot's memory limit counts both (slot.conf, rss_max_mb; a training alone reaches 2.6 GB).
#   The analysis is the same function with the same settings, and an analysis in a process of its own gives the same
#   bits (checked on 20 stored reports of C-u.5).
CONTROLS_CODE="conf/config.yaml
src/ipomdp/experiments/runs.py
src/ipomdp/models/__init__.py
src/ipomdp/models/slow_svreg.py
src/ipomdp/models/world_model.py
src/ipomdp/training/run.py
src/ipomdp/training/trainer.py"

# controls_guard <item>: C-ae or C-af.
controls_guard() {
  local commit base=$RERUN_COMMIT
  grep -q "^- \*\*$1 (" reports/2026-10-19_eval_protocol/PROTOCOL.md || { echo "$1 is not registered in PROTOCOL.md: not started"; return 1; }
  commit=$(cat runs/week/controls_commit 2>/dev/null)
  [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "runs/week/controls_commit names no commit (the patch is not applied yet): not started"; return 1; }
  [ "$(git diff --name-only $base $commit -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock)" = "$CONTROLS_CODE" ] \
    || { echo "$commit differs from $base in other code files than the registered patch: not started"; return 1; }
  RERUN_COMMIT=$commit
  rerun_guard
}

# controls_pinned <file...>: every file a stage uses is committed as it is.
controls_pinned() {
  local f
  for f in "$@"; do
    git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; return 1; }
  done
  git diff --quiet HEAD -- "$@" || { echo "a file this stage uses has uncommitted changes: not started"; return 1; }
}

# controls_seed <sweep> <seed> <analysis seed> [hydra overrides...]: one training run and its analysis.
controls_seed() {
  local sweep=$1 seed=$2 analysis=$3 dir=runs/sweeps/$1/seed$2 benchmark=""
  shift 3
  [[ " $* " == *" env=itiger "* ]] && benchmark="--benchmark runs/benchmarks/rust/itiger_level1.pt"
  SLOT_STEP_MINUTES=25
  slot_step train_${sweep}_$seed "$sweep seed $seed, training" bash runs/week/train_seed.sh $dir $PY "$@"
  SLOT_STEP_MINUTES=10
  slot_step analyse_${sweep}_$seed "$sweep seed $seed, analysis" $PY analyze.py $dir --seed $analysis $benchmark
  SLOT_STEP_MINUTES=5
}
