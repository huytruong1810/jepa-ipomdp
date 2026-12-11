#!/bin/bash
# A stage of the week queue since 2026-12-11, queued with m1 once C-v was registered after stages l1 and l2 passed (it
# was a draft until then; the single-set draft of 2026-12-09 was rewritten to the crossed design on 2026-12-11).
#
# PROTOCOL.md C-v, part 1 of 2 (part 2: stage m1_rust_wumpus_heldout_plays): the held-out Wumpus design of C-a/C-o rerun
# on the migrated code, crossed: training seeds 5-14 x analysis sets 20261019 (set 1, C-o's), 20261210, 20261211,
# 20261212 and 20261213 (ruling of 2026-12-09), every reference played again on the migrated simulator.
#   1. The exact-belief planner on each of the five sets, at its frozen 1000 simulations and at the learned planner's 50
#      (the equal budget; the internal review's item of 2026-12-11), 512 games each. The planner runs on two CPU threads,
#      its pairing rows on the GPU (exact_planner_play.py, section 3), so each play is a GPU step (about 10 min at
#      1000 simulations, measured in l1).
#   2. The recipe on training seeds 5-14, one seed at a time (sweep_retry): training, then sweep.py's analysis on set 1
#      into analysis_heldout/ (returns and probes at best.pt), its aggregate pairing the 1000-simulation planner's
#      set-1 games (--exact-planner-games). About 3.5-4.2 h a seed with its analysis (l0).
# - Single read: nothing here prints a return into this stage's own log. Every step writes its own log under $O/logs/,
#   and C-v is read ONCE, by reports/2026-12-02_rust_migration/wumpus_rerun_readout.py, after m1 has finished. To
#   diagnose a failure read $O/failure.err only (the failing log without any line that may carry a result), and not
#   $O/logs/recipe_sweep.log or runs/week/sweep_retry_last.err (main.py's progress bar prints training evaluations).
# - The code state is the reruns' (runs/week/rerun_guard.sh's commit and extension); rerun_guard() itself demands
#   asynchronous launches, so the checks are inline, as in stages l0-l2. Blocking launches, as in l0: a seed is not
#   interrupted and one driver fault restarts it.
# - A seed is not interrupted: the gate is checked before each step and each seed only. A project that needs the
#   machine quiet writes its PAUSE 3.5 h ahead of a seed boundary (agreed with the ipomcp project, 2026-12-11), so
#   the timeout below leaves room for one such window inside the stage.
# - Needs the development stages l0, l1 and l2 to have passed (the end-to-end checks of every tool used here and in m1).
# TIMEOUT_HOURS=120
# EXPECTED_HOURS=40
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/sweep_retry.sh
source runs/week/rerun_guard.sh
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
grep -q '^- \*\*C-v (' $P || { echo "C-v is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { echo "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
for s in l0_rust_wumpus_dev l1_rust_wumpus_dev_refs l2_rust_wumpus_dev_tools; do
  [ -e runs/week/done/$s ] || { echo "stage $s has not passed: not started"; exit 1; }
done
git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
  || { echo "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
[ -z "$(git status --porcelain -- src conf rust)" ] || { echo "untracked or changed files under src, conf or rust: not started"; exit 1; }
[ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { echo "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
# The scripts that make C-v's numbers, and this stage itself, must be committed and unchanged (a review of 2026-12-11).
PINNED="$0 runs/week/sweep_retry.sh runs/week/rerun_guard.sh reports/2026-10-19_eval_protocol/exact_planner_play.py"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a script this stage calls has uncommitted changes: not started"; exit 1; }
export CUDA_LAUNCH_BLOCKING=1
taskset -cp 0-1 $$ > /dev/null
O=runs/wumpus/rust_heldout
L=$O/logs
mkdir -p $L
echo "commit $(git log -1 --format=%H); code state $RERUN_COMMIT, extension $RERUN_EXTENSION, CPUs $(taskset -cp $$ | sed 's/.*: //'), CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"

# The frozen recipe (PROTOCOL.md, "Frozen choices"; runs/sweeps/wumpus_retrain_heldout/sweep.json holds the same list).
RECIPE="env=wumpus model.representation=decoder model.observation_horizon=5 training.updates_per_collection=64 training.total_episodes=6400 training.store_eval_episodes=true agent.epsilon=0.25 agent.epsilon_min=0.1 model.value_estimator=double training.retrain_every=50 training.retrain_updates=6400"
SEEDS="5 6 7 8 9 10 11 12 13 14"
SETS="20261019 20261210 20261211 20261212 20261213"     # set 1 first: C-o's analysis seed (wumpus_rerun_readout.py SETS)
SWEEP=rust_wumpus_heldout
EXACT=runs/references/wumpus_exact_planner_rust/seed20261019/games.npz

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
  OMP_NUM_THREADS=2 gstep "m0 $label" $L/$name.log "$@" \
    || { excerpt $L/$name.log; echo "step $label failed: read $O/failure.err only"; exit 1; }
  echo "$label: $(( $(date +%s) - start )) s" >> $O/cost.log
  touch $marker
}

# 1. The exact-belief planner on the five sets at 1000 and 50 simulations (it prints progress only).
for set in $SETS; do
  for sims in 1000 50; do
    tag=exact_planner_$set$([ $sims = 1000 ] || echo _sims$sims)
    step $tag "exact planner, $sims simulations, set $set" env OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 nice -n 19 \
      .venv/bin/python reports/2026-10-19_eval_protocol/exact_planner_play.py $set --sims $sims
  done
done
[ -e $EXACT ] || { echo "$EXACT is missing after step 1"; exit 1; }

# 2. The recipe on training seeds 5-14 in ONE sweep_retry call, as stage g0 ran C-o's: sweep_retry runs sweep.py once
#    per seed with a growing seed prefix (finished seeds are only reloaded) and checks the gate between seeds. (The
#    draft called sweep_retry once per seed with the prefix up to it, which ran sweep.py 55 times instead of 10; a
#    review of 2026-12-11.) The per-seed costs come from each seed's TRAINED file and the time its held-out report was
#    written.
if [ ! -e $O/recipe.done ]; then
  echo "recipe start $(date '+%F %T')" >> $O/cost.log
  sweep_retry $SWEEP --seeds ${SEEDS// /,} --analysis-seed 20261019 --analysis-output analysis_heldout \
    --exact-planner-games $EXACT $RECIPE >> $L/recipe_sweep.log 2>&1 \
    || { failure_excerpt $O/failure.err; echo "the recipe sweep failed: read $O/failure.err only"; exit 1; }
  for seed in $SEEDS; do
    d=runs/sweeps/$SWEEP/seed$seed
    [ -e $d/analysis_heldout/report.json ] || { echo "seed $seed has no held-out report"; exit 1; }
    echo "seed $seed: training seconds $(cut -d' ' -f1 $d/TRAINED); held-out report written $(date -r $d/analysis_heldout/report.json '+%F %T')" >> $O/cost.log
  done
  echo "recipe end $(date '+%F %T'); peak host memory $(awk '{ if ($3 > m) m = $3 } END { print m }' $O/rss.log) MB" >> $O/cost.log
  touch $O/recipe.done
fi
echo "C-v part 1 complete $(date '+%F %T'): the exact planner on five sets, the recipe on seeds 5-14 (stage m1 plays the rest)"
