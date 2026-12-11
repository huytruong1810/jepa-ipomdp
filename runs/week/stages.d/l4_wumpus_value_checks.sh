#!/bin/bash
# A stage of the week queue since 2026-12-11: PROTOCOL C-w's check A4 (it was a draft until C-w was registered).
#
# PROTOCOL.md C-w, check A4 (ordered 2026-12-09; review items M7a and M7c): on the development runs of
# stage l0 (runs/sweeps/rust_wumpus_dev seeds 0 and 1, best.pt, development analysis set 12345),
# reports/2026-12-10_review_checks/wumpus_value_checks.py replays the learned planner's analysis games (they must equal
# analysis/games.npz bit for bit) and reads the learned value at the glitter latents beside R(z, GRAB) + gamma V(the
# game-over child), the post-game values, the two heads' error correlation where the truth is exact, the GRAB reward,
# the two-hot bins near +-1000, the live action mix and idling, and a delta = 0 replay paired with the stock one.
# - Development data only: the output may be read at once (runs/wumpus/review_checks/value_checks/, and the log).
# - The code state is the reruns' (checked inline as in l0-l2), blocking kernel launches as in l0 (whose analysis made
#   the games.npz this replay must equal), the process tree pinned to CPUs 0-1, one GPU process.
# - About 6 min per seed (two plays of 512 games, about 150 s each in l1, and chunked expansions).
# TIMEOUT_HOURS=3
# EXPECTED_HOURS=0.3
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
[ -e runs/week/done/l0_rust_wumpus_dev ] || { echo "stage l0_rust_wumpus_dev has not passed: not started"; exit 1; }
P=reports/2026-10-19_eval_protocol/PROTOCOL.md
grep -q '^- \*\*C-w (' $P || { echo "C-w is not registered in PROTOCOL.md: not started"; exit 1; }
git diff --quiet HEAD -- $P || { echo "PROTOCOL.md has uncommitted changes: commit the registration first"; exit 1; }
source runs/week/rerun_guard.sh
git diff --quiet $RERUN_COMMIT -- src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock \
  || { echo "the code state differs from $RERUN_COMMIT: not started"; exit 1; }
[ -z "$(git status --porcelain -- src conf rust)" ] || { echo "untracked or changed files under src, conf or rust: not started"; exit 1; }
[ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = "$RERUN_EXTENSION" ] || { echo "the built extension is not $RERUN_EXTENSION: not started"; exit 1; }
# The check's script, and this stage itself, must be committed and unchanged (C-w registers them).
PINNED="$0 runs/week/rerun_guard.sh reports/2026-12-10_review_checks/wumpus_value_checks.py"
for f in $PINNED; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 || { echo "$f is not tracked: not started"; exit 1; }
done
git diff --quiet HEAD -- $PINNED || { echo "a script this stage calls has uncommitted changes: not started"; exit 1; }
export CUDA_LAUNCH_BLOCKING=1
taskset -cp 0-1 $$ > /dev/null
O=runs/wumpus/review_checks/value_checks
mkdir -p $O
excerpt() {  # excerpt <log>: its last lines without any line that may carry a result -> $O/failure.err (C-w: read once)
  tr '\r' '\n' < "$1" | grep -v -i -e 'return' -e 'reward' -e 'rate' -e 'glitter' -e 'corr' -e 'changed' \
    -e 'agree' -e '[0-9]%|' | awk '!/[0-9][.][0-9]/ || /^ *File "/' | tail -n 80 > $O/failure.err
}
echo "commit $(git log -1 --format=%H); code state $RERUN_COMMIT, extension $RERUN_EXTENSION, CPUs $(taskset -cp $$ | sed 's/.*: //'), CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"
SID=$(ps -o sess= -p $$ | tr -d ' ')
( while sleep 30; do
    ps -eo rss=,sess=,args= | awk -v t="$(date '+%F %T')" -v sid="$SID" \
      '$2 == sid && /[.]venv\/bin\/python/ { printf "%s %d MB %s\n", t, $1 / 1024, $4 }'
  done >> $O/rss.log ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
start=$(date +%s)
OMP_NUM_THREADS=2 gstep "l4 A4 value checks" $O/value_checks.log .venv/bin/python \
  reports/2026-12-10_review_checks/wumpus_value_checks.py --seeds 0,1 \
  || { excerpt $O/value_checks.log; echo "the value checks failed: read $O/failure.err only"; exit 1; }
echo "A4 value checks, seeds 0 and 1: $(( $(date +%s) - start )) s; peak host memory $(awk '{ if ($3 > m) m = $3 } END { print m }' $O/rss.log) MB" >> $O/cost.log
cp $O/value_checks.log reports/2026-12-10_review_checks/wumpus_value_checks.log
echo "A4 complete $(date '+%F %T'): $O (value_checks.log, seed<k>.json), copied to reports/2026-12-10_review_checks/wumpus_value_checks.log"
