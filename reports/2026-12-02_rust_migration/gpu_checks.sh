#!/bin/bash
# ABSOLUTE PATH: reports/2026-12-02_rust_migration/gpu_checks.sh
# ==============================================================================
# GPU CHECKS OF THE MIGRATED CODE: SAME BITS UNDER EVERY LAUNCH SETTING, AND THE ACCEPTANCE GATE
# ==============================================================================
# DESIGN DECISIONS
# 1. What Is Checked:
#    - A training run's result must not depend on how its GPU kernels are launched or on what else uses the GPU.
#      The week queue exports CUDA_LAUNCH_BLOCKING=1 (same kernels, launched synchronously), and throughput.py
#      measures runs beside each other. If either changed a bit, a rerun under another setting would not be the
#      same experiment.
#    - Part 1 runs two fingerprint cases of tools/fingerprint/fingerprint.py on the GPU (the three tiny Tiger
#      configurations and the tiny Wumpus recipe; every metric and a SHA-256 of the complete state) four times:
#      with blocking launches, with asynchronous launches, and twice at once with asynchronous launches. The four
#      outputs must be byte-equal.
#    - Part 2 does the same with a real-size run: main.py on canonical Tiger at its defaults, 7 collections (four
#      warm-up, three with the planner, one evaluation), and compares the SHA-256 of every tensor and scalar in the
#      run's latest.pt.
#    - Part 3 runs the GPU acceptance test (tests/test_world_model_acceptance.py), the last open check of phase 1.
# 2. Output:
#    - gpu_checks.log beside this file holds the verdicts. The steps' own output goes to
#      runs/profile/throughput/bits/steps.out: main.py prints training evaluations, which do not belong in a
#      tracked log.
#    - Every step goes through tools/fingerprint/gpu_run.sh (the queue's gate, runs/week/GPU_BUSY). About 35 min.
# ==============================================================================
cd "$(dirname "$0")/../.." || exit 1
LOG=reports/2026-12-02_rust_migration/gpu_checks.log
B=runs/profile/throughput/bits
PY=.venv/bin/python
FP="$PY tools/fingerprint/fingerprint.py --device cuda"
rm -rf $B; mkdir -p $B
echo "commit $(git log -1 --format=%h), $(date '+%Y-%m-%d %H:%M')" > $LOG

gpu() {  # gpu <blocking> <label> <command...>
  local blocking=$1 label=$2; shift 2
  JEPA_LAUNCH_BLOCKING=$blocking bash tools/fingerprint/gpu_run.sh "$label" "$@" >> $B/steps.out 2>&1 \
    || { echo "FAILED: $label (see $B/steps.out)" >> $LOG; exit 1; }
}
pair() {  # pair <command A> <command B>: both at once, failing if either fails
  bash -c "$1 & a=\$!; $2 & b=\$!; wait \$a; ra=\$?; wait \$b; rb=\$?; [ \$ra = 0 ] && [ \$rb = 0 ]"
}
export -f pair

echo "Part 1: fingerprint cases on the GPU" >> $LOG
for case in tiger w_recipe; do
  gpu 1 "bits $case blocking" $FP --case $case --out $B/blocking
  gpu 0 "bits $case async"    $FP --case $case --out $B/async
  gpu 0 "bits $case pair"     bash -c "pair '$FP --case $case --out $B/pair1' '$FP --case $case --out $B/pair2'"
  for other in async pair1 pair2; do
    if cmp -s $B/blocking/$case.txt $B/$other/$case.txt; then verdict=EQUAL; else verdict=DIFFERENT; fi
    echo "  $case: blocking against $other: $verdict ($(wc -l < $B/blocking/$case.txt) lines, $(sha256sum < $B/$other/$case.txt | cut -c1-16))" >> $LOG
  done
done

echo "Part 2: main.py on canonical Tiger, 7 collections of the default configuration, seed 0" >> $LOG
RUN="$PY main.py seed=0 training.total_episodes=448"
gpu 1 "bits tiger run blocking" $RUN hydra.run.dir=$B/run_blocking
gpu 0 "bits tiger run async"    $RUN hydra.run.dir=$B/run_async
gpu 0 "bits tiger run pair"     bash -c "pair '$RUN hydra.run.dir=$B/run_pair1' '$RUN hydra.run.dir=$B/run_pair2'"
CUDA_VISIBLE_DEVICES= $PY - $B >> $LOG <<'EOF'
import hashlib, importlib.util, sys
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("fingerprint", "tools/fingerprint/fingerprint.py")
fingerprint = importlib.util.module_from_spec(spec); spec.loader.exec_module(fingerprint)
digests = {}
for name in ("run_blocking", "run_async", "run_pair1", "run_pair2"):
    state = torch.load(Path(sys.argv[1]) / name / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    h = hashlib.sha256(); fingerprint.digest(state, h)
    digests[name] = h.hexdigest()
    print(f"  {name}: collection {state['collection']}, state sha256 {digests[name][:16]}")
print("  the four states are", "EQUAL" if len(set(digests.values())) == 1 else "DIFFERENT")
EOF

echo "Part 3: the GPU acceptance test (asynchronous launches)" >> $LOG
start=$(date +%s)
gpu 0 "acceptance test" $PY -m pytest -m slow tests/test_world_model_acceptance.py -q -p no:cacheprovider
echo "  $(grep -E 'passed|failed|error' $B/steps.out | tail -n 1) (wall $(( $(date +%s) - start )) s)" >> $LOG
echo "CHECKS DONE $(date '+%Y-%m-%d %H:%M')" >> $LOG
