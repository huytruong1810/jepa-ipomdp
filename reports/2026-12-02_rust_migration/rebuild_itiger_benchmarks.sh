#!/bin/bash
# ABSOLUTE PATH: reports/2026-12-02_rust_migration/rebuild_itiger_benchmarks.sh
# ==============================================================================
# THE INTERACTIVE TIGER BENCHMARK FILES REBUILT ON THE RUST CORE (MIGRATION PHASE 4), BESIDE THE FILES OF 2026-11-23
# ==============================================================================
#
# DESIGN DECISIONS:
# 1. The recipe of the files of 2026-11-23 (runs/benchmarks/itiger_level{1,2}.pt), step for step, with
#    reports/2026-11-16_code_audit/itiger_benchmark.py:
#    a. the relaxation run: the information relaxation at delays 0, 1 and 2, then HSVI seeded with the delay-1
#       relaxation (40 trials at level 1, 60 at level 2, as then) and the Monte-Carlo threshold estimates;
#    b. the lower-bound run: unseeded HSVI, 1,000 trials toward width 0.5, checkpointed every 10 trials; its file takes
#       as upper end the delay-2 bound of run a, at full precision (the files of 2026-11-23 took its 4-decimal print).
# 2. The new files go to runs/benchmarks/rust/, the logs beside this script. The folds are the old ones bit for bit
#    (compare_bounds.py, check d), so the new brackets must overlap the old ones; both are proofs.
# 3. CPU only, nice 19, 4 rayon threads, one numpy thread, MemoryMax 3G with no swap (the machine's sharing rules).
#    Run it as a transient user unit, so that it does not depend on the shell that started it:
#      systemd-run --user --unit=jepa-itiger-rust -p MemoryMax=3G -p MemorySwapMax=0 -p Nice=19 \
#        --working-directory=/home/andyj1810/projects/jepa_ipomdp \
#        bash reports/2026-12-02_rust_migration/rebuild_itiger_benchmarks.sh 1 2
#    Running it again continues an interrupted lower-bound run from its checkpoint and skips a level whose file
#    exists.
# ==============================================================================
set -euo pipefail
repo=/home/andyj1810/projects/jepa_ipomdp
cd "$repo"
export PATH=/home/andyj1810/.cargo/bin:/home/andyj1810/.local/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 CARGO_BUILD_JOBS=4
out=reports/2026-12-02_rust_migration
mkdir -p runs/benchmarks/rust
for level in "$@"; do
  artifact=runs/benchmarks/rust/itiger_level${level}.pt
  if [ -e "$artifact" ]; then echo "$(date '+%F %T') $artifact exists: level $level skipped"; continue; fi
  seeded=$([ "$level" = 1 ] && echo 40 || echo 60)
  relaxation_log=$out/itiger_level${level}_benchmark.log
  if ! grep -q "CERTIFIED BRACKET" "$relaxation_log" 2>/dev/null; then
    uv run python reports/2026-11-16_code_audit/itiger_benchmark.py --level "$level" --delays 0,1,2 --seed-delay 1 \
      --trials "$seeded" >> "$relaxation_log" 2>&1
  fi
  upper=$(grep -o "relaxation, delay 2: U(b0) = [0-9.]* (full value [0-9.e+-]*" "$relaxation_log" | tail -1 \
          | sed 's/.*full value //')
  commit=$(grep -o "commit [0-9a-f]*" "$relaxation_log" | tail -1 | cut -d' ' -f2)     # the relaxation run's
  uv run python reports/2026-11-16_code_audit/itiger_benchmark.py --level "$level" --lower-only --trials 1000 \
    --artifact "$artifact" --upper "$upper" \
    --upper-source "information relaxation, delay 2 ($relaxation_log, $commit)" \
    --checkpoint "runs/benchmarks/rust/itiger_level${level}.search.npz" --checkpoint-every 10 \
    >> "$out/itiger_level${level}_artifact.log" 2>&1
done
