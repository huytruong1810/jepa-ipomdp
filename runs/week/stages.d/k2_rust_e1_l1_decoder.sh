#!/bin/bash
# PROTOCOL.md C-u.2, arm 2 (level 1, decoder): E1 (C-s) on the migrated code. Training seeds 0-9 at the canonical Tiger's default
# configuration, analysed against the rebuilt benchmark file runs/benchmarks/rust/itiger_level1.pt with analysis
# seed 20261124. runs/week/e1_arm.sh holds the steps and the single-read rule: nothing of this arm is read before
# reports/2026-10-19_eval_protocol/e1_readout.py, once, after all ten seeds. runs/week/rerun_guard.sh refuses to start
# on another code state than the registered one.
# TIMEOUT_HOURS=24
# EXPECTED_HOURS=3.6
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
set -o pipefail
source runs/week/sweep_retry.sh
source runs/week/e1_arm.sh
source runs/week/rerun_guard.sh
rerun_guard || exit 1
e1_arm rust_itiger_l1_decoder runs/benchmarks/rust/itiger_level1.pt 20261124 1 model.representation=decoder || exit 1
