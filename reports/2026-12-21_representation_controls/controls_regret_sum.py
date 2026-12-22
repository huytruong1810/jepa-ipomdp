# ABSOLUTE PATH: reports/2026-12-21_representation_controls/controls_regret_sum.py
# ==============================================================================
# C-ae AND C-af: THE LOW-VARIANCE RETURN ESTIMATORS ON THE NEW ARMS (CPU PLAYS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Two Existing Estimators, Unchanged:
#    - Tiger: A2 (reports/2026-12-10_review_checks/tiger_regret_sum.py), the loss to the optimal agent as a discounted sum
#      of exact advantages, on five episode sets. The fold: C-aa (itiger_counter_regret_sum.py), the value as a regret sum
#      against the best growl counter, on its sets A and B.
#    - Both are loaded as modules and only their path tables are changed, as tiger_regret_sum_latest.py does: which runs
#      they play, and where their output goes. So the new arms' files pair row by row with the trained arms' stored
#      ones: the same episode streams, the same reference, the same checks inside the plays (A2's identity and backup
#      checks, C-aa's identity check and its reproduction of the paired plays on set B).
# 2. Order: C-aa's play needs each run's paired_seed11.npz (paired_episodes.py play, C-s.2), which has to be made first.
# 3. The plays print timings and check values only. controls_readout.py reads the files, once.
#
# Use (from the repository root; one thread, the GPU hidden):
#   CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 .venv/bin/python \
#       reports/2026-12-21_representation_controls/controls_regret_sum.py <arm> --seeds 0,1,...,9
#   <arm>: tiger_frozen | itiger_frozen | itiger_slow_svreg
# Output: runs/interpretability/representation_controls/{tiger_regret_sum,counter_regret_sum}/, one file per unit,
# written atomically; a file that exists is skipped. --episodes with --out gives a rehearsal at a small size.
# ==============================================================================

import argparse
import importlib.util
from pathlib import Path

import torch

CHECKS = Path(__file__).resolve().parents[1] / "2026-12-10_review_checks"
OUT = Path("runs/interpretability/representation_controls")
FOLD_ARMS = {"frozen": Path("runs/sweeps/rust_itiger_l1_frozen"), "slow_svreg": Path("runs/sweeps/rust_itiger_l1_slow_svreg")}


def _module(name: str):
    """A review-check script as a module (it runs its main() only as __main__)."""
    spec = importlib.util.spec_from_file_location(name, CHECKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def play(arm: str, seeds: list[int], episodes: int | None, out: Path | None) -> None:
    if (episodes is None) != (out is None):
        raise ValueError("a rehearsal needs --episodes and --out; the registered size takes neither.")
    if arm == "tiger_frozen":
        a2 = _module("tiger_regret_sum")
        a2.SWEEPS, a2.OUT = {"rust_tiger_frozen": Path("runs/sweeps/rust_tiger_frozen")}, OUT / "tiger_regret_sum"
        a2.play("rust_tiger_frozen", seeds, list(a2.EVALUATION_SEEDS),
                a2.SETTINGS.episodes if episodes is None else episodes, out)
        return
    caa = _module("itiger_counter_regret_sum")
    caa.ARMS = {1: {**caa.ARMS[1], **FOLD_ARMS}}                 # the JEPA arm stays: its configuration defines the fold
    caa.OUT = OUT / "counter_regret_sum"
    caa.play(1, arm.removeprefix("itiger_"), seeds, caa.FULL_EPISODES if episodes is None else episodes,
             caa.OUT if out is None else out)


def main() -> None:
    parser = argparse.ArgumentParser(description="C-ae and C-af: the regret-sum plays of the new arms (module header).")
    parser.add_argument("arm", choices=("tiger_frozen", "itiger_frozen", "itiger_slow_svreg"))
    parser.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): the plays run on the CPU.")
    play(args.arm, args.seeds, args.episodes, args.out)


if __name__ == "__main__":
    main()
