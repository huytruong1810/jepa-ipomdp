# ABSOLUTE PATH: reports/2026-12-02_rust_migration/check_itiger_benchmarks.py
# ==============================================================================
# THE I-TIGER BENCHMARK FILES REBUILT ON THE RUST CORE AGAINST THE FILES OF 2026-11-23 (MIGRATION PHASE 4)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question: are the rebuilt files (runs/benchmarks/rust/itiger_level{1,2}.pt, rebuild_itiger_benchmarks.sh) valid
#    benchmark files of the same folds, and how do they compare with the files of 2026-11-23
#    (runs/benchmarks/itiger_level{1,2}.pt)?
# 2. Checks, per level:
#    a. Both files load against a freshly built fold (conf/env/itiger.yaml's settings): reference_sets() raises if the
#       fold digest differs or if the stored vectors do not reproduce the stored L(b0) (experiments/
#       interactive_analysis.py, section 2).
#    b. Both brackets are proofs of V*(b0) of one fold, so they must overlap: max(L) <= min(U). Printed at full
#       precision, with the old file's upper end against the new one's full-precision relaxation bound (the old
#       files stored the relaxation's 4-decimal print; itiger_benchmark.py, section 6). When the two files hold the
#       same number of vectors (the searches did not part, compare_hsvi.py), the vectors are compared one by one.
#    c. The reference agents of both files (the exact Bayes filter of the fold and the action of the best lower-bound
#       vector) play the same 512 episodes of 100 steps on the DEVELOPMENT simulator seed 12345 (never a seed of a
#       registered readout). Reported: each agent's mean discounted return with its standard error, and the paired
#       difference new - old. Each agent's value at b0 is at least its file's L(b0) (a greedy policy on a uniformly
#       improvable lower bound, bounds.py, section 2); the Monte-Carlo means are descriptions, not tests.
# 3. Usage (CPU, under 1 GB, about a minute):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#          uv run python reports/2026-12-02_rust_migration/check_itiger_benchmarks.py
# ==============================================================================

import subprocess
from pathlib import Path

import numpy as np
import torch

from ipomdp.domain import BatchedPOMDPEnv, belief_update
from ipomdp.domain.interactive import TIGER_LEVEL_ZERO_NOISE, nested_problem, tiger_growl_counters
from ipomdp.domain.multiagent_tiger import Agent, build_multiagent_tiger
from ipomdp.domain.tiger import TigerAction
from ipomdp.experiments.interactive_analysis import InteractiveBenchmark, fold_digest, reference_sets

CPU = torch.device("cpu")
EPISODES, STEPS, DEVELOPMENT_SEED = 512, 100, 12345
OLD, NEW = Path("runs/benchmarks"), Path("runs/benchmarks/rust")


def returns(model, value_function) -> np.ndarray:
    """Discounted returns of the reference agent of `value_function` on the paired development episodes."""
    env = BatchedPOMDPEnv(model, EPISODES, STEPS, DEVELOPMENT_SEED, CPU)
    env.reset()
    belief = model.initial_belief.expand(EPISODES, -1).clone()
    total = torch.zeros(EPISODES, dtype=torch.float64)
    for t in range(STEPS):
        action = value_function.greedy_action(belief)
        out = env.step(action)
        belief = belief_update(model, belief, action, out.observation)
        total += model.discount ** t * out.reward.double()
    return total.numpy()


def main() -> None:
    torch.set_num_threads(1)
    commit = subprocess.run(["git", "log", "-1", "--format=%h"], check=True, capture_output=True,
                            text=True).stdout.strip()
    print(f"commit {commit}; development simulator seed {DEVELOPMENT_SEED}, {EPISODES} episodes of {STEPS} steps")
    physics = build_multiagent_tiger(0.95)
    for level in (1, 2):
        model = nested_problem(physics, Agent.I, level, TIGER_LEVEL_ZERO_NOISE, 0.05, 0.5, int(TigerAction.LISTEN),
                               tiger_growl_counters()).pomdp
        files = {"old": OLD / f"itiger_level{level}.pt", "new": NEW / f"itiger_level{level}.pt"}
        bench = {name: InteractiveBenchmark.load(path) for name, path in files.items()}
        sets = {name: reference_sets(b, model)[0] for name, b in bench.items()}           # a. raises on a mismatch
        print(f"\nlevel {level}: fold of {model.num_states} states, digest {fold_digest(model)[:16]}")
        for name, b in bench.items():
            print(f"  {name}: {files[name]}: [{b.lower!r}, {b.upper!r}], width {b.upper - b.lower:.6f}, "
                  f"{b.vectors.shape[0]} vectors; digest and L(b0) reproduced\n      source: {b.source}")
        low, high = max(b.lower for b in bench.values()), min(b.upper for b in bench.values())
        print(f"  b. overlap [{low:.6f}, {high:.6f}]: {'yes' if low <= high else 'NO'}; old U - new U "
              f"{bench['old'].upper - bench['new'].upper:+.2e}; new L - old L "
              f"{bench['new'].lower - bench['old'].lower:+.6f}")
        if not low <= high:
            raise SystemExit("the two brackets do not overlap: one of them is not a proof")
        old_vectors, new_vectors = bench["old"].vectors, bench["new"].vectors
        if old_vectors.shape == new_vectors.shape:
            gap = float((old_vectors - new_vectors).abs().max())
            same = torch.equal(bench["old"].actions, bench["new"].actions)
            print(f"     the same number of vectors: largest difference {gap:.1e}, actions "
                  f"{'equal' if same else 'DIFFERENT'}")
        played = {name: returns(model, value) for name, value in sets.items()}
        for name, r in played.items():
            print(f"  c. reference agent ({name} file): {r.mean():.3f} +- {r.std(ddof=1) / np.sqrt(EPISODES):.3f} "
                  f"(its L(b0) {bench[name].lower:.4f})")
        diff = played["new"] - played["old"]
        print(f"     paired difference new - old: {diff.mean():+.3f} +- {diff.std(ddof=1) / np.sqrt(EPISODES):.3f}; "
              f"the returns differ in {int((diff != 0).sum())} of {EPISODES} episodes")


if __name__ == "__main__":
    main()
