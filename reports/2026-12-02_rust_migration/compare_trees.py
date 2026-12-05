# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_trees.py
# ==============================================================================
# THE RUST TREE AGAINST THE PYTHON TREE OF python-final: SAME DISTRIBUTION, AND HOW MUCH FASTER (CPU)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question (migration plan of 2026-12-02, phase 1, verification):
#    - Does the Rust tree (rust/ipomdp-core/src/tree.rs, driven by src/ipomdp/planning/mcts.py) search the SAME
#      distribution of trees as the Python tree it replaced (src/ipomdp/planning/mcts.py at tag python-final)? The two
#      draw different random numbers (keyed per-root streams against one numpy Generator; the experiments are rerun
#      on the new code), so equality is tested in distribution, not bit for bit.
#    - What does a search cost on each, with the model held fixed?
# 2. Method:
#    - The old tree is loaded from git (`git show python-final:src/ipomdp/planning/mcts.py`) into its own module and
#      driven with the same SearchModel objects as the new one.
#    - Distribution: for each case, S independent seeds per implementation; per seed the root visit counts and root
#      Q values of every (root, action). For each (root, action) the two means are compared by Welch's z; the
#      project's tolerance is 5 standard errors (CLAUDE.md, conventions). The largest |z| is printed with every
#      mean, so a systematic shift shows even under the tolerance. Cases:
#        A. exact canonical Tiger, V_3 leaves, 4 roots, 50 simulations, Dirichlet noise 0.25, temperature 1;
#        B. exact canonical Tiger, zero leaves, 4 roots, 8 simulations, no noise (the horizon-effect regime of
#           mcts.py section 8);
#        C. an untrained Wumpus learned model (latent 128, weights spread as in tests/test_wumpus.py so pruning bites),
#           8 roots, 20 simulations, observation_prune 1e-3, noise 0.25.
#    - Speed: one search of 64 roots x 50 simulations on the CPU (one torch thread), the median of 5 after a warm-up,
#      for case A's model and case C's model (the recipe's Wumpus collection searches 64 roots x 50 simulations per
#      step). The GPU is not used (the machine's GPU is shared with other projects); the full-collection GPU
#      timing is a separate measurement. On the CPU the network calls cost what they cost in
#      both implementations, so the difference is the tree's own cost.
# 3. Usage (CPU, a few minutes, < 2 GB):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run python reports/2026-12-02_rust_migration/compare_trees.py
# 4. Since phase 5 the new tree searches an ExactSearchModel without returning to Python (TreeSearch.search_exact,
#    rust/ipomdp-core/src/exact_model.rs). It builds the Python-driven search's trees bit for bit
#    (compare_exact_search.py), so cases A and B test the same distribution; the exact-Tiger timing of a rerun
#    measures the native search, while compare_trees.log (2026-12-03) records the Python-driven one.
# ==============================================================================

import importlib.util
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from ipomdp.domain import build_tiger_pomdp, solve_finite_horizon
from ipomdp.experiments import build_training_run
from ipomdp.planning import BeliefTreeSearch, ExactSearchModel

ROOT = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")
torch.set_num_threads(1)


def old_tree_class():
    """BeliefTreeSearch of tag python-final, loaded as its own module."""
    source = subprocess.run(["git", "-C", str(ROOT), "show", "python-final:src/ipomdp/planning/mcts.py"],
                            check=True, capture_output=True, text=True).stdout
    source = source.replace("from .search_model import SearchModel", "from ipomdp.planning.search_model import SearchModel")
    path = Path(__file__).with_name("_old_mcts_python_final.py")
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("old_mcts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path.unlink()
    return module.BeliefTreeSearch


OldTree = old_tree_class()


def samples(tree_class, model, roots, sims, epsilon, prune, temperature, seeds):
    """Root visit counts and Q values (seeds, roots, |A|) of independent searches."""
    counts, qs = [], []
    for seed in seeds:
        tree = tree_class(model, sims, 1.25, 0.3, epsilon, seed, observation_prune=prune)
        tree.search(roots, temperature)
        counts.append(np.asarray(tree.statistics.visit_counts, dtype=np.float64))
        qs.append(np.asarray(tree.statistics.q_values, dtype=np.float64))
    return np.stack(counts), np.stack(qs)


def welch_z(a, b):
    """Welch z of the per-(root, action) means of two sample stacks; 0 where both are constant and equal."""
    se = np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))
    diff = a.mean(axis=0) - b.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, diff / se, np.where(diff == 0, 0.0, np.inf))
    return z


def compare(name, model, roots, sims, epsilon, prune, temperature, num_seeds):
    old = samples(OldTree, model, roots, sims, epsilon, prune, temperature, range(num_seeds))
    new = samples(BeliefTreeSearch, model, roots, sims, epsilon, prune, temperature, range(10_000, 10_000 + num_seeds))
    print(f"\n== {name}: {num_seeds} seeds per implementation")
    worst = 0.0
    for label, a, b in (("visit counts", old[0], new[0]), ("root Q", old[1], new[1])):
        z = welch_z(a, b)
        worst = max(worst, float(np.abs(z).max()))
        print(f"  {label}: max |z| = {np.abs(z).max():.2f}")
        for r in range(a.shape[1]):
            print(f"    root {r}: python " + " ".join(f"{v:9.3f}" for v in a[:, r].mean(0))
                  + "  |  rust " + " ".join(f"{v:9.3f}" for v in b[:, r].mean(0))
                  + "  |  z " + " ".join(f"{v:+5.2f}" for v in z[r]))
    verdict = "PASS" if worst < 5.0 else "FAIL"
    print(f"  {verdict}: largest |z| {worst:.2f} (tolerance 5)")
    return worst < 5.0


def timing(name, model, roots, sims, epsilon, prune):
    out = {}
    for label, tree_class in (("python", OldTree), ("rust", BeliefTreeSearch)):
        tree = tree_class(model, sims, 1.25, 0.3, epsilon, 0, observation_prune=prune)
        tree.search(roots, 1.0)
        runs = []
        for _ in range(5):
            start = time.perf_counter()
            tree.search(roots, 1.0)
            runs.append(time.perf_counter() - start)
        out[label] = statistics.median(runs)
    print(f"  {name}: python {out['python'] * 1e3:8.1f} ms, rust {out['rust'] * 1e3:8.1f} ms per search "
          f"(x{out['python'] / out['rust']:.1f})")
    return out


def expand_only(name, model, roots, sims):
    """The model's own cost: the same number of batched expansions, without any tree."""
    model.expand(roots)
    runs = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(sims + 1):
            model.expand(roots)
        runs.append(time.perf_counter() - start)
    print(f"  {name}: {sims + 1} batched expansions alone {statistics.median(runs) * 1e3:8.1f} ms")


class ReplayModel:
    """A SearchModel that returns one stored expansion for every call (the tree's own cost, without the network)."""

    def __init__(self, inner, roots):
        self.num_actions, self.num_observations, self.discount = inner.num_actions, inner.num_observations, inner.discount
        self._expansion = inner.expand(roots)

    def expand(self, states):
        return self._expansion


def wumpus_model():
    """An untrained Wumpus learned planner model, its weights spread so that pruning bites (tests/test_wumpus.py)."""
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        cfg = compose(config_name="config", overrides=["env=wumpus", "model.representation=decoder"])
    _, run = build_training_run(cfg, CPU)
    torch.manual_seed(0)
    for net in (run.observation_head, run.value_head, run.reward_head):
        for p in net.parameters():
            p.data.add_(0.3 * torch.randn_like(p))
    run._update_acting()
    return run.eval_agent.model, cfg.model.latent_dim


def main():
    tiger = build_tiger_pomdp()
    v3 = solve_finite_horizon(tiger, 3)[-1]
    exact_v3, exact_zero = ExactSearchModel(tiger, v3, CPU), ExactSearchModel(tiger, None, CPU)
    beliefs = torch.tensor([[p, 1 - p] for p in (0.5, 0.85, 0.97, 0.03)], dtype=torch.float64)
    wumpus, dim = wumpus_model()
    torch.manual_seed(1)
    latents = torch.randn(8, dim)
    ok = [
        compare("A. Tiger, V_3 leaves, 50 simulations, noise 0.25, T = 1", exact_v3, beliefs, 50, 0.25, 0.0, 1.0, 400),
        compare("B. Tiger, zero leaves, 8 simulations, no noise, T = 0", exact_zero, beliefs, 8, 0.0, 0.0, 0.0, 400),
        compare("C. Wumpus learned model (untrained), 20 simulations, prune 1e-3", wumpus, latents, 20, 0.25, 1e-3, 1.0, 150),
    ]
    print("\n== speed on the CPU (one torch thread), 64 roots x 50 simulations, median of 5")
    tiger_roots = beliefs.repeat(16, 1)
    torch.manual_seed(2)
    wumpus_roots = torch.randn(64, dim)
    timing("exact Tiger (V_3 leaves)", exact_v3, tiger_roots, 50, 0.25, 0.0)
    expand_only("exact Tiger (V_3 leaves)", exact_v3, tiger_roots, 50)
    timing("Wumpus learned model, prune 1e-3", wumpus, wumpus_roots, 50, 0.25, 1e-3)
    expand_only("Wumpus learned model", wumpus, wumpus_roots, 50)
    # The recipe's Wumpus collection runs these networks on the GPU, where the expansions are far cheaper than on this
    # CPU; replaying one stored expansion of the same shape (64 x 5 x 33, prune 1e-3) times the tree work alone.
    replay = ReplayModel(wumpus, wumpus_roots)
    timing("Wumpus-shaped replay (tree and driver only)", replay, wumpus_roots, 50, 0.25, 1e-3)
    print("\nALL PASS" if all(ok) else "\nSOME CASE FAILED")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
