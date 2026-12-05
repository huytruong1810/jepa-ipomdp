# ABSOLUTE PATH: src/ipomdp/planning/mcts.py
# ==============================================================================
# BELIEF-TREE MONTE CARLO TREE SEARCH WITH EXACT OBSERVATION BRANCHING (PYTHON DRIVER OF THE RUST TREE)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Tree Structure (a belief tree, as in exact POMDP planning):
#      decision node  s          (a belief b or a learned latent z; see search_model.py)
#        -> edge (s, a)          reward R(s, a), observation probabilities P(o | s, a)
#          -> child  tau(s,a,o)  one decision node per observation o (exact branching)
#    - Expanding a node calls SearchModel.expand and creates ALL |A| x |O| children, each with a leaf estimate
#      V(child). Every action therefore has a one-step lookahead value from the moment its parent is expanded.
#
# 2. Values: Expectimax Backups on the Expanded Tree:
#      V^(s)    = max_a Q(s, a)            if s is expanded, else its leaf estimate V(s)
#      Q(s, a)  = R(s, a) + gamma * sum_o P(o | s, a) * V^(tau(s, a, o))
#    - Decision nodes take the MAX over actions and chance edges the EXACT EXPECTATION over observations, so the
#      expanded tree computes precisely the finite belief-tree values the exact solver computes, with the leaf
#      estimates at its frontier.
#    - Why not a mean backup (MuZero): measured, it makes estimates WORSE with more search. At b = (0.97, 0.03)
#      with exact V_8 leaves, a mean backup's root Q(OPEN_RIGHT) falls from the exact 12.80 (1 simulation) to
#      -2.98 (1000 simulations), because returns of exploratory door openings (Q = -90) are averaged in; the search
#      then prefers LISTEN over the optimal OPEN_RIGHT. MuZero tolerates mean backups only because a learned policy
#      prior keeps exploration narrow; here the prior is uniform and the branch probabilities are exact.
#
# 3. Selection (PUCT, AlphaZero/MuZero form):
#      a* = argmax_a  Q_norm(s, a) + c_puct * P(a) * sqrt(N(s) + 1) / (1 + N(s, a))
#    - P(a) is uniform (no policy network); at the root it is mixed with Dirichlet(alpha) noise with weight epsilon
#      when exploration is requested (training), and left uniform for evaluation (dirichlet_epsilon = 0).
#    - Q_norm is Q min-max normalised over all Q values computed in the current root's tree, so c_puct is
#      independent of the reward scale (-100 .. +10 on Tiger).
#    - Descent below the chosen edge samples o ~ P(o | s, a), so simulations concentrate on likely branches.
#    - Every action is scored by its edge's Q(s, a), which includes the immediate reward, from the moment its
#      parent is expanded; an unvisited action is never scored by V(child) alone, under which opening a door
#      (r = -45 in expectation at b0) would look as good as listening.
#
# 4. Where the Work Happens (Rust migration, design decision of 2026-12-02):
#    - The tree (selection, branch sampling, pruning, expectimax backups, statistics) runs in Rust:
#      rust/ipomdp-core/src/tree.rs, exposed as `ipomdp._core.TreeSearch`. Its header holds the algorithmic detail.
#      The Python tree it replaced spent about three quarters of a Wumpus seed's wall time in this module
#      (reports/2026-10-02_wumpus_diagnostics/profile_recipe.py, runs/profile/after_async.log).
#    - The SearchModel stays in Python (networks are trained and run in PyTorch). The contract is unchanged: ONE
#      batched model.expand per simulation step over all roots, states as rows of next_states. Every SearchModel
#      and wrapper (RiskMarginModel, PrunedModel, AbsorbingValueModel, TokenSearchModel, horizon states) relies on
#      that alone, so all of them keep working.
#    - The driver loop (search below): expand the roots, then per simulation step: Rust selects one leaf per root
#      and returns its state HANDLE, Python gathers those states from the state store, expands them in one call
#      and submits rewards, probabilities and child values (float64, one device-to-host copy per step).
#    - The state store holds a reference to every expansion's next_states block and maps the handles of the kept
#      branches back to its rows; a step gathers its leaves as views and stacks them once. Nothing is copied until a
#      leaf is expanded (the same memory as the Python tree, which kept the blocks alive through its edges).
#    - The exact model of a finite POMDP (ExactSearchModel) never leaves Rust (migration phase 5): its expansions are
#      the Rust model's own (search_model.py, section 11), so the Rust tree runs the whole search itself
#      (TreeSearch.search_exact; tree.rs, section 4), keyed exactly as the stepwise search. The two drivers build
#      the same trees bit for bit (tests/test_planner_and_agent.py), so statistics, export_root and the invariant
#      check read the same tree either way. A wrapper of the exact model is driven step by step like any model.
#
# 5. Reproducibility:
#    - Random draws (Dirichlet noise, branch sampling) come from one keyed stream per (seed, search index, root)
#      (rust/ipomdp-core/src/rng.rs). The planner's whole random state is (seed, searches started): state_dict()
#      returns it and load_state_dict() restores it, so resume is exact. Results do not depend on the number of
#      threads (RAYON_NUM_THREADS).
#    - The Rust tree gives different (equally valid) draws from the numpy-driven Python tree of commit 309817b, so
#      runs of this code do not reproduce runs of that code bit for bit; the experiments are rerun on this code
#      (design decision of 2026-12-02).
#
# 6. Output:
#    - temperature = 0 (evaluation): a one-hot on argmax_a Q(root, a), the Bellman-optimal action of the tree.
#    - temperature > 0 (training collection): visit counts shaped by counts^(1/T).
#    - Root visit counts and Q values are recorded in SearchStatistics for telemetry, tests and the trial agent.
#
# 7. Pruning Negligible Observations (Wumpus World):
#    - With observation_prune = eps > 0 an edge keeps only the observations with P(o | s, a) >= eps and
#      renormalises their probabilities. The neglected mass is at most |O| * eps per edge (0.033 at eps = 1e-3);
#      the largest neglected mass of a search is reported in SearchStatistics.max_pruned_mass.
#    - observation_prune = 0 keeps every observation, zero-probability ones included, and does NOT renormalise.
#
# 8. What a Larger Budget Guarantees, and What It Does Not
#    (reports/2026-11-16_code_audit/planner_budget.py and its log; tests/test_planner_and_agent.py):
#    - Guaranteed, for the model the search is given: if every leaf estimate is within eps of that model's optimal
#      value, every root edge satisfies |Q_tree(s, a) - Q*(s, a)| <= gamma^{d_a} eps, where d_a = 1 + the shallowest
#      positive-probability frontier depth below the edge. With a fixed seed the tree after N simulations is a
#      prefix of the tree after N' > N, so the bound is non-increasing in N; PUCT reaches every branch eventually,
#      so Q_tree converges to Q* (consistency).
#    - Not guaranteed: the decision at a finite budget. PUCT deepens the promising action first, so actions are
#      compared on subtrees of different depths, and with biased leaves the comparison can flip as N grows (the
#      horizon effect of best-first search). Measured on the Python tree (commit 309817b): on the exact canonical
#      Tiger with zero leaves the greedy agent plays optimally at N = 1, loses 5.4 per episode at N = 2 and 5.9 at
#      N = 4, comes back to -0.6 at N = 64 and falls again to -4.3 at N = 128. Rerun on the Rust tree (2026-12-04;
#      other episodes and random streams; reports/2026-12-02_rust_migration/planner_budget.log): losses of 3.6 at
#      N = 2, 4.3 at N = 4 and 5.1 at N = 16, 0.04 at N = 32, then 1.4 and 1.5 at N = 64 and 128 (each +- 1.5 to
#      3.2 at 1.96 standard errors); the bound above held in every case of both runs.
#    - Consequence: at practical budgets the leaf value and the model set the decision quality, not the number of
#      simulations, and with a learned model more search converges to the optimal policy of the MODEL (the
#      optimizer's curse).
# ==============================================================================

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from .._core import TreeSearch
from .search_model import ExactSearchModel, Expansion, SearchModel


@dataclass
class SearchStatistics:
    """Root-level results of the last search (one row per root)."""

    visit_counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    q_values: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    mean_depth: float = 0.0
    max_depth: int = 0
    max_pruned_mass: float = 0.0


class _StateStore:
    """The states behind the tree's handles (section 4): references to each expansion's next_states block.

    Handles are numbered consecutively per expansion over its KEPT branches; `kept` maps them back to rows of the
    block. No state is copied when it is stored: a search reads back one leaf per root per step, and copying every
    kept child (measured 2026-12-03: 5.4 MB per step on a Wumpus-shaped search, 90% of the search's time) would cost
    far more than the tree. The blocks stay alive for the search, as the Python tree's edges kept them alive.
    """

    def __init__(self, roots: Tensor):
        self._blocks: list[Tensor] = [roots]
        self._kept: list[np.ndarray | None] = [None]          # None: handle offset == row
        self._starts: list[int] = [0]
        self.size = roots.shape[0]
        self._dtype, self._shape = roots.dtype, roots.shape[1:]

    def append(self, first_handle: int, next_states: Tensor, kept: np.ndarray) -> None:
        """Registers one expansion; `kept` indexes its flattened (N, A, O) block, in handle order."""
        if first_handle != self.size:
            raise RuntimeError(f"state store holds {self.size} handles, the tree numbered from {first_handle}.")
        n, num_a, num_o = next_states.shape[:3]
        rows = next_states.reshape(n * num_a * num_o, *next_states.shape[3:])
        if rows.dtype != self._dtype or rows.shape[1:] != self._shape:
            raise ValueError(f"child states {tuple(rows.shape[1:])} {rows.dtype} do not match the roots "
                             f"{tuple(self._shape)} {self._dtype}.")
        self._blocks.append(rows)
        self._kept.append(None if len(kept) == rows.shape[0] else kept)
        self._starts.append(first_handle)
        self.size += len(kept)

    def gather(self, handles: np.ndarray) -> Tensor:
        """The states of `handles` stacked in order: one view per handle, one stack (one kernel on the GPU)."""
        blocks = np.searchsorted(self._starts, handles, side="right") - 1
        views = []
        for handle, b in zip(handles.tolist(), blocks.tolist()):
            offset = handle - self._starts[b]
            kept = self._kept[b]
            views.append(self._blocks[b][offset if kept is None else int(kept[offset])])
        return torch.stack(views)


class BeliefTreeSearch:
    """Batched PUCT search over belief trees with exact observation branching (the tree runs in Rust)."""

    def __init__(
        self,
        model: SearchModel,
        num_simulations: int,
        c_puct: float,
        dirichlet_alpha: float,
        dirichlet_epsilon: float,
        seed: int,
        observation_prune: float = 0.0,
    ):
        """
        Args:
            model: SearchModel providing expansions (exact or learned).
            num_simulations: Simulations per root per search (>= 1).
            c_puct: Exploration constant.
            dirichlet_alpha: Concentration of the root prior noise.
            dirichlet_epsilon: Weight of the root prior noise (0 disables it).
            seed: Seed of the planner's random streams (a non-negative integer).
            observation_prune: Minimum P(o | s, a) of a kept observation branch (section 7); 0 keeps all.
        """
        if seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed}.")
        self.model = model
        self.num_simulations = num_simulations
        self.observation_prune = observation_prune
        self._tree = TreeSearch(model.num_actions, model.num_observations, float(model.discount), num_simulations,
                                float(c_puct), float(dirichlet_alpha), float(dirichlet_epsilon),
                                float(observation_prune), int(seed))
        self.statistics = SearchStatistics()

    def state_dict(self) -> dict:
        """The planner's random state (section 5); trees are rebuilt on every search."""
        seed, searches = self._tree.rng_state()
        return {"seed": seed, "searches": searches}

    def load_state_dict(self, state: dict) -> None:
        """Restores a state produced by state_dict()."""
        self._tree.set_rng_state(int(state["seed"]), int(state["searches"]))

    @staticmethod
    def _host(expansion: Expansion) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rewards, probabilities and child values as contiguous float64 numpy arrays, with ONE device-to-host copy."""
        parts = (expansion.rewards, expansion.observation_probs, expansion.next_values)
        flat = torch.cat([t.detach().double().reshape(-1) for t in parts]).cpu().numpy()
        sizes = np.cumsum([t.numel() for t in parts])
        return flat[:sizes[0]], flat[sizes[0]:sizes[1]], flat[sizes[1]:]

    @torch.no_grad()
    def search(self, root_states: Tensor, temperature: float) -> Tensor:
        """
        Runs num_simulations simulations from every root (section 4).

        Args:
            root_states: States of shape (B, ...), as produced by the SearchModel.
            temperature: 0 for a one-hot on argmax_a Q(root, a), > 0 for visit counts^(1/T).

        Returns:
            Action distributions of shape (B, |A|), float32 on the states' device.
        """
        tree = self._tree
        if isinstance(self.model, ExactSearchModel):
            tree.search_exact(self.model.native, self.model.host_beliefs(root_states))
        else:
            tree.begin(root_states.shape[0])
            store = _StateStore(root_states)
            states = root_states
            while True:
                expansion = self.model.expand(states)
                first_handle, kept, finished = tree.submit(*self._host(expansion))
                store.append(first_handle, expansion.next_states, kept)
                if finished:
                    break
                states = store.gather(tree.select())
        result = tree.finish(float(temperature))
        self.statistics = SearchStatistics(
            visit_counts=result["visit_counts"],
            q_values=result["q_values"],
            mean_depth=result["mean_depth"],
            max_depth=result["max_depth"],
            max_pruned_mass=result["max_pruned_mass"],
        )
        return torch.as_tensor(result["policy"], dtype=torch.float32, device=root_states.device)

    def export_root(self, index: int, depth: int) -> dict:
        """Root `index` of the last search to `depth` decision levels, as nested dicts (telemetry/visualizers.py):
        a node {visits, value, edges}, edges None or a list of {visits, q, reward, observations, probabilities,
        children}; an unvisited child carries its leaf value and no edges."""
        return self._tree.export_root(index, depth)
