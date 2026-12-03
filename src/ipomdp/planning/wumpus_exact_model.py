# ABSOLUTE PATH: src/ipomdp/planning/wumpus_exact_model.py
# ==============================================================================
# EXACT-BELIEF WUMPUS SEARCH MODEL: THE ONLINE-PLANNING REFERENCE (NO LEARNING)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why a Planning Reference (gap 3; 2026-10-19):
#    - The only Wumpus yardstick so far is a hand-written heuristic on the exact belief
#      (agents/wumpus_reference.py, 573 per game), whose risk threshold was tuned on the same
#      evaluation games. A reviewer expects a standard online POMDP planner with the TRUE model
#      (POMCP, Silver & Veness 2010; DESPOT) as the upper reference for a learned planner.
#    - This model plugs the true Wumpus rules into the SAME belief-tree search the learned
#      agent uses (planning/mcts.py: PUCT selection, exact observation branching, expectimax
#      backups). The planners then differ only in the model (exact vs learned) and the leaf
#      estimator (rollouts vs the learned value), which is the comparison the paper needs.
#
# 2. Exact Beliefs Instead of Particles:
#    - POMCP represents beliefs by particles because exact beliefs are usually intractable.
#      Here the exact posterior is the uniform prior over the 16,380 layouts restricted to
#      those consistent with the history, and the hunter's own state is shared by all of them
#      (domain/wumpus.py, section 5). Exact beliefs remove particle depletion and make every
#      R(b, a) and P(o | b, a) exact.
#    - Since the Rust migration (2026-12) the model, its beliefs and the search live in
#      rust/ipomdp-core/src/wumpus.rs (ExactWumpusModel, ExactWumpusPlanner), searched natively by
#      the tree of rust/ipomdp-core/src/tree.rs (section 4 there): a belief is a 2 KB bitset over the
#      layouts, a child's bitset is materialised from its parent's only when the search expands it
#      (mask(child) = mask(parent) & (obs(parent, a) == o), the lazy registry of the former torch
#      implementation), and every game's tree is searched on its own thread with its own keyed
#      random streams (seed, search, game), so a play does not depend on the thread count.
#    - Every expansion evaluates the rules once per (consistent layout, action): R(b, a) = mean
#      reward over consistent layouts, P(o | b, a) = share of consistent layouts emitting o. Tested
#      against a per-node brute force on domain/wumpus.py's step_rules (tests/test_wumpus.py), and
#      against the torch implementation of tag python-final
#      (reports/2026-12-02_rust_migration/compare_wumpus.py).
#
# 3. The 50-Step Window Is Part of the State:
#    - The scored return is the discounted return inside the window, so each node carries
#      its steps left k (root: max_steps - t). A node with k = 0 pays 0 for every action and
#      its children are worth 0: the search cannot collect reward after the window, and it is
#      not misled by a stationary value bootstrapping through the truncation (the problem
#      diagnosed in the learned value).
#    - Finished games are absorbing in the rules themselves (reward 0, GAME_OVER), so a
#      game-over child is worth exactly 0. With an exact model that is correct (the
#      co-adaptation caveat of exact_model_play.py, header 3a, concerns learned values only).
#
# 4. Leaf Values (`leaf`; development smoke of 2026-10-19 in
#    reports/2026-10-19_eval_protocol/exact_planner_smoke.py, 128 development games, heuristic
#    544 on the same games):
#    - "full_info" (the reference's leaf): the posterior mean of the KNOWN-LAYOUT value with the
#      child's remaining window, V(child) = mean over its consistent layouts l of V_k(l, h), where
#      V_k is the exact k-step full-information value of hunter state h in layout l
#      (full_information_values: finite-horizon value iteration over 16,380 layouts x 257 hunter
#      states with the true rules). This is hindsight optimisation (Yoon et al. 2008) and the
#      leaf upper bound of DESPOT (Somani et al. 2013): optimistic about information beyond the
#      leaf, while every risk INSIDE the tree is evaluated exactly. It is computed exactly per
#      branch by a bincount over consistent layouts (no sampling), so it is deterministic.
#      Smoke: 50 simulations 335 +- 38 (win 45%, deaths 0%, unfinished 55%, 11 s per
#      decision); 200 simulations 424 +- 41 (win 56%, deaths 2.3%, unfinished 41%, 45 s);
#      1000 simulations 476 +- 41 (win 61%, deaths 2.3%, unfinished 37%, 193 s per decision of
#      128 roots). Paired gap to the heuristic: -208 +- 37, -120 +- 28, -68 +- 25; 1000 minus
#      200 sims paired: +51 +- 14. The QMDP-style optimism about post-leaf information is what
#      keeps it below the heuristic: it undervalues the risk of walking into unexplored cells
#      it could have sensed first, and leaves more games unfinished.
#    - FROZEN REFERENCE CONFIGURATION (choice rule of the smoke script, written before the
#      runs: the cheapest configuration within one standard error of the best return seen,
#      subject to a 512-game play of at most ~12 h): leaf="full_info", 1000 simulations,
#      rollouts=0, c_puct 1.25, observation prune 1e-3, greedy argmax Q. 200 simulations
#      (424) lies outside one standard error (41) of the best (476), and 1000 simulations
#      on 512 roots costs ~4 x 193 s x 50 decisions ~ 11 h (linear in roots, an upper
#      estimate), inside the budget. This is fixed for every held-out play
#      (reports/2026-10-19_eval_protocol/PROTOCOL.md).
#    - "zero": every leaf 0. 50 simulations: 145 per game, 0% deaths, 80% unfinished, FORWARD
#      on 92% of live steps (walking into walls: a safe bump costs only -1 and an unexpanded
#      continuation is worth 0, the same as exploring).
#    - "rollout" (POMCP's estimator), described below. 50 simulations, 8 rollouts: 11 per game,
#      91% unfinished, a near-uniform action mix. A uniform hunter dies in ~55% of games, so
#      every leaf looks equally doomed and the argmax is noise; the uninformed rollout policy
#      is the known weak point of POMCP (Silver & Veness use domain "preferred actions"). The
#      200-simulation arms were stopped: more search cannot repair the leaf estimator.
#    - Rollouts: a new non-terminal child with k > 0 steps left gets the mean discounted return of
#      `rollouts` simulated continuations: each draws a layout uniformly from the child's
#      consistent set (an exact posterior sample, POMCP's particle) and plays the default
#      policy on the true rules for the child's remaining k steps.
#    - Default policy: uniform over the actions that are not certain no-ops given the
#      hunter's own percepts: FORWARD, TURN_LEFT and TURN_RIGHT always, GRAB only on glitter
#      (gold in the hunter's cell), SHOOT only with the arrow. That is the uninformed rollout
#      policy of Silver & Veness (2010) with legal-action pruning, and it uses nothing a real
#      hunter could not perceive.
#    - Rollouts draw from the game's own model stream (tree.rs, section 4), so a search is
#      reproducible.
#
# 5. Efficiency Notes:
#    - The torch implementation ran the exact parts on the GPU in chunks of 128 nodes x 16,380 layouts and
#      the tree in Python: 193 s per decision of 128 games at 1000 simulations, ~11 h per 512-game play
#      (2026-10-19). The Rust model runs on the CPU (RAYON_NUM_THREADS threads, one game per thread);
#      the measured cost is in reports/2026-12-02_rust_migration/README.md.
#    - The full-information table is stored (k, h, l) so that a branch's consistent layouts read
#      contiguous memory (858 MB at max_steps = 50, as before).
#    - Finished games (and games with no step left) are not searched: they are absorbing, so any
#      action is a no-op of reward 0; their policy row is one-hot on FORWARD and their Q values 0.
#    - The tree is rebuilt from the roots at every decision, so nothing older is kept.
# ==============================================================================

import numpy as np
import torch
from torch import Tensor

from .. import _core
from ..domain.wumpus import WumpusState, WumpusWorld

LEAVES = ("full_info", "zero", "rollout")
HUNTER_STATES = 257          # cell * 16 + heading * 4 + arrow * 2 + alive (256), and 256 = game over


def hunter_index(state: WumpusState) -> Tensor:
    """Index of the hunter's own state in 0..256 (HUNTER_STATES); 256 for a finished game."""
    index = state.cell * 16 + state.heading * 4 + state.arrow.long() * 2 + state.wumpus_alive.long()
    return torch.where(state.done, HUNTER_STATES - 1, index)


def full_information_values(world: WumpusWorld, horizon: int) -> Tensor:
    """
    V_k(layout, hunter) for k = 0..horizon steps left, float32 (horizon + 1, L, 257) on the CPU: the exact
    finite-horizon value with the layout KNOWN (section 4), V_0 = 0 and the game-over state worth 0, by backward
    induction with the true rules (rust/ipomdp-core/src/wumpus.rs, section 4; as
    reports/2026-10-02_wumpus_diagnostics/full_info_vi.py, which runs it to convergence instead).
    """
    return torch.from_numpy(_core.wumpus_full_information_values(world.discount, horizon))


class ExactWumpusPlanner:
    """
    The exact-belief planner as an agent (reset / act / update, training/rollout.py's protocol): the exact filter of
    every game and one native search per decision; greedy argmax Q (the frozen reference configuration, section 4).
    """

    def __init__(self, world: WumpusWorld, batch_size: int, num_simulations: int, max_steps: int, leaf: str,
                 rollouts: int, c_puct: float, observation_prune: float, seed: int,
                 dirichlet_alpha: float = 0.3, dirichlet_epsilon: float = 0.0):
        """
        Args:
            world: The Wumpus rules (actions are returned on its device).
            batch_size: Number of games B.
            num_simulations: Simulations per search.
            max_steps: The window length; games start with max_steps steps left (section 3).
            leaf: "full_info", "zero" or "rollout" (section 4).
            rollouts: Rollouts per new non-terminal leaf; > 0 exactly when leaf is "rollout".
            c_puct: PUCT exploration constant.
            observation_prune: Branches of probability below this are pruned and the rest renormalised
                (planning/mcts.py, section 5).
            seed: Seed of the search and rollout streams (>= 0).
            dirichlet_alpha, dirichlet_epsilon: Root noise (the reference uses none).
        """
        if leaf not in LEAVES:
            raise ValueError(f"leaf must be one of {LEAVES}, got {leaf}.")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}.")
        self.world, self.device, self.batch_size = world, world.device, batch_size
        self.num_actions, self.num_observations, self.discount = world.num_actions, world.num_observations, world.discount
        self.planner = _core.WumpusExactPlanner(world.discount, max_steps, leaf, rollouts, num_simulations, c_puct,
                                                dirichlet_alpha, dirichlet_epsilon, observation_prune, seed)
        self.statistics: dict | None = None

    @staticmethod
    def _codes(values: Tensor) -> np.ndarray:
        return np.ascontiguousarray(values.detach().to("cpu", torch.int64).numpy())

    def reset(self, initial_observation: Tensor) -> None:
        if initial_observation is None or initial_observation.shape != (self.batch_size,):
            raise ValueError(f"needs the o_0 of exactly {self.batch_size} games.")
        self.planner.reset(self._codes(initial_observation))

    def update(self, action: Tensor, observation: Tensor) -> None:
        self.planner.update(self._codes(action), self._codes(observation))

    def act(self) -> Tensor:
        self.statistics = self.planner.search(0.0)
        return torch.from_numpy(self.statistics["policy"].argmax(1)).to(self.device)

    def state_dict(self) -> dict:
        seed, searches = self.planner.rng_state()
        return {"seed": seed, "searches": searches}
