# ABSOLUTE PATH: src/ipomdp/agents/wumpus_reference.py
# ==============================================================================
# EXACT-BELIEF REFERENCE AGENT FOR WUMPUS WORLD (A LOWER BOUND ON V*)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why a Reference Agent:
#    - Wumpus World has no exact solver (domain/wumpus.py, section 4), so a learned agent's
#      return has no optimum to be compared with. This agent supplies the missing yardstick
#      from below: any policy's return is a lower bound on V*(b0). The full-information bound
#      (the mean over layouts of each known layout's MDP value, about 936) bounds it from above.
#    - It is a hand-written policy on the EXACT belief (WumpusBeliefTracker), in the spirit of
#      R&N's hybrid Wumpus agent. It is not optimal; it is a reference, never a training signal.
#
# 2. The Policy, Evaluated in Priority Order at Every Step:
#    a. GLITTER here (P(gold at own cell) = 1): GRAB, which wins.
#    b. Explore safely: walk to the nearest provably safe unvisited cell. A cell is provably
#       safe when P(pit) = 0 and, while the wumpus lives, P(wumpus) = 0. The posterior is the
#       uniform prior restricted to consistent layouts, so "probability 0" is an exact zero.
#       A cell with P(gold) = 1 is always provably safe (pits, wumpus and gold occupy distinct
#       cells) and is preferred over every other target.
#    c. Shoot to clear: with the arrow, a living wumpus, and no safe target left, walk to the
#       nearest (safe cell, heading) whose cell straight ahead is pit-free, unvisited and may
#       hold the wumpus, and SHOOT. Either outcome makes that cell provably safe: SCREAM means
#       the wumpus is dead, silence means it is on no cell of the arrow's line.
#    d. Gamble: otherwise step into the frontier cell (unvisited, next to a reachable safe
#       cell) with the lowest death probability P(pit) + P(wumpus alive there), if that
#       probability is at most `risk_threshold`.
#    e. Idle: otherwise TURN_LEFT. There is no Climb (design decision), so waiting out the window
#       at -1 per step is the remaining choice.
#    - risk_threshold = 0 never gambles, so the agent can never die (tested); larger values
#      trade deaths for wins. The analysis reports a small grid of thresholds.
#
# 3. Movement Is Exact Shortest-Path Search:
#    - Breadth-first search over (cell, heading) with unit-cost FORWARD / TURN_LEFT /
#      TURN_RIGHT, entering provably safe cells only. Every action costs -1 (shooting -10), so
#      the fewest actions are the cheapest.
#    - Ties between equally near goals go to the search's discovery order (FORWARD, TURN_LEFT,
#      TURN_RIGHT from each node); rule (d) takes the lowest danger first, then the nearest
#      stepping-off node.
#
# 4. Deterministic:
#    - The policy has no randomness, so it needs no seed and no checkpoint.
#
# 5. The Rust Core (migration phase 5, 2026-12-04):
#    - The exact belief and rules a-e run in rust/ipomdp-core/src/wumpus_reference.rs, on the filter
#      of wumpus.rs (section 7); this class converts tensors. The B games act and update on rayon
#      threads, each from its own belief, so the actions do not depend on the thread count; the agent
#      runs on the CPU whatever the world's device, and returns its actions on that device.
#    - Every probability the rules test is a ratio of layout counts, tested exactly: "P = 0" is a zero
#      count, "P = 1" a count equal to the consistent layouts, and a cell's death probability is
#      (pit count + live-wumpus count) / consistent layouts. The implementation of tag python-final
#      tested float marginals against 1e-12, which decides the same zero and one tests, but it
#      compared dangers as floats: two frontier cells of exactly equal danger could be ordered by
#      rounding noise, and a danger exactly at the threshold could fall on either side. Here equal
#      dangers go to the nearer stepping-off node, and the gamble test is the count ratio rounded once
#      to float64 against risk_threshold.
#    - Replayed on python-final's games (reports/2026-12-02_rust_migration/compare_wumpus_belief.py:
#      256 games of 50 steps per threshold and development seed), every decision agrees except at
#      those two places. Threshold 0 agrees everywhere; threshold 0.4 (the analysis's reported
#      heuristic) differs at exact ties only, in 2-3 games of 256; threshold 1 differs in 17-18 games
#      of 256, mostly where the lowest danger is a certain death (P = 1 exactly): python-final's summed
#      float marginals put some of those dangers just above 1, so it idled, where this agent takes the
#      gamble that the rule allows at threshold 1.
# ==============================================================================

import numpy as np
import torch
from torch import Tensor

from .. import _core
from ..domain.wumpus import WumpusWorld


def _codes(values: Tensor) -> np.ndarray:
    """A contiguous int64 host copy of actions or observations (the Rust core range-checks them)."""
    return values.detach().to("cpu", torch.int64).contiguous().numpy()


class WumpusReferenceAgent:
    """Section 2's policy on the exact enumeration belief (section 5); implements the rollout Agent protocol."""

    def __init__(self, world: WumpusWorld, batch_size: int, risk_threshold: float):
        if not 0.0 <= risk_threshold <= 1.0:
            raise ValueError(f"risk_threshold must lie in [0, 1], got {risk_threshold}.")
        self.world = world
        self.batch_size = batch_size
        self.risk_threshold = risk_threshold
        self._games = _core.WumpusReferenceAgents(batch_size, risk_threshold)

    def reset(self, initial_observation: Tensor | None) -> None:
        if initial_observation is None:
            raise ValueError("Wumpus World emits the start-cell percept o_0.")
        self._games.reset(_codes(initial_observation))

    def update(self, action: Tensor, observation: Tensor) -> None:
        self._games.update(_codes(action), _codes(observation))

    def act(self) -> Tensor:
        return torch.from_numpy(self._games.act()).to(self.world.device)
