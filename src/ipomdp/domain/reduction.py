# ABSOLUTE PATH: src/ipomdp/domain/reduction.py
# ==============================================================================
# EXACT REDUCTIONS OF A FINITE POMDP: MERGING OBSERVATIONS THAT CARRY THE SAME EVIDENCE
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Observation Lumping Is Value-Preserving:
#    - Two observations o1, o2 carry the same evidence about the arrival state when, for every action a, their
#      likelihood columns are proportional: O(o1 | s', a) = c_a O(o2 | s', a) for all s'. Then
#      tau(b, a, o1) = tau(b, a, o2) for every belief, so in the Bellman backup
#         V_{h+1}(b) = max_a [ b . R_a + gamma sum_o P(o | b, a) V_h(tau(b, a, o)) ]
#      the two terms share V_h(tau) and add their probabilities. The model with the group merged into one
#      observation, O(m | s', a) = sum_{o in group} O(o | s', a), has exactly the same optimal values and policies.
#    - Why it matters here: a level-0 opponent of the two-agent tiger game folds the other agent's actions into its
#      tables as fixed noise (domain/interactive.py, section 2). Its creak then depends only on that noise, not on the
#      state, so the six (growl, creak) pairs carry the evidence of two growls. Incremental pruning performs one
#      cross-sum prune per observation, so the merged model is solved far faster with identical results.
#    - The canonical Tiger has no proportional observations (growl left and right have reversed likelihoods), so
#      nothing in the single-agent benchmark changes.
#
# 2. A Controller of the Reduced Model Acts in the Original One:
#    - A policy graph extracted from the reduced model moves on merged observations. expand_observations maps it
#      back: an original observation moves the controller as its group does. The controller is identical as a
#      function of the observation history, so folding it into another agent's problem (interactive.py) is exact.
#
# 3. Tolerance:
#    - Proportionality is tested on the normalised columns with an absolute tolerance of 1e-12: the tables are
#      products of decimal literals, so equal evidence is equal to round-off, and real differences are large.
#
# 4. Implementation:
#    - Since the Rust migration (2026-12-02, phase 4) the grouping and the merged table are computed in
#      rust/ipomdp-core/src/interactive.rs (lump_observations: the same rule, supports equal and normalised columns
#      within 1e-12, groups numbered in order of first appearance). The torch implementation is at tag python-final.
# ==============================================================================

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .. import _core
from .policy_graph import PolicyGraph
from .pomdp import FinitePOMDP


@dataclass(frozen=True)
class ObservationLumping:
    """
    Attributes:
        model: The reduced model, one observation per group.
        group: The group of every original observation, int64 (O,).
    """

    model: FinitePOMDP
    group: Tensor


def lump_observations(model: FinitePOMDP) -> ObservationLumping:
    """
    Merges every group of observations with proportional likelihoods under every action (section 1). A merged
    observation's name joins its members' names with "+".
    """
    group, merged, groups = _core.lump_observations(model.native)
    group = torch.from_numpy(group)
    names = tuple("+".join(model.observation_names[o] for o in range(model.num_observations) if group[o] == g)
                  for g in range(groups))
    observation = torch.from_numpy(merged).reshape(model.num_actions, model.num_states, groups)
    return ObservationLumping(replace(model, observation=observation, observation_names=names), group)


def expand_observations(graph: PolicyGraph, group: Tensor) -> PolicyGraph:
    """The controller of a reduced model as a controller over the original observations (section 2)."""
    return replace(graph, successor_law=graph.successor_law[:, :, group, :].contiguous())
