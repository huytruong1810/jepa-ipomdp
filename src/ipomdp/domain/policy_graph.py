# ABSOLUTE PATH: src/ipomdp/domain/policy_graph.py
# ==============================================================================
# POLICY GRAPHS: FINITE-STATE CONTROLLERS EXTRACTED FROM EXACT SOLUTIONS
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why Controllers:
#    - A finitely nested I-POMDP of agent i at level l models agent j by j's level-(l-1) solution. The fold of
#      domain/interactive.py needs that solution in a form that a POMDP over i's interactive states can carry: a
#      finite set of controller nodes, an action law per node and a successor law driven by j's own observations.
#      A policy graph is exactly that. With a finite node set, I-POMDP_{i,l} becomes a POMDP over
#      S x N_j x A_j, so the exact Bayes filter, the solver and the simulator of this package apply unchanged
#      (Panella & Gmytrasiewicz 2017 use the same reduction for finite-state models of other agents).
#
# 2. The Successor Law Has Four Indices:
#    - eta[n, a, o, n'] = P(next node n' | node n, action taken a, observation o). With a deterministic action law
#      the action index is redundant, but Doshi & Gmytrasiewicz (2009) let a modelled agent break ties uniformly
#      over its optimal actions; the node it moves to then depends on the action it actually took. Entries for
#      actions a node never takes are self-loops: they carry no probability and keep every row stochastic.
#
# 3. Two Extractions:
#    - plan_graph (finite horizon, exact): every alpha vector of Gamma_k is a k-step conditional plan, and Bellman
#      optimality fixes its continuation: at an interior witness belief b of alpha's region, each observation's
#      continuation is a maximiser of Gamma_{k-1} at tau(b, a, o). The continuation is chosen among the maximisers
#      so that R(a) + gamma sum_o M_{a,o} alpha_succ(o) reproduces alpha exactly (1e-9); if no combination does,
#      extraction raises. Nodes are (k, index) for k = H..1 plus one sink after the last step: the modelled agent's
#      horizon equals the modelling agent's (Gmytrasiewicz & Doshi 2005, Section 7.1), so the sink is never acted
#      from within the horizon.
#    - stationary_graph (infinite horizon, certified): one node per vector of the envelope of a value function
#      (re-pruned at a declared epsilon; at the exact epsilon epsilon-pruning cannot leave an asymmetric mirror
#      pair); successors are
#      the maximisers at tau(witness, a, o), ties split uniformly. This is exact only for finitely transient
#      policies, so it is never trusted on its own: evaluate() gives the controller's exact value, and an upper
#      bound of V* (domain/bounds.py) certifies its distance to the optimum at b0.
#
# 4. Witnesses and the Envelope:
#    - prune() keeps no witness beliefs (the seeded members come from sample beliefs, not LPs), so witnesses are
#      recomputed here against the final set with solver.witness.
#    - A pruned set can still hold a vector that owns no region of the final envelope: Lark's filter adds members to
#      W as it finds them and never re-examines an early member once later members cover its region. Such a vector
#      changes no value, so envelope() drops every vector whose witness margin against all the others is not
#      positive. Both extractions take envelopes; plan_graph raises on a vector without a region, so a caller that
#      forgot envelope() fails loudly instead of building a node no belief ever starts in.
#    - envelope() needs pairwise different vectors and raises otherwise. Two equal vectors have margin 0 against each
#      other, so the rule above would drop BOTH and the value would fall wherever they are maximal: on
#      {(1,0), (1,0), (0,1)} only (0,1) would remain and the value at (1,0) would fall from 1 to 0. solver.prune removes
#      exact duplicates first, so a pruned set, which is what every caller passes, always qualifies.
#
# 5. Initial Nodes From a Prior Over Beliefs:
#    - The modelling agent's uncertainty about the other's beliefs becomes a law over the other's first node:
#      node_law_on_beliefs for a finite set of beliefs (ties split uniformly), node_law_on_segment for a uniform
#      density on a segment of beliefs (the "no information about j's belief" prior of Gmytrasiewicz & Doshi 2005,
#      Fig. 5 (ii)), computed exactly from the upper envelope along the segment.
#
# 6. Implementation:
#    - Since the Rust migration (2026-12-02, phase 4) every algorithm of this module runs in
#      rust/ipomdp-core/src/policy_graph.rs: validation, evaluate (one dense LU solve over (n, s)), envelope,
#      witnesses, both extractions and the node laws. This module keeps the Python API (torch tensors, node names)
#      and the design notes above; the torch implementation is at tag python-final. The rules are unchanged: the same
#      tolerances (stochastic rows to 1e-9, maximisers within 1e-9 max(1, |best|), reconstruction to 1e-9 relative),
#      the same tie order (itertools.product order, the last observation fastest) and the same 4096-combination cap.
#    - A witness is now a certified LP solution (lp.rs, section 3): envelope() keeps a vector only when the LP found a
#      belief at which it strictly wins (the certificate's lower end is positive).
#    - A PolicyGraph builds its native twin (`native`) when it is constructed, and that construction is the validation,
#      as for FinitePOMDP; evaluate and the fold (interactive.py) read `native`, so they read exactly the tensors.
#    - plan_graph takes the discount of the finite-horizon sum like solve_finite_horizon (the examples of
#      Gmytrasiewicz & Doshi 2005 are undiscounted), instead of a model whose discount was overwritten.
# ==============================================================================

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from .. import _core
from .pomdp import FinitePOMDP
from .solver import AlphaVectorSet, seed_beliefs


def _host(array: Tensor, dtype: torch.dtype) -> np.ndarray:
    """A contiguous host copy (or view) of a tensor as numpy, for the Rust core."""
    return np.ascontiguousarray(array.detach().to("cpu", dtype).numpy())


@dataclass(frozen=True)
class PolicyGraph:
    """
    A finite-state controller (section 2), validated by its native twin (section 6).

    Attributes:
        action_law: psi[n, a], float64 (N, A).
        successor_law: eta[n, a, o, n'], float64 (N, A, O, N).
        initial_law: P(first node), float64 (N,).
        node_names: One name per node.
    """

    action_law: Tensor
    successor_law: Tensor
    initial_law: Tensor
    node_names: tuple[str, ...]

    def __post_init__(self) -> None:
        n = self.action_law.shape[0]
        if tuple(self.initial_law.shape) != (n,) or len(self.node_names) != n:
            raise ValueError("initial_law and node_names must have one entry per node.")
        for name in ("action_law", "successor_law", "initial_law"):
            if getattr(self, name).dtype != torch.float64:
                raise ValueError(f"{name} must be float64, got {getattr(self, name).dtype}.")
        # Shapes, non-negativity and rows summing to 1 (to 1e-9) are checked by the native construction.
        object.__setattr__(self, "native", _core.PolicyGraph(_host(self.action_law, torch.float64),
                                                              _host(self.successor_law, torch.float64),
                                                              _host(self.initial_law, torch.float64)))

    @property
    def num_nodes(self) -> int:
        return self.action_law.shape[0]

    @property
    def num_actions(self) -> int:
        return self.action_law.shape[1]

    @property
    def num_observations(self) -> int:
        return self.successor_law.shape[2]

    def with_initial_law(self, law: Tensor) -> "PolicyGraph":
        return replace(self, initial_law=law)


def _graph(laws: dict, names: tuple[str, ...]) -> PolicyGraph:
    return PolicyGraph(torch.from_numpy(laws["action_law"]), torch.from_numpy(laws["successor_law"]),
                       torch.from_numpy(laws["initial_law"]), names)


def constant_policy(action_probs: Tensor, num_observations: int, name: str) -> PolicyGraph:
    """A one-node controller acting by a fixed float64 action law: a test fixture or a subintentional model."""
    if action_probs.dtype != torch.float64:
        raise ValueError(f"the action law must be float64 (a float32 0.8 is 0.800000011920929), got {action_probs.dtype}.")
    probs = action_probs.reshape(1, -1)
    return PolicyGraph(probs, torch.ones(1, probs.shape[1], num_observations, 1, dtype=torch.float64),
                       torch.ones(1, dtype=torch.float64), (name,))


def envelope(value_function: AlphaVectorSet) -> AlphaVectorSet:
    """
    The vectors that own a region of max_k alpha_k . b, in their original order (section 4). Raises on two equal
    vectors: pass a pruned set (solver.prune removes exact duplicates).
    """
    vectors, actions = _core.envelope(_host(value_function.vectors, torch.float64),
                                      _host(value_function.actions, torch.int64))
    return AlphaVectorSet(torch.from_numpy(vectors), torch.from_numpy(actions))


def plan_graph(model: FinitePOMDP, value_functions: list[AlphaVectorSet], discount: float | None = None) -> PolicyGraph:
    """
    The exact plan tree behind [Gamma_1, ..., Gamma_H] as a controller (section 3), with an initial law on the
    top-level plans that is uniform until a prior over beliefs replaces it (section 5). Every set must be an
    envelope (section 4): pass [envelope(g) for g in solve_finite_horizon(model, H, discount)].

    Args:
        model: The modelled agent's POMDP.
        value_functions: [Gamma_1, ..., Gamma_H], each an envelope.
        discount: The discount the sets were solved with (solver.solve_finite_horizon), the model's by default.

    Returns:
        Nodes (k, index) for k = H, ..., 1, then a sink; node names "h<k>.<index>" and "sink".
    """
    sets = [(_host(g.vectors, torch.float64), _host(g.actions, torch.int64)) for g in value_functions]
    laws = _core.plan_graph(model.native, sets, model.discount if discount is None else discount)
    return _graph(laws, tuple(laws["names"]))


def stationary_graph(model: FinitePOMDP, value_function: AlphaVectorSet, prune_epsilon: float) -> PolicyGraph:
    """
    A controller with one node per vector of the epsilon-pruned envelope of a value function (section 3). Not exact by
    itself: certify it with an upper bound of V* (domain/bounds.py). Initial law: the maximisers at the model's
    initial belief.

    prune_epsilon trades nodes for value: the pruned envelope is within prune_epsilon of the input everywhere
    (solver.py, section 4). A converged exact value function is extracted at EXACT_PRUNE_EPSILON; a point-based lower
    bound (thousands of nearly tangent vectors, each a node) is extracted at a fraction of its bracket width, which
    keeps the controller small enough to fold into the other agent's problem. Either way the controller's value is
    computed exactly by evaluate() and certified against the upper bound, so the choice never affects a correctness
    claim, only the controller's size and how close to optimal it is.
    """
    laws = _core.stationary_graph(model.native, _host(value_function.vectors, torch.float64),
                                  _host(value_function.actions, torch.int64), prune_epsilon,
                                  seed_beliefs(model.num_states))
    return _graph(laws, tuple(f"n{k}" for k in range(laws["action_law"].shape[0])))


def evaluate(model: FinitePOMDP, graph: PolicyGraph) -> Tensor:
    """
    Exact value of a controller acting in `model`: V[n, s] = sum_a psi[n,a] (R[a,s] + gamma sum_{s',o} T O
    sum_{n'} eta V[n', s']), one linear solve over (n, s). Returns V of shape (N, S). Raises when the controller's
    action and observation sets are not the model's.
    """
    return torch.from_numpy(_core.evaluate(model.native, graph.native))


def node_law_on_beliefs(vectors: Tensor, beliefs: Tensor, weights: Tensor, offset: int, size: int) -> Tensor:
    """P(first node) for a finite prior over beliefs: each belief starts at its maximiser, ties split (section 5)."""
    return torch.from_numpy(_core.node_law_on_beliefs(_host(vectors, torch.float64), _host(beliefs, torch.float64),
                                                      _host(weights, torch.float64), offset, size))


def node_law_on_segment(vectors: Tensor, start: Tensor, end: Tensor, offset: int, size: int) -> Tensor:
    """
    P(first node) for a uniform density on the belief segment b(p) = (1 - p) start + p end, p in [0, 1]: the length
    of the interval on which each vector is the maximiser (section 5). Exact up to float64 rounding.
    """
    return torch.from_numpy(_core.node_law_on_segment(_host(vectors, torch.float64), _host(start, torch.float64),
                                                      _host(end, torch.float64), offset, size))


def segment_breakpoints(vectors: Tensor, start: Tensor, end: Tensor) -> list[tuple[float, int]]:
    """
    The upper envelope of max_k vectors[k] . b(p) along b(p) = (1 - p) start + p end: a list of (right end of the
    interval, maximiser) in increasing p, merging neighbouring intervals with the same maximiser.
    """
    return [(float(p), int(k)) for p, k in _core.segment_breakpoints(_host(vectors, torch.float64),
                                                                      _host(start, torch.float64),
                                                                      _host(end, torch.float64))]
