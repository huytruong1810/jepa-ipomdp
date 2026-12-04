# ABSOLUTE PATH: src/ipomdp/domain/solver.py
# ==============================================================================
# EXACT POMDP VALUE ITERATION (ALPHA VECTORS + INCREMENTAL PRUNING)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Role in the Project:
#    - This is the exact benchmark of the canonical Tiger: the learned agent must reproduce its values and
#      actions there before any larger experiment is run. It also certifies small folded interactive problems
#      (domain/interactive.py), but its linear programs grow with the number of states and observations: the folded
#      levels (tens of states, 6 observations) are out of reach. Those are bracketed by domain/bounds.py (HSVI),
#      whose interval this solver's values must fall inside on the Tiger.
#    - Since the Rust migration (2026-12-02, phase 4) the algorithm runs in rust/ipomdp-core/src/solver.rs and its one
#      linear program in lp.rs; this module keeps the Python API (AlphaVectorSet with torch tensors) and the design
#      notes. The torch/scipy implementation is at tag python-final.
#
# 2. Representation:
#    - The optimal h-step value function is piecewise-linear and convex (Sondik, 1971):
#         V_h(b) = max_{alpha in Gamma_h} alpha . b
#      Each alpha vector is tagged with the first action of the conditional plan it
#      represents, so argmax over Gamma_h is also the optimal first action.
#    - Gamma_1 = {R(., a) : a in A}. There is no Gamma_0 object: V_0 = 0 needs no policy,
#      and starting at Gamma_1 avoids a sentinel "no action" tag.
#
# 3. Backup via Incremental Pruning (Cassandra, Littman & Zhang, 1997):
#      Gamma_{a,o}   = { R(., a)/|O| + gamma * M_{a,o} alpha : alpha in Gamma_h },
#                      M_{a,o}[s, s'] = T(s'|s,a) O(o|s',a)
#      Gamma_a       = prune( ... prune( prune(Gamma_{a,o1} (+) Gamma_{a,o2}) (+) Gamma_{a,o3}) ... )
#      Gamma_{h+1}   = prune( union_a Gamma_a )
#    - (+) is the cross-sum. Pruning after every cross-sum keeps intermediate sets small. The actions are independent
#      until the union, so the Rust solver backs them up on parallel threads (the result does not depend on the
#      thread count).
#
# 4. epsilon-Pruning With a Proven Error (Lark's filter, as in White 1991 / Cassandra 1998):
#    - prune(Gamma, eps) returns W subset of Gamma with  V_Gamma - eps <= V_W <= V_Gamma
#      everywhere on the simplex. Steps:
#         a) remove exact duplicates and pointwise-dominated vectors (error 0);
#         b) seed W with the argmax vector at the simplex vertices and at 256 fixed random beliefs (each is a true
#            maximiser of V_Gamma at that belief, so it belongs to the envelope);
#         c) for each remaining candidate alpha solve the witness LP against W only:
#               max delta  s.t.  (alpha - w) . b >= delta  for all w in W,  b in simplex.
#            If delta <= eps, discard alpha: V_W >= alpha - eps now, and W only grows, so
#            the inequality still holds at the end. Otherwise the LP returns a witness
#            belief b; the best remaining candidate at b is moved into W and alpha is
#            re-examined later.
#      Testing against W (not against "all other survivors") matters: sequential removal
#      against survivors lets errors chain (a vector removed for being within eps of a
#      vector that is itself later removed), which breaks the eps guarantee.
#    - The seed beliefs are python-final's: the simplex vertices, then 256 Dirichlet(1) draws of numpy's
#      default_rng(0) (seed_beliefs, passed to every prune of the Rust core). They never change the guarantee, only
#      which LPs are solved; but an eps-pruned set is not unique, and an extracted set can define a problem downstream:
#      the level-0 controller of the interactive hierarchy is the pruned envelope of an HSVI lower bound
#      (policy_graph.stationary_graph). A keyed stream of the Rust core kept 16 of the 17 vectors kept there under
#      python-final, which changed the level-1 fold from 26 to 24 states; with numpy's draws the Rust prune keeps the
#      same 17 and the folds are python-final's bit for bit (reports/2026-12-02_rust_migration/).
#    - An exact backup therefore uses eps = EXACT_PRUNE_EPSILON (float64 round-off scale).
#      A larger eps trades a PROVEN value error for speed: one backup performs |O|
#      projection prunes, |O| - 1 cross-sum prunes and one union prune per action set, so
#         || B~V - BV ||_inf <= 2 |O| eps     (B = exact Bellman operator).
#
# 5. Certified Infinite-Horizon Error Bound:
#    - With V~_n = B~ V~_{n-1} and e = 2|O| eps, the triangle inequality and gamma-contraction
#      of B give
#         || V* - V~_n ||_inf <= ( gamma * || V~_n - V~_{n-1} ||_inf + e ) / (1 - gamma).
#      The sup-norm distance between two PWLC functions is computed EXACTLY by LPs
#      (max over the simplex of each one minus the other), so the reported bound is a
#      proof, not an estimate. Iteration stops once the bound is below `tolerance`.
#    - Precision of that statement (rust/ipomdp-core/src/lp.rs, section 3): every LP returns a feasible strategy for
#      each player, so weak duality brackets its optimum between two values computed from the original payoffs; a
#      candidate is discarded only when the UPPER end is at most eps, and a sup-norm distance is reported as its UPPER
#      end. The guarantees therefore hold up to the round-off of dot products (about 1e-16 relative), and a solve
#      whose bracket is wider than 1e-9 (1 + max |payoff|) raises. python-final relied on HiGHS's optima being
#      accurate to its feasibility tolerance, 1e-7.
#    - On the canonical Tiger, eps = 1e-6 certifies V* to 0.01 in under a second (2.5 minutes in python-final).
#
# 6. Evaluating a Large Set at Many Beliefs (AlphaVectorSet.value, maximiser, greedy_action):
#    - V(b) = max_k alpha_k . b. The lower bound of a folded interactive problem has tens of thousands of vectors
#      (domain/bounds.py: 49,909 at level 1, 67,241 at level 2), and the interpretability analysis evaluates it at
#      every belief of 512 episodes of 100 steps (interpretability/error_bounds.py). The Rust core makes one pass over
#      the vectors per belief, beliefs on parallel threads, so nothing of size B x K is ever allocated (python-final
#      cut the product into row blocks of 2^26 entries to stay within memory). Beliefs on another device are copied
#      to the host and the results returned on their device.
#    - The beliefs go through the vectors in tiles of 8 (rust/ipomdp-core/src/solver.rs, section 4): every vector is
#      read once per tile, and every dot product keeps the summation order of the one-belief loop, so the values and
#      the first maximisers are unchanged bit for bit.
#    - best_in_sets evaluates several sets in ONE pass over all their vectors: the value and the first maximiser of
#      every set at every belief. The per-action sets of Q* are its main use (interpretability/error_bounds.py,
#      q_values, and the greedy agents of interpretability/analysis.py), with the value set beside them in the span
#      bounds.
# ==============================================================================

import functools
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .. import _core
from .pomdp import FinitePOMDP

# Pruning epsilon for "exact" solves. Tiger values are O(10^2); 1e-9 is ~1e-11 relative,
# above float64 round-off in the backups and far below anything that affects decisions.
# Accumulated over any horizon it contributes at most 2|O| * 1e-9 / (1 - gamma) = 8e-8.
EXACT_PRUNE_EPSILON = 1e-9

# Section 4: the random beliefs that seed W in every prune, python-final's stream.
_NUM_SEED_BELIEFS = 256
_SEED_BELIEF_RNG_SEED = 0


@functools.cache
def seed_beliefs(num_states: int) -> np.ndarray:
    """
    The seed beliefs of every prune over `num_states` states (section 4): the simplex vertices, then 256 Dirichlet(1)
    draws of numpy's default_rng(0), float64 (S + 256, S), read-only. python-final drew the same table in every prune.
    """
    rng = np.random.default_rng(_SEED_BELIEF_RNG_SEED)
    seeds = np.vstack([np.eye(num_states), rng.dirichlet(np.ones(num_states), size=_NUM_SEED_BELIEFS)])
    seeds.setflags(write=False)
    return seeds


def _host(array: Tensor, dtype: torch.dtype) -> np.ndarray:
    """A contiguous host copy (or view) of a tensor as numpy, for the Rust core."""
    return np.ascontiguousarray(array.detach().to("cpu", dtype).numpy())


def _set(pair: tuple[np.ndarray, np.ndarray]) -> "AlphaVectorSet":
    vectors, actions = pair
    return AlphaVectorSet(torch.from_numpy(vectors), torch.from_numpy(actions))


@dataclass(frozen=True)
class AlphaVectorSet:
    """
    Piecewise-linear convex value function V(b) = max_k vectors[k] . b.

    Attributes:
        vectors: float64 tensor of shape (K, S).
        actions: int64 tensor of shape (K,), first action of each vector's conditional plan.
    """

    vectors: Tensor
    actions: Tensor

    def _best(self, belief: Tensor) -> tuple[Tensor, Tensor]:
        """Section 6: (V(b), first maximiser) for beliefs of shape (..., S), returned on the beliefs' device."""
        flat = _host(belief.reshape(-1, belief.shape[-1]), torch.float64)
        values, best = _core.best_vectors(_host(self.vectors, torch.float64), flat)
        shape = belief.shape[:-1]
        return (torch.from_numpy(values).reshape(shape).to(belief.device),
                torch.from_numpy(best).reshape(shape).to(belief.device))

    def value(self, belief: Tensor) -> Tensor:
        """V(b) for beliefs of shape (B, S); returns float64 shape (B,)."""
        return self._best(belief)[0]

    def maximiser(self, belief: Tensor) -> Tensor:
        """
        Index k of a vector with vectors[k] . b = V(b) for beliefs of shape (B, S), the first one on a tie; int64
        shape (B,). greedy_action is its action; the local error bounds read its span
        (interpretability/error_bounds.py, section 5).
        """
        return self._best(belief)[1]

    def greedy_action(self, belief: Tensor) -> Tensor:
        """Optimal first action for beliefs of shape (B, S); returns int64 shape (B,)."""
        return self.actions.to(belief.device)[self.maximiser(belief)]


def best_in_sets(sets: list[AlphaVectorSet], beliefs: Tensor) -> tuple[Tensor, Tensor]:
    """
    Section 6: max_k alpha_k . b and the first maximiser (an index into its own set) of every set at every belief, in
    one pass over all the sets' vectors.

    Args:
        sets: G >= 1 vector sets over the same S states.
        beliefs: (N, S).

    Returns:
        float64 (N, G) values and int64 (N, G) maximisers, on the beliefs' device.
    """
    if not sets:
        raise ValueError("best_in_sets needs at least one vector set.")
    values, best = _core.best_in_sets([_host(s.vectors, torch.float64) for s in sets], _host(beliefs, torch.float64))
    return torch.from_numpy(values).to(beliefs.device), torch.from_numpy(best).to(beliefs.device)


@dataclass(frozen=True)
class InfiniteHorizonSolution:
    """
    Result of value iteration run to a certified tolerance.

    Attributes:
        value_function: Gamma_n, the final alpha-vector set.
        iterations: n, the number of backups performed (horizon of V~_n).
        error_bound: Proven upper bound on || V* - V~_n ||_inf.
    """

    value_function: AlphaVectorSet
    iterations: int
    error_bound: float


def witness(candidate: np.ndarray, envelope: np.ndarray) -> tuple[float, float, np.ndarray]:
    """
    The largest margin by which `candidate` beats every vector of `envelope` at a single belief (section 4).

    Returns:
        (lower, upper, b): b is a belief at which candidate - w >= lower for every w (a verified witness when
        lower > 0), and the true margin max_b min_w (candidate - w) . b lies in [lower, upper].
    """
    return _core.witness(np.ascontiguousarray(candidate, dtype=np.float64),
                         np.ascontiguousarray(envelope, dtype=np.float64))


def prune(vectors: Tensor, actions: Tensor, epsilon: float) -> tuple[Tensor, Tensor]:
    """
    epsilon-prunes an alpha-vector set (Lark's filter; see module header, section 4).

    Args:
        vectors: float64 tensor of shape (K, S).
        actions: int64 tensor of shape (K,).
        epsilon: Maximum allowed loss of value anywhere on the simplex (>= 0).

    Returns:
        (vectors, actions) of the kept subset W, in original order, with
        V_input - epsilon <= V_W <= V_input.
    """
    kept = _core.prune(_host(vectors, torch.float64), _host(actions, torch.int64), epsilon,
                       seed_beliefs(vectors.shape[1]))
    return torch.from_numpy(kept[0]), torch.from_numpy(kept[1])


def action_value_functions(model: FinitePOMDP, value_function: AlphaVectorSet, epsilon: float) -> list[AlphaVectorSet]:
    """
    Per-action backups: Q(b, a) = max over Gamma_a of alpha . b, with
    Q(b, a) = b . R[a] + gamma * sum_o P(o | b, a) V(tau(b, a, o)) for V given by `value_function`.

    Used by backup() (V_{h+1} = max_a Q) and by the interpretability error bounds, which need the
    Lipschitz constants of each Q(., a) (src/ipomdp/interpretability/error_bounds.py).

    Args:
        model: Exact POMDP specification.
        value_function: Alpha vectors of V.
        epsilon: Pruning epsilon; each Q(., a) is within (2|O| - 1) epsilon of the exact backup.

    Returns:
        [Gamma_{a=0}, ..., Gamma_{a=|A|-1}], every vector tagged with its action.
    """
    return [_set(q) for q in _core.action_value_functions(model.native, _host(value_function.vectors, torch.float64),
                                                          _host(value_function.actions, torch.int64), epsilon,
                                                          seed_beliefs(model.num_states))]


def backup(model: FinitePOMDP, value_function: AlphaVectorSet, epsilon: float) -> AlphaVectorSet:
    """
    One dynamic-programming backup Gamma_h -> Gamma_{h+1} by incremental pruning.

    Args:
        model: Exact POMDP specification.
        value_function: Gamma_h.
        epsilon: Pruning epsilon; the result is within 2|O| epsilon of the exact backup.

    Returns:
        Gamma_{h+1} = prune(union_a Gamma_a).
    """
    return _set(_core.backup(model.native, _host(value_function.vectors, torch.float64),
                             _host(value_function.actions, torch.int64), epsilon, seed_beliefs(model.num_states)))


def solve_finite_horizon(model: FinitePOMDP, horizon: int, discount: float | None = None) -> list[AlphaVectorSet]:
    """
    Exact optimal value functions for horizons 1..horizon (pruning at EXACT_PRUNE_EPSILON).

    Args:
        model: Exact POMDP specification.
        horizon: Largest horizon to solve (>= 1).
        discount: The discount of the finite-horizon sum, the model's by default. A finite horizon may be
            undiscounted (1.0): the examples of Gmytrasiewicz & Doshi (2005) are.

    Returns:
        [Gamma_1, ..., Gamma_horizon]. With t steps remaining, act greedily w.r.t. Gamma_t.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")
    return [_set(g) for g in _core.solve_finite_horizon(model.native, horizon,
                                                        model.discount if discount is None else discount,
                                                        seed_beliefs(model.num_states))]


def sup_norm_distance(first: AlphaVectorSet, second: AlphaVectorSet) -> float:
    """Exact || V_first - V_second ||_inf over the belief simplex (the LPs' upper bounds, section 5)."""
    return _core.sup_norm_distance(_host(first.vectors, torch.float64), _host(second.vectors, torch.float64))


def solve_infinite_horizon(
    model: FinitePOMDP,
    tolerance: float,
    prune_epsilon: float,
    max_iterations: int = 10_000,
) -> InfiniteHorizonSolution:
    """
    Value iteration until the certified bound || V* - V~_n ||_inf <= tolerance.

    Args:
        model: Exact POMDP specification.
        tolerance: Required bound on the sup-norm error to V*.
        prune_epsilon: Pruning epsilon. Its contribution 2|O| eps / (1 - gamma) to the bound
            must be below `tolerance`, otherwise the tolerance is unreachable.
        max_iterations: Hard cap; exceeding it raises instead of returning an uncertified result.

    Returns:
        InfiniteHorizonSolution with the final Gamma_n and its proven error bound.
    """
    vectors, actions, iterations, bound = _core.solve_infinite_horizon(model.native, tolerance, prune_epsilon,
                                                                       max_iterations, seed_beliefs(model.num_states))
    return InfiniteHorizonSolution(AlphaVectorSet(torch.from_numpy(vectors), torch.from_numpy(actions)), iterations,
                                   bound)
