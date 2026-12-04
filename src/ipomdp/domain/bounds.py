# ABSOLUTE PATH: src/ipomdp/domain/bounds.py
# ==============================================================================
# CERTIFIED BRACKETS OF V*: HEURISTIC SEARCH VALUE ITERATION (HSVI2) WITH AN EXECUTABLE LOWER BOUND
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why a Bracket:
#    - Exact incremental pruning (solver.py) certifies V* of the canonical Tiger, but its linear programs grow with
#      the number of states and observations; the interactive problems (domain/interactive.py: tens of states, six
#      observations) are out of its reach at gamma = 0.95. HSVI (Smith & Simmons 2004, 2005) keeps a lower bound L
#      and an upper bound U of V* and tightens both along beliefs reachable from b0, until U(b0) - L(b0) <= epsilon.
#      Both bounds are proofs, so the benchmark is the certified interval [L(b0), U(b0)], never an estimate.
#    - Since the Rust migration (2026-12-02, phase 4) the search runs in rust/ipomdp-core/src/hsvi.rs and the
#      relaxation in relaxation.rs; this module keeps the Python API, the trial loop with its checkpoints and progress
#      reports (section 7), and the design notes. The numpy implementation is at tag python-final. The Rust search
#      performs the same operations in the same order, but its dot products sum in another order than numpy's BLAS
#      products, so a near-tied argmax can pick another, equally valid vector and the trajectories then differ:
#      both certify their brackets, and the migration report (reports/2026-12-02_rust_migration/) compares them.
#
# 2. The Lower Bound Is a Controller:
#    - Every lower-bound vector is the exact value of a policy that the bracket can execute: the blind vectors
#      alpha_a = (I - gamma T_a)^{-1} R_a are the values of "always do a", and a point backup at b builds
#      alpha = R_a + gamma sum_o M_{a,o} beta_o from existing vectors beta_o, recording the index of beta_o as the
#      successor after observation o. By induction each vector is a lower bound of the value of its pointer plan,
#      so the pointers form a finite-state controller (policy_graph.PolicyGraph) whose exact value (evaluate())
#      dominates the lower bound at every node. That controller is the "optimal agent" of the interactive
#      benchmark: its played return estimates a value inside the certified bracket.
#    - Vectors are never pruned: a pruned vector could be the successor of a kept one. The sets stay small (one vector
#      per backup), and pointwise-dominated vectors cost only time.
#
# 3. The Upper Bound Is a Sawtooth:
#    - Corner values c(s) start at the fast informed bound (Hauskrecht 2000): the fixed point of
#      c_a(s) = R_a(s) + gamma sum_o max_a' sum_s' T(s'|s,a) O(o|s',a) c_a'(s'), a valid upper bound. A point
#      update stores (b, u = max_a Q_U(b, a)). The sawtooth interpolation
#         U(b) = min( c . b, min_k [ c . b + (u_k - c . b_k) min_{s in supp b_k} b(s) / b_k(s) ] )
#      is an upper bound of V* whenever every stored value is (Hauskrecht 2000, section 4.2), and every update keeps
#      it so (a Bellman backup of an upper bound is an upper bound).
#
# 4. Exploration (Smith & Simmons 2005, HSVI2):
#    - A trial descends from b0 while the gap exceeds epsilon * gamma^(-t): action by the upper bound's Q, observation
#      by the largest probability-weighted excess gap; on the way back both bounds are updated at every visited
#      belief. Each trial improves the bounds at b0 or at a belief whose excess gap is positive, which bounds the
#      number of trials (Smith & Simmons 2004, Theorem 1). A cap on trials raises instead of returning an
#      uncertified result.
#
# 5. An Upper Bound by Information Relaxation over a Finite Belief Graph (revealed_upper_bound):
#    - Why: on folded interactive problems the sawtooth stalls. On the level-1 two-agent tiger fold (26 states),
#      U(b0) is still 44.8 after about 1,000 trials, while L(b0) = 16.54. Two causes: the fold's beliefs spread over
#      the other agent's nodes, so a stored point rarely fits inside a new belief's support; and the corners keep their
#      fast-informed values (about 77) because no reachable belief comes near a corner. LP (convex-hull)
#      interpolation over the same points moved U(b0) only from 55.3 to 53.4 in one sweep of backups.
#    - The relaxation: on every transition c -> c' the agent receives an extra symbol y = reveal(a, history). Any
#      policy of the original problem is a policy of the relaxed one (it can ignore y), so V*_relaxed >= V* at every
#      belief. With a well-chosen y, the beliefs reachable from b0 in the relaxed problem form a finite set, because
#      every reset lands on one of finitely many beliefs. Value iteration on that finite graph then gives
#      V*_relaxed(b0), with no interpolation (domain/interactive.py, section 5, chooses y for the tiger game).
#    - Standard form: y may read the departure state and earlier states, while FinitePOMDP emits observations from
#      the arrival state. So the state is augmented with the last `memory` states (a history). This leaves the
#      problem unchanged, because the past never enters T, O or R, and makes y a function of the arrival history.
#    - Certification:
#      * Beliefs are merged when they agree after rounding to `rounding`. Let delta be the largest L1 distance of a
#        merge and span = (max R - min R) / (1 - gamma). Merging costs at most (span / 2) delta / (1 - gamma), by the
#        span-Holder lemma (every alpha vector's components lie in [min R, max R] / (1 - gamma)), and that slack is
#        added.
#      * Value iteration starts at max R / (1 - gamma), which is >= its own Bellman image, so every iterate lies above
#        the merged graph's fixed point.
#      * The result is a proof whatever the enumeration's size; a cap on beliefs raises instead of truncating.
#    - Each enumerated belief's marginal over the original states, with its relaxed value, is an upper-bound point of
#      the original problem: the past components of the history never enter the original problem's future. The
#      values at the roots (b0 and any extra beliefs) are returned for that use.
#    - Implementation: the enumeration and the value iteration run in rust/ipomdp-core/src/relaxation.rs (beliefs
#      stored sparse, a verified 128-bit digest per rounded belief, the numpy code's insertion order, so the numbering
#      and every merge do not depend on the thread count). The reveal rule stays a Python callable of the experiment:
#      revealed_upper_bound evaluates it once per (action, history) and passes the labels to the core.
#
# 6. Seeding HSVI with the Relaxation (hsvi_budget):
#    - The relaxed values at the corners and at the enumerated beliefs are valid upper-bound points of the original
#      problem, so they replace the fast-informed corners and seed the sawtooth. HSVI's own backups on the original
#      problem then tighten the bound below the relaxation (the relaxation ignores the cost of the noise it removes).
#    - Corners are backed up after every trial (hsvi.rs, back_up_corners). hsvi() runs the same search without seeds
#      and without corner backups: the controllers that define the interactive problems (interactive.py, section 2)
#      are extracted from it.
#
# 7. Checkpoints of a Budgeted Search (hsvi_vector_bracket):
#    - Why: a trial's cost grows with the stored vectors and points, so the 1,000 trials behind the level-1 benchmark
#      take most of a day. Without a checkpoint an interruption loses all of them, and the run says nothing until
#      its last line.
#    - What is stored: the whole mutable state of the search (the lower-bound vectors with their actions and
#      successors; the sawtooth points with their inverses, values and excesses; the corners), the number of
#      finished trials, the epsilon that set the depth and gap thresholds, a digest of the model's tables, and the
#      implementation that wrote it. A checkpoint of the numpy implementation (python-final) is refused: continuing it
#      with the Rust arithmetic would be neither implementation's uninterrupted run.
#    - A resumed run is the uninterrupted run: trials draw no random numbers, every array is restored bit for bit and
#      the Rust kernels reduce in a fixed order whatever the thread count, so both give identical vectors (tested). A
#      run that had reached its width is not given another trial.
#    - A checkpoint of another model or another epsilon raises, and so does a budget below the stored trials: none
#      of them is the search the caller asked for.
#    - The file is replaced atomically (written beside itself, then renamed), so an interruption during a write
#      leaves the previous checkpoint.
# ==============================================================================

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import _core
from .policy_graph import PolicyGraph
from .pomdp import FinitePOMDP


# The dense form of a bracket's pointer controller is refused above this size (section 2). Its successor law has
# K * A * O * K float64 entries: 359 GB for the 49,909 vectors of the level-1 tiger fold, and about 2 GB for a level-0
# bracket of width 0.05, which every Interactive Tiger process used to allocate while it built its problem.
DENSE_CONTROLLER_BYTES = 4 * 2 ** 30

# Written into every checkpoint and required when one is read (section 7).
CHECKPOINT_IMPLEMENTATION = "rust/ipomdp-core/src/hsvi.rs"


def _host(array: torch.Tensor, dtype: torch.dtype) -> np.ndarray:
    """A contiguous host copy (or view) of a tensor as numpy, for the Rust core."""
    return np.ascontiguousarray(array.detach().to("cpu", dtype).numpy())


@dataclass(frozen=True)
class Bracket:
    """
    A certified interval of V*(b0) and the lower bound behind its lower end (section 2).

    Attributes:
        lower: L(b0), the lower bound (a value the pointer controller provably attains or exceeds).
        upper: U(b0), the upper bound of V*(b0).
        lower_vectors: float64 (K, S), the lower-bound vectors (node k's lower bound).
        actions: int64 (K,), the action of node k of the pointer controller.
        successors: int64 (K, O), the node that node k moves to after each observation.
        initial_node: The best vector at b0, where the pointer controller starts.
        num_actions: |A|.
        trials: Exploration trials used.
    """

    lower: float
    upper: float
    lower_vectors: torch.Tensor
    actions: torch.Tensor
    successors: torch.Tensor
    initial_node: int
    num_actions: int
    trials: int

    @property
    def controller(self) -> PolicyGraph:
        """
        The pointer controller as a dense PolicyGraph, the form that policy_graph.evaluate and the fold take. It is
        built on request, because most callers need only the vectors and their actions, and it is refused above
        DENSE_CONTROLLER_BYTES instead of exhausting the machine.
        """
        k, z = self.successors.shape
        size = 8 * k * self.num_actions * z * k
        if size > DENSE_CONTROLLER_BYTES:
            raise ValueError(f"the dense pointer controller of {k} vectors needs {size / 2 ** 30:.1f} GB; use "
                             f"lower_vectors, actions and successors instead.")
        nodes = torch.arange(k)
        action_law = torch.zeros(k, self.num_actions, dtype=torch.float64)
        action_law[nodes, self.actions] = 1.0
        successor = torch.zeros(k, self.num_actions, z, k, dtype=torch.float64)
        successor[:, :, :, :] = torch.eye(k, dtype=torch.float64)[:, None, None, :]   # untaken actions: self-loops
        successor[nodes, self.actions] = 0.0
        successor[nodes[:, None], self.actions[:, None], torch.arange(z)[None, :], self.successors] = 1.0
        initial = torch.zeros(k, dtype=torch.float64)
        initial[self.initial_node] = 1.0
        return PolicyGraph(action_law, successor, initial, tuple(f"l{i}" for i in range(k)))


def fast_informed_bound(model: FinitePOMDP) -> torch.Tensor:
    """The fast informed bound's corner values c(s) (section 3), float64 (S,): where every fresh search's U starts."""
    return torch.from_numpy(_core.fast_informed_bound(model.native))


def _search(model: FinitePOMDP, epsilon: float, corners: torch.Tensor | None = None,
            points: tuple[torch.Tensor, torch.Tensor] | None = None) -> "_core.Hsvi":
    """A fresh search toward width epsilon (which sets its depth limit), optionally seeded (section 6)."""
    return _core.Hsvi(model.native, epsilon, None if corners is None else _host(corners, torch.float64),
                      None if points is None else _host(points[0], torch.float64),
                      None if points is None else _host(points[1], torch.float64))


def _bracket(search: "_core.Hsvi", model: FinitePOMDP, trials: int) -> Bracket:
    """The bracket at b0 with the lower bound's vectors, actions and successor pointers (section 2)."""
    lower, upper = search.bounds()
    state = search.state()
    return Bracket(float(lower), float(upper), torch.from_numpy(state["vectors"]), torch.from_numpy(state["actions"]),
                   torch.from_numpy(state["successors"]), int(search.initial_node()), model.num_actions, trials)


def _width(search: "_core.Hsvi") -> float:
    lower, upper = search.bounds()
    return upper - lower


def hsvi(model: FinitePOMDP, epsilon: float, max_trials: int = 100_000) -> Bracket:
    """
    Certified bracket of V*(b0) with U(b0) - L(b0) <= epsilon (sections 1-4).

    Args:
        model: Exact POMDP specification.
        epsilon: Required width of the bracket at b0.
        max_trials: Exceeding it raises (an uncertified result is never returned).
    """
    search = _search(model, epsilon)
    for trial in range(1, max_trials + 1):
        search.trial(epsilon)
        if _width(search) <= epsilon:
            break
    else:
        raise RuntimeError(f"HSVI did not reach a bracket of {epsilon} within {max_trials} trials.")
    return _bracket(search, model, trial)


def hsvi_budget(model: FinitePOMDP, epsilon: float, trials: int, corners: torch.Tensor | None = None,
                points: tuple[torch.Tensor, torch.Tensor] | None = None, back_up_corners: bool = True) -> Bracket:
    """
    The certified bracket after at most `trials` HSVI trials toward width `epsilon` (sections 4 and 6). Unlike
    hsvi(), the width is whatever the budget reached: both ends are proofs either way, and the caller reports the
    width. It stops early once the width is at most epsilon.

    Args:
        model: Exact POMDP specification.
        epsilon: Target width; it also sets the trials' depth and gap thresholds, as in hsvi().
        trials: The trial budget.
        corners: Optional float64 (S,) upper bounds of V* at the corners (e.g. RelaxedBound.root_values).
        points: Optional (beliefs (K, S), values (K,)) upper bounds of V* (e.g. RelaxedBound.beliefs, .values).
        back_up_corners: Back up the corners after every trial (section 6). The cost of a sweep grows with the stored
            points (on the level-1 fold, 1,000 trials did not finish in 11 hours with it in the numpy implementation).
            Without it and without seeds, the trials are hsvi()'s, so a run that needs only the lower end turns it off.
    """
    search, trial = _run_budget(model, epsilon, trials, corners, points, back_up_corners)
    return _bracket(search, model, trial)


def _model_digest(model: FinitePOMDP) -> str:
    """SHA-256 of the model's tables and discount, which ties a checkpoint to the problem it searched (section 7)."""
    digest = hashlib.sha256()
    for table in (model.transition, model.observation, model.reward, model.initial_belief):
        digest.update(str(tuple(table.shape)).encode())
        digest.update(np.ascontiguousarray(table.numpy()).tobytes())
    digest.update(repr(float(model.discount)).encode())
    return digest.hexdigest()


_STATE_KEYS = ("vectors", "actions", "successors", "points", "inverse", "excess", "values", "corner")


def _save_search(search: "_core.Hsvi", path: Path, digest: str, epsilon: float, trial: int) -> None:
    """Write the search's whole mutable state after `trial` trials (section 7), replacing the file atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, digest=np.array(digest), epsilon=np.float64(epsilon), trial=np.int64(trial),
                 implementation=np.array(CHECKPOINT_IMPLEMENTATION), **search.state())
    temporary.replace(path)


def _restore_search(search: "_core.Hsvi", path: Path, digest: str, epsilon: float) -> int:
    """
    Load a checkpoint into a freshly built search of the same model and return its finished trials (section 7). Every
    array goes back bit for bit, so every later operation reads the values the uninterrupted search would read.
    """
    with np.load(path) as stored:
        if "implementation" not in stored or str(stored["implementation"]) != CHECKPOINT_IMPLEMENTATION:
            raise ValueError(f"{path} was written by another implementation of the search (the numpy one of tag "
                             f"python-final?); continuing it here would be neither run (section 7).")
        if str(stored["digest"]) != digest or float(stored["epsilon"]) != epsilon:
            raise ValueError(f"{path} is the checkpoint of another model or another epsilon (section 7).")
        search.restore(*(np.ascontiguousarray(stored[key]) for key in _STATE_KEYS))
        return int(stored["trial"])


def _run_budget(model: FinitePOMDP, epsilon: float, trials: int, corners, points, back_up_corners: bool,
                checkpoint: Path | None = None, every: int = 10,
                report: Callable[[int, float, float, int], None] | None = None):
    search = _search(model, epsilon, corners, points)
    digest = None if checkpoint is None else _model_digest(model)
    trial = 0
    if checkpoint is not None and checkpoint.exists():
        trial = _restore_search(search, checkpoint, digest, epsilon)
        if trial > trials:
            raise ValueError(f"{checkpoint} holds {trial} trials, more than the budget of {trials} (section 7).")
        if _width(search) <= epsilon:
            # The stored search had stopped at this trial. Another trial would go beyond the uninterrupted run.
            return search, trial
    for trial in range(trial + 1, trials + 1):
        search.trial(epsilon)
        if back_up_corners:
            search.back_up_corners()
        lower, upper = search.bounds()
        reached = upper - lower <= epsilon
        if reached or trial == trials or trial % every == 0:
            if checkpoint is not None:
                _save_search(search, checkpoint, digest, epsilon, trial)
            if report is not None:
                report(trial, float(lower), float(upper), int(search.num_vectors()))
        if reached:
            break
    return search, trial


def hsvi_vector_bracket(model: FinitePOMDP, epsilon: float, trials: int, checkpoint: Path | None = None,
                        every: int = 10,
                        report: Callable[[int, float, float, int], None] | None = None) -> Bracket:
    """
    hsvi_budget without seeds and without corner backups (its trials are hsvi()'s), for the long searches that give a
    benchmark its lower-bound vectors: it can checkpoint and continue, and it reports progress. A reference agent
    needs only the vectors and their actions (the best vector's action at the exact belief is worth at least L). The
    dense controller of such a search cannot be built: with the K = 49,909 vectors that 1,000 trials left on the
    level-1 fold (A = 3, O = 6) it needs 8 * 3 * 6 * K^2 bytes = 359 GB, which killed a run after all its trials had
    finished, when every bracket still carried its controller in dense form (Bracket.controller refuses it now).

    Args:
        model: Exact POMDP specification.
        epsilon: Target width; it also sets the trials' depth and gap thresholds, as in hsvi().
        trials: The trial budget.
        checkpoint: Optional file (section 7). If it exists the search continues from it, and the result equals the
            uninterrupted run's. It is rewritten every `every` trials and after the last one.
        every: Trials between checkpoints and between progress reports.
        report: Optional callback (trial, L(b0), U(b0), number of lower-bound vectors), called at the same trials.
    """
    search, trial = _run_budget(model, epsilon, trials, None, None, False, checkpoint, every, report)
    return _bracket(search, model, trial)


@dataclass(frozen=True)
class RelaxedBound:
    """
    A certified upper bound of V* from an information relaxation over a finite belief graph (section 5).

    Attributes:
        upper: The bound at b0 (merge slack included).
        root_values: The bound at every root, b0 first, then the extra roots in the order given (slack included).
        beliefs: float64 (K, S), every enumerated belief's marginal over the original states.
        values: float64 (K,), an upper bound of V* at each of those marginals (slack included).
        merge_slack: The slack added for merged beliefs (section 5).
    """

    upper: float
    root_values: torch.Tensor
    beliefs: torch.Tensor
    values: torch.Tensor
    merge_slack: float


def revealed_upper_bound(model: FinitePOMDP, reveal: Callable[[int, tuple[int, ...]], int], memory: int,
                         extra_roots: torch.Tensor | None = None, rounding: float = 1e-10,
                         max_beliefs: int = 1_000_000) -> RelaxedBound:
    """
    V*_relaxed at b0 (and at extra roots) when the agent also observes reveal(a, history) on every transition
    (section 5). An upper bound of V* of `model`.

    Args:
        model: Exact POMDP specification.
        reveal: The extra symbol emitted when action a arrives at history[-1]; history holds the last memory + 1
            states, oldest first (at the first step the past is padded with the initial state itself).
        memory: How many past states reveal may read (>= 1).
        extra_roots: Optional float64 (k, S) beliefs whose bounds are wanted as well (e.g. the corners).
        rounding: Merge tolerance of the enumeration (section 5).
        max_beliefs: Exceeding it raises: the bound is never computed on a truncated graph.
    """
    if memory < 1:
        raise ValueError(f"memory must be >= 1, got {memory}.")
    starts = model.initial_belief.reshape(1, -1)
    if extra_roots is not None:
        starts = torch.cat([starts, extra_roots.reshape(-1, model.num_states)])
    starts = _host(starts, torch.float64)
    histories = _core.relaxation_histories(model.native, starts, memory)              # (X, memory + 1)
    keys = [tuple(row) for row in histories.tolist()]
    labels = np.array([[reveal(a, h) for h in keys] for a in range(model.num_actions)], dtype=np.int64)   # (A, X)
    bound = _core.revealed_upper_bound(model.native, histories, labels, starts, rounding, max_beliefs)
    return RelaxedBound(float(bound["upper"]), torch.from_numpy(bound["root_values"]),
                        torch.from_numpy(bound["beliefs"]), torch.from_numpy(bound["values"]),
                        float(bound["merge_slack"]))
