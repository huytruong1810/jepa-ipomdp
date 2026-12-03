# ABSOLUTE PATH: src/ipomdp/domain/pomdp.py
# ==============================================================================
# FINITE POMDP SPECIFICATION: THE SINGLE SOURCE OF TRUTH FOR A DOMAIN
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. One Specification, Many Consumers:
#    - A domain is described exactly once, as dense probability/reward tensors.
#      Every component that needs the true model reads these same tensors:
#         * BatchedPOMDPEnv   (src/ipomdp/domain/env.py)    samples from T, O, R, b0.
#         * belief_update     (src/ipomdp/domain/belief.py) computes the exact posterior.
#         * solve_*           (src/ipomdp/domain/solver.py) computes exact optimal values.
#    - Rationale: an earlier iteration hard-coded the Tiger dynamics separately in the
#      simulator, in an analytical "oracle", and in an observation-class table. The copies
#      drifted from the canonical specification (an informative growl after door openings
#      and a free observation at t=0) and, because the oracle shared the simulator's error,
#      no test could detect it. A single specification makes that class of bug impossible.
#
# 2. Tensor Conventions (action-major, float64):
#    - transition[a, s, s']  = T(s' | s, a)
#    - observation[a, s', o] = O(o | s', a)     (observation emitted from the ARRIVAL state)
#    - reward[a, s]          = R(s, a)          (expected immediate reward before transition)
#    - initial_belief[s]     = b0(s)
#    - Action-major layout makes the per-action slices used by the Bayes filter and the
#      value-iteration backup contiguous (T[a], O[a]) and matches the Cassandra .POMDP
#      file format (per-action "T:" and "O:" blocks), easing audits against the reference.
#    - float64 is mandatory: exact solvers and Bayes filters are used as ground truth for
#      learned components, so their numerical error must be negligible relative to any
#      error we want to measure (float32 epsilon ~1e-7 would dominate KL values ~1e-6).
#
# 3. Validation Is Eager and Strict:
#    - Every invariant (shapes, finiteness, non-negativity, row-stochasticity within 1e-9, discount in (0, 1), unique
#      names) is checked at construction and raises ValueError. There is no silent renormalisation: a malformed
#      model is a bug in the domain definition.
#    - Since the Rust migration (2026-12) the numeric checks live in one place, rust/ipomdp-core/src/pomdp.rs:
#      __post_init__ builds the native model (`native`) from the tensors, and that construction is the validation.
#      Every Rust consumer (the batched env, the exact filter, later the solver and the native search models) reads
#      `native`, so it reads exactly the numbers the torch consumers read from the tensors.
#
# 4. I-POMDPs Are FinitePOMDPs Over Interactive States:
#    - A finitely nested I-POMDP_{i,l} whose models of the other agent are the nodes of a finite controller is a
#      POMDP over the interactive states IS_i = S x N_j x A_j (domain/interactive.py folds the controller into the
#      joint tables of domain/multiagent_tiger.py). The same env, filter, solvers and learned agent therefore serve
#      every nesting level; the canonical Tiger is the single-agent case.
# ==============================================================================

from dataclasses import dataclass

import torch
from torch import Tensor

from .. import _core

@dataclass(frozen=True)
class FinitePOMDP:
    """
    Exact specification of a discrete, discounted, infinite-horizon POMDP.

    Attributes:
        transition: T(s' | s, a), float64 tensor of shape (A, S, S).
        observation: O(o | s', a), float64 tensor of shape (A, S, O).
        reward: R(s, a), float64 tensor of shape (A, S).
        initial_belief: b0(s), float64 tensor of shape (S,).
        discount: Discount factor gamma in (0, 1).
        state_names: Human-readable name per state, length S.
        action_names: Human-readable name per action, length A.
        observation_names: Human-readable name per observation, length O.
    """

    transition: Tensor
    observation: Tensor
    reward: Tensor
    initial_belief: Tensor
    discount: float
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    observation_names: tuple[str, ...]

    def __post_init__(self) -> None:
        for label, names in (("state", self.state_names), ("action", self.action_names),
                             ("observation", self.observation_names)):
            if len(names) == 0:
                raise ValueError(f"FinitePOMDP requires at least one {label}.")
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate {label} names: {names}")
        tables = {}
        for field_name in ("transition", "observation", "reward", "initial_belief"):
            tensor = getattr(self, field_name)
            if not isinstance(tensor, Tensor):
                raise ValueError(f"{field_name} must be a torch.Tensor, got {type(tensor).__name__}.")
            if tensor.dtype != torch.float64:
                raise ValueError(f"{field_name} must be float64, got {tensor.dtype}.")
            tables[field_name] = tensor.detach().cpu().contiguous().numpy()
        # The numeric validation (section 3); raises ValueError.
        object.__setattr__(self, "native", _core.FinitePOMDP(
            tables["transition"], tables["observation"], tables["reward"], tables["initial_belief"],
            float(self.discount), len(self.action_names), len(self.state_names), len(self.observation_names)))

    @property
    def num_states(self) -> int:
        """Number of hidden states |S|."""
        return len(self.state_names)

    @property
    def num_actions(self) -> int:
        """Number of actions |A|."""
        return len(self.action_names)

    @property
    def num_observations(self) -> int:
        """Number of observations |O|."""
        return len(self.observation_names)

    @property
    def has_initial_observation(self) -> bool:
        """Always False: canonical POMDP timing emits no observation before the first action (env.py, 2)."""
        return False

    @property
    def absorbing_return_bound(self) -> None:
        """None: a FinitePOMDP has no absorbing game, so model.codec_bound=absorbing raises (training/run.py, 22)."""
        return None

    @property
    def value_bound(self) -> float:
        """
        Bound on |r| and on |V^pi(b)| for every policy and belief: max|R| / (1 - gamma).

        Used to size the two-hot value/reward bins (src/ipomdp/models/distributions.py).
        """
        return float(self.reward.abs().max()) / (1.0 - self.discount)
