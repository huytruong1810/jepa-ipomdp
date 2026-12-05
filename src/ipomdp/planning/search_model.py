# ABSOLUTE PATH: src/ipomdp/planning/search_model.py
# ==============================================================================
# SEARCH MODELS: WHAT THE BELIEF-TREE SEARCH NEEDS FROM A MODEL
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. One Interface, Two Implementations:
#    - The planner (planning/mcts.py) is written against SearchModel only. Two models
#      implement it:
#         ExactSearchModel    states are exact beliefs b in the simplex; rewards, observation
#                             probabilities and successors come from the FinitePOMDP.
#         LearnedSearchModel  states are learned latents z; rewards/observations/values come
#                             from the heads, successors from the BeliefFilter.
#    - The exact model lets the SEARCH be validated against the exact solver with no learning
#      involved (tests/test_planner_and_agent.py); swapping in the learned model then isolates
#      the cost of the learned representation. A search bug cannot hide behind a learning bug
#      or vice versa.
#
# 2. Expansion Returns Every Child at Once:
#      expand(states (N, ...)) -> rewards (N, A)          E[r | s, a]
#                                 observation_probs (N, A, O)  P(o' | s, a)
#                                 next_states (N, A, O, ...)   tau(s, a, o')
#                                 next_values (N, A, O)        leaf estimate V(tau(s, a, o'))
#    - Branching over observations is exact (|O| is small in discrete POMDPs), so every action
#      of an expanded node has a one-step lookahead Q immediately:
#         Q(s, a) = R(s, a) + gamma * sum_o P(o | s, a) V(tau(s, a, o))
#
# 3. Belief Tracking Uses the Same Model:
#    - initial_states(B, o_0) and update(states, a, o) are the model's filter: exact Bayes for
#      the exact model, BeliefFilter for the learned one. o_0 is None for domains without an
#      initial observation (a FinitePOMDP never has one; models/world_model.py section 1). The agent therefore plans from exactly the
#      state representation it tracks.
#
# 4. Precision:
#    - The exact model computes in float64 (ground truth). The learned model runs its networks
#      in float32 without autocast: planning evaluates few, small batches, and bfloat16 logits
#      would perturb the two-hot means the search compares.
#
# 5. Optional Finite Horizon (LearnedSearchModel(horizon=H); model.time_aware_value):
#    - The state becomes [z, k]: the latent with the number of steps left in the agent's
#      H-step window appended as one more column (exact small integers in float32). The agent's
#      own step counter is not privileged. initial_states sets k = H, update and every imagined
#      successor count k down, and the filter only ever sees z.
#    - The value is V(z, k) (models/heads.py, section 2b) with the terminal rule V(z, 0) = 0
#      applied here, never learned. A node whose window has ended (k = 0) earns reward 0 for
#      every action, so the search cannot collect reward past the window. The tree search
#      (planning/mcts.py) only stores and stacks states, so it needs no change.
#    - Why: the scored return is the return inside the window. A stationary V(z) bootstraps
#      through the truncation and values a wasted step at only about 1 + (1 - gamma) * V
#      (reports/2026-10-02_wumpus_diagnostics/unfinished_diag.py).
#    - horizon=None (the default and canonical Tiger) leaves every computation unchanged.
#    - Verdict: not adopted (training/run.py, section 9: 200 / 108 / 143 per game against 186 / 166 / 215 on three
#      paired seeds, about 69% of games still unfinished).
#
# 6. Fixed Planning-Time Risk Margin (RiskMarginModel; mcts.risk_margin; training/run.py, 16):
#    - A domain with a fatal outcome describes it by a RiskSpec: the step action whose outcome can be fatal
#      (Wumpus: FORWARD), the fatal observation (GAME_OVER, which FORWARD only emits on a death; a win ends on
#      GRAB), the fatal reward (-1000) and the ordinary step cost (-1). No literal of a domain appears here.
#    - RiskMarginModel(inner, spec, k) wraps any SearchModel. At every expansion, for the step action only:
#         P(fatal) -> min(k p, 1), the other outcomes rescaled to sum to 1 - min(k p, 1);
#         p_R = clip((R - step_cost) / fatal_reward, 0, 1)   (the death risk the reward head implies),
#         R -> R + fatal_reward (min(k p_R, 1) - p_R).
#      Successor states and their values are unchanged; so is every other action.
#    - Why: the planner's argmax picks out exactly the steps whose death risk the learned model under-rates
#      (the optimizer's curse, Smith & Winkler 2006; reports/2026-10-02_wumpus_diagnostics/risk_localise.py:
#      83-100% of fatal steps rated below half the exact danger). A lower-confidence model at planning time
#      (MOPO, Yu et al. 2020; SPIBB, Laroche et al. 2019) counters it. The uncertainty-scaled margin was the
#      aim, but no ensemble located the errors (disagreement_screen.py, ensemble_disagreement.py), so k is
#      fixed. Offline (pessimism_play.py, PessimisticModel, which this reproduces exactly) k = 2 on the control
#      networks gained +33 on 5 of 5 seeds, deaths 0.2-4.1%.
#    - Used by the PLANNER only (collection and evaluation). The trainer's Bellman value targets keep the
#      unwrapped model: the value must stay an unbiased backup of the learned model.
#    - Verdict: not adopted. In-agent (runs/sweeps/wumpus_margin, k = 2, development seeds 0-2, best.pt paired per game
#      with the recipe on its 512 analysis games; ledger ids dev.remedy.margin_minus_recipe.*) the return is lower on
#      all three seeds (-74.5 / -4.7 / -25.7 per game, Student-t [-123.9, +54.0]), unfinished games rise on all three
#      and deaths fall on two. The registered bar (training/run.py, section 17: +50 per game on 2 of 3 seeds) is not
#      met: the offline gain on frozen networks does not survive training with the margin acting in collection.
#
# 7. Anchored Absorbing Value (AbsorbingValueModel; reports/2026-10-02_wumpus_diagnostics/retrain_play.py, 6):
#    - A domain whose games end in an absorbing state that the agent PERCEIVES (Wumpus: the GAME_OVER percept, emitted
#      on every step after a win or a death, reward 0 forever after) has V = 0 at every latent reached through that
#      percept. AbsorbingValueModel(inner, o_abs) wraps any SearchModel and sets next_values[:, :, o_abs] = 0 at every
#      expansion; rewards, probabilities and successor states are unchanged. It is the latent counterpart of the
#      done mask of episodic RL: it uses only an observed percept, nothing privileged.
#    - Why: the learned value pins the absorbing latent only through its own Bellman residual,
#      V(go) - gamma V(go) = (1 - gamma) V(go), a pull 100x weaker than an ordinary target at gamma = 0.99, so a long,
#      strongly regularised retrain can leave V(go) anywhere (-50 / +184 / +70 on three networks of one seed,
#      objective_ab.py 2m). Q(GRAB at the gold) = r + gamma V(go) then decides whether the agent ends the game: at
#      V(go) = -50 the agent stood on the gold and did not grab it (GRAB the argmax on 3.9% of GLITTER steps).
#    - A domain without an absorbing percept (Tiger) is never wrapped.
#    - Verdict: not adopted. The anchor alone, in training and planning, does not help the recipe offline
#      (reports/2026-10-02_wumpus_diagnostics/objective_ab.py 2n, PASS-A: -44.5 / +11.6 / +5.7 per game). Combined
#      with the strong-weight-decay retrain in-agent (training/run.py, section 14, sweep wumpus_retrain_wd1_abs) it
#      fails the registered mean bar: +22.1 per game over three seeds against +30.
#
# 8. Observation-Conditioned Reward (LearnedSearchModel with an ObservationRewardHead; model.observation_reward;
#    models/heads.py, section 2d):
#    - The reward head reads (z, a, o'). The expansion evaluates it on the N x A x O rows it already builds for the
#      filter's successors and returns
#         branch_rewards (N, A, O)   r(z, a, o')
#         rewards        (N, A)      sum_o P(o | z, a) r(z, a, o)
#      The backup is linear, Q = sum_o P(o) [r(o) + gamma V(o)] = rewards + gamma sum_o P(o) V(o), so the tree search,
#      the protocol and every wrapper read rewards (N, A) exactly as before. branch_rewards is read by the trainer's
#      Q-equivalent term (training/trainer.py, section 2i) and is None for every other model.
#    - Not combined with a finite horizon (raises).
#    - Verdict: not adopted (objective_ab.py 2p, retrain screen: the restructured reward alone plays -45.9 / +20.6 /
#      -42.8 per game against the control, and with the Q-equivalent term -91.0 / +41.7 / +40.1; FAIL on both rules).
#
# 9. Planner-Consistent Pruning (PrunedModel; model.target_prune; training/trainer.py, 3h):
#    - The tree search drops observation branches with P(o | s, a) < delta and renormalises the rest (planning/mcts.py,
#      section 6). The trainer's value targets summed every observation, so the value was fitted to a backup the
#      planner never computes: branches the planner discards (often off the filter's manifold, where the value head
#      is least reliable) entered every target. PrunedModel(inner, delta) applies the planner's rule inside expand:
#      P'(o) = P(o) 1[P(o) >= delta] / sum_{o'} P(o') 1[P(o') >= delta]. The mass of the largest branch is >= 1/|O|
#      > delta, so the sum is never 0. Rewards, successor states and values are unchanged, as in the tree (an
#      observation-conditioned reward keeps its unpruned expectation, exactly as the tree's edge reward does).
#    - Used only for the trainer's targets; the planners prune in the tree. delta = 0 is never wrapped.
#    - Verdict: not adopted. Screened only together with the absorbing codec bound (PROTOCOL.md, C-h, arm CBP): +5.7 /
#      +41.9 / +9.8 per game against the control, mean +19.2, below the registered +20.
#
# 10. History-Token States (TokenSearchModel; model.filter=transformer; models/history_filter.py):
#    - A history filter has no step(z, a, o): its state is the history. A state is an int64 vector
#      [length, a_-1, o_0, a_0, o_1, ...] of 1 + 2 L_max entries (pairs = the filter's tokens; unused pairs are 0).
#      update appends one pair; L_max = the filter's max_len, and a history that would exceed it raises.
#    - expand(states), in chunks of `chunk` parents: encode the parents once (trimmed to the chunk's longest history),
#      read reward and P(o | h, a) from the parents' hidden states, then append the |A| |O| one-token children against
#      the parents' keys and values (read-only) and read their values. next_states are the parents' histories with the
#      pair appended; next_latents (Expansion) carries the children's hidden states, which the trainer's double-value
#      target reads instead of next_states.
#    - Not combined with a finite horizon or an observation-conditioned reward (raises). The tree search, the planning
#      agent and every wrapper (sections 6, 7, 9) work unchanged: they only pass states through.
#    - Verdict: not adopted (PROTOCOL.md, C-j, arm TR: -487.6 / -408.1 / -425.0 per game against the control, deaths
#      54-56%; FAIL on both rules). The history filter learns a weaker latent in the recipe's 6400 updates, without
#      tuning of its own; the token-state search itself reproduces the filter's unroll to 1e-6.
#
# 11. The Exact Model in Rust (migration 2026-12, phase 5; rust/ipomdp-core/src/exact_model.rs):
#    - ExactSearchModel.expand is one call of the Rust model: rewards b . R(., a), the predicted distribution, the
#      observation probabilities as the normalisers of the posteriors (the exact filter's arithmetic, so every child
#      equals belief_update's posterior bit for bit), the child of a zero-probability observation set to the
#      predicted distribution (so every child is a valid belief), and leaf values bit-equal to AlphaVectorSet.value.
#      It replaced a torch einsum implementation of the same formulas.
#    - The planner searches an ExactSearchModel without returning to Python (planning/mcts.py, section 4): the
#      Rust tree expands the same Rust model itself, keyed like the stepwise search, so the two drivers build the
#      same trees bit for bit (tests/test_planner_and_agent.py). A wrapper of the exact model (PrunedModel,
#      RiskMarginModel, ...) changes expansions in Python and is driven step by step, as every other model.
#    - Beliefs are float64 (ground truth); anything else raises instead of being cast.
# ==============================================================================

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _core
from ..domain import AlphaVectorSet, FinitePOMDP, belief_update, initial_beliefs
from ..models.distributions import TwoHotSymlog
from ..models.heads import HorizonValueHead, ObservationHead, ObservationRewardHead, RewardHead, ValueHead, ValuePair
from ..models.world_model import BeliefFilter


@dataclass(frozen=True)
class Expansion:
    """All one-step successors of N states (shapes in the module header, section 2)."""

    rewards: Tensor
    observation_probs: Tensor
    next_states: Tensor
    next_values: Tensor
    branch_rewards: Tensor | None = None      # (N, A, O) r(s, a, o') of an observation-conditioned reward (section 8)
    next_latents: Tensor | None = None        # (N, A, O, D) the children's latents when states are not latents (section 10)


class SearchModel(Protocol):
    """What the belief-tree search and the planning agent need from a model."""

    num_actions: int
    num_observations: int
    discount: float

    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        """States representing the prior (conditioned on o_0, int64 (B,), if given), shape (B, ...)."""
        ...

    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        """Filter step s' = tau(s, a, o'), int64 actions/observations of shape (B,)."""
        ...

    def expand(self, states: Tensor) -> Expansion:
        """All children of each state (module header, section 2)."""
        ...


class ExactSearchModel:
    """Exact beliefs over a FinitePOMDP; leaf values from an optional alpha-vector set (section 11: in Rust)."""

    def __init__(self, model: FinitePOMDP, leaf_values: AlphaVectorSet | None, device: torch.device):
        """
        Args:
            model: Exact POMDP.
            leaf_values: Leaf evaluation V(b) (e.g. the solver's V*); None means V = 0.
            device: Device of the belief tensors.
        """
        self.model = model
        self.leaf_values = leaf_values
        self.device = device
        self.num_actions = model.num_actions
        self.num_observations = model.num_observations
        self.discount = model.discount
        vectors = None if leaf_values is None else np.ascontiguousarray(
            leaf_values.vectors.detach().to("cpu", torch.float64).numpy())
        self.native = _core.ExactBeliefModel(model.native, vectors)

    @staticmethod
    def host_beliefs(beliefs: Tensor) -> np.ndarray:
        """Beliefs (N, S) as a contiguous float64 host array for the Rust model (section 11); float64 only."""
        if beliefs.dtype != torch.float64:
            raise ValueError(f"exact beliefs are float64 (ground truth), got {beliefs.dtype}.")
        return np.ascontiguousarray(beliefs.detach().cpu().numpy())

    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        if initial_observations is not None:
            raise ValueError("A FinitePOMDP emits no initial observation.")
        return initial_beliefs(self.model, batch_size, self.device)

    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        return belief_update(self.model, states, actions, observations)

    def expand(self, states: Tensor) -> Expansion:
        # Zero-probability observations have weight 0 in every expectation; their successor is the predicted state
        # distribution, so that every child is a valid belief (rust/ipomdp-core/src/exact_model.rs, section 1).
        rewards, probs, children, values = self.native.expand(self.host_beliefs(states))
        put = lambda array: torch.from_numpy(array).to(self.device)  # noqa: E731
        return Expansion(put(rewards), put(probs), put(children), put(values))


@dataclass(frozen=True)
class RiskSpec:
    """A domain's fatal outcome (section 6): action indices, the fatal observation, the fatal reward and the step cost."""

    step_action: int
    turn_actions: tuple[int, int]
    fatal_observation: int
    fatal_reward: float
    step_cost: float


class LearnedSearchModel:
    """Learned latents: BeliefFilter successors, two-hot reward/value heads, observation head."""

    def __init__(
        self,
        belief_filter: BeliefFilter,
        reward_head: RewardHead | ObservationRewardHead,
        observation_head: ObservationHead,
        value_head: ValueHead | ValuePair | HorizonValueHead,
        codec: TwoHotSymlog,
        num_actions: int,
        num_observations: int,
        discount: float,
        horizon: int | None = None,
    ):
        """
        Args:
            value_head: ValueHead or a ValuePair (one combined value; models/heads.py, section 2c), or
                HorizonValueHead exactly when horizon is given (section 5).
            horizon: Steps per window H for the finite-horizon state [z, k] (section 5), or None.
            reward_head: R(z, a), or r(z, a, o') (ObservationRewardHead, section 8; no horizon).
        """
        if horizon is not None and isinstance(reward_head, ObservationRewardHead):
            raise ValueError("an observation-conditioned reward is not combined with a horizon (section 8).")
        if (horizon is not None) != isinstance(value_head, HorizonValueHead):
            raise ValueError("A HorizonValueHead needs a horizon, and a horizon needs a HorizonValueHead.")
        if horizon is not None and value_head.horizon != horizon:
            raise ValueError(f"value head horizon {value_head.horizon} != search model horizon {horizon}.")
        self.horizon = horizon
        self.belief_filter = belief_filter
        self.reward_head = reward_head
        self.observation_head = observation_head
        self.value_head = value_head
        self.codec = codec
        self.num_actions = num_actions
        self.num_observations = num_observations
        self.discount = discount

    def values(self, states: Tensor) -> Tensor:
        """Decoded V of states (N, ...) -> (N,); with a horizon, V(z, k) and exactly 0 at k = 0 (section 5)."""
        if self.horizon is None:
            return self.value_head.value(states, self.codec)
        latents, steps_left = states[:, :-1], states[:, -1]
        return torch.where(steps_left > 0, self.codec.mean(self.value_head(latents, steps_left)), 0.0)

    @torch.no_grad()
    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        onehot = (None if initial_observations is None
                  else F.one_hot(initial_observations, self.num_observations).float())
        latents = self.belief_filter.start(batch_size, onehot).clone()
        if self.horizon is None:
            return latents
        return torch.cat([latents, latents.new_full((batch_size, 1), float(self.horizon))], dim=-1)

    @torch.no_grad()
    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        latents = states if self.horizon is None else states[:, :-1]
        next_latents = self.belief_filter.step(latents, F.one_hot(actions, self.num_actions).float(),
                                               F.one_hot(observations, self.num_observations).float())
        if self.horizon is None:
            return next_latents
        if bool((states[:, -1] <= 0).any()):
            raise RuntimeError("update() past the end of the window (k = 0).")
        return torch.cat([next_latents, states[:, -1:] - 1.0], dim=-1)

    @torch.no_grad()
    def expand(self, states: Tensor) -> Expansion:
        n, num_a, num_o = states.shape[0], self.num_actions, self.num_observations
        z = states if self.horizon is None else states[:, :-1]
        eye_a = torch.eye(num_a, device=states.device)
        latents = z.repeat_interleave(num_a, dim=0)                                      # (N*A, D)
        actions = eye_a.repeat(n, 1)                                                     # (N*A, A)
        observation_probs = F.softmax(self.observation_head(latents, actions).float(), dim=-1).view(n, num_a, num_o)
        branch_latents, branch_actions = latents.repeat_interleave(num_o, dim=0), actions.repeat_interleave(num_o, dim=0)
        branch_observations = torch.eye(num_o, device=states.device).repeat(n * num_a, 1)
        if isinstance(self.reward_head, ObservationRewardHead):                          # section 8
            branch_rewards = self.codec.mean(self.reward_head(branch_latents, branch_actions, branch_observations))
            branch_rewards = branch_rewards.view(n, num_a, num_o)
            rewards = (observation_probs * branch_rewards).sum(-1)
        else:
            branch_rewards = None
            rewards = self.codec.mean(self.reward_head(latents, actions)).view(n, num_a)
        next_states = self.belief_filter.step(branch_latents, branch_actions, branch_observations)  # (N*A*O, D)
        if self.horizon is not None:
            steps_left = states[:, -1]
            rewards = torch.where((steps_left > 0).unsqueeze(-1), rewards, 0.0)           # no reward past the window
            next_steps = (steps_left - 1.0).clamp(min=0.0).repeat_interleave(num_a * num_o)
            next_states = torch.cat([next_states, next_steps.unsqueeze(-1)], dim=-1)
        next_values = self.values(next_states).view(n, num_a, num_o)
        return Expansion(rewards, observation_probs, next_states.view(n, num_a, num_o, -1), next_values, branch_rewards)


class RiskMarginModel:
    """A SearchModel whose step action's predicted fatal risk is inflated by a fixed factor k (section 6)."""

    def __init__(self, inner: SearchModel, spec: RiskSpec, margin: float):
        """
        Args:
            inner: The model whose expansions are made pessimistic.
            spec: The domain's fatal outcome.
            margin: k > 1 (k = 1 is "off" and is never wrapped).
        """
        if not margin > 1.0:
            raise ValueError(f"risk margin must exceed 1 (1 = off, not wrapped), got {margin}.")
        if not spec.fatal_reward < 0.0:
            raise ValueError(f"the fatal reward must be negative, got {spec.fatal_reward}.")
        self.inner, self.spec, self.margin = inner, spec, margin
        self.num_actions, self.num_observations, self.discount = inner.num_actions, inner.num_observations, inner.discount

    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        return self.inner.initial_states(batch_size, initial_observations)

    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        return self.inner.update(states, actions, observations)

    @torch.no_grad()
    def expand(self, states: Tensor) -> Expansion:
        e = self.inner.expand(states)
        a, fatal, k = self.spec.step_action, self.spec.fatal_observation, self.margin
        probs, rewards = e.observation_probs.clone(), e.rewards.clone()
        p_o = probs[:, a, fatal]
        inflated = (k * p_o).clamp(max=1.0)
        rest_scale = torch.where(p_o < 1.0, (1.0 - inflated) / (1.0 - p_o).clamp(min=1e-12), torch.zeros_like(p_o))
        probs[:, a] = probs[:, a] * rest_scale.unsqueeze(-1)
        probs[:, a, fatal] = inflated
        p_r = ((rewards[:, a] - self.spec.step_cost) / self.spec.fatal_reward).clamp(0.0, 1.0)
        rewards[:, a] = rewards[:, a] + self.spec.fatal_reward * ((k * p_r).clamp(max=1.0) - p_r)
        return replace(e, rewards=rewards, observation_probs=probs)


class PrunedModel:
    """A SearchModel whose observation branches below delta are dropped and the rest renormalised (section 9)."""

    def __init__(self, inner: SearchModel, threshold: float):
        if not 0.0 < threshold < 1.0 / inner.num_observations:
            raise ValueError(f"the prune threshold must lie in (0, 1/|O|), got {threshold} (section 9).")
        self.inner, self.threshold = inner, threshold
        self.num_actions, self.num_observations, self.discount = inner.num_actions, inner.num_observations, inner.discount

    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        return self.inner.initial_states(batch_size, initial_observations)

    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        return self.inner.update(states, actions, observations)

    @torch.no_grad()
    def expand(self, states: Tensor) -> Expansion:
        e = self.inner.expand(states)
        kept = e.observation_probs * (e.observation_probs >= self.threshold)
        probs = kept / kept.sum(-1, keepdim=True)
        return replace(e, observation_probs=probs)


class AbsorbingValueModel:
    """A SearchModel whose successors through the absorbing percept are worth exactly 0 (section 7)."""

    def __init__(self, inner: SearchModel, absorbing_observation: int):
        if not 0 <= absorbing_observation < inner.num_observations:
            raise ValueError(f"absorbing observation {absorbing_observation} is not in 0..{inner.num_observations - 1}.")
        self.inner, self.absorbing_observation = inner, absorbing_observation
        self.num_actions, self.num_observations, self.discount = inner.num_actions, inner.num_observations, inner.discount

    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        return self.inner.initial_states(batch_size, initial_observations)

    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        return self.inner.update(states, actions, observations)

    @torch.no_grad()
    def expand(self, states: Tensor) -> Expansion:
        e = self.inner.expand(states)
        values = e.next_values.clone()
        values[:, :, self.absorbing_observation] = 0.0
        return replace(e, next_values=values)


class TokenSearchModel:
    """History-token states over a CausalTransformerFilter (section 10)."""

    def __init__(self, history_filter, reward_head: RewardHead, observation_head, value_head: ValueHead | ValuePair,
                 codec: TwoHotSymlog, num_actions: int, num_observations: int, discount: float, chunk: int = 256):
        if isinstance(reward_head, ObservationRewardHead) or isinstance(value_head, HorizonValueHead):
            raise ValueError("history-token states are not combined with an observation-conditioned reward or a horizon "
                             "(section 10).")
        self.belief_filter, self.reward_head, self.observation_head, self.value_head = (history_filter, reward_head,
                                                                                         observation_head, value_head)
        self.codec, self.num_actions, self.num_observations, self.discount = codec, num_actions, num_observations, discount
        self.max_len, self.chunk = history_filter.max_len, chunk
        self.horizon = None

    def _parse(self, states: Tensor) -> tuple[Tensor, Tensor]:
        """states (N, 1 + 2 L_max) -> lengths (N,), tokens (N, L, 2) trimmed to the longest history."""
        lengths = states[:, 0]
        longest = int(lengths.max())
        return lengths, states[:, 1:1 + 2 * longest].view(-1, longest, 2)

    def latents(self, states: Tensor) -> Tensor:
        """The filter's hidden state at the end of each history, (N, D)."""
        out = []
        for i in range(0, states.shape[0], self.chunk):
            lengths, tokens = self._parse(states[i:i + self.chunk])
            out.append(self.belief_filter.encode(tokens, lengths)[0].float())
        return torch.cat(out)

    def values(self, states: Tensor) -> Tensor:
        return self.value_head.value(self.latents(states), self.codec)

    @torch.no_grad()
    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        device = next(self.belief_filter.parameters()).device
        states = torch.zeros(batch_size, 1 + 2 * self.max_len, dtype=torch.long, device=device)
        states[:, 0] = 1
        states[:, 1] = self.belief_filter.null_action
        states[:, 2] = (self.belief_filter.null_observation if initial_observations is None else initial_observations)
        return states

    @torch.no_grad()
    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        lengths = states[:, 0]
        if bool((lengths >= self.max_len).any()):
            raise RuntimeError(f"history longer than the filter's max_len {self.max_len} (section 10).")
        out = states.clone()
        rows = torch.arange(states.shape[0], device=states.device)
        out[rows, 1 + 2 * lengths] = actions
        out[rows, 2 + 2 * lengths] = observations
        out[:, 0] = lengths + 1
        return out

    @torch.no_grad()
    def expand(self, states: Tensor) -> Expansion:
        parts = [self._expand(states[i:i + self.chunk]) for i in range(0, states.shape[0], self.chunk)]
        return Expansion(*(torch.cat([getattr(p, f) for p in parts]) for f in ("rewards", "observation_probs", "next_states",
                                                                                 "next_values")),
                         next_latents=torch.cat([p.next_latents for p in parts]))

    def _expand(self, states: Tensor) -> Expansion:
        n, num_a, num_o = states.shape[0], self.num_actions, self.num_observations
        lengths, tokens = self._parse(states)
        if bool((lengths >= self.max_len).any()):
            raise RuntimeError(f"a child would exceed the filter's max_len {self.max_len} (section 10).")
        h, keys, values = self.belief_filter.encode(tokens, lengths)
        h = h.float()
        eye_a = torch.eye(num_a, device=states.device)
        parents, actions = h.repeat_interleave(num_a, dim=0), eye_a.repeat(n, 1)
        observation_probs = F.softmax(self.observation_head(parents, actions).float(), dim=-1).view(n, num_a, num_o)
        rewards = self.codec.mean(self.reward_head(parents, actions)).view(n, num_a)
        child_a = torch.arange(num_a, device=states.device).repeat_interleave(num_o).expand(n, -1)
        child_o = torch.arange(num_o, device=states.device).repeat(num_a).expand(n, -1)
        child_h = self.belief_filter.append(keys, values, lengths, child_a, child_o).float()       # (N, A*O, D)
        next_values = self.value_head.value(child_h.flatten(0, 1), self.codec).view(n, num_a, num_o)
        next_states = states[:, None].expand(-1, num_a * num_o, -1).clone()
        pos = (1 + 2 * lengths)[:, None].expand(-1, num_a * num_o)
        next_states.scatter_(2, pos[..., None], child_a[..., None])
        next_states.scatter_(2, (pos + 1)[..., None], child_o[..., None])
        next_states[:, :, 0] = (lengths + 1)[:, None]
        return Expansion(rewards, observation_probs, next_states.view(n, num_a, num_o, -1), next_values,
                         next_latents=child_h.view(n, num_a, num_o, -1))
