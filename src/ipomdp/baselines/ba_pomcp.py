# ABSOLUTE PATH: src/ipomdp/baselines/ba_pomcp.py
# ==============================================================================
# BAYES-ADAPTIVE POMCP (KATT, OLIEHOEK & AMATO 2017): THE MODEL-LEARNING PLANNING BASELINE
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why This Baseline:
#    - Our agent learns a model of an unknown POMDP from experience and plans with it as if it were exact
#      (certainty equivalence): it never values an action for what it would teach about the model. The
#      Bayes-adaptive POMDP (BA-POMDP; Ross, Chaib-draa & Pineau 2007; Ross et al. 2011) plans in the belief over
#      the model itself, so exploring to learn the model is part of the optimal plan. BA-POMCP (Katt, Oliehoek &
#      Amato, ICML 2017; arXiv 1806.05631, the extended version, read at the source) is its Monte Carlo tree
#      search solver: the state-of-the-art competitor for learning while planning in POMDPs.
#    - It is told what our agent is not: the state space, the reward function and a prior over the dynamics. Every
#      comparison states that advantage.
#
# 2. The BA-POMDP With Factored Counts (paper, section 2.2 and footnote 1):
#    - The augmented state is (s, chi), chi the Dirichlet counts of the dynamics. The paper writes one count vector
#      per (s, a) over (s', z) and uses the usual factorisation in its experiments; so does this module:
#         chi_T[a, s, s']  transition counts,     chi_O[a, s', z]  observation counts.
#    - Expected dynamics (paper, Eq. 1):  P(s' | s, a) = chi_T[a, s, s'] / sum_s'' chi_T[a, s, s''],
#                                         P(z | a, s') = chi_O[a, s', z] / sum_z' chi_O[a, s', z'].
#      A step of the BA-POMDP samples from them and adds one count to each entry it used. The reward R(s, a) is
#      known (paper, section 2.2).
#    - Zero counts are structural zeros, known impossibilities: they stay zero for ever. An observation that every
#      particle's counts make impossible cannot be accepted by the belief update (section 3), which then raises.
#
# 3. Beliefs Are Particles Over (s, chi), Updated by Rejection Sampling (paper, sections 2.1 and 3):
#    - K particles (paper, Table 1: 1000), each a hidden state with its own counts. After a real step (a, z): draw a
#      particle uniformly, sample s' and z' from its expected dynamics, and keep (s', chi + the two increments) when
#      z' = z, until K particles are kept. A cap on the attempts raises instead of reinvigorating the particle set:
#      a silent fallback would change the method.
#    - Between episodes the counts carry over and every particle's state is redrawn from b0: the agent keeps what it
#      has learned about the dynamics and starts each game uninformed about the hidden state.
#
# 4. Search (paper, Algorithms 1, 2 and 5; POMCP, Silver & Veness 2010):
#    - Each simulation samples a root particle and simulates the BA-POMDP from it on a copy of its counts. A step
#      uses the EXPECTED-MODEL variant (paper, Algorithm 5): sample s' and z from the expected dynamics and add the
#      counts to the copy. In distribution this is the basic BA-POMCP step (Algorithm 3: draw D ~ Dir(chi), then
#      (s', z) ~ D), because a Dirichlet draw followed by a categorical draw is the Dirichlet-multinomial
#      predictive; the paper reports that its variants give the same Tiger results.
#    - Action selection is UCB1: U(h, a) = Q(h, a) + c sqrt(log(N(h) + 1) / N(h, a)), untried actions first in
#      index order, with c = H (max R - min R) for the planning horizon H (paper, Table 1).
#    - One node is added per simulation. Below it, a rollout runs to the planning horizon on the same BA-POMDP; the
#      paper does not state its rollout policy, so it is an argument (section 4b).
#    - The action played is the greedy argmax_a Q(root, a) (paper, Algorithm 1), first maximum on ties.
#
# 4b. Rollout Policies (Rollout):
#    - UNIFORM: uniformly random actions, POMCP's default (Silver & Veness 2010) and the faithful reading of the paper.
#    - EXPECTED_MDP: the optimal policy of the MDP of the posterior-mean dynamics (the particle average of the expected
#      dynamics, section 2) with the known reward, solved by value iteration once per decision and applied to the
#      rollout's own (simulated, hence known) state. It uses only what the agent itself has: its prior, its data and
#      the reward function; it is the rollout counterpart of the QMDP heuristic (Littman, Cassandra & Kaelbling 1995).
#    - Why both: on the canonical, CONTINUING Tiger (a door re-places the tiger and play goes on) a uniformly random
#      continuation is worth about -380 over 20 steps, whatever the belief. Opening a door hands the search that
#      continuation one step earlier than listening does, so the search prefers to listen even when the tiger's side
#      is almost certain: on the TRUE model (point-mass prior), at P(tiger left) = 0.9999 and 10,000 simulations,
#      Q(LISTEN) = -326 against Q(OPEN_RIGHT) = -333 (3 of 3 seeds listen; at 1,000 simulations 1 of 3), and at
#      P = 0.97, where the optimum opens by a margin of 0.72, it listens at both budgets. A door that ENDS the game
#      (the episodic Tiger of many BA-POMDP studies) would not have this bias. The EXPECTED_MDP rollout values every
#      continuation by a policy that opens the right door, which removes it; the comparison reports both.
#    - Removing that bias does not make the search exact. With the TRUE model (point-mass prior) and the EXPECTED_MDP
#      rollout at 1,000 simulations, the root decision is the optimal action in most searches at each of the six
#      beliefs the optimal policy reaches, not in all: at P(tiger left) 0.85 and 0.15 a door is opened in 5-8% of the
#      searches, at 0.97 and 0.03 the agent listens in 3-6% (200 searches per belief and implementation;
#      reports/2026-12-02_rust_migration/compare_ba_pomcp.log, check A; tests). Over whole episodes it loses
#      6.22 +- 3.27 per episode to the optimal agent (256 paired episodes of seed 11, a wrong door in 7% of them;
#      reports/2026-10-19_eval_protocol/ba_pomcp_point_mass_check.log, numpy implementation of tag python-final) and
#      6.58 +- 1.66 on the Rust core's episodes of the same seed (compare_ba_pomcp.log, check E). The Monte Carlo
#      averages of a search whose UCB constant explores almost uniformly are noisy enough that a door is sometimes
#      opened on the wrong side, at a cost of about 110.
#
# 5. The Planning Horizon Is an Argument:
#    - The paper's Tiger horizon is 20 steps. The protocol that compares this baseline with our agent fixes H; a
#      search never plans past the steps left in the episode window (act's steps_left).
#
# 6. Reproducibility and Precision:
#    - One seeded random stream per agent draws every random number (particle draws, simulations, rollouts and the
#      belief update): a keyed xoshiro256++ stream of the Rust core since 2026-12-04, a numpy Generator before (tag
#      python-final). reseed() gives a copy of an agent its own stream. Counts and probabilities are float64.
#
# 7. The Rust Core (migration phase 5, 2026-12-04):
#    - The agent, its particles, the search and the belief update run in rust/ipomdp-core/src/ba_pomcp.rs, statement
#      for statement the numpy implementation of tag python-final; this module validates, converts and documents. A
#      simulation reads its particle's counts plus its own increments instead of copying them (ba_pomcp.rs, section
#      3), the rejection cap is counted per attempt instead of per batch of 4 K attempts (section 5), and the
#      EXPECTED_MDP value iteration runs to MDP_TOLERANCE = 1e-10 in the sup norm with sums in index order (section 6).
#    - Errors of the core (an impossible observation, a malformed state) raise ValueError.
#    - BAPOMCPBatch acts and updates its agents on parallel threads (RAYON_NUM_THREADS); each agent owns its stream,
#      so the results do not depend on the thread count.
#    - The two implementations draw different random numbers, so they are compared in distribution
#      (reports/2026-12-02_rust_migration/compare_ba_pomcp.py).
# ==============================================================================

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch
from torch import Tensor

from .. import _core
from ..domain import FinitePOMDP


class Rollout(StrEnum):
    """The rollout policy below the search tree (section 4b)."""

    UNIFORM = "uniform"                # uniformly random actions (POMCP's default)
    EXPECTED_MDP = "expected_mdp"      # the optimal policy of the posterior-mean MDP


@dataclass(frozen=True)
class DirichletPrior:
    """
    Dirichlet counts of the dynamics (section 2).

    Attributes:
        transition: chi_T[a, s, s'], float64 (A, S, S), non-negative, every row with a positive sum.
        observation: chi_O[a, s', z], float64 (A, S, Z), non-negative, every row with a positive sum.
    """

    transition: np.ndarray
    observation: np.ndarray

    def __post_init__(self) -> None:
        for name, counts in (("transition", self.transition), ("observation", self.observation)):
            if counts.dtype != np.float64 or counts.ndim != 3:
                raise ValueError(f"{name} counts must be a float64 array of rank 3, got {counts.dtype} {counts.shape}.")
            if not np.isfinite(counts).all() or (counts < 0).any() or not (counts.sum(-1) > 0).all():
                raise ValueError(f"{name} counts must be finite and non-negative, with a positive sum in every row.")
        if self.transition.shape[:2] != self.observation.shape[:2] or self.transition.shape[1] != self.transition.shape[2]:
            raise ValueError(f"shapes disagree: transition {self.transition.shape}, observation {self.observation.shape}.")

    @staticmethod
    def from_model(model: FinitePOMDP, transition_total: float, observation_total: float) -> "DirichletPrior":
        """Counts proportional to the true tables, each row summing to its total: a point mass as the total grows."""
        if not (transition_total > 0 and observation_total > 0):
            raise ValueError("the count totals must be positive.")
        return DirichletPrior(model.transition.numpy() * transition_total, model.observation.numpy() * observation_total)

    def with_observation_counts(self, action: int, counts: np.ndarray) -> "DirichletPrior":
        """A copy whose observation counts after `action` are replaced by `counts`, float64 (S, Z)."""
        observation = self.observation.copy()
        observation[action] = counts
        return DirichletPrior(self.transition.copy(), observation)

    def with_transition_counts(self, action: int, counts: np.ndarray) -> "DirichletPrior":
        """A copy whose transition counts of `action` are replaced by `counts`, float64 (S, S)."""
        transition = self.transition.copy()
        transition[action] = counts
        return DirichletPrior(transition, self.observation.copy())


def draw(row: np.ndarray, u: float) -> int:
    """
    Index i of a count row with probability row[i] / sum(row), by inversion at u in [0, 1) (ba_pomcp.rs, section 4):
    the running sum reaches the total exactly at the last positive entry, so a structural zero is never returned.
    """
    return _core.ba_pomcp_draw(np.ascontiguousarray(row, dtype=np.float64), float(u))


def _host(array, dtype=np.float64) -> np.ndarray:
    """A contiguous host array (a torch tensor or numpy array) for the Rust core."""
    if isinstance(array, Tensor):
        array = array.detach().cpu().numpy()
    return np.ascontiguousarray(array, dtype=dtype)


class BAPOMCPAgent:
    """One BA-POMCP learner over a FinitePOMDP's state, action and observation spaces (module header)."""

    def __init__(self, model: FinitePOMDP, prior: DirichletPrior, num_particles: int, num_simulations: int,
                 horizon: int, rollout: Rollout, seed: int, rejection_cap: int):
        """
        Args:
            model: Supplies S, A, Z, the known reward R(s, a), b0 and gamma; its T and O are NOT read.
            prior: Dirichlet counts of the dynamics (section 2).
            num_particles: K particles over (s, chi) (section 3).
            num_simulations: Simulations per decision.
            horizon: Planning horizon H (section 5); c = H (max R - min R).
            rollout: The rollout policy (section 4b).
            seed: Seed of the agent's random stream (section 6).
            rejection_cap: Attempts per kept particle before the belief update raises (section 3).
        """
        num_a, num_s = model.reward.shape
        if prior.transition.shape != (num_a, num_s, num_s) or prior.observation.shape != (num_a, num_s,
                                                                                         model.num_observations):
            raise ValueError("the prior's shapes do not match the model's state, action and observation spaces.")
        self._native = _core.BaPomcpAgent(_host(model.reward), _host(model.initial_belief), float(model.discount),
                                          _host(prior.transition), _host(prior.observation), num_particles,
                                          num_simulations, horizon, Rollout(rollout).value, seed, rejection_cap)

    # -- what the agent holds ------------------------------------------------------------------------------------------
    num_actions = property(lambda self: self._native.num_actions)
    num_states = property(lambda self: self._native.num_states)
    num_observations = property(lambda self: self._native.num_observations)
    num_particles = property(lambda self: self._native.num_particles)
    num_simulations = property(lambda self: self._native.num_simulations)
    horizon = property(lambda self: self._native.horizon)
    discount = property(lambda self: self._native.discount)
    exploration = property(lambda self: self._native.exploration)
    rejection_cap = property(lambda self: self._native.rejection_cap)
    rollout = property(lambda self: Rollout(self._native.rollout))

    @property
    def states(self) -> np.ndarray:
        """The particles' hidden states, int64 (K,) (a copy)."""
        return self._native.states

    @property
    def transition_counts(self) -> np.ndarray:
        """The particles' transition counts, float64 (K, A, S, S) (a copy)."""
        return self._native.transition_counts

    @property
    def observation_counts(self) -> np.ndarray:
        """The particles' observation counts, float64 (K, A, S, Z) (a copy)."""
        return self._native.observation_counts

    @property
    def root_values(self) -> list[float] | None:
        """Q(root, a) of the last search, None before the first."""
        return self._native.root_values

    def reseed(self, seed: int) -> None:
        """A fresh random stream (section 6): every evaluation copy of one learned agent gets its own."""
        self._native.reseed(seed)

    # -- episodes and beliefs (section 3) --------------------------------------------------------------------------
    def redraw_states(self, belief: np.ndarray) -> None:
        """Redraws every particle's hidden state from `belief` (S,), keeping its counts: b0 at an episode start."""
        self._native.redraw_states(_host(belief))

    def begin_episode(self) -> None:
        """A new game: counts carry over, hidden states restart from b0 (section 3)."""
        self._native.begin_episode()

    def update(self, action: int, observation: int) -> None:
        """Rejection-sampling update of the particles after the real step (action, observation) (section 3)."""
        self._native.update(int(action), int(observation))

    def expected_dynamics(self) -> tuple[np.ndarray, np.ndarray]:
        """The particle average of the expected dynamics (paper, Eq. 1): T (A, S, S) and O (A, S, Z)."""
        return self._native.expected_dynamics()

    # -- search (section 4) ------------------------------------------------------------------------------------------
    def act(self, steps_left: int) -> int:
        """Plans from the current particles with num_simulations simulations and returns argmax_a Q(root, a)."""
        return self._native.act(int(steps_left))

    def expected_mdp_policy(self) -> list[int]:
        """The optimal policy of the posterior-mean MDP with the known reward (section 4b), first maximiser per state."""
        return self._native.expected_mdp_policy()

    # -- checkpoints (pickle and copy.deepcopy go through these) ----------------------------------------------------
    def __getstate__(self) -> dict:
        return {"native": self._native.state()}

    def __setstate__(self, state: dict) -> None:
        if "native" not in state:
            raise ValueError("this pickle holds an agent of the numpy implementation of tag python-final, which the "
                             "Rust core does not continue (section 7): rerun the campaign that stored it.")
        self._native = _core.BaPomcpAgent.from_state(state["native"])


class BAPOMCPBatch:
    """
    B independent BA-POMCP learners behind the batched Agent protocol (training/rollout.py), one per row of a
    BatchedPOMDPEnv. Each row's learner keeps its own particles, counts and stream; the rows act and update on
    parallel threads (section 7).
    """

    def __init__(self, agents: list[BAPOMCPAgent], episode_length: int):
        if not agents:
            raise ValueError("a batch needs at least one agent.")
        self.agents, self.batch_size, self.episode_length = agents, len(agents), episode_length
        self.step = 0

    def reset(self, initial_observation: Tensor | None) -> None:
        if initial_observation is not None:
            raise ValueError("a FinitePOMDP emits no initial observation.")
        for agent in self.agents:
            agent.begin_episode()
        self.step = 0

    def act(self) -> Tensor:
        steps_left = self.episode_length - self.step
        return torch.tensor(_core.ba_pomcp_act_all([agent._native for agent in self.agents], steps_left),
                            dtype=torch.int64)

    def update(self, action: Tensor, observation: Tensor) -> None:
        _core.ba_pomcp_update_all([agent._native for agent in self.agents], action.tolist(), observation.tolist())
        self.step += 1
