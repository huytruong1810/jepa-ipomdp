# ABSOLUTE PATH: src/ipomdp/domain/interactive.py
# ==============================================================================
# FINITELY NESTED I-POMDPS AS POMDPS: FOLDING THE OTHER AGENT'S CONTROLLER INTO THE PHYSICS
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. The Reduction:
#    - In a finitely nested I-POMDP_{i,l} (Gmytrasiewicz & Doshi 2005, Definition 4), agent i's interactive state is
#      IS_{i,l} = S x M_{j,l-1}: the physical state and a model of j. When the models of j that i entertains are
#      the nodes of one finite policy graph (domain/policy_graph.py; j's beliefs are summarised by the node its
#      controller is in, and i's uncertainty about j's beliefs is a law over nodes), i's problem is an ordinary
#      POMDP over S x N_j x A_j:
#         T~(s', n', a'_j | s, n, a_prev; a_i)
#             = psi[n, a'_j] T(s' | s, a_i, a'_j) sum_{o_j} O_j(o_j | s', a_i, a'_j) eta[n, a'_j, o_j, n'],
#         O~(o_i | s', n', a'_j; a_i) = O_i(o_i | s', a_i, a'_j),
#         R~(s, n, a_prev; a_i)       = sum_{a_j} psi[n, a_j] R_i(s, a_i, a_j).
#      The previous action of j sits in the post-state only because i's observation (its creak) depends on it and
#      FinitePOMDP emits observations from the arrival state; T~ and R~ never read it. So the exact Bayes filter,
#      the exact solver, the batched simulator and the learned agent of this package apply to the interactive
#      problem without any change: the I-POMDP extension path that pomdp.py's header promised.
#    - j's node moves on j's OWN observation, drawn from the true physics with i's true action. That is the
#      semantics of "j executes its controller": j's controller was computed against j's model of i (noise at level
#      0, i's level-(l-2) controller above), but it reacts to what j actually hears.
#    - o_i and o_j are conditionally independent given (s', a_i, a_j) (multiagent_tiger.py, section 2), so i's
#      observation law and j's node update multiply.
#
# 2. Levels and the Recursion:
#    - Level 0 (Gmytrasiewicz & Doshi 2005, footnotes 13 and 17: "the other agent's actions are folded into the T, O
#      and R functions as noise"; "the POMDP with noise is the same as level-0 I-POMDP"): noise_model averages each
#      table separately over a fixed action law of the other agent. For the multi-agent tiger game the paper's noise
#      is OL 0.1, L 0.8, OR 0.1, which is what a horizon-1 level-0 agent with a uniform prior over its belief does.
#      Averaging the tables separately is the paper's definition and it is what reproduces the paper's Fig. 4
#      thresholds; it is not the same problem as fold() with a one-node noise controller, which keeps the
#      correlation between a noise action, the reset it causes and the creak that reports it (a better-informed
#      level-0 agent than the paper's).
#    - Level l: solve the other agent's level-(l-1) problem, extract its controller (exactly, as a plan tree, for a
#      finite horizon; stationary and certified for the infinite horizon), and fold that controller into this
#      agent's view. Each level is therefore an ordinary POMDP, and the exactness claim is precise: the solution is
#      optimal against the other agent executing its extracted controller.
#
# 3. Unreachable Interactive States Are Dropped:
#    - The full grid S x N x A is built, then only the states reachable from the initial belief under some sequence
#      of actions are kept (breadth-first over the support of T~). With a deterministic controller most (n', a'_j)
#      pairs cannot occur (a'_j is the action of the node j left); keeping them would only inflate the solver's
#      linear programs. Reachable rows of T~ put all their mass on reachable states, so the kept model is exact.
#
# 4. The Initial Previous Action Is a Convention:
#    - Before the first step there is no previous action of j; the initial belief puts it on one declared action.
#      Nothing reads it (T~ and R~ ignore it, and no observation precedes the first action), so values are
#      unaffected, but it is part of the joint belief; probes therefore read the S x N_j marginal.
#
# 5. The Benchmark's Upper Bound: What the Relaxation Reveals (relaxation_reveal; bounds.py, section 5):
#    - The relaxed agent receives two extra symbols:
#      * j's previous action, `delay` steps late. The creak is a garbling of it (independent noise given that
#        action, multiagent_tiger.py, section 2), so it is more information than the creak.
#      * On the agent's own door openings, j's node BEFORE the step.
#    - Why before the step: when i opens and j listens, j's growl in that step names the re-placed tiger's side
#      (Table 1: a listener's growl reads the arrival state, whoever opened). j's node after the step therefore
#      carries one growl about the new tiger. Revealing it was measured to leak about 4.6 of value.
#    - Why the reachable beliefs are finite:
#      * After i's opening, the belief is a fixed function of the revealed node: the tiger is re-placed uniformly,
#        j moves on one growl of it, and i's own observation in an opening step is uniform.
#      * After j's opening, once revealed, the tiger is re-placed and j's next node has a known law.
#      * Between openings, the belief depends only on the last reset, i's growl count, the time since the reset, and
#        the observations of the last `delay` steps.
#    - Measured on the level-1 fold (26 states, the 11 reachable nodes of the 17-node level-0 controller extracted
#      at epsilon 0.5), against L(b0) = 16.54. U(b0) is 22.79 when j's node after the step is revealed, 20.92 with
#      delay 0, and 19.96 with delay 1. Threshold policies that are given the relaxed information reach the relaxed
#      value (22.8 against 22.79), so what remains is information value, not slack in the bound; a longer delay
#      shrinks it.
#
# 6. The Other Agent's Controller Is Extracted Coarse and Certified Tight (nested_problem):
#    - A controller extracted from a tight bracket inherits the bracket's many lower-bound vectors. On the level-0
#      tiger problem, extraction at epsilon 0.05 gives 38 nodes, with stochastic tie-splitting successors that
#      exact minimisation cannot merge, and a level-1 fold of 80 states. Extraction at epsilon 0.5 gives 17 nodes,
#      11 of them reachable and minimal, and a 26-state fold. Its exact value is in fact higher: 8.2378 against
#      8.2367, with level-0 V* in [8.2380, 8.2879]. The size tracks the number of HSVI vectors, not the policy's
#      complexity.
#    - So each level below the top is bracketed twice. The controller comes from the bracket of width
#      controller_epsilon. The bracket of width epsilon certifies it: bracket.upper - controller_value bounds its
#      suboptimality (0.050 at level 0 with 0.5 and 0.05).
#    - A compact controller also keeps the relaxation of section 5 finite. With the 12-node controller extracted at
#      epsilon 2.0, j can listen for long stretches without opening, its node law never repeats exactly, and the
#      relaxed belief graph exceeded 200,000 beliefs at delay 0. With the 11-node one it has 31,420.
#    - Design decision for the interactive experiments: controller_epsilon 0.5, epsilon 0.05
#      (conf/env/itiger.yaml).
#
# 7. Above Level 0 the Modelled Agent's Controller Is the Best Member of a Declared Family (nested_problem):
#    - Why section 6 stops at level 0: it needs a bracket of the modelled agent's problem of width controller_epsilon,
#      and on the level-1 tiger fold (26 states) HSVI's upper end stalls at 43.6 against a lower end of 16.55 after
#      1,000 trials (bounds.py, section 5). The relaxation's bound (19.67) certifies an interval but gives no
#      controller, and both ways of taking a controller from the lower bound fail at this size
#      (reports/2026-11-16_code_audit/level2_controller.py and its log):
#      * policy_graph.stationary_graph picks each node's successors at one witness belief. In a 26-dimensional belief
#        space a node's region is large, and the controllers it gives are worth -14.3 to +5.1 where the lower bound
#        is 15.8 to 16.2.
#      * The lower bound's own pointer controller attains the lower bound, but it is a plan tree, not a stationary
#        controller: 32,637 of its 49,909 nodes are reachable after 1,000 trials, none of them mergeable, and every
#        path ends in "listen forever" after 65 to 17,064 steps. Its fold would have up to 195,822 states.
#    - So above level 0 the modelled agent's controller is chosen from a small declared family, by exact evaluation
#      (policy_graph.evaluate) in the modelled agent's own problem, and its exact value is reported against that
#      problem's certified interval. The claim one level up stays exact in the sense of section 2: optimal against
#      the other agent executing this controller. What is approximate is the other agent: its controller is within
#      (upper bound - value) of its optimum, and that number is stated with every result.
#    - The tiger family (growl_counter, tiger_growl_counters): a counter of growls-left minus growls-right. It listens
#      below a threshold, opens the door away from the tiger at the threshold, and restarts after opening. A heard
#      creak says that the other agent probably opened a door, which re-places the tiger; four rules for it:
#        ignore              count the growl as if nothing had happened;
#        restart             forget everything, the growl of this step included;
#        restart_from_growl  forget the past and count this step's growl (Table 1: a listener's growl reads the
#                            arrival state, so it already reports the re-placed tiger);
#        one_step_back       move the count one step towards zero, then count this step's growl.
#      Thresholds 1 to 4 with each rule: 16 controllers of 3 to 9 nodes.
#    - Measured for j at level 1 (gamma 0.95, against i's level-0 controller): the best is threshold 2 with
#      restart_from_growl, 5 nodes, exact value 15.3567, while j's optimum lies in [16.55, 19.67]. It is close to the
#      best small controller there is: an exact local search over every single change of an action or a successor,
#      with up to 12 spare nodes, ends at 15.4516, and 24 random starts end at -20 (always listen) or at 15.40 to
#      15.42. The remaining 1.2 to the lower bound is what tracking the other agent's node is worth to j.
#    - Such a rung has no bracket of its own (Level.bracket is None): the certified interval of its problem comes from
#      an experiment's benchmark file, which costs hours and is computed once.
#
# 8. Implementation:
#    - Since the Rust migration (2026-12-02, phase 4) the constructions run in rust/ipomdp-core/src/interactive.rs:
#      the level-0 noise model (each table averaged over the noise law), the fold over the grid (s, n, y) with y
#      fastest and its breadth-first reachability, and the growl counters with their node names. This module keeps
#      the Python API, the relaxation's reveal rule (a Python callable, bounds.py, section 5), the recursion of
#      nested_problem and the design notes. The torch implementation is at tag python-final; its sums ran in torch's
#      einsum order, so a folded table can differ from it in the last bits (the migration report compares them).
# ==============================================================================

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .. import _core
from .bounds import Bracket, hsvi
from .multiagent_tiger import Agent, AgentView, TwoAgentModel
from .policy_graph import PolicyGraph, evaluate, stationary_graph
from .pomdp import FinitePOMDP
from .reduction import expand_observations, lump_observations
from .solver import AlphaVectorSet

# The level-0 noise of the two-agent tiger game (Gmytrasiewicz & Doshi 2005, Section 7.3 and footnote 3): the other
# agent listens with probability 0.8 and opens each door with probability 0.1, in TigerAction order (L, OL, OR).
TIGER_LEVEL_ZERO_NOISE = (0.8, 0.1, 0.1)

# A lower level's controller is extracted from the lower-bound vectors of a bracket of width controller_epsilon,
# pruned at this fraction of that width (policy_graph.stationary_graph), and certified by the upper end of a
# separate, tighter bracket of width epsilon (section 6).
CONTROLLER_PRUNE_FRACTION = 0.1

# The declared family of section 7: what a growl counter does with a heard creak, and the thresholds it may open at.
CREAK_RULES = ("ignore", "restart", "restart_from_growl", "one_step_back")
GROWL_COUNTER_THRESHOLDS = (1, 2, 3, 4)


@dataclass(frozen=True)
class InteractiveModel:
    """
    An agent's decision problem against a modelled other agent, as a FinitePOMDP over the reachable interactive
    states (section 3).

    Attributes:
        pomdp: The folded problem.
        physical_state: s of each interactive state, int64 (IS,).
        other_node: The other agent's controller node, int64 (IS,).
        other_previous_action: The other agent's previous action, int64 (IS,).
        other: The folded controller.
        num_physical_states: |S|.
    """

    pomdp: FinitePOMDP
    physical_state: Tensor
    other_node: Tensor
    other_previous_action: Tensor
    other: PolicyGraph
    num_physical_states: int

    def physical_marginal(self, belief: Tensor) -> Tensor:
        """P(s) of interactive beliefs of shape (B, IS); returns (B, S)."""
        index = self.physical_state.to(belief.device).expand_as(belief)
        return torch.zeros(belief.shape[0], self.num_physical_states, dtype=belief.dtype, device=belief.device
                           ).scatter_add_(1, index, belief)

    def other_node_marginal(self, belief: Tensor) -> Tensor:
        """P(other agent's node) of interactive beliefs of shape (B, IS); returns (B, N)."""
        index = self.other_node.to(belief.device).expand_as(belief)
        return torch.zeros(belief.shape[0], self.other.num_nodes, dtype=belief.dtype, device=belief.device
                           ).scatter_add_(1, index, belief)


def relaxation_reveal(interactive: InteractiveModel, delay: int,
                      node_actions: tuple[int, ...]) -> tuple[Callable[[int, tuple[int, ...]], int], int]:
    """
    The extra symbol of section 5, for bounds.revealed_upper_bound. It is j's previous action at the state `delay`
    steps before the arrival, plus j's node at the departure state when the agent's action is in `node_actions`.

    Returns:
        (reveal, memory): the function of (action, history) and the history length it needs.
    """
    if delay < 0:
        raise ValueError(f"delay must be >= 0, got {delay}.")
    previous = interactive.other_previous_action.tolist()
    node = interactive.other_node.tolist()
    num_other_actions = interactive.other.num_actions

    def reveal(action: int, history: tuple[int, ...]) -> int:
        symbol = previous[history[-1 - delay]]
        if action in node_actions:
            symbol += num_other_actions * (1 + node[history[-2]])
        return symbol

    return reveal, max(delay, 1)


def _view_tables(view: AgentView) -> tuple[np.ndarray, ...]:
    """The view's tables as contiguous float64 arrays, in the order the Rust core takes them."""
    return tuple(np.ascontiguousarray(t.numpy()) for t in (view.transition, view.own_observation,
                                                            view.other_observation, view.own_reward,
                                                            view.initial_state))


def noise_model(view: AgentView, noise: tuple[float, ...]) -> FinitePOMDP:
    """
    A level-0 problem as the paper defines it (section 2): the other agent's actions folded into T, O and R as a fixed
    action law, each table averaged separately. Its creaks then depend on the noise only, not on the state, so they
    carry no evidence (domain/reduction.py lumps them). The law is taken as Python floats and passed in float64: a
    float32 0.8 is 0.800000011920929, which the stochasticity check rightly rejects.
    """
    num_s, num_a, num_o = view.transition.shape[2], view.transition.shape[0], view.own_observation.shape[-1]
    tables = _core.noise_model(*_view_tables(view), view.discount, [float(p) for p in noise])
    return FinitePOMDP(torch.from_numpy(tables["transition"]).reshape(num_a, num_s, num_s),
                       torch.from_numpy(tables["observation"]).reshape(num_a, num_s, num_o),
                       torch.from_numpy(tables["reward"]).reshape(num_a, num_s),
                       torch.from_numpy(tables["initial_belief"]), view.discount,
                       view.state_names, view.action_names, view.observation_names)


def fold(view: AgentView, other: PolicyGraph, initial_previous_action: int) -> InteractiveModel:
    """
    The agent of `view` facing the other agent executing `other` (section 1), reachable states only (section 3).

    Args:
        view: The joint physics from this agent's side (multiagent_tiger.AgentView).
        other: The other agent's controller over the other agent's actions and observations; its initial law is
            this agent's prior over the other's first node, independent of the physical state.
        initial_previous_action: The convention of section 4.
    """
    num_a, num_o = view.transition.shape[0], view.own_observation.shape[-1]
    folded = _core.fold(*_view_tables(view), view.discount, other.native, initial_previous_action)
    size = int(folded["num_states"])
    physical = torch.from_numpy(folded["physical_state"])
    node = torch.from_numpy(folded["other_node"])
    previous = torch.from_numpy(folded["other_previous_action"])
    names = tuple(f"{view.state_names[s]}|{other.node_names[n]}|{view.action_names[a]}"
                  for s, n, a in zip(physical.tolist(), node.tolist(), previous.tolist()))
    pomdp = FinitePOMDP(torch.from_numpy(folded["transition"]).reshape(num_a, size, size),
                        torch.from_numpy(folded["observation"]).reshape(num_a, size, num_o),
                        torch.from_numpy(folded["reward"]).reshape(num_a, size),
                        torch.from_numpy(folded["initial_belief"]), view.discount, names, view.action_names,
                        view.observation_names)
    return InteractiveModel(pomdp, physical, node, previous, other, view.transition.shape[2])


def growl_counter(threshold: int, creak_rule: str) -> PolicyGraph:
    """
    A member of the tiger family of section 7, over the six (growl, creak) observations of the two-agent tiger game.

    Its nodes are the counts d = growls-left minus growls-right, from -threshold to +threshold, starting at 0. It
    listens while |d| < threshold, opens the right door at +threshold (the tiger is believed left) and the left door at
    -threshold, and returns to 0 after opening, whatever it hears then. While it listens, silence moves d by this
    step's growl, and a heard creak is handled by `creak_rule`. Counts are clipped at the thresholds. Node names are
    "t<threshold>.<rule>.d<signed count>". Raises on a threshold below 1 or a rule outside CREAK_RULES.
    """
    laws = _core.growl_counter(threshold, creak_rule)
    return PolicyGraph(torch.from_numpy(laws["action_law"]), torch.from_numpy(laws["successor_law"]),
                       torch.from_numpy(laws["initial_law"]), tuple(laws["names"]))


def tiger_growl_counters() -> tuple[PolicyGraph, ...]:
    """The declared family of section 7 in its fixed order: thresholds 1 to 4, each with the four creak rules."""
    return tuple(growl_counter(threshold, rule) for threshold in GROWL_COUNTER_THRESHOLDS for rule in CREAK_RULES)


@dataclass(frozen=True)
class Level:
    """
    One rung of the nested hierarchy below the modelled agent's own problem (section 2).

    Attributes:
        level: Strategy level l of this agent's model.
        agent: Whose problem this is.
        problem: This agent's decision problem: the paper's noise model at level 0 (its uninformative creaks merged,
            domain/reduction.py), the fold of the other agent's level-(l-1) controller above.
        bracket: At level 0, the certified [L, U] of this problem's V*(b0), of width at most epsilon
            (domain/bounds.py). None above level 0: such a rung is not bracketed here (section 7).
        controller: This agent's compact stationary controller over its own six observations: the model of this
            agent that the other agent folds one level up. Extracted and certified at level 0 (section 6), the best
            member of the declared family above (section 7).
        controller_value: The controller's exact value at b0. At level 0, bracket.upper - controller_value bounds
            its suboptimality; above, an upper bound of the problem from a benchmark file does.
    """

    level: int
    agent: Agent
    problem: FinitePOMDP
    bracket: Bracket | None
    controller: PolicyGraph
    controller_value: float


@dataclass(frozen=True)
class NestedProblem:
    """
    An agent's level-l problem (level >= 1) with the certified levels 0..l-1 that define it.

    Attributes:
        agent: The modelling agent.
        level: l.
        interactive: The fold of the level-(l-1) controller of the other agent into this agent's view.
        below: Levels 0..l-1, alternating agents, the last one the other agent's.
    """

    agent: Agent
    level: int
    interactive: InteractiveModel
    below: tuple[Level, ...]

    @property
    def pomdp(self) -> FinitePOMDP:
        return self.interactive.pomdp


def _certified_level(level: int, agent: Agent, problem: FinitePOMDP, group: Tensor | None, epsilon: float,
                     controller_epsilon: float) -> Level:
    """
    Extract the agent's compact controller from a bracket of width controller_epsilon, evaluate it exactly, and
    certify it with a bracket of width epsilon (sections 2 and 6).
    """
    if controller_epsilon < epsilon:
        raise ValueError(f"controller_epsilon ({controller_epsilon}) must be at least epsilon ({epsilon}).")
    coarse = hsvi(problem, controller_epsilon)
    compact = stationary_graph(problem, AlphaVectorSet(coarse.lower_vectors, coarse.actions),
                               CONTROLLER_PRUNE_FRACTION * controller_epsilon)
    value = float(compact.initial_law @ (evaluate(problem, compact) @ problem.initial_belief))
    bracket = coarse if controller_epsilon == epsilon else hsvi(problem, epsilon)
    controller = expand_observations(compact, group) if group is not None else compact
    return Level(level, agent, problem, bracket, controller, value)


def _family_level(level: int, agent: Agent, problem: FinitePOMDP, family: Sequence[PolicyGraph]) -> Level:
    """
    Section 7: the member of the declared family with the largest exact value at the problem's initial belief. Equal
    values go to the earlier member, so the choice does not depend on anything but the family's order.
    """
    if len(family) == 0:
        raise ValueError(f"level {level} needs a declared family of controllers (section 7).")
    values = [float(member.initial_law @ (evaluate(problem, member) @ problem.initial_belief)) for member in family]
    best = max(range(len(family)), key=lambda k: values[k])
    return Level(level, agent, problem, None, family[best], values[best])


def nested_problem(physics: TwoAgentModel, agent: Agent, level: int, noise: tuple[float, ...], epsilon: float,
                   controller_epsilon: float, initial_previous_action: int,
                   family: Sequence[PolicyGraph]) -> NestedProblem:
    """
    `agent`'s level-`level` problem by the recursion of section 2, bottom-up: level 0 is the noise model of the agent
    at the bottom of the chain, and each level folds the controller of the level below into the other agent's view.
    Level 0 contributes the compact controller extracted at `controller_epsilon`, certified by a bracket of width
    `epsilon` (section 6). Every level above it contributes the best member of `family` (section 7), which a level-1
    problem never reads. The top problem itself is not bracketed here: the benchmark of an experiment brackets it
    once, and training needs only the problem.
    """
    if level < 1:
        raise ValueError(f"a nested problem has level >= 1 (level 0 is noise_model), got {level}.")
    below: list[Level] = []
    for rung in range(level):
        rung_agent = agent if (level - rung) % 2 == 0 else Agent(1 - int(agent))
        view = physics.view(rung_agent)
        if rung == 0:
            lumped = lump_observations(noise_model(view, noise))
            below.append(_certified_level(rung, rung_agent, lumped.model, lumped.group, epsilon, controller_epsilon))
        else:
            folded = fold(view, below[-1].controller, initial_previous_action)
            below.append(_family_level(rung, rung_agent, folded.pomdp, family))
    interactive = fold(physics.view(agent), below[-1].controller, initial_previous_action)
    return NestedProblem(agent, level, interactive, tuple(below))
