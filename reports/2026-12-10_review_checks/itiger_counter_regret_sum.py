# ABSOLUTE PATH: reports/2026-12-10_review_checks/itiger_counter_regret_sum.py
# ==============================================================================
# A13: THE INTERACTIVE TIGER AGENTS' VALUE BY A REGRET SUM AGAINST THE BEST GROWL COUNTER
#      (A2'S IDENTITY WITH THE COUNTER IN PLACE OF THE OPTIMUM; CPU, STORED RUNS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - The Interactive Tiger results compare the learned agents with the reference agent by a paired return gap on one
#      set of episodes. A door opened on another step moves one episode by about +-110, and the episode set alone moves
#      the level-1 planner's gap with a standard deviation of about 1.1 (PROTOCOL "C-x and C-s.2, post hoc": -1.373
#      [-3.509, +0.763] crossed over seeds x episodes for the JEPA planner, against a registered +-0.096). One set of
#      256 or 512 episodes therefore does not show where the learned agents stand.
#    - A2 removed that noise on the canonical Tiger with the exact optimal values. The folds have no exact optimum, only
#      a certified bracket [L, U] and lower-bound vectors. But A8 found that the learned planners play the best
#      node-blind growl counter (99.95% and 99.84% of all steps for the JEPA planners), and a counter's value on the
#      fold is EXACT: it is a finite controller, evaluated by one linear solve (policy_graph.evaluate). With the counter
#      in the optimum's place, A2's identity gives each agent's value with noise only from the steps where it leaves
#      the counter.
#
# 2. The Identity (exact for any history-dependent policy, randomised or not):
#    - The counter c has nodes n (signed counts), a deterministic action pi_c(n) and a deterministic successor
#      delta(n, a, o) for EVERY action a, its own and any other (section 3: after an opening it returns to 0 whatever
#      it hears; while listening the count moves by the growl and the creak rule). Its node is therefore a function of
#      agent i's own history, whatever i did. Along an episode n_0 is the initial node and
#      n_{t+1} = delta(n_t, a_t, o_{t+1}). The identity below holds for any such delta, provided Qc uses the same one.
#    - V[n, s] = evaluate(fold, c) solves V[n, s] = R[pi_c(n), s] + gamma sum_{s', o} T O V[delta(n, pi_c(n), o), s'].
#      For any action a: Qc[n, a, s] = R[a, s] + gamma sum_{s', o} T[a, s, s'] O[a, s', o] V[delta(n, a, o), s'], so
#      Qc[n, pi_c(n)] = V[n] (the evaluation residual, checked on every (n, s) to RESIDUAL_TOLERANCE).
#    - With the exact fold belief b_t of i's history: V^c(b, n) = b . V[n] and Q^c(b, n, a) = b . Qc[n, a]. Because b_t
#      is the exact posterior of h_t and n_{t+1} is a function of (h_t, a_t, o_{t+1}),
#        E[r_t + gamma V^c(b_{t+1}, n_{t+1}) | h_t, a_t] = Q^c(b_t, n_t, a_t)
#      for any policy. Telescoping over the window t < T, with A_t = V^c(b_t, n_t) - Q^c(b_t, n_t, a_t):
#        E[G_T] + gamma^T E[V^c(b_T, n_T)] = V^c(b_0, n_0) - E[sum_{t<T} gamma^t A_t].
#      A_t is exactly 0 wherever the agent takes the counter's action, and is an expectation, not a sampled outcome,
#      where it does not. The noise of a door outcome never enters.
#    - Two estimators per episode:
#        Y = V^c(b_0, n_0) - sum_{t<T} gamma^t A_t
#        X = Y - gamma^T V^c(b_T, n_T)
#      E[Y] is EXACTLY the infinite-horizon value of the composite policy "the agent for the T-step window, then the
#      counter from n_T", a history-dependent policy of agent i. So V*(b0) >= E[Y], and the composite's loss to the
#      optimum lies in [L - E[Y], U - E[Y]] with the certified bracket of the benchmark file, with no truncation term.
#      E[X] = E[G_T], the analysis's window return.
#    - The agent's OWN infinite-horizon value differs from E[Y] by gamma^T E[W_T - V^c(b_T, n_T)], where W_T is its own
#      continuation value. gamma^T = 0.95^100 = 0.0059. This is not bounded here. The certified statement is about the
#      composite; for an agent that plays the counter at nearly every step the two should be close, but that is a
#      reading, not a certificate.
#    - On the window: any policy's window return is at most the optimal window value, so V*_T(b0) - E[G_T^agent] >=
#      E[G_T^reference] - E[G_T^agent], estimated without the door noise by mean X(reference) - mean X(agent) on the
#      same episodes.
#    - Check, as in A2: mean (G - X) must lie within IDENTITY_TOLERANCE_SE standard errors of 0 for every agent, run
#      and set, or the script raises. A wrong belief, a wrong node, a wrong Qc or an off-by-one in the alignment of
#      beliefs, nodes and actions would show here.
#
# 3. The Counter, its Nodes and the Checks of Section 2:
#    - The counter is the first best of the sixteen by exact value in the level's fold (A8's best_counter, copied):
#      t2.restart_from_growl at both levels in A8 (15.3567 at level 1, 12.2262 at level 2).
#    - Its laws must be deterministic (0/1 entries); the script raises otherwise.
#    - delta for the counter's OWN action is the graph's successor law (the Rust controller's, the one evaluate uses).
#      delta for the OTHER actions cannot come from the graph: its rows there are self-loops, a placeholder that never
#      enters its value (a controller never takes them). Followed, they would keep a stale count after the agent
#      opens a door and the tiger is re-placed. Found by a self-test of this draft on 2026-12-12, on scratch episodes:
#      46 of the 90 (n, a, o) rows of t2.restart_from_growl differ from the tracker, every one at an action the counter
#      does not take. So delta for every action is A8's tracker rule (an opening restarts the count at 0; listening
#      moves it by the growl and the creak rule, clipped), as tabulated by successor_table. It must equal the graph's
#      law at (n, pi_c(n), o) for every (n, o), or the script raises; so Qc[n, pi_c(n)] = V[n] still holds exactly.
#      This is also the rule A8's decide used to say what the counter would do on the planner's history, so A8's
#      shares are unaffected.
#    - Two independent checks of the nodes:
#      - on every history of every agent, A8's CountTracker (copied unchanged) run step by step and read through the
#        node names ("t<threshold>.<rule>.d<signed count>") must give the tabulated node at every step;
#      - on the counter's own episodes, the nodes the executed controller held (ControllerAgent, recording) must equal
#        the offline nodes at every step, its actions must equal pi_c(node), and every A_t must vanish to
#        RESIDUAL_TOLERANCE.
#    - V^c(b_0, n_0) on every episode must equal the counter's exact value (A8's expression) to 1e-12.
#
# 4. The Episode Sets (the ruling of 2026-12-12: "both sets"):
#    - Set A, both levels: the C-u.2 analysis's return episodes, 512 episodes on stream RETURN_STREAM of the analysis
#      seed (20261124), as A8's decide builds them (interpretability/analysis.py). The reference agent is
#      ExactBeliefAgent on reference_sets' per-action sets (the analysis's "optimal"); it must reproduce every C-u.2
#      report of the level to REFERENCE_TOLERANCE (A8's check). The counter must reproduce A8's stored node-blind
#      return on these episodes to REFERENCE_TOLERANCE.
#    - Set B, level 1 only: C-x's 256 paired episodes, exactly as paired_episodes.py builds them: BatchedPOMDPEnv(fold,
#      256, 100, 11, CPU) with simulator seed 11 directly (not a stream), returns accumulated as returns +=
#      gamma**t * reward.double(). Its reference agent is paired_episodes.py's ReferenceAgent (copied: the exact filter
#      and the action of the best vector of reference_sets' value set); its returns must equal every level-1 run's
#      paired_seed11.npz["reference"] bit for bit. The learned planner is built as there (search seed 0, agent seed 0)
#      and its returns must equal the run's paired_seed11.npz["learned"] bit for bit at the full size: then the plain
#      gaps on set B ARE C-x's.
#
# 5. The Agents per Run (best.pt, CPU, one thread; nothing is written into the run directory):
#    - The learned planner: on set A as A8's decide (streams PLANNER_STREAM and AGENT_STREAM of the analysis seed,
#      greedy, its own search budget and observation prune), on set B as paired_episodes.py. On set A its CPU decisions
#      may differ from the GPU analysis's at a near-tie (A8, section 4): its mean return is printed beside the report's
#      learned_planner mean, not checked.
#    - The decoded-belief agent with the MLP probe (the ruling's "+0.68" is this agent's, decoder arm, level 2; A8's
#      log): the probe fitted as analyze_beliefs fits the analysis's decoded agents (random fit set: stream 1 of the
#      analysis seed, a uniform agent on stream 6, settings.episodes episodes, the report's mlp_probe_steps; fit_mlp_probe
#      reseeds itself), acting greedily on reference_sets' per-action sets at the decoded belief (DecodedBeliefAgent).
#      Fitted once per run and used on both sets. It is a FRESH DRAW of the analysis's decoded agent, not a replay. The
#      uniform agent that plays the fit set draws from a device-dependent generator (agents/uniform_agent.py,
#      torch.Generator(device=device)), and the C-u.2 analysis ran on the GPU, so the CPU fit set holds other random
#      histories of the same law (found in review, 2026-12-12). Its set-A mean is printed beside the report's
#      decoded_mlp mean, not checked. A8's +0.68 also came from one fit draw per run, so the interval over the ten
#      runs carries the fit-to-fit variation in both.
#    - Order within a run: the planner on set B, then on set A, right after the run is loaded; then the probe fit; then
#      the decoded agent on each set. paired_episodes.py ran nothing but the reference agent between loading a run and
#      its planner, so nothing runs here before the set-B planner that did not run there.
#    - The references (once per level and set): the reference agent of section 4 and the counter itself.
#
# 6. Quantities (`readout`, once, after the references and all forty runs exist), per level, set, arm and agent
#    (learned planner, decoded MLP agent); every interval both Student-t 95% over the ten runs and crossed over runs x
#    episodes (C-q.9's estimator, copied from A2, Satterthwaite's df; the one to cite here, as in PROTOCOL's post hoc
#    of 2026-12-12):
#    - the composite's value E[Y], E[Y] - V^c(b0, n0) (the agent against the counter), and the composite's loss to the
#      optimum: at least L - E[Y] and at most U - E[Y], each with its one-sided 95% bound;
#    - on the window, the agent minus the counter and the agent minus the reference agent, by the regret sum (X) and by
#      the plain return (G), with the per-episode standard deviation of each (the variance reduction);
#    - the largest identity |z|; the share of steps and of episodes off the counter's action;
#    - set A: the replayed mean returns beside the reports' (planner and decoded agent).
#
# 7. Stated Before Any Run (no pass rule):
#    - E1: for the JEPA planners the regret sum's per-episode standard deviation of "agent minus reference agent" is a
#      small fraction of the plain paired gap's (they leave the counter at 0.05-0.16% of steps).
#    - E2: the planners' composites lose at least about 1.1 (level 1) and 1.0 (level 2) to the optimum: the counter is
#      1.196 below L at level 1 and 1.037 below L at level 2, and A8 put the planners 0.07-0.24 below the counter on one
#      set.
#    - E3: no expectation on the sign of the decoder arm's decoded-agent-minus-counter at level 2 (A8's +0.681
#      [+0.466, +0.897] is on one set, whose episode noise at level 2 is not known).
#    - READING. The paper's Interactive Tiger rows take the composite's certified loss and the regret-sum window gaps
#      with their crossed intervals; the plain gaps go beside them. For the decision on A9 (the ruling of 2026-12-12):
#      if the decoder arm's decoded MLP agent minus the counter at level 2 has its crossed interval above 0 by the
#      regret sum, the latent's information about j is usable, and A9 asks why the planner does not use it; if the
#      interval contains 0, A8's +0.68 is not supported, and A9 loses that motivation.
#    - SEEN before this was written: every number of A8 (its log), C-x, its post hoc of 2026-12-12, C-u.2 and C-s.
#      No A13 quantity on set A or set B at any size, and no learned agent's. A self-test of 2026-12-12 played this
#      script's functions on 128 SCRATCH episodes of simulator seed 424242 (not a registered set) with four agents
#      that are not learned: a uniform-random agent (off the counter's action at 68% of steps), the two reference
#      agents and the counter. At both levels the identity held (|z| <= 1.4), the residuals were about 1e-14 and the
#      executed controller's nodes equalled the tabulated ones; it printed those agents' scratch-set means.
#      The rehearsal of 2026-12-12 wrote to a scratch folder and was read for its check and timing fields only:
#      - `references` at the full size: every check of sections 3 and 4 passed, in 98 s at a 0.8 GB peak.
#      - `play` at 8 episodes: level 2, decoder, seed 0 passed. Level 1, JEPA, seed 0 raised the identity check on
#        set A at z = 5.0. For a planner that plays the counter X is nearly constant, while G - X carries the plain
#        return's skew (rare -100 doors), and eight episodes understate its spread.
#      - At 64 episodes the same run passed: |z| <= 1.9 for both agents on both sets, residuals <= 2e-14, and the set-B
#        planner equal to the first 64 rows of the paired file. It took 271 s, beside two other processes on the two
#        CPUs.
#
# 8. Use (from the repository root; one thread, the GPU hidden; time one run first):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 .venv/bin/python \
#          reports/2026-12-10_review_checks/itiger_counter_regret_sum.py references             # seconds to minutes
#      (the same prefix) ... itiger_counter_regret_sum.py play --level 1 --representation jepa --seeds 0,...,9
#                                                       # and the other three arms
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-10_review_checks/itiger_counter_regret_sum.py readout \
#          > reports/2026-12-10_review_checks/itiger_counter_regret_sum.log
#    `play --episodes 8 --out <scratch>` (and `references --out <scratch>`) is a rehearsal: every set and the probe's
#    fit set then hold 8 episodes, and the bit-for-bit check of the planner on set B is printed, not raised. Output
#    under runs/interpretability/review_checks/counter_regret_sum/: references/level<l>_set<A|B>.npz and
#    runs/l<l>_<representation>_seed<k>.npz, written atomically; a file that exists is not written again.
#    Cost (my estimate from A8's decide, 11-16 min per arm of 10 runs at 128 episodes, plus A2's probe fit): about
#    9-12 min per level-1 run (768 episodes) and 6-9 min per level-2 run (512), so 5-7 CPU-hours in all.
# ==============================================================================

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import stats
from torch import Tensor

from ipomdp.agents import PlanningAgent, UniformRandomAgent
from ipomdp.domain import BatchedPOMDPEnv, FinitePOMDP, TigerAction, belief_update, initial_beliefs
from ipomdp.domain.interactive import CREAK_RULES, GROWL_COUNTER_THRESHOLDS, tiger_growl_counters
from ipomdp.domain.multiagent_tiger import Creak
from ipomdp.domain.policy_graph import PolicyGraph, evaluate
from ipomdp.experiments.interactive_analysis import (InteractiveBenchmark, fold_digest, interactive_problem,
                                                     reference_sets)
from ipomdp.experiments.runs import load_trained_run
from ipomdp.interpretability.analysis import DecodedBeliefAgent, ExactBeliefAgent
from ipomdp.interpretability.belief_probe import build_probe_dataset, fit_mlp_probe
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training.rollout import discounted_returns, play_episodes
from ipomdp.training.seeding import stream_seed

CPU = torch.device("cpu")
LEVELS = (1, 2)
ARMS = {1: {"jepa": Path("runs/sweeps/rust_itiger_l1_jepa"), "decoder": Path("runs/sweeps/rust_itiger_l1_decoder")},
        2: {"jepa": Path("runs/sweeps/rust_itiger_l2_jepa"), "decoder": Path("runs/sweeps/rust_itiger_l2_decoder")}}
BENCHMARKS = {1: Path("runs/benchmarks/rust/itiger_level1.pt"), 2: Path("runs/benchmarks/rust/itiger_level2.pt")}
SEEDS = tuple(range(10))
SETS = {1: ("A", "B"), 2: ("A",)}                      # section 4
AGENTS = ("planner", "decoded_mlp")                    # section 5
REFERENCES = ("reference", "counter")
RETURN_STREAM = 5                                      # analyze_beliefs' common stream of the return estimates
PLANNER_STREAM, AGENT_STREAM = 7, 8                    # analyze_interactive_run's streams of the planner and its agent
PROBE_FIT_STREAM, UNIFORM_STREAM = 1, 6                # analyze_beliefs' random fit set and its uniform agent
CONTROLLER_STREAM = 31                                 # A8's (the counter is deterministic; the stream draws nothing)
PAIRED_SEED, PAIRED_EPISODES, PAIRED_STEPS = 11, 256, 100   # paired_episodes.py
PAIRED_FILE = f"paired_seed{PAIRED_SEED}.npz"
FULL_EPISODES = 512                                    # the C-u.2 analysis's episodes per set (InteractiveAnalysisSettings)
REFERENCE_TOLERANCE = 1e-9                             # A8's
RESIDUAL_TOLERANCE = 1e-9                              # section 3: evaluate's solution against its own equations
IDENTITY_TOLERANCE_SE = 5.0                            # the repository's tolerance for statistical checks
OUT = Path("runs/interpretability/review_checks/counter_regret_sum")
A8_LEVELS = Path("runs/interpretability/review_checks/no_tom_reference")   # A8's level<l>.json (section 4)
LISTEN = int(TigerAction.LISTEN)
# The growl counters in tiger_growl_counters' order, and their names (domain/interactive.py, section 7); as A8.
COUNTERS = tuple((threshold, rule) for threshold in GROWL_COUNTER_THRESHOLDS for rule in CREAK_RULES)
COUNTER_NAMES = tuple(f"t{threshold}.{rule}" for threshold, rule in COUNTERS)
QUANTITIES = ("G", "X", "Y", "advantage_sum", "truncation", "off_steps")


# ---------------------------------------------------------------------------------------------------------------------
# Agents. CountTracker and best_counter are A8's (itiger_no_tom_reference.py), copied unchanged; scripts do not import
# each other. RecordingController is A8's ControllerAgent with the node it holds recorded at every step. ValueSetAgent
# is paired_episodes.py's ReferenceAgent with a batch size, so that play_episodes accepts it.
# ---------------------------------------------------------------------------------------------------------------------

class CountTracker:
    """
    A growl counter that reads any history (A8, section 4): the count of left minus right growls since the last opening.
    It listens while the count is inside its threshold and opens the door away from the growls at it.
    """

    def __init__(self, threshold: int, rule: str, batch_size: int):
        self.threshold, self.rule, self.batch_size = threshold, rule, batch_size
        self.count = torch.zeros(batch_size, dtype=torch.int64)

    def reset(self, initial_observation: Tensor | None) -> None:
        if initial_observation is not None:
            raise ValueError("A FinitePOMDP emits no initial observation.")
        self.count = torch.zeros(self.batch_size, dtype=torch.int64)

    def act(self) -> Tensor:
        action = torch.full_like(self.count, LISTEN)
        action[self.count >= self.threshold] = int(TigerAction.OPEN_RIGHT)       # growls on the left: the tiger is left
        action[self.count <= -self.threshold] = int(TigerAction.OPEN_LEFT)
        return action

    def update(self, action: Tensor, observation: Tensor) -> None:
        # Observations are growl-major, creak-minor (domain/multiagent_tiger.py, OBSERVATIONS).
        action, observation = action.cpu().long(), observation.cpu().long()
        growl = 1 - 2 * (observation // len(Creak))                              # +1 on the left, -1 on the right
        creaked = observation % len(Creak) != int(Creak.SILENCE)
        in_silence = self.count + growl
        after_creak = {"ignore": in_silence, "restart": torch.zeros_like(growl), "restart_from_growl": growl,
                       "one_step_back": self.count - self.count.sign() + growl}[self.rule]
        moved = torch.where(creaked, after_creak, in_silence).clamp(-self.threshold, self.threshold)
        self.count = torch.where(action == LISTEN, moved, torch.zeros_like(moved))


class RecordingController:
    """A8's ControllerAgent (a node per row, its action law, its successor law on (a, o)), recording the node it holds."""

    def __init__(self, graph: PolicyGraph, batch_size: int, seed: int):
        self.graph, self.batch_size = graph, batch_size
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.node: Tensor | None = None
        self.nodes: list[Tensor] = []

    def _draw(self, laws: Tensor) -> Tensor:
        return torch.multinomial(laws, 1, generator=self.generator).squeeze(1)

    def reset(self, initial_observation: Tensor | None) -> None:
        if initial_observation is not None:
            raise ValueError("A FinitePOMDP emits no initial observation.")
        self.node = self._draw(self.graph.initial_law.unsqueeze(0).expand(self.batch_size, -1).contiguous())
        self.nodes = []

    def act(self) -> Tensor:
        self.nodes.append(self.node.clone())
        self.action = self._draw(self.graph.action_law[self.node])
        return self.action

    def update(self, action: Tensor, observation: Tensor) -> None:
        action, observation = action.cpu(), observation.cpu()
        if not bool(torch.equal(action, self.action)):
            raise RuntimeError("the environment stepped an action the controller did not choose.")
        self.node = self._draw(self.graph.successor_law[self.node, action, observation])


class ValueSetAgent:
    """paired_episodes.py's ReferenceAgent: the exact filter of the fold and the action of the best vector of a set."""

    def __init__(self, model: FinitePOMDP, value_function, batch_size: int):
        self.model, self.value_function, self.batch_size, self.state = model, value_function, batch_size, None

    def reset(self, initial_observation) -> None:
        if initial_observation is not None:
            raise ValueError("A FinitePOMDP emits no initial observation.")
        self.state = self.model.initial_belief.expand(self.batch_size, -1).clone()

    def act(self):
        return self.value_function.greedy_action(self.state)

    def update(self, action, observation) -> None:
        self.state = belief_update(self.model, self.state, action, observation)


def best_counter(fold: FinitePOMDP) -> tuple[int, list[float]]:
    """A8, section 2a: every growl counter's exact value in `fold`, and the index of the first largest one."""
    values = []
    for name, graph in zip(COUNTER_NAMES, tiger_growl_counters(), strict=True):
        if not graph.node_names[0].startswith(f"{name}.d"):
            raise RuntimeError(f"tiger_growl_counters holds {graph.node_names[0]} where {name} was expected.")
        values.append(float(graph.initial_law @ (evaluate(fold, graph) @ fold.initial_belief)))
    return max(range(len(values)), key=values.__getitem__), values


# ---------------------------------------------------------------------------------------------------------------------
# Section 2 and 3: the counter's exact values, its Q vectors, its nodes along any history, and the per-episode terms.
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Counter:
    """The best counter of a fold with everything section 2 needs; float64 throughout."""

    index: int
    name: str
    graph: PolicyGraph
    values: Tensor         # V[n, s], (N, S)
    q: Tensor              # Qc[n, a, s], (N, A, S)
    policy: Tensor         # pi_c(n), (N,) int64
    successor: Tensor      # delta(n, a, o), (N, A, O) int64
    initial: int           # n_0
    node_of_count: dict[int, int]
    value_b0: float        # the counter's exact value in the fold (A8's expression)
    residual: float        # max over (n, s) of |Qc[n, pi_c(n), s] - V[n, s]|


def _deterministic(law: Tensor, name: str) -> Tensor:
    if not bool(((law == 0.0) | (law == 1.0)).all()) or not bool((law.sum(-1) == 1.0).all()):
        raise RuntimeError(f"the counter's {name} law is not deterministic; section 2 needs a deterministic counter.")
    return law.argmax(-1)


def successor_table(index: int, graph: PolicyGraph, policy: Tensor, node_of_count: dict[int, int]) -> Tensor:
    """
    Section 3: delta(n, a, o) for every action by A8's tracker rule, checked against the graph's own successor law at
    the counter's own action pi_c(n) for every (n, o). The graph's rows for the other actions are self-loops, a
    placeholder that never enters its value (found by the self-test of 2026-12-12); they are not used.
    """
    threshold, rule = COUNTERS[index]
    num_nodes, num_actions, num_observations = graph.successor_law.shape[:3]
    table = torch.empty(num_nodes, num_actions, num_observations, dtype=torch.int64)
    for count, node in node_of_count.items():
        for action in range(num_actions):
            tracker = CountTracker(threshold, rule, num_observations)
            tracker.count = torch.full((num_observations,), count, dtype=torch.int64)
            tracker.update(torch.full((num_observations,), action, dtype=torch.int64), torch.arange(num_observations))
            table[node, action] = torch.tensor([node_of_count[int(c)] for c in tracker.count])
    graph_successor = _deterministic(graph.successor_law, "successor")
    nodes = torch.arange(num_nodes)
    if not bool(torch.equal(table[nodes, policy], graph_successor[nodes, policy])):
        raise RuntimeError(f"{COUNTER_NAMES[index]}: A8's tracker rule and the graph's successor law differ at the "
                           "counter's own action (section 3).")
    return table


def counter_of(fold: FinitePOMDP) -> Counter:
    best, values_all = best_counter(fold)
    graph = tiger_growl_counters()[best]
    values = evaluate(fold, graph)                                                 # (N, S)
    num_nodes = values.shape[0]
    policy = _deterministic(graph.action_law, "action")
    initial = int(_deterministic(graph.initial_law.unsqueeze(0), "initial")[0])
    node_of_count = {}
    for index, node_name in enumerate(graph.node_names):
        prefix, count = node_name.rsplit(".d", 1)
        if prefix != COUNTER_NAMES[best]:
            raise RuntimeError(f"node {node_name} does not belong to {COUNTER_NAMES[best]}.")
        node_of_count[int(count)] = index
    successor = successor_table(best, graph, policy, node_of_count)               # (N, A, O)
    # Qc[n, a, s] = R[a, s] + gamma sum_{s'} T[a, s, s'] sum_o O[a, s', o] V[delta(n, a, o), s'].
    eta = torch.nn.functional.one_hot(successor, num_nodes).double()              # (N, A, O, N')
    successor_values = torch.einsum("naom,mt->naot", eta, values)                 # (N, A, O, S')
    expected = torch.einsum("ato,naot->nat", fold.observation, successor_values)   # (N, A, S')
    q = fold.reward.unsqueeze(0) + fold.discount * torch.einsum("ast,nat->nas", fold.transition, expected)
    nodes = torch.arange(num_nodes)
    residual = float((q[nodes, policy] - values).abs().max())
    if residual > RESIDUAL_TOLERANCE:
        raise RuntimeError(f"Qc at the counter's own action differs from its value by {residual:.3g} (section 2).")
    value_b0 = float(graph.initial_law @ (values @ fold.initial_belief))
    if value_b0 != values_all[best]:
        raise RuntimeError("the counter's value differs from best_counter's (section 3).")
    return Counter(best, COUNTER_NAMES[best], graph, values, q, policy, successor, initial, node_of_count, value_b0,
                   residual)


def counter_nodes(counter: Counter, actions: Tensor, observations: Tensor) -> Tensor:
    """n_0 .. n_T along each history from the tabulated delta, checked step by step against A8's CountTracker (section 3)."""
    batch, steps = actions.shape
    nodes = torch.empty(batch, steps + 1, dtype=torch.int64)
    nodes[:, 0] = counter.initial
    threshold, rule = COUNTERS[counter.index]
    tracker = CountTracker(threshold, rule, batch)
    tracker.reset(None)
    lookup = torch.full((2 * threshold + 1,), -1, dtype=torch.int64)
    for count, index in counter.node_of_count.items():
        lookup[count + threshold] = index
    if bool((lookup < 0).any()) or int(lookup[threshold]) != counter.initial:
        raise RuntimeError(f"{counter.name}: its node names do not cover the counts -{threshold}..{threshold} with 0 first.")
    for t in range(steps):
        nodes[:, t + 1] = counter.successor[nodes[:, t], actions[:, t], observations[:, t]]
        tracker.update(actions[:, t], observations[:, t])
        if not bool(torch.equal(lookup[tracker.count + threshold], nodes[:, t + 1])):
            raise RuntimeError(f"{counter.name}: A8's CountTracker and the graph's successor law disagree at step {t + 1} "
                               "(section 3).")
    return nodes


def episode_terms(fold: FinitePOMDP, counter: Counter, actions: Tensor, observations: Tensor, rewards: Tensor,
                  paired_sum: bool) -> tuple[dict[str, Tensor], Tensor, float]:
    """
    Section 2 for a batch of episodes (actions, observations, rewards of shape (B, T); observations[:, t] is o_{t+1}):
    per episode G, X, Y, the discounted advantage sum, the truncation term and the steps off the counter's action,
    float64 of shape (B,); the nodes (B, T + 1); the largest residual at a visited (b_t, n_t).
    G is accumulated as paired_episodes.py does (paired_sum, set B) or by discounted_returns (set A), so that each set's
    returns are bit-identical to the files they are checked against.
    """
    actions, observations = actions.cpu().long(), observations.cpu().long()
    batch, steps = actions.shape
    belief = initial_beliefs(fold, batch, CPU)
    beliefs = [belief]
    for t in range(steps):
        belief = belief_update(fold, belief, actions[:, t], observations[:, t])
        beliefs.append(belief)
    stacked = torch.stack(beliefs, 1).double()                                     # (B, T + 1, S)
    nodes = counter_nodes(counter, actions, observations)
    v = (counter.values[nodes] * stacked).sum(-1)                                  # V^c(b_t, n_t), (B, T + 1)
    if float((v[:, 0] - counter.value_b0).abs().max()) > 1e-12:
        raise RuntimeError("V^c(b_0, n_0) differs from the counter's exact value (section 3).")
    q_taken = (counter.q[nodes[:, :steps], actions] * stacked[:, :steps]).sum(-1)  # Q^c(b_t, n_t, a_t)
    own = counter.policy[nodes[:, :steps]]
    q_own = (counter.q[nodes[:, :steps], own] * stacked[:, :steps]).sum(-1)
    residual = float((q_own - v[:, :steps]).abs().max())
    weights = fold.discount ** torch.arange(steps, dtype=torch.float64)
    advantage_sum = ((v[:, :steps] - q_taken) * weights).sum(1)
    if paired_sum:
        returns = torch.zeros(batch, dtype=torch.float64)
        for t in range(steps):
            returns += fold.discount ** t * rewards[:, t].double()
    else:
        returns = discounted_returns(rewards.cpu(), fold.discount)
    terms = {"G": returns, "Y": counter.value_b0 - advantage_sum, "advantage_sum": advantage_sum,
             "truncation": fold.discount ** steps * v[:, steps], "off_steps": (actions != own).sum(1).double()}
    terms["X"] = terms["Y"] - terms["truncation"]
    return terms, nodes, residual


def identity_z(terms: dict[str, Tensor]) -> float:
    """Section 2's check: mean (G - X) in standard errors (E[G - X] = 0 for any policy)."""
    difference = terms["G"] - terms["X"]
    se = float(difference.std()) / math.sqrt(len(difference))
    if not se > 0.0:                                   # a constant difference: no z, and a NaN must not pass the check
        raise RuntimeError(f"G - X is constant over the episodes (mean {float(difference.mean()):.3g}); section 2's check "
                           "needs a non-zero standard error.")
    return float(difference.mean()) / se


# ---------------------------------------------------------------------------------------------------------------------
# Plays.
# ---------------------------------------------------------------------------------------------------------------------

def _commit() -> str:
    return subprocess.run(["git", "log", "-1", "--format=%H"], check=True, capture_output=True, text=True).stdout.strip()


def _save(path: Path, arrays: dict[str, np.ndarray], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, path)


def _env_cfg(level: int):
    """The env section of the level's first JEPA run: the parameters the folds were trained and analysed with (A8)."""
    cfg = OmegaConf.load(ARMS[level]["jepa"] / "seed0" / ".hydra" / "config.yaml").env
    if cfg.name != "itiger" or int(cfg.level) != level:
        raise ValueError(f"{ARMS[level]['jepa']} is not an itiger level-{level} sweep.")
    if int(cfg.max_steps) != PAIRED_STEPS:
        raise ValueError(f"the window is {cfg.max_steps} steps, set B's {PAIRED_STEPS}.")
    return cfg


def _report(level: int, representation: str, seed: int) -> dict:
    return json.loads((ARMS[level][representation] / f"seed{seed}" / "analysis" / "report.json").read_text())


def _sizes(episodes: int) -> dict[str, int]:
    """Episodes per set and in the probe's fit set: the registered sizes, or `episodes` everywhere in a rehearsal."""
    if episodes == FULL_EPISODES:
        return {"A": FULL_EPISODES, "B": PAIRED_EPISODES, "fit": FULL_EPISODES}
    if not 1 <= episodes <= PAIRED_EPISODES:
        raise ValueError(f"a rehearsal plays 1 to {PAIRED_EPISODES} episodes, got {episodes}.")
    return {"A": episodes, "B": episodes, "fit": episodes}


def _env(fold: FinitePOMDP, episode_set: str, episodes: int, analysis_seed: int) -> BatchedPOMDPEnv:
    seed = stream_seed(analysis_seed, RETURN_STREAM) if episode_set == "A" else PAIRED_SEED
    return BatchedPOMDPEnv(fold, episodes, PAIRED_STEPS, seed, CPU)


def _flat(arrays: dict[str, np.ndarray], prefix: str, terms: dict[str, Tensor]) -> None:
    for quantity in QUANTITIES:
        arrays[f"{prefix}__{quantity}"] = terms[quantity].numpy()


def references(levels: list[int], out: Path) -> None:
    """Sections 3 and 4: the counter and the reference agent on every set of a level, with all their checks."""
    torch.set_num_threads(1)
    commit = _commit()
    for level in levels:
        env_cfg = _env_cfg(level)
        fold = interactive_problem(env_cfg).pomdp
        benchmark = InteractiveBenchmark.load(BENCHMARKS[level])
        value, per_action = reference_sets(benchmark, fold)                       # raises on a digest mismatch
        counter = counter_of(fold)
        reports = {(rep, seed): _report(level, rep, seed) for rep in ARMS[level] for seed in SEEDS}
        settings = {(r["settings"]["seed"], r["settings"]["episodes"]) for r in reports.values()}
        if len(settings) != 1:
            raise ValueError(f"level {level}: the runs were analysed with different settings {settings}.")
        analysis_seed, episodes = settings.pop()
        if episodes != FULL_EPISODES:
            raise ValueError(f"level {level}: the analysis played {episodes} episodes, not {FULL_EPISODES}.")
        for episode_set in SETS[level]:
            path = out / "references" / f"level{level}_set{episode_set}.npz"
            if path.exists():
                print(f"{path} exists; not played again", flush=True)
                continue
            start = time.time()
            n = FULL_EPISODES if episode_set == "A" else PAIRED_EPISODES
            reference_agent = (ExactBeliefAgent(fold, per_action, n, CPU) if episode_set == "A"
                               else ValueSetAgent(fold, value, n))
            controller = RecordingController(counter.graph, n, stream_seed(analysis_seed, CONTROLLER_STREAM))
            arrays, meta = {}, {"level": level, "set": episode_set, "commit": commit, "episodes": n,
                                "analysis_seed": analysis_seed, "counter": counter.name, "counter_value": counter.value_b0,
                                "lower": benchmark.lower, "upper": benchmark.upper, "fold_states": fold.num_states,
                                "evaluation_residual": counter.residual, "identity_z": {}, "visited_residual": {}}
            for name, agent in (("reference", reference_agent), ("counter", controller)):
                batch = play_episodes(_env(fold, episode_set, n, analysis_seed), agent)[0]
                terms, nodes, residual = episode_terms(fold, counter, batch.actions, batch.observations, batch.rewards,
                                                       paired_sum=episode_set == "B")
                z = identity_z(terms)
                if abs(z) > IDENTITY_TOLERANCE_SE:
                    raise RuntimeError(f"level {level} set {episode_set} {name}: mean G - X is {z:.1f} standard errors "
                                       "from 0 (section 2).")
                meta["identity_z"][name], meta["visited_residual"][name] = z, residual
                _flat(arrays, name, terms)
                if name == "counter":
                    held = torch.stack(controller.nodes, 1)
                    if not bool(torch.equal(held, nodes[:, :-1])):
                        raise RuntimeError(f"level {level} set {episode_set}: the executed controller's nodes differ from "
                                           "the offline nodes (section 3).")
                    if (float(terms["off_steps"].max()) != 0.0
                            or float(terms["advantage_sum"].abs().max()) > RESIDUAL_TOLERANCE / (1.0 - fold.discount)):
                        raise RuntimeError(f"level {level} set {episode_set}: the counter left its own action or its "
                                           "advantages do not vanish (section 3).")
            # Section 4: the reproductions.
            reference_g = arrays["reference__G"]
            if episode_set == "A":
                stored = {r["reference"]["returns"]["optimal"]["mean"] for r in reports.values()}
                if len(stored) != 1 or abs(float(reference_g.mean()) - stored.pop()) > REFERENCE_TOLERANCE:
                    raise RuntimeError(f"level {level}: the reference agent does not reproduce the C-u.2 reports; these "
                                       "are not their episodes (section 4).")
                a8 = json.loads((A8_LEVELS / f"level{level}.json").read_text())["episodes"]["blind"]
                if abs(float(arrays["counter__G"].mean()) - a8) > REFERENCE_TOLERANCE:
                    raise RuntimeError(f"level {level}: the counter does not reproduce A8's node-blind return (section 4).")
            else:
                for rep in ARMS[level]:
                    for seed in SEEDS:
                        paired = np.load(ARMS[level][rep] / f"seed{seed}" / PAIRED_FILE)
                        if str(paired["benchmark"]) != str(BENCHMARKS[level]) or not np.array_equal(paired["reference"],
                                                                                                    reference_g):
                            raise RuntimeError(f"level {level} {rep} seed {seed}: the reference agent does not reproduce "
                                               f"{PAIRED_FILE} bit for bit (section 4).")
            meta["seconds"] = time.time() - start
            _save(path, arrays, meta)
            print(f"level {level} set {episode_set}: references done in {meta['seconds']:.0f} s; every check passed "
                  "(values are read once, by readout)", flush=True)


def play(level: int, representation: str, seeds: list[int], episodes: int, out: Path) -> None:
    """Section 5: per run, the learned planner and the decoded MLP agent on every set of the level."""
    torch.set_num_threads(1)
    sizes = _sizes(episodes)
    if (episodes == FULL_EPISODES) != (out == OUT):
        raise ValueError(f"{OUT} holds the registered size ({FULL_EPISODES} episodes) and nothing else.")
    commit = _commit()
    env_cfg = _env_cfg(level)
    fold = interactive_problem(env_cfg).pomdp
    _, per_action = reference_sets(InteractiveBenchmark.load(BENCHMARKS[level]), fold)
    counter = counter_of(fold)
    for seed in seeds:
        path = out / "runs" / f"l{level}_{representation}_seed{seed}.npz"
        if path.exists():
            print(f"{path} exists; not played again", flush=True)
            continue
        start = time.time()
        run_dir = ARMS[level][representation] / f"seed{seed}"
        report = _report(level, representation, seed)
        analysis_seed, probe_steps = report["settings"]["seed"], report["settings"]["mlp_probe_steps"]
        trained = load_trained_run(run_dir, CPU)
        if fold_digest(trained.setup.domain) != fold_digest(fold):
            raise ValueError(f"{run_dir} was trained on another fold.")
        model, mcts, acting_filter = trained.run.eval_agent.model, trained.cfg.mcts, trained.run.acting_filter
        meta = {"level": level, "representation": representation, "seed": seed, "commit": commit, "episodes": sizes,
                "checkpoint_collection": trained.checkpoint_collection, "counter": counter.name,
                "analysis_seed": analysis_seed,
                "report_means": {"planner": report["reference"]["returns"]["learned_planner"]["mean"],
                                 "decoded_mlp": report["reference"]["returns"]["decoded_mlp"]["mean"]},
                "identity_z": {}, "visited_residual": {}, "seconds": {}, "set_b_planner_reproduced": None}
        arrays: dict[str, np.ndarray] = {}

        def record(episode_set: str, name: str, agent) -> None:
            agent_start = time.time()
            batch = play_episodes(_env(fold, episode_set, sizes[episode_set], analysis_seed), agent)[0]
            terms, _, residual = episode_terms(fold, counter, batch.actions, batch.observations, batch.rewards,
                                               paired_sum=episode_set == "B")
            z = identity_z(terms)
            if abs(z) > IDENTITY_TOLERANCE_SE:
                raise RuntimeError(f"level {level} {representation} seed {seed} set {episode_set} {name}: mean G - X is "
                                   f"{z:.1f} standard errors from 0 (section 2).")
            key = f"{episode_set}/{name}"
            meta["identity_z"][key], meta["visited_residual"][key] = z, residual
            meta["seconds"][key] = time.time() - agent_start
            _flat(arrays, f"{episode_set}__{name}", terms)

        # The planners first, set B before set A, right after loading the run: paired_episodes.py played its planner
        # with nothing in between but the reference agent, so nothing here runs before set B that it did not run.
        for episode_set in sorted(SETS[level], reverse=True):
            search_seed, agent_seed = ((stream_seed(analysis_seed, PLANNER_STREAM), stream_seed(analysis_seed, AGENT_STREAM))
                                       if episode_set == "A" else (0, 0))
            record(episode_set, "planner", PlanningAgent(
                model, BeliefTreeSearch(model, mcts.num_simulations, mcts.c_puct, mcts.dirichlet_alpha,
                                        dirichlet_epsilon=0.0, seed=search_seed, observation_prune=mcts.observation_prune),
                sizes[episode_set], temperature=0.0, seed=agent_seed, device=CPU))
            if episode_set == "B":
                n = sizes["B"]
                stored = np.load(run_dir / PAIRED_FILE)["learned"]
                same = bool(np.array_equal(stored[:n], arrays["B__planner__G"]))
                meta["set_b_planner_reproduced"] = same
                if n == PAIRED_EPISODES and not same:
                    raise RuntimeError(f"level {level} {representation} seed {seed}: the planner does not reproduce "
                                       f"{PAIRED_FILE} bit for bit; these are not C-x's plays (section 4).")
                if n != PAIRED_EPISODES:
                    print(f"  rehearsal: set B planner equals the first {n} rows of {PAIRED_FILE}: {same} (not checked "
                          "at this size)", flush=True)
        # Section 5: the MLP probe as analyze_beliefs fits the decoded agents' (random fit set; fit_mlp_probe reseeds).
        fit_start = time.time()
        fit_env = BatchedPOMDPEnv(fold, sizes["fit"], PAIRED_STEPS, stream_seed(analysis_seed, PROBE_FIT_STREAM), CPU)
        uniform = UniformRandomAgent(fold.num_actions, sizes["fit"], stream_seed(analysis_seed, UNIFORM_STREAM), CPU)
        probe = fit_mlp_probe(build_probe_dataset(fold, acting_filter, play_episodes(fit_env, uniform)[0]),
                              steps=probe_steps)
        meta["seconds"]["probe_fit"] = time.time() - fit_start
        for episode_set in SETS[level]:
            record(episode_set, "decoded_mlp", DecodedBeliefAgent(acting_filter, probe, per_action, fold.num_actions,
                                                                  fold.num_observations, sizes[episode_set]))
        meta["seconds"]["run"] = time.time() - start
        _save(path, arrays, meta)
        print(f"level {level} {representation} seed {seed}: {meta['seconds']['run']:.0f} s (probe fit "
              f"{meta['seconds']['probe_fit']:.0f} s; values are read once, by readout)", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Readout (section 6).
# ---------------------------------------------------------------------------------------------------------------------

def _student(values: np.ndarray) -> tuple[float, float, float]:
    """Mean, Student-t 95% two-sided half-width and one-sided 95% half-width over runs."""
    x = np.asarray(values, dtype=np.float64)
    se = x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * se), float(stats.t.ppf(0.95, len(x) - 1) * se)


def _crossed(table: np.ndarray) -> dict[str, float]:
    """Runs (rows) by episodes (columns), two crossed random factors without replication (PROTOCOL C-q.9; A2's copy)."""
    runs, columns = table.shape
    grand, row_means, column_means = table.mean(), table.mean(axis=1), table.mean(axis=0)
    ms_run = columns * ((row_means - grand) ** 2).sum() / (runs - 1)
    ms_col = runs * ((column_means - grand) ** 2).sum() / (columns - 1)
    residual = table - row_means[:, None] - column_means[None, :] + grand
    df_res = (runs - 1) * (columns - 1)
    ms_res = (residual ** 2).sum() / df_res
    variance = (ms_run + ms_col - ms_res) / (runs * columns)
    out = {"mean": float(grand), "sd_run": math.sqrt(max((ms_run - ms_res) / columns, 0.0)),
           "sd_episode": math.sqrt(max((ms_col - ms_res) / runs, 0.0)), "sd_res": math.sqrt(ms_res),
           "half": float("nan"), "one_sided": float("nan"), "df": float("nan")}
    if variance > 0:
        df = (ms_run + ms_col - ms_res) ** 2 / (ms_run ** 2 / (runs - 1) + ms_col ** 2 / (columns - 1) + ms_res ** 2 / df_res)
        se = math.sqrt(variance)
        out.update(half=float(stats.t.ppf(0.975, df) * se), one_sided=float(stats.t.ppf(0.95, df) * se), df=float(df))
    return out


def _both(table: np.ndarray, digits: int = 3) -> str:
    """The Student-t interval over the run means and the crossed interval of a runs x episodes table."""
    mean, half, _ = _student(table.mean(axis=1))
    c = _crossed(table)
    crossed = (f"[{c['mean'] - c['half']:+.{digits}f}, {c['mean'] + c['half']:+.{digits}f}] (df {c['df']:.0f})"
               if not math.isnan(c["half"]) else "[variance of the grand mean estimated at or below 0]")
    return (f"{mean:+.{digits}f}; Student-t over runs [{mean - half:+.{digits}f}, {mean + half:+.{digits}f}]; "
            f"crossed runs x episodes {crossed}")


def _load(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    data = np.load(path)
    return {key: data[key] for key in data.files if key != "meta"}, json.loads(str(data["meta"]))


def _read_all() -> tuple[dict, dict]:
    """Section 6: every file, checked before anything is printed."""
    reference_paths = {(level, s): OUT / "references" / f"level{level}_set{s}.npz" for level in LEVELS for s in SETS[level]}
    run_paths = {(level, rep, seed): OUT / "runs" / f"l{level}_{rep}_seed{seed}.npz"
                 for level in LEVELS for rep in ARMS[level] for seed in SEEDS}
    missing = [p for p in (*reference_paths.values(), *run_paths.values()) if not p.exists()]
    if missing:
        raise SystemExit(f"not read: {len(missing)} files are missing, the first {missing[0]}")
    refs = {key: _load(path) for key, path in reference_paths.items()}
    runs = {key: _load(path) for key, path in run_paths.items()}
    for (level, rep, seed), (_, meta) in runs.items():
        if meta["episodes"] != _sizes(FULL_EPISODES) or meta["counter"] != refs[(level, "A")][1]["counter"]:
            raise SystemExit(f"not read: level {level} {rep} seed {seed} was played at another size or counter")
        if level == 1 and meta["set_b_planner_reproduced"] is not True:
            raise SystemExit(f"not read: level 1 {rep} seed {seed} does not reproduce C-x's planner on set B")
    return refs, runs


def readout() -> None:
    refs, runs = _read_all()
    print("A13: the Interactive Tiger agents' value by a regret sum against the best growl counter (module header). "
          "Composite = the agent for the 100-step window, then the counter; its value is certified against the bracket. "
          "Window quantities: X = regret sum, G = plain return.")
    for level in LEVELS:
        for episode_set in SETS[level]:
            ref, meta = refs[(level, episode_set)]
            lower, upper, value_b0 = meta["lower"], meta["upper"], meta["counter_value"]
            label = ("set A: C-u.2's analysis episodes" if episode_set == "A" else "set B: C-x's paired episodes")
            print(f"\n=== level {level}, {label} ({meta['episodes']} episodes; fold of {meta['fold_states']} states; "
                  f"references at {meta['commit'][:7]})")
            print(f"  bracket of V*(b0) [{lower:.4f}, {upper:.4f}]; counter {meta['counter']}, exact value {value_b0:.4f}, "
                  f"below the optimum by [{lower - value_b0:.4f}, {upper - value_b0:.4f}]; evaluation residual "
                  f"{meta['evaluation_residual']:.2g}")
            print(f"  reference agent: G {ref['reference__G'].mean():.3f} (reproduced), X {ref['reference__X'].mean():.3f}, "
                  f"steps off the counter's action {100 * ref['reference__off_steps'].sum() / (meta['episodes'] * PAIRED_STEPS):.2f}%; "
                  f"counter: G {ref['counter__G'].mean():.3f}, X {ref['counter__X'].mean():.3f}; identity z "
                  f"{meta['identity_z']}")
            for rep in ARMS[level]:
                group = [runs[(level, rep, seed)] for seed in SEEDS]
                for agent in AGENTS:
                    prefix = f"{episode_set}__{agent}"
                    table = {q: np.stack([arrays[f"{prefix}__{q}"] for arrays, _ in group]) for q in QUANTITIES}
                    print(f"\n  {rep} {agent} (ten runs)")
                    y_mean, _, y_one = _student(table["Y"].mean(axis=1))
                    c = _crossed(table["Y"])
                    print(f"    composite value E[Y]: {_both(table['Y'])}")
                    print(f"    composite minus the counter, E[Y] - V^c(b0): {_both(table['Y'] - value_b0)}")
                    bound = (f"at least {lower - c['mean'] - c['one_sided']:.3f} and at most {upper - c['mean'] + c['one_sided']:.3f}"
                             if not math.isnan(c["one_sided"]) else "(crossed variance at or below 0)")
                    print(f"    composite's loss to the optimum: [{lower - y_mean:.3f}, {upper - y_mean:.3f}] at the mean; "
                          f"one-sided 95% crossed: {bound}; Student-t over runs: at least {lower - y_mean - y_one:.3f}")
                    print(f"      per run, L - E[Y]: {np.round(lower - table['Y'].mean(axis=1), 3).tolist()}")
                    for other in REFERENCES:
                        for q in ("X", "G"):
                            diff = table[q] - ref[f"{other}__{q}"][None, :]
                            name = "regret sum" if q == "X" else "plain return"
                            pooled_sd = math.sqrt(float(diff.var(axis=1, ddof=1).mean()))   # over runs, as A2 pools
                            print(f"    window, minus the {other} agent, {name:<12}: {_both(diff)}; per-episode sd "
                                  f"{pooled_sd:.3f}")
                    z = max(abs(m["identity_z"][f"{episode_set}/{agent}"]) for _, m in group)
                    off = table["off_steps"]
                    print(f"    identity largest |z| {z:.2f}; steps off the counter's action "
                          f"{100 * off.sum() / (off.size * PAIRED_STEPS):.3f}%; episodes with one {100 * (off > 0).mean():.1f}%")
                    if episode_set == "A":
                        gap = [float(arrays[f"{prefix}__G"].mean()) - m["report_means"][agent] for arrays, m in group]
                        print(f"    replayed mean G minus the report's (CPU against the GPU analysis; not checked): "
                              f"largest |diff| {max(abs(x) for x in gap):.4f}, per run {np.round(gap, 4).tolist()}")
    cost = {level: np.mean([m["seconds"]["run"] for (run_level, _, _), (_, m) in runs.items() if run_level == level])
            for level in LEVELS}
    print(f"\ncost: {cost[1] / 60:.1f} min per level-1 run, {cost[2] / 60:.1f} min per level-2 run (one CPU thread)")


def main() -> None:
    parser = argparse.ArgumentParser(description="A13: regret sum against the best growl counter (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("references")
    r.add_argument("--levels", type=lambda text: [int(k) for k in text.split(",")], default=list(LEVELS))
    r.add_argument("--out", type=Path, default=OUT)
    p = sub.add_parser("play")
    p.add_argument("--level", type=int, required=True, choices=LEVELS)
    p.add_argument("--representation", required=True, choices=("jepa", "decoder"))
    p.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    p.add_argument("--episodes", type=int, default=FULL_EPISODES)
    p.add_argument("--out", type=Path, default=OUT)
    sub.add_parser("readout")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): this analysis runs on the CPU (section 8).")
    if args.command == "references":
        references(args.levels, args.out)
    elif args.command == "play":
        play(args.level, args.representation, args.seeds, args.episodes, args.out)
    else:
        readout()


if __name__ == "__main__":
    main()
