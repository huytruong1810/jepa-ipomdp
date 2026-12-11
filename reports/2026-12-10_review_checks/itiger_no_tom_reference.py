# ABSOLUTE PATH: reports/2026-12-10_review_checks/itiger_no_tom_reference.py
# ==============================================================================
# A8: WHAT MODELLING THE OTHER AGENT IS WORTH ON THE INTERACTIVE TIGER FOLDS, AND WHETHER THE LEARNED AGENT DOES IT
#     (TWO REFERENCES THAT DO NOT MODEL AGENT j; CPU, STORED RUNS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - The interactive experiments (PROTOCOL C-s, C-u.2) score the learned agent against a reference agent that acts on
#      the exact interactive belief over (tiger side, j's controller node, j's last action). They do not say how much
#      of that reference's value comes from modelling agent j at all. If an agent that ignores j's model earns nearly
#      as much, the folds do not test whether a latent "learns the other agent", and a null result for a
#      representation's encoding of j's node is expected rather than informative.
#    - If it earns much less, the next question is which of the two the learned agent plays like. At level 1 all twenty
#      runs of C-u.2 lose between 0.90 and 1.33 to the reference agent, with either representation, although only the
#      decoder's latent carries j's node. Twenty agents with one and the same j-blind policy would look like that.
#
# 2. The Level-0 Reference (exact; seconds of CPU):
#    - The natural no-ToM agent is the paper's own level-0 type (Gmytrasiewicz & Doshi 2005, footnotes 13 and 17;
#      domain/interactive.py, section 2): agent i's POMDP with j's actions folded into T, O and R as the fixed noise
#      law TIGER_LEVEL_ZERO_NOISE (open-left 0.1, listen 0.8, open-right 0.1), each table averaged separately.
#    - Its controller is extracted and certified exactly as nested_problem extracts every level-0 controller
#      (domain/interactive.py, _certified_level, section 6): HSVI on i's lumped noise model at controller_epsilon, the
#      compact stationary controller, its exact value on the level-0 problem, and a bracket of width bracket_epsilon
#      that certifies it. The parameters are the training runs' own (read from a run's .hydra/config.yaml), so the
#      folds are the ones the runs were trained and analysed on.
#    - For level 2 this controller is exactly the bottom rung of i's level-2 chain (nested_problem's below[0], which
#      is agent i's own level-0 type); the script checks that the two are equal and raises if not.
#    - Its EXACT value when executed in the level-l fold: policy_graph.evaluate solves the linear system of the
#      controller acting in the fold's tables (the product of fold states and controller nodes), and V_noToM(b0) is its
#      initial law times V times the fold's initial belief. evaluate raises if the controller's action or observation
#      sets are not the fold's.
#    - Against the fold's certified bracket [L, U] of V*(b0) (runs/benchmarks/rust/itiger_level<l>.pt, whose digest
#      must match the rebuilt fold): the optimum exceeds this agent by an amount in [L - V_noToM, U - V_noToM].
#
# 2a. The Node-Blind Reference: the Best Growl Counter (added 2026-12-11, before any run of this script):
#    - The level-0 controller cannot use the creaks: its tables average j's actions separately, so in its model a creak
#      is independent of the reset it reports (domain/interactive.py, section 2). Its shortfall therefore also counts
#      what the creaks alone are worth, and overstates what modelling j is worth.
#    - The growl counters of domain/interactive.py, section 7, use the creaks and hold nothing about j. A counter is
#      the number of left growls minus right growls since i's last opening; a creak says that the tiger may have been
#      re-placed, and one of four rules says what the count does then. The best of the sixteen by exact value in the
#      fold (policy_graph.evaluate; the first maximum) is the NODE-BLIND reference. No bracket has to converge for it.
#    - The family is small, so a better node-blind agent may exist: V* - V_blind is still an upper estimate of what
#      modelling j is worth, but a tighter one than the level-0 controller gives. On the level-1 fold the best
#      controller that a local search found, with up to 17 nodes, is worth 15.4516 against the best counter's 15.3567
#      (reports/2026-11-16_code_audit/level2_controller.log, part e).
#
# 3. The Same Comparison on the Learned Agents' Episodes (paired by common random numbers):
#    - The analysis of C-u.2 plays its returns on stream 5 of analysis seed 20261124 with 512 episodes
#      (interpretability/analysis.py). The script plays the reference agent, the level-0 controller and the node-blind
#      counter on that stream on the CPU. The simulator's draws come from keyed per-row streams that do not depend on
#      the device (domain/env.py), so the reference agent must reproduce the return the C-u.2 reports hold, to
#      REFERENCE_TOLERANCE; the script raises if it does not (then these are not the C-u.2 episodes).
#    - Per arm (level x representation): the learned planner's and the decoded-belief agents' returns from the reports,
#      minus each of the two references' return on the same episodes, per run, with a Student-t 95% interval over the
#      ten runs. The level-0 controller's own randomness (its stochastic successor laws, if any) comes from stream
#      CONTROLLER_STREAM; the counters are deterministic.
#
# 4. Whose Decisions Does the Learned Planner Take? (`decide`; added 2026-12-11, before any run of this script):
#    - Two policies can earn the same return by chance, and a return over 512 episodes is noisy. The decisive question
#      is asked at the decisions where modelling j changes the action. The learned planner plays; the reference agent
#      (the exact interactive belief) and the node-blind counter read the same history, and each says what it would do.
#      D is the set of steps at which those two say different things.
#    - Per run: the share of D at which the planner took the counter's action, the reference agent's, or neither, also
#      split by KINDS (who would open a door); and, over all steps, how often the planner's action equals the reference
#      agent's and each of the sixteen counters' (which counter it is closest to).
#    - The planner is the one the analysis scores (best.pt, its own search budget, greedy, streams 7 and 8 of the
#      analysis seed), on the first DECISION_EPISODES rows of the C-u.2 stream: a row's episode depends on the seed, its
#      index and its own actions, not on the number of rows. One CPU thread; the decisions may differ from the GPU
#      analysis's in a near-tie, which no quantity here depends on.
#    - Following a counter along a history it did not choose (CountTracker): after a listening step the count moves as
#      the counter's rule says, clipped at its threshold, and after any opening it restarts at 0. On the histories the
#      counter chooses itself this is the controller of domain/interactive.py, which `play` checks: the tracker's 512
#      episodes must give the controller's returns bit for bit. There is no tolerance: both take integer decisions on
#      the same streams, so any difference is an error in the tracker.
#
# 5. Quantities (`readout`, once, after both levels and all forty decision files exist):
#    - per level: L, U; for each of the two references its exact value in the fold and [L - V, U - V]; the level-0
#      controller's node count, its value on its own level-0 problem and that problem's bracket; every counter's value;
#    - per arm: the reference agent's return (reproduced), the two references' returns on the same episodes, and the
#      learned planner minus each of them (Student-t 95% over runs, per-run values);
#    - per arm: the shares of section 4 (Student-t 95% over runs, per-run values; the KINDS pooled over the runs).
#
# 6. Stated Before Any Run:
#    - PREDICTION: in each of the four arms the planner takes the counter's action more often than the reference agent's
#      at the steps of D. It HOLDS in an arm if the Student-t 95% interval over the ten runs of the per-run difference of
#      the two shares lies above 0, FAILS if it lies below 0, and is UNDECIDED otherwise. (Two means alone would call it
#      on noise: random actions made it "hold" in a test on made-up inputs.)
#    - READING. Where the prediction holds, that arm's agent plays more like a policy that ignores j than like the
#      reference agent, whatever its latent carries. A majority does not show that it never uses j: the reference
#      agent's share of D is the most that modelling j can account for (a better rule that also ignores j could choose
#      those actions too), so only a counter's share near 100% says that j is ignored. In a decoder arm the information
#      would then be in the latent (the probe's share of the history-free divergence is 0.033 at level 1 and 0.022 at
#      level 2, against 0.144 and 0.124 untrained) and not in the plan. Where the prediction fails, the agent uses more
#      than the counts, and its loss to the reference agent lies at least partly elsewhere.
#    - If L - V_blind is small beside the learned planner's gap to the reference agent (1.07 at level 1, 1.56 to 1.64 at
#      level 2), the folds do not reward modelling j enough to test it.
#    - No pass rule.
#    - SEEN before this was written: the sixteen counters' exact values at level 1. The two agents' level-1 folds are
#      one model (digest 957782ffdac6d103), and level2_controller.log, part d, holds the values for j: the best is
#      t2.restart_from_growl at 15.3567, 1.196 under L = 16.5526. The values at level 2, every return of a reference
#      other than the reference agent's, and every decision of section 4 are unseen.
#
# 7. Use (from the repository root; one thread, the GPU hidden):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 .venv/bin/python \
#          reports/2026-12-10_review_checks/itiger_no_tom_reference.py play                       # minutes
#      (the same prefix) ... itiger_no_tom_reference.py decide --level 1 --representation jepa --seeds 0,1,2,3,4,5,6,7,8,9
#                                                       # and the other three arms; one to two minutes per run, my estimate
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-10_review_checks/itiger_no_tom_reference.py readout \
#          > reports/2026-12-10_review_checks/itiger_no_tom_reference.log
#    `decide --episodes 8 --out <scratch>` is a rehearsal at a small size. Output, under
#    runs/interpretability/review_checks/no_tom_reference/: level<l>.json and decisions/l<l>_<representation>_seed<k>.json,
#    written atomically; a file that exists is not written again.
# ==============================================================================

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import stats
from torch import Tensor

from ipomdp.agents import PlanningAgent
from ipomdp.domain import BatchedPOMDPEnv, FinitePOMDP, TigerAction
from ipomdp.domain.interactive import (CREAK_RULES, GROWL_COUNTER_THRESHOLDS, TIGER_LEVEL_ZERO_NOISE, _certified_level,
                                       nested_problem, noise_model, tiger_growl_counters)
from ipomdp.domain.multiagent_tiger import Agent, Creak, build_multiagent_tiger
from ipomdp.domain.policy_graph import PolicyGraph, evaluate
from ipomdp.domain.reduction import lump_observations
from ipomdp.experiments.interactive_analysis import (InteractiveBenchmark, fold_digest, interactive_problem,
                                                     reference_sets)
from ipomdp.experiments.runs import load_trained_run
from ipomdp.interpretability.analysis import ExactBeliefAgent
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training.rollout import discounted_returns, play_episodes
from ipomdp.training.seeding import stream_seed

CPU = torch.device("cpu")
LEVELS = (1, 2)
ARMS = {1: {"jepa": Path("runs/sweeps/rust_itiger_l1_jepa"), "decoder": Path("runs/sweeps/rust_itiger_l1_decoder")},
        2: {"jepa": Path("runs/sweeps/rust_itiger_l2_jepa"), "decoder": Path("runs/sweeps/rust_itiger_l2_decoder")}}
BENCHMARKS = {1: Path("runs/benchmarks/rust/itiger_level1.pt"), 2: Path("runs/benchmarks/rust/itiger_level2.pt")}
SEEDS = tuple(range(10))
RETURN_STREAM = 5                       # analyze_beliefs' common stream of the return estimates
PLANNER_STREAM, AGENT_STREAM = 7, 8     # analyze_interactive_run's streams of the greedy planner and of its agent
CONTROLLER_STREAM = 31                  # unused by any analysis (streams 1-16 are taken)
REFERENCE_TOLERANCE = 1e-9              # section 3: the reference agent's return against the C-u.2 reports'
OUT = Path("runs/interpretability/review_checks/no_tom_reference")
DECISIONS = OUT / "decisions"
DECISION_EPISODES = 128                 # section 4
LISTEN = int(TigerAction.LISTEN)
# The growl counters in tiger_growl_counters' order, and their names (domain/interactive.py, section 7).
COUNTERS = tuple((threshold, rule) for threshold in GROWL_COUNTER_THRESHOLDS for rule in CREAK_RULES)
COUNTER_NAMES = tuple(f"t{threshold}.{rule}" for threshold, rule in COUNTERS)
KINDS = ("reference agent opens, counter listens", "counter opens, reference agent listens", "both open, different doors")


class ControllerAgent:
    """Executes a policy graph on a batch of episodes: a node per row, its action law, its successor law on (a, o)."""

    def __init__(self, graph: PolicyGraph, batch_size: int, seed: int, device: torch.device):
        self.graph, self.batch_size, self.device = graph, batch_size, device
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.node: Tensor | None = None

    def _draw(self, laws: Tensor) -> Tensor:
        return torch.multinomial(laws, 1, generator=self.generator).squeeze(1)

    def reset(self, initial_observation: Tensor | None) -> None:
        if initial_observation is not None:
            raise ValueError("A FinitePOMDP emits no initial observation.")
        self.node = self._draw(self.graph.initial_law.unsqueeze(0).expand(self.batch_size, -1).contiguous())

    def act(self) -> Tensor:
        self.action = self._draw(self.graph.action_law[self.node])
        return self.action.to(self.device)

    def update(self, action: Tensor, observation: Tensor) -> None:
        action, observation = action.cpu(), observation.cpu()
        if not bool(torch.equal(action, self.action)):
            raise RuntimeError("the environment stepped an action the controller did not choose.")
        self.node = self._draw(self.graph.successor_law[self.node, action, observation])


class CountTracker:
    """
    A growl counter that reads any history (section 4): the count of left minus right growls since the last opening.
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


class Watched:
    """The learned planner plays; the reference agent and the sixteen counters read its history (section 4)."""

    def __init__(self, planner: PlanningAgent, reference: ExactBeliefAgent):
        self.planner, self.batch_size = planner, planner.batch_size
        self.readers = [reference, *(CountTracker(threshold, rule, planner.batch_size) for threshold, rule in COUNTERS)]
        self.actions: list[Tensor] = []       # per step (18, B): the planner's action, the reference agent's, the counters'

    def reset(self, initial_observation: Tensor | None) -> None:
        for agent in (self.planner, *self.readers):
            agent.reset(initial_observation)
        self.actions = []

    def act(self) -> Tensor:
        taken = self.planner.act()
        self.actions.append(torch.stack([taken.cpu(), *(reader.act().cpu() for reader in self.readers)]))
        return taken

    def update(self, action: Tensor, observation: Tensor) -> None:
        for agent in (self.planner, *self.readers):
            agent.update(action, observation)


def _commit() -> str:
    return subprocess.run(["git", "log", "-1", "--format=%H"], check=True, capture_output=True, text=True).stdout.strip()


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(row))
    os.replace(tmp, path)


def _env_cfg(level: int):
    """The env section of the level's first JEPA run: the parameters the folds were trained and analysed with."""
    cfg = OmegaConf.load(ARMS[level]["jepa"] / "seed0" / ".hydra" / "config.yaml").env
    if cfg.name != "itiger" or int(cfg.level) != level:
        raise ValueError(f"{ARMS[level]['jepa']} is not an itiger level-{level} sweep.")
    return cfg


def best_counter(fold: FinitePOMDP) -> tuple[int, list[float]]:
    """Section 2a: every growl counter's exact value in `fold`, and the index of the first largest one."""
    values = []
    for name, graph in zip(COUNTER_NAMES, tiger_growl_counters(), strict=True):
        if not graph.node_names[0].startswith(f"{name}.d"):
            raise RuntimeError(f"tiger_growl_counters holds {graph.node_names[0]} where {name} was expected.")
        values.append(float(graph.initial_law @ (evaluate(fold, graph) @ fold.initial_belief)))
    return max(range(len(values)), key=values.__getitem__), values


def play(level: int) -> None:
    torch.set_num_threads(1)
    start = time.time()
    commit = _commit()
    env_cfg = _env_cfg(level)
    physics = build_multiagent_tiger(env_cfg.discount)
    nested = nested_problem(physics, Agent.I, level, TIGER_LEVEL_ZERO_NOISE, env_cfg.bracket_epsilon,
                            env_cfg.controller_epsilon, LISTEN, tiger_growl_counters())
    fold = nested.interactive.pomdp
    benchmark = InteractiveBenchmark.load(BENCHMARKS[level])
    _, per_action = reference_sets(benchmark, fold)             # raises on a digest mismatch (wrong fold)
    # Section 2: agent i's level-0 type, extracted and certified as nested_problem extracts a level-0 rung.
    lumped = lump_observations(noise_model(physics.view(Agent.I), TIGER_LEVEL_ZERO_NOISE))
    level0 = _certified_level(0, Agent.I, lumped.model, lumped.group, env_cfg.bracket_epsilon, env_cfg.controller_epsilon)
    if level == 2:
        bottom = nested.below[0]
        if bottom.agent != Agent.I or not all(torch.equal(getattr(level0.controller, name), getattr(bottom.controller, name))
                                              for name in ("action_law", "successor_law", "initial_law")):
            raise RuntimeError("i's level-0 controller differs from the bottom rung of its level-2 chain (section 2).")
    graph = level0.controller
    exact = float(graph.initial_law @ (evaluate(fold, graph) @ fold.initial_belief))
    # Section 2a: the node-blind reference.
    best, counter_values = best_counter(fold)
    blind_exact = counter_values[best]
    # Section 3: the C-u.2 return episodes, the reference agent reproduced, the two references on the same stream.
    analysis_seed, episodes = None, None
    arms = {}
    for representation, sweep in ARMS[level].items():
        reports = [json.loads((sweep / f"seed{seed}" / "analysis" / "report.json").read_text()) for seed in SEEDS]
        settings = {(r["settings"]["seed"], r["settings"]["episodes"]) for r in reports}
        if len(settings) != 1:
            raise ValueError(f"{sweep}: its runs were analysed with different settings {settings}.")
        analysis_seed, episodes = settings.pop()
        arms[representation] = {agent: [r["reference"]["returns"][agent]["mean"] for r in reports]
                                for agent in ("optimal", "learned_planner", "decoded_mlp", "decoded_linear")}

    def returns(agent) -> Tensor:
        env = BatchedPOMDPEnv(fold, episodes, int(env_cfg.max_steps), stream_seed(analysis_seed, RETURN_STREAM), CPU)
        return discounted_returns(play_episodes(env, agent)[0].rewards, fold.discount)

    def controller(policy: PolicyGraph) -> ControllerAgent:
        return ControllerAgent(policy, episodes, stream_seed(analysis_seed, CONTROLLER_STREAM), CPU)

    reference = returns(ExactBeliefAgent(fold, per_action, episodes, CPU))
    stored_reference = {x for arm in arms.values() for x in arm["optimal"]}
    if len(stored_reference) != 1 or abs(float(reference.mean()) - stored_reference.pop()) > REFERENCE_TOLERANCE:
        raise RuntimeError(f"level {level}: the reference agent's return {float(reference.mean())} does not reproduce the "
                           "C-u.2 reports'; these are not their episodes (section 3).")
    level0_returns = returns(controller(graph))
    blind_returns = returns(controller(tiger_growl_counters()[best]))
    if not torch.equal(returns(CountTracker(*COUNTERS[best], episodes)), blind_returns):
        raise RuntimeError(f"level {level}: the count tracker does not play the episodes of {COUNTER_NAMES[best]} (section 4).")

    stderr = lambda x: float(x.std()) / math.sqrt(episodes)  # noqa: E731
    row = {"level": level, "commit": commit, "fold_states": fold.num_states, "lower": benchmark.lower,
           "upper": benchmark.upper, "no_tom_exact": exact, "tom_value_range": [benchmark.lower - exact, benchmark.upper - exact],
           "level0": {"nodes": graph.num_nodes, "value_on_level0": level0.controller_value,
                      "level0_bracket": [level0.bracket.lower, level0.bracket.upper]},
           "blind": {"name": COUNTER_NAMES[best], "exact": blind_exact,
                     "value_range": [benchmark.lower - blind_exact, benchmark.upper - blind_exact],
                     "all": dict(zip(COUNTER_NAMES, counter_values, strict=True))},
           "episodes": {"analysis_seed": analysis_seed, "count": episodes,
                        "reference": float(reference.mean()), "reference_se": stderr(reference),
                        "no_tom": float(level0_returns.mean()), "no_tom_se": stderr(level0_returns),
                        "reference_minus_no_tom_paired": float((reference - level0_returns).mean()),
                        "reference_minus_no_tom_paired_se": stderr(reference - level0_returns),
                        "blind": float(blind_returns.mean()), "blind_se": stderr(blind_returns),
                        "reference_minus_blind_paired": float((reference - blind_returns).mean()),
                        "reference_minus_blind_paired_se": stderr(reference - blind_returns)},
           "arms": arms, "seconds": time.time() - start}
    _write(OUT / f"level{level}.json", row)
    print(f"level {level}: done in {row['seconds']:.0f} s (values are read once, by readout)", flush=True)


def decision_row(actions: Tensor, best: int) -> dict:
    """Section 4: one run's counts; actions (18, T, B): the planner's, the reference agent's, the sixteen counters'."""
    planner, reference, counters = actions[0], actions[1], actions[2:]
    blind = counters[best]
    differ = blind != reference
    masks = (differ & (blind == LISTEN), differ & (reference == LISTEN), differ & (blind != LISTEN) & (reference != LISTEN))

    def count(mask: Tensor) -> dict[str, int]:
        return {"steps": int(mask.sum()), "counter": int((mask & (planner == blind)).sum()),
                "reference": int((mask & (planner == reference)).sum())}

    return {"decisions": planner.numel(), "differ": count(differ),
            "kinds": {kind: count(mask) for kind, mask in zip(KINDS, masks, strict=True)},
            "agree_reference": float((planner == reference).double().mean()),
            "agree_counters": {name: float((planner == counters[k]).double().mean()) for k, name in enumerate(COUNTER_NAMES)}}


def decide(level: int, representation: str, seeds: list[int], episodes: int, out: Path | None) -> None:
    torch.set_num_threads(1)
    out = DECISIONS if out is None else out
    if (episodes == DECISION_EPISODES) != (out == DECISIONS):
        raise ValueError(f"{DECISIONS} holds the registered size ({DECISION_EPISODES} episodes) and nothing else.")
    commit = _commit()
    env_cfg = _env_cfg(level)
    fold = interactive_problem(env_cfg).pomdp
    _, per_action = reference_sets(InteractiveBenchmark.load(BENCHMARKS[level]), fold)
    best, _ = best_counter(fold)
    for seed in seeds:
        path = out / f"l{level}_{representation}_seed{seed}.json"
        if path.exists():
            print(f"{path} exists; not played again", flush=True)
            continue
        start = time.time()
        run_dir = ARMS[level][representation] / f"seed{seed}"
        analysis_seed = json.loads((run_dir / "analysis" / "report.json").read_text())["settings"]["seed"]
        trained = load_trained_run(run_dir, CPU)
        if fold_digest(trained.setup.domain) != fold_digest(fold):
            raise ValueError(f"{run_dir} was trained on another fold.")
        model, mcts = trained.run.eval_agent.model, trained.cfg.mcts
        planner = PlanningAgent(
            model, BeliefTreeSearch(model, mcts.num_simulations, mcts.c_puct, mcts.dirichlet_alpha, dirichlet_epsilon=0.0,
                                    seed=stream_seed(analysis_seed, PLANNER_STREAM), observation_prune=mcts.observation_prune),
            episodes, temperature=0.0, seed=stream_seed(analysis_seed, AGENT_STREAM), device=CPU)
        watched = Watched(planner, ExactBeliefAgent(fold, per_action, episodes, CPU))
        play_episodes(BatchedPOMDPEnv(fold, episodes, int(env_cfg.max_steps), stream_seed(analysis_seed, RETURN_STREAM), CPU),
                      watched)
        row = {"level": level, "representation": representation, "seed": seed, "commit": commit, "episodes": episodes,
               "checkpoint_collection": trained.checkpoint_collection, "counter": COUNTER_NAMES[best],
               **decision_row(torch.stack(watched.actions, 1), best), "seconds": time.time() - start}
        _write(path, row)
        print(f"level {level} {representation} seed {seed}: {row['seconds']:.0f} s (values are read once, by readout)",
              flush=True)


def _mean_half(values: list[float]) -> tuple[float, float]:
    """Mean and Student-t 95% half-width."""
    x = np.asarray(values, dtype=np.float64)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def _interval(values: list[float], digits: int) -> str:
    mean, half = _mean_half(values)
    return f"{mean:.{digits}f} [{mean - half:.{digits}f}, {mean + half:.{digits}f}]"


def _read_all() -> tuple[dict[int, dict], dict[tuple[int, str], list[dict]]]:
    """Section 5: every file of both levels and all four arms, checked before anything is printed."""
    paths = {level: OUT / f"level{level}.json" for level in LEVELS}
    decision_paths = {(level, arm): [DECISIONS / f"l{level}_{arm}_seed{seed}.json" for seed in SEEDS]
                      for level in LEVELS for arm in ARMS[level]}
    missing = [path for path in (*paths.values(), *(p for group in decision_paths.values() for p in group)) if not path.exists()]
    if missing:
        raise SystemExit(f"not read: {len(missing)} files are missing, the first {missing[0]}")
    levels = {level: json.loads(path.read_text()) for level, path in paths.items()}
    decisions = {key: [json.loads(path.read_text()) for path in group] for key, group in decision_paths.items()}
    for (level, arm), runs in decisions.items():
        for run in runs:
            if run["counter"] != levels[level]["blind"]["name"] or run["episodes"] != DECISION_EPISODES:
                raise SystemExit(f"not read: level {level} {arm} seed {run['seed']} was played against another counter or size")
            if run["differ"]["steps"] == 0:
                raise SystemExit(f"not read: level {level} {arm} seed {run['seed']} has no decision at which the two differ")
    return levels, decisions


def readout() -> None:
    levels, decisions = _read_all()
    print("A8: two references that do not model agent j on the Interactive Tiger folds (the paper's level-0 type; the best "
          "growl counter, which also uses the creaks): exact values, the C-u.2 return episodes, and whose decisions the "
          "learned planner takes")
    for level, row in levels.items():
        print(f"\n=== level {level} (fold of {row['fold_states']} states; commit {row['commit'][:7]})")
        print(f"  certified bracket of V*(b0): [{row['lower']:.4f}, {row['upper']:.4f}]")
        lo, hi = row["tom_value_range"]
        print(f"  level-0 controller: {row['level0']['nodes']} nodes, value {row['level0']['value_on_level0']:.4f} on its "
              f"own level-0 problem, whose bracket is [{row['level0']['level0_bracket'][0]:.4f}, "
              f"{row['level0']['level0_bracket'][1]:.4f}]; exact value in the fold {row['no_tom_exact']:.4f}; the optimum "
              f"exceeds it by [{lo:.4f}, {hi:.4f}]")
        blind = row["blind"]
        lo, hi = blind["value_range"]
        print(f"  node-blind counter: {blind['name']}; exact value in the fold {blind['exact']:.4f}; the optimum exceeds it by "
              f"[{lo:.4f}, {hi:.4f}]")
        print("    all sixteen: " + ", ".join(f"{name} {value:.4f}" for name, value in blind["all"].items()))
        e = row["episodes"]
        print(f"  on the C-u.2 return episodes (analysis seed {e['analysis_seed']}, {e['count']} episodes, stream "
              f"{RETURN_STREAM}; s.e. over episodes): reference agent {e['reference']:.3f} +- {e['reference_se']:.3f} (reproduced)")
        for name, key in (("level-0 controller", "no_tom"), ("node-blind counter", "blind")):
            print(f"    {name}: {e[key]:.3f} +- {e[f'{key}_se']:.3f}; reference agent minus it, paired: "
                  f"{e[f'reference_minus_{key}_paired']:.3f} +- {e[f'reference_minus_{key}_paired_se']:.3f}")
        for representation, returns in row["arms"].items():
            for agent in ("learned_planner", "decoded_mlp"):
                for name, key in (("level-0 controller", "no_tom"), ("node-blind counter", "blind")):
                    diff = [x - e[key] for x in returns[agent]]
                    print(f"    {representation:<8} {agent:<16} minus the {name}, per run on the same episodes: "
                          f"{_interval(diff, 3)}  per run {np.round(diff, 3).tolist()}")
        print(f"  whose decisions the learned planner takes (the first {DECISION_EPISODES} of those episodes, the planner's own "
              "histories; Student-t 95% over the ten runs)")
        for representation in ARMS[level]:
            runs = decisions[(level, representation)]
            share = {who: [100.0 * run["differ"][who] / run["differ"]["steps"] for run in runs] for who in ("counter", "reference")}
            rate = [100.0 * run["differ"]["steps"] / run["decisions"] for run in runs]
            print(f"    {representation}: the reference agent and the counter differ at {_interval(rate, 2)}% of the steps; there "
                  f"the planner takes the counter's action at {_interval(share['counter'], 1)}% and the reference agent's at "
                  f"{_interval(share['reference'], 1)}%")
            print(f"      per run: counter {np.round(share['counter'], 1).tolist()}, reference agent "
                  f"{np.round(share['reference'], 1).tolist()}")
            for kind in KINDS:
                pooled = {key: sum(run["kinds"][kind][key] for run in runs) for key in ("steps", "counter", "reference")}
                print(f"      {kind} ({pooled['steps']} steps, pooled): counter's action {pooled['counter']}, reference agent's "
                      f"{pooled['reference']}, neither {pooled['steps'] - pooled['counter'] - pooled['reference']}")
            agree = {name: float(np.mean([run["agree_counters"][name] for run in runs])) for name in COUNTER_NAMES}
            closest = max(agree, key=agree.get)
            print(f"      over all steps its action equals the reference agent's at "
                  f"{100 * np.mean([run['agree_reference'] for run in runs]):.2f}%, the counter's at "
                  f"{100 * agree[blind['name']]:.2f}%, and that of its closest counter, {closest}, at {100 * agree[closest]:.2f}%")
            difference = [a - b for a, b in zip(share["counter"], share["reference"], strict=True)]
            mean, half = _mean_half(difference)
            verdict = "HOLDS" if mean - half > 0 else "FAILS" if mean + half < 0 else "UNDECIDED"
            print(f"      prediction (section 6): {verdict}; the counter's share minus the reference agent's, per run: "
                  f"{_interval(difference, 1)} points")
        seconds = [run["seconds"] for representation in ARMS[level] for run in decisions[(level, representation)]]
        print(f"  cost: {row['seconds']:.0f} s for the references, {np.mean(seconds):.0f} s per run for the decisions")


def main() -> None:
    parser = argparse.ArgumentParser(description="A8: references without a model of j on the Interactive Tiger (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--levels", type=lambda text: [int(k) for k in text.split(",")], default=list(LEVELS))
    p = sub.add_parser("decide")
    p.add_argument("--level", type=int, required=True, choices=LEVELS)
    p.add_argument("--representation", required=True, choices=("jepa", "decoder"))
    p.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    p.add_argument("--episodes", type=int, default=DECISION_EPISODES)
    p.add_argument("--out", type=Path, default=None)
    sub.add_parser("readout")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): this analysis runs on the CPU (section 7).")
    if args.command == "play":
        for level in args.levels:
            # A level already computed is not played again (no output is overwritten; an internal review of 2026-12-11):
            # after a failure at level 2 a rerun must not rewrite level 1, perhaps on another commit.
            if (OUT / f"level{level}.json").exists():
                print(f"level {level}: {OUT / f'level{level}.json'} exists; not played again", flush=True)
                continue
            play(level)
    elif args.command == "decide":
        decide(args.level, args.representation, args.seeds, args.episodes, args.out)
    else:
        readout()


if __name__ == "__main__":
    main()
