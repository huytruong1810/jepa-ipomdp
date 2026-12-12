# ABSOLUTE PATH: reports/2026-12-10_review_checks/tiger_decoded_decisions.py
# ==============================================================================
# C-z.1: THE TIGER DECODED-BELIEF AGENT'S DECISIONS ON ITS OWN HISTORIES, AND WHICH PROBE AND WHICH HISTORIES THE
# ANALYSIS'S DECISION RATE DESCRIBES (CPU, STORED RUNS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why (raised by the internal review on 2026-12-11, after C-w's A1 and A2 were read; PROTOCOL "C-w result, A1",
#    the note at its end):
#    - The analysis's decision quantities (error_bounds.py: suboptimal-decision rate, one-step regret, value error), as
#      A1 recomputes them, use the probe fitted on the trained planner's histories, scored on the planner's held-out
#      histories: 0.14% (JEPA) and 0.09% (decoder) suboptimal decisions with the MLP probe.
#    - The decoded-belief agent, whose return gap the analysis reports, acts with the probe fitted on RANDOM histories
#      (analyze_beliefs), on its own trajectories. A2 finds at least one of its actions off argmax Q* in 78% (JEPA) and
#      62% (decoder) of its 100-step episodes, so at least 0.78% and 0.62% of its decisions: 5 to 7 times the rate above.
#    - The two rates describe different probes on different histories. This script measures the decoded agent's own
#      error rate and splits the difference into the probe's part and the histories' part.
#
# 2. Method (per run; nothing is written into the run directory; C-u.1's 20 runs at best.pt, analysis seed 12345):
#    - A1's trained-filter path, line for line and through A1's own functions (tiger_untrained_control.py, loaded as a
#      module): the random histories (streams 1 and 2, one uniform agent on stream 6), the planner's histories (streams
#      3 and 4, the planner on streams 7 and 8), the linear and the MLP probe fitted on each fit set, and the
#      decoded-belief agents with the RANDOM-fit probes on stream 5, linear first, as A1 plays them.
#      initial_acting_filter is called where A1 calls it, before the histories, so the global generator is in A1's
#      state (nothing downstream draws from it, as far as the code shows; check (i) would show it).
#    - New: each decoded agent's own stream-5 episodes, replayed through the same filter (build_probe_dataset).
#      The replay unrolls whole episodes and decodes all their latents at once, while the agent stepped and decoded
#      one decision at a time. The decisions at the replayed latents (argmax Q* at the random-fit probe's output, for
#      t < T) are compared with the actions played, and the number that differ is recorded (expected 0; added before
#      any run, on a comment of the internal review). Float rounding under the different tensor shapes could flip a
#      decision at a near tie; a larger count would mean the replayed cells do not describe the agent's decisions.
#    - Decision quality (error_bounds, over all T + 1 beliefs of every episode, as A1's rates count them): for each
#      probe kind (linear, MLP), each fit source (random, planner) and each scored history set (random held-out,
#      planner held-out, the decoded agent's own episodes of that kind). Twelve cells per run.
#    - The decoded agent's own decisions (the T actions it took per episode): the share off argmax Q* on the exact
#      belief, max_a Q(b_t, a) - Q(b_t, a_t) > 0 with the beliefs and Q of tiger_regret_sum.py (episode_terms' own
#      arithmetic, repeated in step_regrets and checked against it), the mean one-step regret per decision, and the
#      share of episodes with at least one such step. These count decisions taken (t < T); error_bounds also counts
#      the belief after the last observation, at which no action is taken.
#
# 3. Checks (each raises; at the registered size only, since they compare with files written at that size):
#    (i)   the planner-fit probe on the planner's held-out histories gives A1's trained decision row, all four keys,
#          both kinds, to CHECK_TOLERANCE (the same CPU code and streams);
#    (ii)  the decoded agents' paired return gap to the optimal agent equals A1's trained one, to CHECK_TOLERANCE;
#    (iii) the share of the decoded agent's episodes with a step off argmax equals A2's steps_off_argmax at evaluation
#          set 12345 for the run, exactly: A2's stream 5 of 12345 is this stream 5, its probes are fitted the same way,
#          and a sum of non-negative terms is positive exactly when one term is (step_regrets is checked against
#          episode_terms' D_adv on every run, at every size).
#    The A1 and A2 files are opened for these checks only; their values were read by their own readouts.
#
# 4. Quantities (`readout`, once, after all 20 runs; it refuses while any file is missing), per sweep, mean with a
#    Student-t 95% interval over the ten training seeds and the per-seed values:
#    - per decoded agent: its decisions off argmax, its mean regret per decision, its episodes with such a step, and
#      its paired return gap (A1's row, reproduced). Its decisions off argmax is its error rate, the number to cite:
#      it counts the actions it played, on the exact belief;
#    - the replay count of section 2, per seed;
#    - the 2 x 2 x 3 table of error_bounds' suboptimal-decision rate, one-step regret, value error and belief L1. It
#      counts T + 1 beliefs per episode (the last has no decision) at replayed latents, so it serves the split below
#      and is not the agent's rate;
#    - the difference between A1's cell (the planner-fit probe on the planner's held-out histories) and the agent's
#      own (the random-fit probe on its own histories), split into the probe and the histories in both orders (the
#      probe first, then the histories; the histories first, then the probe) with the interaction (the difference of
#      the two probe steps), each paired per seed. No share of the difference is given to either: with an
#      interaction the shares depend on the order (the readout's split and the citing rule above were added before
#      any run, on comments of the internal review).
#    - No pass rule.
#
# 5. Use (from the repository root; one thread, the GPU hidden; the C-z runner runs the plays):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 .venv/bin/python \
#          reports/2026-12-10_review_checks/tiger_decoded_decisions.py play --sweep rust_tiger_jepa --seeds 0,1,2
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-10_review_checks/tiger_decoded_decisions.py readout \
#          > reports/2026-12-10_review_checks/tiger_decoded_decisions.log
#    Output: runs/interpretability/review_checks/decoded_decisions/<sweep>/seed<k>.json, written atomically; a run whose
#    file exists is skipped. `--episodes` with `--out` gives a rehearsal at a small size (without the checks).
# ==============================================================================

import argparse
import importlib.util
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ipomdp.agents import PlanningAgent, UniformRandomAgent
from ipomdp.domain import (BatchedPOMDPEnv, FinitePOMDP, action_value_functions, belief_update, build_tiger_pomdp,
                           initial_beliefs, solve_infinite_horizon)
from ipomdp.domain.solver import AlphaVectorSet
from ipomdp.experiments.interactive_analysis import initial_acting_filter
from ipomdp.experiments.runs import load_trained_run
from ipomdp.interpretability.analysis import DecodedBeliefAgent, ExactBeliefAgent
from ipomdp.interpretability.belief_probe import build_probe_dataset
from ipomdp.interpretability.error_bounds import error_bounds, q_values
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training.rollout import discounted_returns, play_episodes
from ipomdp.training.seeding import stream_seed

HERE = Path(__file__).resolve().parent


def _module(name: str):
    """A sibling check script as a module (each runs its main() only as __main__, so importing it does nothing else)."""
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A1 = _module("tiger_untrained_control")
A2 = _module("tiger_regret_sum")
CPU = torch.device("cpu")
SWEEPS = {sweep: A1.SWEEPS[sweep] for sweep in ("rust_tiger_jepa", "rust_tiger_decoder")}   # C-u.1's 20 runs
OUT = Path("runs/interpretability/review_checks/decoded_decisions")
SEEDS = tuple(range(10))
SETTINGS = A1.SETTINGS                              # 512 episodes, tolerance 0.01, 3,000 probe steps, seed 12345
KINDS = ("mlp", "linear")
SOURCES = ("random", "agent")                       # the histories a probe is fitted on
HISTORIES = ("random", "agent", "decoded")          # the histories it is scored on: held-out, held-out, the agent's own
SOURCE_LABEL = {"random": "random", "agent": "planner"}
HISTORY_LABEL = {"random": "random held-out", "agent": "planner held-out", "decoded": "decoded agent's own"}
DECISION_KEYS = A1.DECISION_KEYS                    # suboptimal-decision rate, regret, value error, belief L1
CHECK_TOLERANCE = 1e-12
CHECK_SET = 12345                                   # A2's evaluation set whose stream 5 is this script's stream 5


def step_regrets(model: FinitePOMDP, action_values: list[AlphaVectorSet], actions: Tensor, observations: Tensor) -> Tensor:
    """max_a Q(b_t, a) - Q(b_t, a_t) for t < T, float64 (B, T): episode_terms' beliefs and Q (tiger_regret_sum.py)."""
    batch, steps = actions.shape
    belief = initial_beliefs(model, batch, actions.device)
    beliefs = [belief]
    for t in range(steps):                                     # b_{t+1} = tau(b_t, a_t, o_{t+1}); observations[:, t] is o_{t+1}
        belief = belief_update(model, belief, actions[:, t], observations[:, t])
        beliefs.append(belief)
    stacked = torch.stack(beliefs, 1).double().cpu()           # (B, T + 1, S)
    q = q_values(action_values, stacked.reshape(-1, stacked.shape[-1])).reshape(batch, steps + 1, -1)
    taken = q[:, :steps].gather(2, actions.cpu().long().unsqueeze(-1)).squeeze(-1)
    return q[:, :steps].max(dim=2).values - taken


def play(sweep: str, seeds: list[int], episodes: int, out: Path | None) -> None:
    torch.set_num_threads(1)
    out = OUT if out is None else out
    registered = episodes == SETTINGS.episodes
    if registered != (out == OUT):
        raise ValueError(f"{OUT} holds the registered size ({SETTINGS.episodes} episodes) and nothing else.")
    commit = subprocess.run(["git", "log", "-1", "--format=%H"], check=True, capture_output=True, text=True).stdout.strip()
    todo = [seed for seed in seeds if not (out / sweep / f"seed{seed}.json").exists()]
    if not todo:
        print("every requested seed is done", flush=True)
        return
    tiger = build_tiger_pomdp()
    solution = solve_infinite_horizon(tiger, tolerance=SETTINGS.solver_tolerance, prune_epsilon=1e-6)
    action_values = action_value_functions(tiger, solution.value_function, 1e-6)
    (out / sweep).mkdir(parents=True, exist_ok=True)
    for seed in todo:
        start = time.time()
        trained = load_trained_run(SWEEPS[sweep] / f"seed{seed}", CPU)
        run, cfg = trained.run, trained.cfg
        belief_filter = run.acting_filter
        initial_acting_filter(trained, CPU)                    # section 2: where A1 builds its control (generator state)
        env = lambda stream: BatchedPOMDPEnv(tiger, episodes, cfg.env.max_steps, A1._stream(stream), CPU)  # noqa: E731
        uniform = UniformRandomAgent(tiger.num_actions, episodes, stream_seed(SETTINGS.seed, 6), CPU)
        random_episodes = (play_episodes(env(1), uniform)[0], play_episodes(env(2), uniform)[0])
        model = run.eval_agent.model
        planner = PlanningAgent(
            model, BeliefTreeSearch(model, cfg.mcts.num_simulations, cfg.mcts.c_puct, cfg.mcts.dirichlet_alpha,
                                    dirichlet_epsilon=0.0, seed=stream_seed(SETTINGS.seed, 7)),
            episodes, temperature=0.0, seed=stream_seed(SETTINGS.seed, 8), device=CPU)
        agent_episodes = (play_episodes(env(3), planner)[0], play_episodes(env(4), planner)[0])
        optimal = discounted_returns(play_episodes(env(5), ExactBeliefAgent(tiger, action_values, episodes, CPU))[0].rewards,
                                     tiger.discount)
        data = {source: tuple(build_probe_dataset(tiger, belief_filter, batch) for batch in pair)
                for source, pair in (("random", random_episodes), ("agent", agent_episodes))}
        fits = {source: A1._fits(pair, SETTINGS.mlp_probe_steps) for source, pair in data.items()}
        row = {"sweep": sweep, "seed": seed, "commit": commit, "episodes": episodes,
               "checkpoint_collection": trained.checkpoint_collection, "decisions": {}, "decoded": {}}
        for kind in ("linear", "mlp"):                         # A1's order
            agent = DecodedBeliefAgent(belief_filter, fits["random"][kind][0], action_values, tiger.num_actions,
                                       tiger.num_observations, episodes)
            batch = play_episodes(env(5), agent)[0]
            regrets = step_regrets(tiger, action_values, batch.actions, batch.observations)
            off = regrets > 0
            terms = A2.episode_terms(tiger, solution.value_function, action_values, batch.actions, batch.observations,
                                     batch.rewards)
            if not torch.equal(terms["D_adv"] > 0, off.any(1)):
                raise RuntimeError(f"{sweep} seed {seed} {kind}: the per-step regrets disagree with episode_terms' D_adv "
                                   "(section 2).")
            histories = {"random": data["random"][1], "agent": data["agent"][1],
                         "decoded": build_probe_dataset(tiger, belief_filter, batch)}
            replayed = q_values(action_values, fits["random"][kind][0](histories["decoded"].latents)).argmax(-1)
            replayed = replayed.reshape(episodes, -1)[:, :-1]  # section 2: (B, T), the decisions at z_0..z_{T-1}
            for source in SOURCES:
                for history, dataset in histories.items():
                    bounds = asdict(error_bounds(solution.value_function, action_values, tiger.discount, dataset.posteriors,
                                                 fits[source][kind][0](dataset.latents)))
                    row["decisions"][f"{kind}/{source}/{history}"] = {key: bounds[key] for key in DECISION_KEYS}
            row["decoded"][kind] = {
                "gap": float((discounted_returns(batch.rewards, tiger.discount) - optimal).mean()),
                "decisions_off_argmax": float(off.double().mean()),
                "regret_per_decision": float(regrets.mean()),
                "episodes_with_off_step": float(off.any(1).double().mean()),
                "decisions": int(batch.actions.numel()),
                "replay_mismatches": int((replayed != batch.actions.cpu()).sum())}
        if registered:                                         # section 3, checks (i) to (iii)
            a1 = json.loads((A1.OUT / sweep / f"seed{seed}.json").read_text())
            a2 = json.loads((A2.OUT / sweep / f"seed{seed}_set{CHECK_SET}.json").read_text())
            for kind in KINDS:
                for key in DECISION_KEYS:
                    mine, theirs = row["decisions"][f"{kind}/agent/agent"][key], a1["decisions"]["trained"][kind][key]
                    if abs(mine - theirs) > CHECK_TOLERANCE:
                        raise RuntimeError(f"{sweep} seed {seed} {kind} {key}: {mine!r} here, {theirs!r} in A1 (check i).")
                mine, theirs = row["decoded"][kind]["gap"], a1["decoded_gap"]["trained"][kind]
                if abs(mine - theirs) > CHECK_TOLERANCE:
                    raise RuntimeError(f"{sweep} seed {seed} {kind}: decoded gap {mine!r} here, {theirs!r} in A1 (check ii).")
                mine, theirs = row["decoded"][kind]["episodes_with_off_step"], a2["agents"][f"decoded_{kind}"]["steps_off_argmax"]
                if mine != theirs:
                    raise RuntimeError(f"{sweep} seed {seed} {kind}: episodes with a step off argmax {mine!r} here, "
                                       f"{theirs!r} in A2 at set {CHECK_SET} (check iii).")
            row["checks"] = "A1's decision row and decoded gap, and A2's episode share at set 12345, reproduced"
        row["seconds"] = time.time() - start
        tmp = out / sweep / f"seed{seed}.json.tmp"
        tmp.write_text(json.dumps(row))
        os.replace(tmp, out / sweep / f"seed{seed}.json")
        print(f"{sweep} seed {seed}: {time.time() - start:.0f} s; checks "
              f"{'passed' if registered else 'not run (rehearsal size)'} (values are read once, by readout)", flush=True)


def readout() -> None:
    missing = [(sweep, seed) for sweep in SWEEPS for seed in SEEDS if not (OUT / sweep / f"seed{seed}.json").exists()]
    if missing:
        raise SystemExit(f"not read: {len(missing)} of {len(SWEEPS) * len(SEEDS)} runs lack a file, the first {missing[0]}")
    for sweep in SWEEPS:
        rows = [json.loads((OUT / sweep / f"seed{seed}.json").read_text()) for seed in SEEDS]
        if any(row.get("checks") is None or row["episodes"] != SETTINGS.episodes for row in rows):
            raise SystemExit(f"not read: a {sweep} file is not of the registered size or lacks its checks")
        print(f"\n=== C-z.1, {SWEEPS[sweep]}: the decoded-belief agents' decisions on their own histories, and the probes "
              f"by fit and scored histories (analysis seed {SETTINGS.seed}, {SETTINGS.episodes} episodes; commits "
              f"{sorted({row['commit'][:7] for row in rows})}); Student-t 95% over the {len(SEEDS)} training seeds")
        print("  checks passed in every run: A1's decision row and decoded gap, A2's episode share at set 12345")
        for kind in KINDS:
            print(f"\n  {kind} probe; the decoded-belief agent acts with the probe fitted on random histories")
            print("    its own decisions (the T actions per episode, on the exact belief); decisions off argmax is its error "
                  "rate, the number to cite")
            for key, label, digits in (("decisions_off_argmax", "decisions off argmax Q*", 5),
                                       ("regret_per_decision", "one-step regret per decision", 5),
                                       ("episodes_with_off_step", "episodes with a decision off argmax", 4),
                                       ("gap", "paired return gap to the optimal agent", 3)):
                print(A1._line(label, [row["decoded"][kind][key] for row in rows], digits))
            print(f"    replay (section 2): decisions whose replayed latent decodes to another action than the one played, "
                  f"of {rows[0]['decoded'][kind]['decisions']} per run: per seed "
                  f"{[row['decoded'][kind]['replay_mismatches'] for row in rows]}")
            for key in DECISION_KEYS:
                print(f"    {key} (error_bounds on all T + 1 beliefs per episode at replayed latents; for the split only)")
                for source in SOURCES:
                    for history in HISTORIES:
                        mark = {("agent", "agent"): " (A1)",
                                ("random", "decoded"): " (its probe)"}.get((source, history), "")
                        label = f"fit {SOURCE_LABEL[source]}, scored {HISTORY_LABEL[history]}{mark}"
                        print(A1._line(label, [row["decisions"][f"{kind}/{source}/{history}"][key] for row in rows], 5))
                cell = lambda source, history: np.array(  # noqa: E731
                    [row["decisions"][f"{kind}/{source}/{history}"][key] for row in rows])
                probe_on_planner = cell("random", "agent") - cell("agent", "agent")
                probe_on_own = cell("random", "decoded") - cell("agent", "decoded")
                print("      the difference from A1's cell to its own, in both orders (section 4; no shares)")
                for label, values in (("total, A1's cell to its own", cell("random", "decoded") - cell("agent", "agent")),
                                      ("probe first: the probe, on the planner's histories", probe_on_planner),
                                      ("  then the histories, with the random-fit probe",
                                       cell("random", "decoded") - cell("random", "agent")),
                                      ("histories first: the histories, planner-fit probe",
                                       cell("agent", "decoded") - cell("agent", "agent")),
                                      ("  then the probe, on its own histories", probe_on_own),
                                      ("interaction: the two probe steps' difference", probe_on_planner - probe_on_own)):
                    print("  " + A1._line(label, values.tolist(), 5))
        print(f"\n  cost: {np.mean([row['seconds'] for row in rows]) / 60:.1f} min per run on one CPU thread")


def main() -> None:
    parser = argparse.ArgumentParser(description="C-z.1: the Tiger decoded-belief agent's decisions (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--sweep", required=True, choices=sorted(SWEEPS))
    p.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    p.add_argument("--episodes", type=int, default=SETTINGS.episodes)
    p.add_argument("--out", type=Path, default=None)
    sub.add_parser("readout")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): this analysis runs on the CPU (section 5).")
    if args.command == "play":
        play(args.sweep, args.seeds, args.episodes, args.out)
    else:
        readout()


if __name__ == "__main__":
    main()
