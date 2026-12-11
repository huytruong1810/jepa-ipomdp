# ABSOLUTE PATH: reports/2026-12-10_review_checks/tiger_untrained_control.py
# ==============================================================================
# A1: THE CANONICAL TIGER'S BELIEF PROBES AGAINST THE RUN'S OWN UNTRAINED FILTER (CPU, STORED RUNS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - The Tiger analysis reports how well probes decode the exact belief from the trained latent (mean L1 about 0.004
#      with the MLP probe) and what that decoding costs in decisions (error_bounds.py), but it has no control. A
#      recurrent network carries much of its input history before any training: on the canonical Tiger an untrained
#      GRU already reaches belief R^2 = 0.93 (interpretability/belief_probe.py), and on the Interactive Tiger folds
#      the run's untrained filter decodes the tiger's side with a KL share of 0.02 to 0.05
#      (experiments/interactive_analysis.py, section 5). A decodability claim is evidence of learning only as a gain
#      over the same probe on the untrained network (probe controls; Hewitt & Liang 2019).
#    - This script gives the canonical Tiger the control the Interactive Tiger analysis already has, with the same
#      construction: the run's INITIAL acting filter, rebuilt from the run's own config and seed
#      (interactive_analysis.initial_acting_filter).
#
# 2. Method (per run; nothing is written into the run directory):
#    - The run's best.pt acting filter ("trained") and its initial acting filter ("untrained"), both on the CPU.
#    - Histories, played once and read by both filters, so every control number is paired with a trained one:
#        random  analyze_beliefs' random histories, replayed from its streams (1 = fit set, 2 = held-out set, one
#                uniform agent on stream 6; interpretability/analysis.py);
#        agent   the trained greedy planner's histories on streams 3 (fit) and 4 (held-out), the planner built as
#                experiments/runs.py analyze_run builds it (streams 7 and 8), played in analyze_beliefs' order.
#      The simulator draws come from keyed streams that do not depend on the device (domain/env.py), but the planner's
#      decisions read the latents, which differ in the last bits between the CPU and the GPU the stored reports used;
#      the agent histories are therefore this script's own, and the trained rows are compared with the stored report,
#      not required to equal it.
#    - Probes: the linear and the MLP probe of interpretability/belief_probe.py, each fitted on the fit set and scored
#      on the held-out set (ProbeReport), for each filter and each history source. The MLP fit reseeds itself; the
#      linear fit starts from the global generator, which initial_acting_filter reseeds, so the generator is set to
#      LINEAR_PROBE_SEED before every linear fit and both filters' linear probes start from the same weights.
#    - Decisions: error_bounds.error_bounds on the agent's held-out histories for each filter and probe kind (the
#      measured value error, one-step regret and suboptimal-decision rate of acting on the decoded belief with the
#      exact Q*, and the bounds beside them).
#    - The decoded-belief agent's return for each filter (the MLP and the linear probe fitted on RANDOM histories,
#      as analyze_beliefs uses them), on analyze_beliefs' return stream 5 with the exact optimal agent on the same
#      stream: the paired return gap to the optimal agent. Its episode-set noise is large (PROTOCOL C-q.9); the
#      regret-sum estimator of tiger_regret_sum.py is the low-variance version of this row.
#
# 3. Quantities (`readout`, once, after every run of a sweep is done), per sweep, mean with a Student-t 95% interval
#    over the training seeds and the per-seed values, for trained, untrained and their difference (trained minus
#    untrained, per seed):
#    - probes: mean L1 and mean KL, linear and MLP, random and agent histories;
#    - decisions (agent histories): suboptimal-decision rate, measured one-step regret and value error;
#    - the decoded-belief agents' paired return gap to the optimal agent;
#    - beside the trained rows, the stored report's values (GPU, its own agent histories).
#    - No pass rule. What the trained probes gain over the untrained ones is what training adds.
#
# 4. Use (from the repository root; one thread, the GPU hidden; time one run before a sweep):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 uv run python \
#          reports/2026-12-10_review_checks/tiger_untrained_control.py play --sweep rust_tiger_jepa --seeds 0
#      CUDA_VISIBLE_DEVICES= uv run python reports/2026-12-10_review_checks/tiger_untrained_control.py readout \
#          > reports/2026-12-10_review_checks/tiger_untrained_control.log
#    `--episodes` with `--out` gives a rehearsal at a small size; `readout` reads only the registered size.
#    Output: runs/interpretability/review_checks/untrained_control/<sweep>/seed<k>.json, written atomically; a run
#    whose file exists is skipped.
# ==============================================================================

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from ipomdp.agents import PlanningAgent, UniformRandomAgent
from ipomdp.domain import BatchedPOMDPEnv, action_value_functions, build_tiger_pomdp, solve_infinite_horizon
from ipomdp.experiments import AnalysisSettings
from ipomdp.experiments.interactive_analysis import initial_acting_filter
from ipomdp.experiments.runs import load_trained_run
from ipomdp.interpretability.analysis import DecodedBeliefAgent, ExactBeliefAgent
from ipomdp.interpretability.belief_probe import build_probe_dataset, evaluate_probe, fit_linear_probe, fit_mlp_probe
from ipomdp.interpretability.error_bounds import error_bounds
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training.rollout import discounted_returns, play_episodes
from ipomdp.training.seeding import stream_seed

CPU = torch.device("cpu")
SWEEPS = {"rust_tiger_jepa": Path("runs/sweeps/rust_tiger_jepa"), "rust_tiger_decoder": Path("runs/sweeps/rust_tiger_decoder"),
          "polyak": Path("runs/sweeps/polyak"), "decoder": Path("runs/sweeps/decoder")}
OUT = Path("runs/interpretability/review_checks/untrained_control")
SEEDS = tuple(range(10))
SETTINGS = AnalysisSettings()                      # 512 episodes, tolerance 0.01, 3,000 probe steps, seed 12345
LINEAR_PROBE_SEED = 0                              # section 2: both filters' linear probes start from these weights
FILTERS = ("trained", "untrained")
PROBES = ("linear/random", "linear/agent", "mlp/random", "mlp/agent")
DECISION_KEYS = ("suboptimal_decision_rate", "regret_mean", "value_error_mean", "belief_l1_mean")


def _fits(dataset_pair, mlp_steps: int) -> dict:
    """Section 2: the linear and the MLP probe on one (fit, held-out) pair; returns {kind: (probe, report)}."""
    fit_set, eval_set = dataset_pair
    torch.manual_seed(LINEAR_PROBE_SEED)
    linear = fit_linear_probe(fit_set)
    mlp = fit_mlp_probe(fit_set, steps=mlp_steps)
    return {"linear": (linear, evaluate_probe(linear, eval_set)), "mlp": (mlp, evaluate_probe(mlp, eval_set))}


def _stream(stream: int) -> int:
    """The analysis seed's stream `stream` (training/seeding.py), numbered as analyze_beliefs numbers them."""
    return stream_seed(SETTINGS.seed, stream)


def _report(report) -> dict:
    return {k: v for k, v in asdict(report).items() if k != "by_posterior"}     # megabytes no readout uses


def play(sweep: str, seeds: list[int], episodes: int, out: Path | None) -> None:
    torch.set_num_threads(1)
    out = OUT if out is None else out
    if (episodes == SETTINGS.episodes) != (out == OUT):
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
        run_dir = SWEEPS[sweep] / f"seed{seed}"
        stored = json.loads((run_dir / "analysis" / "report.json").read_text())
        if stored["settings"] != asdict(SETTINGS):
            raise ValueError(f"{sweep} seed {seed} was analysed with {stored['settings']}, not {asdict(SETTINGS)}.")
        trained = load_trained_run(run_dir, CPU)
        run, cfg = trained.run, trained.cfg
        filters = {"trained": run.acting_filter, "untrained": initial_acting_filter(trained, CPU)}
        env = lambda stream: BatchedPOMDPEnv(tiger, episodes, cfg.env.max_steps, _stream(stream), CPU)  # noqa: E731
        # Histories, played once (section 2): random as analyze_beliefs plays them, then the planner on 3 and 4.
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
        row = {"sweep": sweep, "seed": seed, "commit": commit, "episodes": episodes,
               "checkpoint_collection": trained.checkpoint_collection, "probes": {}, "decisions": {}, "decoded_gap": {}}
        for name, belief_filter in filters.items():
            data = {source: tuple(build_probe_dataset(tiger, belief_filter, batch) for batch in pair)
                    for source, pair in (("random", random_episodes), ("agent", agent_episodes))}
            fits = {source: _fits(pair, SETTINGS.mlp_probe_steps) for source, pair in data.items()}
            row["probes"][name] = {f"{kind}/{source}": _report(fits[source][kind][1])
                                   for source in fits for kind in ("linear", "mlp")}
            held_out = data["agent"][1]
            row["decisions"][name] = {
                kind: asdict(error_bounds(solution.value_function, action_values, tiger.discount, held_out.posteriors,
                                          fits["agent"][kind][0](held_out.latents)))
                for kind in ("linear", "mlp")}
            for kind in ("linear", "mlp"):                       # the probe fitted on RANDOM histories, as analyze_beliefs
                agent = DecodedBeliefAgent(belief_filter, fits["random"][kind][0], action_values, tiger.num_actions,
                                           tiger.num_observations, episodes)
                decoded = discounted_returns(play_episodes(env(5), agent)[0].rewards, tiger.discount)
                row["decoded_gap"].setdefault(name, {})[kind] = float((decoded - optimal).mean())
        row["stored"] = {"probes": {p: _report_dict(stored["probes"][p]) for p in PROBES},
                         "decisions": {kind: stored["bounds"][f"{kind}/agent"] for kind in ("linear", "mlp")},
                         "decoded_gap": {kind: stored["returns"][f"decoded_{kind}"]["mean"] - stored["returns"]["optimal"]["mean"]
                                         for kind in ("linear", "mlp")}}
        row["seconds"] = time.time() - start
        tmp = out / sweep / f"seed{seed}.json.tmp"
        tmp.write_text(json.dumps(row))
        os.replace(tmp, out / sweep / f"seed{seed}.json")
        print(f"{sweep} seed {seed}: analysed in {row['seconds']:.0f} s (values are read once, by readout)", flush=True)


def _report_dict(report: dict) -> dict:
    return {k: v for k, v in report.items() if k != "by_posterior"}


def _interval(values: list[float], digits: int) -> str:
    x = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return f"{x.mean():.{digits}f} [{x.mean() - half:.{digits}f}, {x.mean() + half:.{digits}f}]"


def _line(label: str, values: list[float], digits: int) -> str:
    return f"    {label:<52} {_interval(values, digits)}  per seed {np.round(values, digits).tolist()}"


def readout() -> None:
    # C-w registers A1 on the 20 runs of C-u.1: both of its sweeps must be complete before anything is read (a review of
    # 2026-12-11: a sweep with no file was skipped silently). The stored sweeps are read only if all their runs exist.
    registered = ("rust_tiger_jepa", "rust_tiger_decoder")
    incomplete = [sweep for sweep in registered if not all((OUT / sweep / f"seed{seed}.json").exists() for seed in SEEDS)]
    if incomplete:
        raise SystemExit(f"not read: {incomplete} lack runs; C-w A1 reads the 20 runs of C-u.1 at once")
    for sweep in SWEEPS:
        done = [seed for seed in SEEDS if (OUT / sweep / f"seed{seed}.json").exists()]
        if not done:
            continue
        if len(done) != len(SEEDS):
            raise SystemExit(f"not read: {sweep} has {len(done)} of {len(SEEDS)} runs analysed")
        rows = [json.loads((OUT / sweep / f"seed{seed}.json").read_text()) for seed in SEEDS]
        print(f"\n=== A1, {SWEEPS[sweep]}: trained against the run's untrained filter, the same probes on the same "
              f"histories (analysis seed {SETTINGS.seed}, {SETTINGS.episodes} episodes; commits "
              f"{sorted({row['commit'][:7] for row in rows})}); Student-t 95% over the {len(rows)} training seeds")
        print("  probes (held-out histories)")
        for probe in PROBES:
            for key, digits in (("mean_l1", 4), ("mean_kl", 5)):
                trained = [row["probes"]["trained"][probe][key] for row in rows]
                untrained = [row["probes"]["untrained"][probe][key] for row in rows]
                print(_line(f"{probe} {key}, trained", trained, digits))
                print(_line(f"{probe} {key}, untrained", untrained, digits))
                print(_line(f"{probe} {key}, trained - untrained", [a - b for a, b in zip(trained, untrained)], digits))
                print(_line(f"{probe} {key}, stored report (trained, GPU)", [row["stored"]["probes"][probe][key] for row in rows], digits))
        print("  decisions on the agent's held-out histories (acting on the decoded belief with the exact Q*)")
        for kind in ("linear", "mlp"):
            for key in DECISION_KEYS:
                trained = [row["decisions"]["trained"][kind][key] for row in rows]
                untrained = [row["decisions"]["untrained"][kind][key] for row in rows]
                print(_line(f"{kind} {key}, trained", trained, 5))
                print(_line(f"{kind} {key}, untrained", untrained, 5))
                print(_line(f"{kind} {key}, trained - untrained", [a - b for a, b in zip(trained, untrained)], 5))
        print("  decoded-belief agent (probe fitted on random histories) minus the optimal agent, paired returns, stream 5")
        for kind in ("linear", "mlp"):
            trained = [row["decoded_gap"]["trained"][kind] for row in rows]
            untrained = [row["decoded_gap"]["untrained"][kind] for row in rows]
            print(_line(f"{kind}, trained", trained, 3))
            print(_line(f"{kind}, untrained", untrained, 3))
            print(_line(f"{kind}, trained - untrained", [a - b for a, b in zip(trained, untrained)], 3))
            print(_line(f"{kind}, stored report (trained, GPU)", [row["stored"]["decoded_gap"][kind] for row in rows], 3))
        print(f"  cost: {np.mean([row['seconds'] for row in rows]) / 60:.1f} min per run on one CPU thread")


def main() -> None:
    parser = argparse.ArgumentParser(description="A1: the Tiger probes against the run's untrained filter (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--sweep", required=True, choices=sorted(SWEEPS))
    p.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    p.add_argument("--episodes", type=int, default=SETTINGS.episodes)
    p.add_argument("--out", type=Path, default=None)
    sub.add_parser("readout")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): this analysis runs on the CPU (section 4).")
    if args.command == "play":
        play(args.sweep, args.seeds, args.episodes, args.out)
    else:
        readout()


if __name__ == "__main__":
    main()
