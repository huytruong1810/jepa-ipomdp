# ABSOLUTE PATH: reports/2026-12-02_rust_migration/wumpus_returns_play.py
# ==============================================================================
# THE RETURNS OF A WUMPUS RUN'S ANALYSIS WITHOUT ITS PROBES: ONE CHECKPOINT ON ONE ANALYSIS SET
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - PROTOCOL C-v analyses every held-out training seed on five analysis sets (ruling of 2026-12-09, after the
#      internal review's item M2: the analysis episode set moves a return by more than the interval over training
#      seeds, C-u.4, C-u.5, C-q.9). The probes do not move with the set (C-u.4, C-u.5), so they are fitted on set 1
#      only; sets 2-5 need the returns of every agent only. experiments/wumpus.py analyze_wumpus_run always fits
#      the probes (about 25 of its 30 minutes per seed), and src/ is frozen during the reruns, so this script plays
#      the analysis's returns without them.
#    - It also plays a run's last checkpoint: C-v reports latest.pt beside best.pt (ruling of 2026-12-09; the
#      reviewer's item M3). reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py writes latest.pt's networks
#      as checkpoints/final_retrain.pt in the selected-checkpoint payload, and --checkpoint final_retrain.pt plays it.
#
# 2. The Same Games, the Same Agents, the Same Streams (line for line analyze_wumpus_run):
#    - load_trained_run(run, cuda, checkpoint); the 512-row simulator on stream_seed(seed, 1); the greedy learned
#      planner (BeliefTreeSearch with the run's cfg.mcts, Dirichlet off, search stream stream_seed(seed, 2), agent
#      stream stream_seed(seed, 3)); the uniform random agent on stream_seed(seed, 4); the heuristic
#      (WumpusReferenceAgent) at every risk threshold of WumpusAnalysisSettings, each play on a fresh simulator of
#      the same stream. The per-agent summaries and games.npz rows are analyze_wumpus_run's own helpers
#      (experiments/wumpus.py _summary and _game_rows, imported, not copied), so a row here and a row of a full
#      analysis are the same function of the same games.
#    - Played on the CUDA device, as every analysis of the reruns: discounted_returns is a float64 matmul on the
#      rewards' device, and the aggregate pairs games.npz files with np.array_equal on the heuristic's rows
#      (experiments/aggregate.py _check_pairing). No CUDA device, no run (no fallback).
#    - --check: plays the checkpoint on a set whose full analysis exists (<run>/<compare>/games.npz) and requires
#      every key to be equal with np.array_equal. Nothing is written. The development stage l2 runs it before C-v.
#
# 3. Outputs (under <run>/<output>/; the script refuses to write into a directory that holds a games.npz or a
#    report.json, so it can never overwrite a full analysis):
#      games.npz     the rows of experiments/wumpus.py, section 2: "<agent>.return", ".won", ".died"
#      report.json   checkpoint, its collection, settings and the "returns" block of a full analysis (no "probes");
#                    "returns_only": true. The learned-replay check of exact_model_play.py reads
#                    returns.learned_planner.discounted_return from it, so EPR can be played on every set.
#
# 4. Blindness:
#    - Off the development analysis seed 12345 nothing is printed but the output path: the held-out numbers are
#      read once, by the registered readout (reports/2026-12-02_rust_migration/wumpus_rerun_readout.py).
#
# 5. Use (from the repository root; one GPU process through the queue):
#      .venv/bin/python reports/2026-12-02_rust_migration/wumpus_returns_play.py <run> --seed S --output D \
#          [--checkpoint best.pt|final_retrain.pt]
#      .venv/bin/python reports/2026-12-02_rust_migration/wumpus_returns_play.py <run> --seed S --check <compare> \
#          [--checkpoint ...]
# ==============================================================================

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np
import torch

from ipomdp.agents import PlanningAgent, UniformRandomAgent, WumpusReferenceAgent
from ipomdp.domain import WumpusSimulator, WumpusWorld
from ipomdp.experiments.runs import load_trained_run
from ipomdp.experiments.wumpus import WumpusAnalysisSettings, _game_rows, _summary
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training import play_episodes, stream_seed

DEVELOPMENT_SEED = 12345


def play_returns(run_dir: Path, settings: WumpusAnalysisSettings, device: torch.device) -> tuple[dict, dict]:
    """Section 2: (report, games) of analyze_wumpus_run without the probes."""
    trained = load_trained_run(run_dir, device, settings.checkpoint)
    world, run, cfg = trained.setup.domain, trained.run, trained.cfg
    if not isinstance(world, WumpusWorld):
        raise TypeError(f"{run_dir} is not a Wumpus World run ({cfg.env.name}).")
    n, length = settings.episodes, cfg.env.max_steps
    simulator = lambda: WumpusSimulator(world, n, length, stream_seed(settings.seed, 1), device)  # noqa: E731

    model = run.eval_agent.model
    planner = PlanningAgent(
        model, BeliefTreeSearch(model, cfg.mcts.num_simulations, cfg.mcts.c_puct, cfg.mcts.dirichlet_alpha,
                                dirichlet_epsilon=0.0, seed=stream_seed(settings.seed, 2),
                                observation_prune=cfg.mcts.observation_prune),
        n, temperature=0.0, seed=stream_seed(settings.seed, 3), device=device)
    agent_episodes, _ = play_episodes(simulator(), planner)
    random_episodes, _ = play_episodes(simulator(), UniformRandomAgent(world.num_actions, n,
                                                                       stream_seed(settings.seed, 4), device))
    report: dict = {"checkpoint": settings.checkpoint, "checkpoint_collection": trained.checkpoint_collection,
                    "checkpoint_eval_return": trained.checkpoint_eval_return,
                    "settings": asdict(settings), "returns_only": True,
                    "returns": {"learned_planner": _summary(agent_episodes, world.discount),
                                "random": _summary(random_episodes, world.discount)}}
    games = {**_game_rows("learned_planner", agent_episodes, world.discount),
             **_game_rows("random", random_episodes, world.discount)}
    for threshold in settings.reference_risk_thresholds:
        reference_episodes, _ = play_episodes(simulator(), WumpusReferenceAgent(world, n, threshold))
        report["returns"][f"reference_risk{threshold:g}"] = _summary(reference_episodes, world.discount)
        games.update(_game_rows(f"reference_risk{threshold:g}", reference_episodes, world.discount))
    return report, games


def main() -> None:
    parser = argparse.ArgumentParser(description="The returns of a Wumpus run's analysis without its probes.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", type=int, required=True, help="the analysis seed")
    parser.add_argument("--checkpoint", default="best.pt", help="file under <run>/checkpoints/ (section 1)")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", help="directory under the run for games.npz and report.json (section 3)")
    target.add_argument("--check", metavar="COMPARE", help="directory under the run holding a full analysis of the "
                                                           "same seed and checkpoint (section 2)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The analysis device is CUDA (section 2): run with the GPU visible.")
    device = torch.device("cuda")

    if args.check is not None:
        compare = args.run_dir / args.check
        stored_report = json.loads((compare / "report.json").read_text())
        if stored_report["settings"]["seed"] != args.seed or stored_report["checkpoint"] != args.checkpoint:
            raise ValueError(f"{compare} analysed seed {stored_report['settings']['seed']} at "
                             f"{stored_report['checkpoint']}, not seed {args.seed} at {args.checkpoint}.")
        settings = WumpusAnalysisSettings(seed=args.seed, checkpoint=args.checkpoint)
        _, games = play_returns(args.run_dir, settings, device)
        with np.load(compare / "games.npz") as data:
            stored = {key: data[key] for key in data.files}
        if set(stored) != set(games):
            raise ValueError(f"the keys differ: stored {sorted(stored)}, played {sorted(games)}.")
        different = [key for key in sorted(games) if not np.array_equal(games[key], stored[key])]
        for key in different:
            print(f"  DIFFERENT: {key}, {int((games[key] != stored[key]).sum())} of {len(games[key])} games", flush=True)
        if different:
            raise RuntimeError(f"CHECK FAILED: {len(different)} of {len(games)} keys differ from {compare}/games.npz.")
        print(f"CHECK PASSED: all {len(games)} keys equal {compare}/games.npz ({args.run_dir}, seed {args.seed}, "
              f"{args.checkpoint})", flush=True)
        return

    out = args.run_dir / args.output
    for name in ("games.npz", "report.json"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists: this script never overwrites an analysis (section 3).")
    settings = WumpusAnalysisSettings(seed=args.seed, output=args.output, checkpoint=args.checkpoint)
    report, games = play_returns(args.run_dir, settings, device)
    out.mkdir(exist_ok=True)
    partial = out / "games.partial.npz"                          # atomic: a file that exists is complete
    np.savez(partial, **games)
    os.replace(partial, out / "games.npz")
    (out / "report.partial.json").write_text(json.dumps(report, indent=2, default=str))
    os.replace(out / "report.partial.json", out / "report.json")
    if args.seed == DEVELOPMENT_SEED:
        for name, summary in report["returns"].items():
            print(f"  {name:<20} discounted return {summary['discounted_return']:8.2f} "
                  f"+- {summary['discounted_return_stderr']:.2f}", flush=True)
    print(f"returns: {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
