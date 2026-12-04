# ABSOLUTE PATH: reports/2026-10-19_eval_protocol/paired_episodes.py
# ==============================================================================
# OUR AGENT ON THE 256 PAIRED EPISODES OF C-r (TIGER AND LEVEL-1 INTERACTIVE TIGER; CPU)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. The Question:
#    - C-r plays BA-POMCP on the 256 episodes of simulator seed 11 (ba_pomcp_baseline.py). This script plays every
#      trained run of a sweep on the same episodes with its greedy learned planner, paired per episode with the same
#      reference agent, so "BA-POMCP minus ours" is a difference of two gaps measured on identical environment numbers:
#        Tiger              the exact optimal agent: exact filter and the greedy action of the certified V* (tolerance
#                           1e-3, prune epsilon 1e-6), as ba_pomcp_baseline.py readout computes it;
#        Interactive Tiger  the reference agent of a benchmark file: exact filter of the fold and the action of the best
#                           lower-bound vector (experiments/interactive_analysis.py, section 2); its value is >= L.
#    - BA-POMCP is told the state space (on the fold, the interactive state space, which reveals the size and
#      structure of j's controller) and the rewards; ours is told neither. Every readout line says so.
#    - It generalises itiger_paired_episodes.py (C-s.2, run on the numpy tree of tag python-final) to both domains, and
#      on Tiger it replaces the N = 50 column of C-q.3 (reports/2026-11-16_code_audit/learned_planner_budget.py) as the
#      source of "ours" for C-r (ba_pomcp_baseline.py, section 8): the same planner, the same episodes, the same
#      optimal agent.
#
# 2. The Planner Is the One the Analysis Scores:
#    - best.pt, the acting (Polyak) copies, loaded strictly (experiments/runs.py, load_trained_run); the run's own
#      search budget, c_puct and observation_prune; dirichlet_epsilon 0 and temperature 0, so nothing is sampled and
#      the planner's and the agent's seeds (0, as C-q.3 and C-s.2) select nothing.
#
# 3. One CPU Thread:
#    - The episodes do not depend on the device since migration phase 2 (the simulator draws row i from the stream
#      (seed, i); domain/env.py). The networks may round differently on another device or with more threads, which
#      could flip a near-tied decision, so the play stays on one CPU thread, as C-q.3 and C-s.2 did. The GPU must be
#      hidden.
#    - Checked, not assumed: on the fold, reference_sets refuses a run whose fold is not the benchmark's; the readout
#      refuses seeds whose reference returns differ (other episodes or another reference agent).
#
# 4. Jobs and Continuation:
#    - `play` writes one file per seed, <sweep>/seed<k>/paired_seed11.npz (per-episode returns of the learned planner
#      and of the reference agent, the domain, the budget, the checkpoint's collection, seconds, peak memory, commit),
#      atomically, and skips a seed whose file exists.
#    - `readout` raises unless every requested seed has its file. It prints the per-seed paired gaps, their mean with a
#      Student-t 95% interval over the seeds (the interval to cite), and, given the BA-POMCP campaign's directory
#      (--ba-pomcp, ba_pomcp_baseline.py's OUT), BA-POMCP minus ours for every arm by Welch's two-sample t on the
#      per-run against the per-seed gaps. The per-run gaps are computed here from the campaign's own evaluation files
#      and this script's reference returns (the same episodes and the same reference agent as the campaign's readout).
#    - It reads data: on registered seeds it is run once, after `play` has finished for all of them.
#
# 5. Use (from the repository root):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 uv run python reports/2026-10-19_eval_protocol/paired_episodes.py \
#          play runs/sweeps/<name> --seeds 0,1,2,3,4,5,6,7,8,9 [--benchmark runs/benchmarks/rust/itiger_level1.pt]
#      CUDA_VISIBLE_DEVICES= uv run python reports/2026-10-19_eval_protocol/paired_episodes.py \
#          readout runs/sweeps/<name> --seeds 0,...,9 [--benchmark ...] [--ba-pomcp runs/baselines/ba_pomcp_rust]
#    - --benchmark is required for an Interactive Tiger sweep and refused for a Tiger sweep.
# ==============================================================================

import argparse
import math
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from ipomdp.agents import PlanningAgent
from ipomdp.domain import BatchedPOMDPEnv, FinitePOMDP, belief_update, solve_infinite_horizon
from ipomdp.experiments.interactive_analysis import InteractiveBenchmark, reference_sets
from ipomdp.experiments.runs import load_trained_run
from ipomdp.planning import BeliefTreeSearch

CPU = torch.device("cpu")
EPISODES, STEPS, SIMULATOR_SEED = 256, 100, 11
OUTPUT = f"paired_seed{SIMULATOR_SEED}.npz"
# The C-r arms and their layout (ba_pomcp_baseline.py: ARMS, RUNS, CHUNK and job_path); scripts do not import each other.
BA_POMCP_ARMS = {"tiger": ("main", "matched", "uniform", "weak"), "itiger": ("main", "known_t")}
BA_POMCP_RUNS, BA_POMCP_CHUNKS = 10, 8
TOLD = {"tiger": "told the states and the rewards", "itiger": "told the interactive state space and the rewards"}


class ReferenceAgent:
    """Exact Bayes filter and the greedy action of an alpha-vector set (section 1)."""

    def __init__(self, model: FinitePOMDP, value_function):
        self.model, self.value_function, self.state = model, value_function, None

    def reset(self, initial_observation) -> None:
        self.state = self.model.initial_belief.expand(EPISODES, -1).clone()

    def act(self):
        return self.value_function.greedy_action(self.state)

    def update(self, action, observation) -> None:
        self.state = belief_update(self.model, self.state, action, observation)


def play_episodes(model: FinitePOMDP, agent) -> np.ndarray:
    """Discounted returns of `agent` on the EPISODES paired episodes of SIMULATOR_SEED; (EPISODES,)."""
    env = BatchedPOMDPEnv(model, EPISODES, STEPS, SIMULATOR_SEED, CPU)
    env.reset()
    agent.reset(None)
    returns = torch.zeros(EPISODES, dtype=torch.float64)
    for t in range(STEPS):
        action = agent.act()
        out = env.step(action)
        agent.update(action, out.observation)
        returns += model.discount ** t * out.reward.double()
    return returns.numpy()


def reference_values(domain: str, model: FinitePOMDP, benchmark: Path | None):
    """Section 1: the reference agent's vector set on this run's model."""
    if domain == "tiger":
        if benchmark is not None:
            raise ValueError("a Tiger sweep is scored against the certified optimum, not a benchmark file.")
        return solve_infinite_horizon(model, tolerance=1e-3, prune_epsilon=1e-6).value_function
    if domain == "itiger":
        if benchmark is None:
            raise ValueError("an Interactive Tiger sweep needs --benchmark.")
        return reference_sets(InteractiveBenchmark.load(benchmark), model)[0]    # refuses another fold
    raise ValueError(f"paired episodes are defined for tiger and itiger runs, got {domain}.")


def play(sweep: Path, seeds: list[int], benchmark: Path | None) -> None:
    torch.set_num_threads(1)
    commit = subprocess.run(["git", "log", "-1", "--format=%H"], check=True, capture_output=True, text=True).stdout.strip()
    for seed in seeds:
        path = sweep / f"seed{seed}" / OUTPUT
        if path.exists():
            print(f"seed {seed}: {path} exists, skipped", flush=True)
            continue
        start = time.time()
        trained = load_trained_run(sweep / f"seed{seed}", CPU)
        model, mcts, domain = trained.setup.domain, trained.cfg.mcts, str(trained.cfg.env.name)
        if domain == "itiger" and int(trained.cfg.env.level) != 1:
            raise ValueError("C-r's Interactive Tiger episodes are those of the level-1 fold.")
        reference = play_episodes(model, ReferenceAgent(model, reference_values(domain, model, benchmark)))
        search_model = trained.run.eval_agent.model
        planner = BeliefTreeSearch(search_model, mcts.num_simulations, mcts.c_puct, mcts.dirichlet_alpha,
                                   dirichlet_epsilon=0.0, seed=0, observation_prune=mcts.observation_prune)
        learned = play_episodes(model, PlanningAgent(search_model, planner, EPISODES, temperature=0.0, seed=0, device=CPU))
        seconds, peak = time.time() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, learned=learned, reference=reference, domain=domain, simulations=mcts.num_simulations,
                 checkpoint_collection=trained.checkpoint_collection, seconds=seconds, peak_rss_mb=peak,
                 commit=commit, benchmark=str(benchmark))
        os.replace(tmp, path)
        # Timing and memory only: no return is printed here, the seeds are read once by `readout` (section 4).
        print(f"seed {seed}: played in {seconds:.0f} s at N = {mcts.num_simulations}, peak RSS {peak:.0f} MB", flush=True)


def _t_interval(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(values.mean())
    half = float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return mean, mean - half, mean + half


def _welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff, half = float(a.mean() - b.mean()), float(stats.t.ppf(0.975, df) * math.sqrt(va + vb))
    return diff, diff - half, diff + half, float(df)


def ba_pomcp_gaps(campaign: Path, domain: str, arm: str, reference: np.ndarray) -> np.ndarray:
    """Section 4: an arm's per-run paired gaps from the campaign's evaluation files; raises if one is missing."""
    gaps = np.zeros(BA_POMCP_RUNS)
    for run in range(BA_POMCP_RUNS):
        returns = np.full(EPISODES, np.nan)
        for chunk in range(BA_POMCP_CHUNKS):
            data = np.load(campaign / domain / arm / f"run{run}_eval{chunk}.npz")
            returns[data["rows"]] = data["returns"]
        if np.isnan(returns).any():
            raise ValueError(f"{campaign}/{domain}/{arm} run {run} does not cover the {EPISODES} episodes.")
        gaps[run] = float((returns - reference).mean())
    return gaps


def readout(sweep: Path, seeds: list[int], benchmark: Path | None, campaign: Path | None) -> None:
    if len(seeds) < 2:
        raise ValueError("an interval over seeds needs at least two seeds.")
    rows = [np.load(sweep / f"seed{seed}" / OUTPUT) for seed in seeds]          # raises on a missing seed
    domain = str(rows[0]["domain"])
    for row in rows:
        if str(row["domain"]) != domain or str(row["benchmark"]) != str(benchmark):
            raise ValueError("the seeds were played on different domains or against different benchmark files.")
        if not np.array_equal(row["reference"], rows[0]["reference"]):
            raise ValueError("the seeds were not played on the same episodes: their reference returns differ.")
    reference = rows[0]["reference"]
    returns = np.stack([row["learned"] for row in rows])
    gaps = (returns - reference[None]).mean(axis=1)
    mean, low, high = _t_interval(gaps)
    label = "exact optimal agent" if domain == "tiger" else f"reference agent of {benchmark}"
    if domain == "itiger":
        b = InteractiveBenchmark.load(benchmark)
        print(f"certified bracket [{b.lower:.5f}, {b.upper:.5f}] ({b.source})")
    print(f"{label}: {reference.mean():.3f} on the {EPISODES} paired episodes of simulator seed {SIMULATOR_SEED}")
    print(f"ours ({sweep}, seeds {seeds}; told neither the states nor the rewards): return {returns.mean():.3f}; gap to "
          f"the {label} {mean:+.3f} [{low:+.3f}, {high:+.3f}] (Student-t over {len(seeds)} seeds); per seed "
          f"{np.round(gaps, 3).tolist()}")
    if campaign is not None:
        for arm in BA_POMCP_ARMS[domain]:
            theirs = ba_pomcp_gaps(campaign, domain, arm, reference)
            diff, dlow, dhigh, df = _welch(theirs, gaps)
            t_mean, t_low, t_high = _t_interval(theirs)
            print(f"  BA-POMCP {arm} ({TOLD[domain]}): gap {t_mean:+.3f} [{t_low:+.3f}, {t_high:+.3f}] over "
                  f"{BA_POMCP_RUNS} runs; minus ours {diff:+.3f} [{dlow:+.3f}, {dhigh:+.3f}] (Welch, {df:.1f} df)")
    seconds = [float(row["seconds"]) for row in rows]
    print(f"cost of the play per seed: {np.mean(seconds):.0f} s on one CPU thread (model build included), peak RSS "
          f"{max(float(row['peak_rss_mb']) for row in rows):.0f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Our agent on the paired episodes of C-r (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("play", "readout"):
        p = sub.add_parser(name)
        p.add_argument("sweep", type=Path, help="Directory holding seed<k>/ run directories (a sweep).")
        p.add_argument("--seeds", required=True, type=lambda s: [int(k) for k in s.split(",")])
        p.add_argument("--benchmark", type=Path, default=None, help="Interactive Tiger: the benchmark file.")
        if name == "readout":
            p.add_argument("--ba-pomcp", type=Path, default=None, help="The C-r campaign directory (section 4).")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): the play runs on one CPU thread (section 3).")
    if args.command == "play":
        play(args.sweep, args.seeds, args.benchmark)
    else:
        readout(args.sweep, args.seeds, args.benchmark, args.ba_pomcp)


if __name__ == "__main__":
    main()
