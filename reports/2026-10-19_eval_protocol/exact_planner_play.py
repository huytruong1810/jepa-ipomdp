# ABSOLUTE PATH: reports/2026-10-19_eval_protocol/exact_planner_play.py
# ==============================================================================
# ONE PLAY OF THE FROZEN EXACT-BELIEF PLANNER ON AN ANALYSIS SEED'S 512 GAMES
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question:
#    - The exact-belief planner is a reference (PROTOCOL.md, "References"): it plays once per
#      ANALYSIS seed, not per training seed, because nothing in it is trained. Its per-game
#      rows are paired game by game with every training seed's games.npz of the same analysis
#      seed, which is what sweep.py --exact-planner-games aggregates (experiments/aggregate.py,
#      section 6).
#
# 2. Usage:
#      uv run reports/2026-10-19_eval_protocol/exact_planner_play.py <analysis_seed> [--sims=<N>]
#    Writes runs/references/wumpus_exact_planner_rust/seed<analysis_seed>/chunk<k>.npz per 128 games
#    and, once all four exist, games.npz with keys "exact_planner.return" / ".won" / ".died" and
#    "reference_risk0.4.return" (the heuristic on the same rows: the pairing check that
#    aggregate_games runs against every training seed's games.npz), plus "analysis_seed" and
#    "simulations".
#    Re-running skips finished chunks, so an interrupted play resumes per chunk (chunk files are written to a
#    .partial name and renamed, so a file that exists is complete).
#    - --sims=<N> (added 2026-12-11 for PROTOCOL C-v, the internal review's item M5c): the same planner with N
#      simulations per decision instead of the frozen 1000, written to its own directory
#      runs/references/wumpus_exact_planner_rust_sims<N>/seed<analysis_seed>/ with the same keys, so a games.npz
#      of one budget can never be taken for the other's. N = 50 is the learned planner's budget: the equal-budget
#      reference row. Nothing else of the configuration changes.
#    - The GPU must be visible (section 3, the pairing rows); the planner itself runs on the CPU threads.
#
# 3. Configuration (frozen on development games; planning/wumpus_exact_model.py, header 4):
#    full_info leaves, 1000 simulations, no rollouts, c_puct 1.25, observation prune 1e-3,
#    greedy argmax Q, the analysis stream of experiments/wumpus.py (stream_seed(seed, 1) for the
#    512-row simulator). The planner's streams are keyed by stream_seed(seed, 2) (search and rollouts,
#    one per game); the full_info leaf and greedy choice make them nearly irrelevant.
#    - 128 games per chunk, so an interrupted play resumes per chunk. The other rows of the 512-row
#      simulator take a fixed TURN_LEFT: layouts are drawn for every row at reset and the rules are
#      deterministic per row, so row i's game does not depend on what the other rows do (the smoke's
#      FirstRows argument).
#    - Since the Rust migration (2026-12) the planner is planning/wumpus_exact_model.py's ExactWumpusPlanner
#      (rust/ipomdp-core/src/wumpus.rs), on the CPU with RAYON_NUM_THREADS threads. The play of 2026-10-19 by the
#      torch planner of tag python-final (193 s per decision of 128 games on the GPU, ~11 h per play) stays in
#      runs/references/wumpus_exact_planner/; this script writes beside it, never over it.
#      Usage on the shared machine: RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 uv run ... with the GPU visible (about
#      1 GB of host memory, the full-information table, plus the CUDA context of the pairing rows).
#    - The planner's simulator runs on the CPU, ALWAYS (no device choice). Since the migration the simulator draws
#      its layouts from keyed per-row streams (domain/wumpus.py, header 4), so the CPU simulator plays the SAME
#      games as the GPU simulator of every training seed's analysis: the development stage l1 (2026-12-10) found
#      the heuristic's per-game returns of the two equal to 3.4e-13. (Until 2026-12-11 this bullet said the
#      opposite: it described the device generators of python-final.)
#    - The pairing rows (fixed 2026-12-11, after l1's pairing step failed on that 3.4e-13): the heuristic's
#      "reference_risk0.4.return" is the key that aggregate._check_pairing compares with np.array_equal against
#      every training seed's games.npz. The analysis (experiments/wumpus.py) plays the heuristic on the CUDA
#      device, and discounted_returns is a float64 matmul on the rewards' device, so the CPU sum differed from
#      the GPU sum in the last bits although the games and the actions were the same. The heuristic is therefore
#      played here exactly as the analysis plays it: a WumpusWorld and a 512-row simulator on the CUDA device,
#      the same stream, the same agent. The script refuses to start without a CUDA device rather than write rows
#      that cannot pair (no fallback). The exact planner's own rows stay CPU sums; they are paired by position,
#      never compared for equality.
#
# 4. Blindness:
#    - On a held-out analysis seed this script prints progress only, never a return: the number
#      is read once, in the registered readout (PROTOCOL.md C-a, C-o and C-v).
# ==============================================================================

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from ipomdp.agents import WumpusReferenceAgent
from ipomdp.domain import WumpusSimulator, WumpusWorld, game_outcome_flags
from ipomdp.experiments.wumpus import WumpusAnalysisSettings
from ipomdp.planning.wumpus_exact_model import ExactWumpusPlanner
from ipomdp.training import discounted_returns, play_episodes, stream_seed

FROZEN_SIMS, LEAF, ROLLOUTS, C_PUCT, PRUNE = 1000, "full_info", 0, 1.25, 1e-3
MAX_STEPS, CHUNK_ROWS, RISK = 50, 128, 0.4

parser = argparse.ArgumentParser(description="One play of the frozen exact-belief planner (section 2).")
parser.add_argument("seed", type=int, help="the analysis seed")
parser.add_argument("--sims", type=int, default=FROZEN_SIMS,
                    help=f"simulations per decision (default: the frozen {FROZEN_SIMS}; section 2)")
args = parser.parse_args()
seed, sims = args.seed, args.sims
if sims < 1:
    raise ValueError(f"--sims must be at least 1, got {sims}.")
if not torch.cuda.is_available():
    raise RuntimeError("The pairing rows are played on the CUDA device, as the analysis plays them (section 3): "
                       "run with the GPU visible.")
dev, analysis_dev = torch.device("cpu"), torch.device("cuda")
settings = WumpusAnalysisSettings(seed=seed)
world = WumpusWorld(dev)
home = "wumpus_exact_planner_rust" if sims == FROZEN_SIMS else f"wumpus_exact_planner_rust_sims{sims}"
out = Path("runs/references") / home / f"seed{seed}"
out.mkdir(parents=True, exist_ok=True)
if settings.episodes % CHUNK_ROWS:
    raise ValueError(f"{settings.episodes} games do not split into chunks of {CHUNK_ROWS}.")
print(f"exact-belief planner, analysis seed {seed}, {sims} simulations per decision -> {out}", flush=True)


def simulator(world: WumpusWorld, device: torch.device) -> WumpusSimulator:
    return WumpusSimulator(world, settings.episodes, MAX_STEPS, stream_seed(settings.seed, 1), device)


class Rows:
    """Plays rows [start, start + count) of the 512-row stream; the others take a fixed TURN_LEFT."""

    def __init__(self, actor, start: int, count: int, total: int):
        self.actor, self.rows, self.batch_size = actor, slice(start, start + count), total
        self.started, self.decisions = time.time(), 0

    def reset(self, initial_observation):
        self.actor.reset(initial_observation[self.rows])

    def update(self, action, observation):
        self.actor.update(action[self.rows], observation[self.rows])

    def act(self):
        action = torch.full((self.batch_size,), int(1), dtype=torch.int64, device=dev)
        action[self.rows] = self.actor.act()
        self.decisions += 1
        if self.decisions % 5 == 0:
            print(f"  [{time.strftime('%H:%M:%S')}] decision {self.decisions}; {time.time() - self.started:.0f} s",
                  flush=True)
        return action


for chunk in range(settings.episodes // CHUNK_ROWS):
    path = out / f"chunk{chunk}.npz"
    if path.exists():
        print(f"chunk {chunk}: done ({path})", flush=True)
        continue
    print(f"[{time.strftime('%H:%M:%S')}] chunk {chunk}: rows {chunk * CHUNK_ROWS}-{(chunk + 1) * CHUNK_ROWS - 1}",
          flush=True)
    planner = ExactWumpusPlanner(world, CHUNK_ROWS, sims, MAX_STEPS, LEAF, ROLLOUTS, C_PUCT, PRUNE,
                                 seed=stream_seed(seed, 2))
    actor = Rows(planner, chunk * CHUNK_ROWS, CHUNK_ROWS, settings.episodes)
    episodes, _ = play_episodes(simulator(world, dev), actor)
    rewards = episodes.rewards[actor.rows]
    won, died = game_outcome_flags(rewards)
    partial = path.with_name(f"{path.stem}.partial.npz")       # atomic: a crash never leaves a truncated chunk
    np.savez(partial, returns=discounted_returns(rewards, world.discount).cpu().numpy(), won=won.cpu().numpy(),
             died=died.cpu().numpy(), seconds=time.time() - actor.started)
    os.replace(partial, path)
    print(f"[{time.strftime('%H:%M:%S')}] chunk {chunk}: saved {path}", flush=True)
    del planner, actor, episodes

chunks = [np.load(out / f"chunk{chunk}.npz") for chunk in range(settings.episodes // CHUNK_ROWS)]
# The pairing rows on the analysis device, as experiments/wumpus.py plays them (section 3).
analysis_world = WumpusWorld(analysis_dev)
reference, _ = play_episodes(simulator(analysis_world, analysis_dev),
                             WumpusReferenceAgent(analysis_world, settings.episodes, RISK))
partial = out / "games.partial.npz"
np.savez(partial,
         **{"exact_planner.return": np.concatenate([c["returns"] for c in chunks]),
            "exact_planner.won": np.concatenate([c["won"] for c in chunks]),
            "exact_planner.died": np.concatenate([c["died"] for c in chunks]),
            f"reference_risk{RISK}.return": discounted_returns(reference.rewards, analysis_world.discount).cpu().numpy(),
            "analysis_seed": np.int64(seed), "simulations": np.int64(sims)})
os.replace(partial, out / "games.npz")
print(f"games: {out / 'games.npz'}", flush=True)
