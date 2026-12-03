# ABSOLUTE PATH: reports/2026-12-02_rust_migration/exact_planner_dev_check.py
# ==============================================================================
# END-TO-END CHECK OF THE RUST EXACT-BELIEF PLANNER: THE FROZEN CONFIGURATION ON THE DEVELOPMENT GAMES
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question (migration plan of 2026-12-02, phase 3, verification): does the Rust planner, in the frozen reference
#    configuration (planning/wumpus_exact_model.py, header 4: full_info leaves, 1000 simulations, c_puct 1.25,
#    prune 1e-3, greedy), play as well as the torch planner did? compare_wumpus.py already shows equal rules,
#    values and expansions and equal search distributions; this is the whole-game check on top.
# 2. Games: the DEVELOPMENT set (analysis seed 12345's simulator stream, the stream of every development number),
#    never a held-out analysis seed, so no registered number is read (PROTOCOL.md, read-once rule). The Rust
#    simulator draws other layouts than the torch one did (domain/wumpus.py, header 4), so the games are not those
#    of the 2026-10-19 smoke, and the comparison is not paired game by game. The heuristic (agents/
#    wumpus_reference.py, risk 0.4) plays the same games in both, so the per-game gap exact - heuristic removes most
#    of the layout luck; the two gaps are compared by Welch's z (tolerance 5, CLAUDE.md, conventions), and the
#    raw returns are printed beside it.
#    - Stored: runs/wumpus/exact_planner/smoke_s1000_full_info_k0_n128.npz (128 development games, torch planner;
#      keys returns, reference).
#    - New: all 512 development games at once (one native search per game and decision, RAYON_NUM_THREADS threads).
# 3. Usage (CPU, ~1 GB, about half an hour on 4 threads):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#        uv run python reports/2026-12-02_rust_migration/exact_planner_dev_check.py
#    Writes runs/references/wumpus_exact_planner_rust/dev_check_seed12345.npz.
# ==============================================================================

import sys
import time
from pathlib import Path

import numpy as np
import torch

from ipomdp.agents import WumpusReferenceAgent
from ipomdp.domain import WumpusSimulator, WumpusWorld, game_outcome_flags
from ipomdp.experiments.wumpus import WumpusAnalysisSettings
from ipomdp.planning.wumpus_exact_model import ExactWumpusPlanner
from ipomdp.training import discounted_returns, play_episodes, stream_seed

SIMS, LEAF, C_PUCT, PRUNE, MAX_STEPS, RISK = 1000, "full_info", 1.25, 1e-3, 50, 0.4
CPU = torch.device("cpu")
STORED = Path("runs/wumpus/exact_planner/smoke_s1000_full_info_k0_n128.npz")
OUT = Path("runs/references/wumpus_exact_planner_rust/dev_check_seed12345.npz")


class Timed:
    """The planner, printing the time of every fifth decision."""

    def __init__(self, planner):
        self.planner, self.batch_size, self.decisions, self.started = planner, planner.batch_size, 0, time.time()

    def reset(self, o):
        self.planner.reset(o)

    def update(self, a, o):
        self.planner.update(a, o)

    def act(self):
        action = self.planner.act()
        self.decisions += 1
        if self.decisions % 5 == 0:
            print(f"  [{time.strftime('%H:%M:%S')}] decision {self.decisions}; {time.time() - self.started:.0f} s; "
                  f"{int(self.planner.statistics['searched'].sum())} games running", flush=True)
        return action


def mean_se(x: np.ndarray) -> str:
    return f"{x.mean():8.1f} +- {x.std(ddof=1) / len(x) ** 0.5:5.1f}"


def main() -> int:
    settings = WumpusAnalysisSettings()
    if settings.seed != 12345:
        raise ValueError(f"the development analysis seed is 12345, the settings say {settings.seed}.")
    world = WumpusWorld(CPU)
    simulator = lambda: WumpusSimulator(world, settings.episodes, MAX_STEPS, stream_seed(settings.seed, 1), CPU)  # noqa: E731
    planner = ExactWumpusPlanner(world, settings.episodes, SIMS, MAX_STEPS, LEAF, 0, C_PUCT, PRUNE,
                                 seed=stream_seed(settings.seed, 2))
    actor = Timed(planner)
    episodes, _ = play_episodes(simulator(), actor)
    seconds = time.time() - actor.started
    exact = discounted_returns(episodes.rewards, world.discount).numpy()
    won, died = (f.numpy() for f in game_outcome_flags(episodes.rewards))
    reference, _ = play_episodes(simulator(), WumpusReferenceAgent(world, settings.episodes, RISK))
    heuristic = discounted_returns(reference.rewards, world.discount).numpy()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, returns=exact, won=won, died=died, reference=heuristic, seconds=seconds)

    stored = np.load(STORED)
    old_gap, new_gap = stored["returns"] - stored["reference"], exact - heuristic
    se = (old_gap.var(ddof=1) / len(old_gap) + new_gap.var(ddof=1) / len(new_gap)) ** 0.5
    z = (new_gap.mean() - old_gap.mean()) / se
    print(f"\n== frozen configuration on development games ({seconds / 60:.1f} min for {len(exact)} games)")
    print(f"  torch (stored, {len(old_gap)} games): exact {mean_se(stored['returns'])}, heuristic "
          f"{mean_se(stored['reference'])}, gap {mean_se(old_gap)}")
    print(f"  rust  ({len(new_gap)} games):         exact {mean_se(exact)}, heuristic {mean_se(heuristic)}, "
          f"gap {mean_se(new_gap)}; won {won.mean():.1%}, died {died.mean():.1%}")
    print(f"  gap difference rust - torch {new_gap.mean() - old_gap.mean():+.1f} +- {se:.1f}, z {z:+.2f}: "
          f"{'PASS' if abs(z) < 5 else 'FAIL'} (tolerance 5)")
    return 0 if abs(z) < 5 else 1


if __name__ == "__main__":
    sys.exit(main())
