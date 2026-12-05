# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_wumpus_belief.py
# ==============================================================================
# THE EXACT WUMPUS BELIEF AND THE REFERENCE AGENT IN RUST AGAINST THE TORCH IMPLEMENTATION OF python-final (PHASE 5)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question: do the Rust filter (rust/ipomdp-core/src/wumpus.rs, section 7) and the Rust reference agent
#    (rust/ipomdp-core/src/wumpus_reference.rs) give what the torch tracker and the Python agent of tag python-final
#    give on the same histories, and at what cost?
# 2. How: a probe on tag python-final (src/ extracted with `git archive`, first on PYTHONPATH; one torch thread) plays
#    its reference agent at the analysis's three risk thresholds (0, 0.4 and 1; experiments/wumpus.py) on GAMES games
#    of 50 steps for each of two development seeds, and runs its tracker over the risk-0.4 games of the first seed
#    and over GAMES uniformly random games. This tree then REPLAYS every recorded history: at every step its agent
#    decides from the same history (initial observation, actions and observations so far), so every decision is
#    compared, also those after a decision that differed.
#    - Games run in calls of CHUNK = 32 (simulator seed 10 * seed + chunk): python-final's tracker steps every
#      (game, layout) pair as torch tensors, and one call over 256 games grew past 8 GB (3 GB resident, 5 GB swapped;
#      the first attempt, stopped 2026-12-04). Both sides are timed on the same calls.
# 3. Checks (fixed before the run):
#    a. Decisions: the Rust agent's action equals python-final's at every step of every recorded game, except where
#       wumpus_reference.rs (section 2) allows a difference: rule (d) at an exact tie of the lowest frontier danger,
#       or with the lowest danger exactly equal to the threshold. Each difference is printed with its game, its step
#       and its class; any other difference fails the check.
#    b. Filter: on every recorded history the consistent-layout counts and the hunter's state are equal, and the pit,
#       wumpus and gold marginals agree within 1e-12 (python-final sums weights 1/n, this tree divides counts).
#    c. Supervision targets (domain/wumpus.py, section 6): equal cell, heading and live flags; soft targets within
#       1e-6 (float32).
#    d. Seconds: the reference agent's play (simulator included; this tree's simulator draws other games from the
#       same seeds) and the episode filter, python-final against Rust.
# 4. Usage (CPU only, under 3 GB, a few minutes, most of it python-final):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#          uv run python reports/2026-12-02_rust_migration/compare_wumpus_belief.py
# ==============================================================================

import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")
GAMES, STEPS, CHUNK = 256, 50, 32           # section 2: games are played and filtered CHUNK at a time
SEEDS = (12345, 12346)                       # development seeds
THRESHOLDS = (0.0, 0.4, 1.0)                 # experiments/wumpus.py, reference_risk_thresholds
RANDOM_SEED = 12347
MARGINAL_TOLERANCE, SOFT_TOLERANCE = 1e-12, 1e-6


def play(world, agent, seed: int) -> tuple[dict, float]:
    """GAMES games of the agent made by agent(), CHUNK per call (section 2): the episodes and the seconds."""
    from ipomdp.domain.wumpus import WumpusSimulator
    from ipomdp.training import play_episodes
    parts, seconds = [], 0.0
    for c in range(GAMES // CHUNK):
        start = time.time()
        episodes, states = play_episodes(WumpusSimulator(world, CHUNK, STEPS, 10 * seed + c, CPU), agent())
        seconds += time.time() - start
        parts.append({"initial": episodes.initial_observations, "actions": episodes.actions,
                      "observations": episodes.observations, "rewards": episodes.rewards, "layouts": states[:, 0, 0]})
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}, seconds


def beliefs(tracker, initial, actions, observations) -> tuple[dict, float]:
    """The tracker's marginals, layout counts and hunter states (B, T + 1, ...), CHUNK games per call, and the
    seconds of filter_episodes alone (section 2)."""
    parts, seconds = [], 0.0
    for c in range(0, initial.shape[0], CHUNK):
        rows = slice(c, c + CHUNK)
        start = time.time()
        steps = tracker.filter_episodes(initial[rows], actions[rows], observations[rows])
        seconds += time.time() - start
        stack = lambda field: torch.stack([getattr(m, field) for m in steps], 1)  # noqa: E731
        parts.append({"pit": stack("pit"), "wumpus": stack("wumpus"), "gold": stack("gold"),
                      "layouts": stack("consistent_layouts"),
                      "hunters": torch.stack([stack("cell"), stack("heading"), stack("arrow").long(),
                                              stack("wumpus_alive").long(), stack("done").long()], -1)})
        targets = tracker.supervision_targets(initial[rows], actions[rows], observations[rows])
        parts[-1].update(zip(("cell", "heading", "soft", "live"), targets))
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}, seconds


def probe(out: Path) -> None:
    """Runs on tag python-final (section 2): its agent's games and its tracker's beliefs."""
    from ipomdp.agents import UniformRandomAgent, WumpusReferenceAgent
    from ipomdp.domain.wumpus import WumpusBeliefTracker, WumpusWorld
    torch.set_num_threads(1)
    world = WumpusWorld(CPU)
    record: dict = {"play": {}, "filter": {}}
    for threshold in THRESHOLDS:
        for seed in SEEDS:
            games, seconds = play(world, lambda: WumpusReferenceAgent(world, CHUNK, threshold), seed)
            record["play"][(threshold, seed)] = {"seconds": seconds, **games}
            print(f"   python-final: risk {threshold}, seed {seed}: {seconds:.1f} s", flush=True)
    random_games, _ = play(world, lambda: UniformRandomAgent(world.num_actions, CHUNK, RANDOM_SEED, CPU), RANDOM_SEED)
    for name, games in (("reference", record["play"][(0.4, SEEDS[0])]), ("random", random_games)):
        history = {k: games[k] for k in ("initial", "actions", "observations")}
        found, seconds = beliefs(WumpusBeliefTracker(world), *history.values())
        record["filter"][name] = {"seconds": seconds, **history, **found}
        print(f"   python-final: filter, {name} games: {seconds:.1f} s", flush=True)
    torch.save(record, out)


def run_probe(out: Path, pythonpath: str) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=pythonpath)
    print("== probe: python-final", flush=True)
    start = time.time()
    subprocess.run([sys.executable, __file__, "--probe", str(out)], check=True, env=env)
    print(f"   {time.time() - start:.0f} s", flush=True)


def neighbours(cell: int) -> list[int]:
    x, y = cell % 4, cell // 4
    return [nx + 4 * ny for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if 0 <= nx < 4 and 0 <= ny < 4]


def classify(threshold: float, counts: dict, hunter: list[int], visited: set[int]) -> str:
    """
    Check a: why the two agents may differ at a decision. Rule (d)'s frontier is the unvisited, not provably safe
    neighbours of the cells reachable through provably safe cells (turning is free, so every heading of a reachable
    cell is a search node). Returns "tie", "threshold" or "unexplained".
    """
    n, alive = counts["layouts"], bool(hunter[3])
    danger = [counts["pit"][c] + (counts["wumpus"][c] if alive else 0) for c in range(16)]
    safe = {c for c in range(16) if danger[c] == 0}
    reachable, todo = {hunter[0]}, [hunter[0]]
    while todo:
        for c in neighbours(todo.pop()):
            if c in safe and c not in reachable:
                reachable.add(c)
                todo.append(c)
    frontier = {t for c in reachable for t in neighbours(c) if t not in visited and t not in safe}
    if not frontier:
        return "unexplained"
    lowest = min(danger[t] for t in frontier)
    if Fraction(lowest, n) == Fraction(str(threshold)):
        return "threshold"
    if sum(danger[t] == lowest for t in frontier) > 1 and Fraction(lowest, n) <= Fraction(str(threshold)):
        return "tie"
    return "unexplained"


def check_decisions(record: dict) -> tuple[bool, list[tuple[float, float]]]:
    from ipomdp.agents import WumpusReferenceAgent
    from ipomdp.domain.wumpus import WumpusBeliefTracker, WumpusWorld
    world = WumpusWorld(CPU)
    ok, timings = True, []
    for (threshold, seed), games in record["play"].items():
        initial, actions, observations = games["initial"], games["actions"], games["observations"]
        beliefs = WumpusBeliefTracker(world).filter_episodes(initial, actions, observations)
        agent = WumpusReferenceAgent(world, GAMES, threshold)
        agent.reset(initial)
        differences: dict[str, int] = {}
        for t in range(STEPS):
            mine = agent.act()
            for g in (mine != actions[:, t]).nonzero().flatten().tolist():
                m = beliefs[t]
                n = int(m.consistent_layouts[g])
                counts = {"layouts": n, **{k: [round(float(v) * n) for v in getattr(m, k)[g]]
                                           for k in ("pit", "wumpus", "gold")}}
                hunter = [int(m.cell[g]), int(m.heading[g]), int(m.arrow[g]), int(m.wumpus_alive[g])]
                visited = {int(beliefs[s].cell[g]) for s in range(t + 1)}
                kind = classify(threshold, counts, hunter, visited)
                differences[kind] = differences.get(kind, 0) + 1
                print(f"     risk {threshold}, seed {seed}, game {g}, step {t}: python-final {int(actions[g, t])}, "
                      f"Rust {int(mine[g])} ({kind})")
            agent.update(actions[:, t], observations[:, t])
        passed = differences.get("unexplained", 0) == 0
        ok &= passed
        _, seconds = play(world, lambda: WumpusReferenceAgent(world, CHUNK, threshold), seed)
        timings.append((games["seconds"], seconds))
        print(f"  {'PASS' if passed else 'FAIL'} a. risk {threshold}, seed {seed}: {GAMES * STEPS} decisions replayed, "
              f"differences {differences or 'none'}; python-final's games won {float((games['rewards'] > 0).any(1).double().mean()):.3f}, "
              f"died {float((games['rewards'] < -500).any(1).double().mean()):.3f}")
    return ok, timings


def check_filter(record: dict) -> tuple[bool, list[tuple[str, float, float]]]:
    from ipomdp.domain.wumpus import WumpusBeliefTracker, WumpusWorld
    tracker = WumpusBeliefTracker(WumpusWorld(CPU))
    ok, timings = True, []
    for name, old in record["filter"].items():
        new, seconds = beliefs(tracker, old["initial"], old["actions"], old["observations"])
        timings.append((name, old["seconds"], seconds))
        exact = torch.equal(new["layouts"], old["layouts"]) and torch.equal(new["hunters"], old["hunters"])
        gap = max(float((new[k] - old[k]).abs().max()) for k in ("pit", "wumpus", "gold"))
        passed = exact and gap <= MARGINAL_TOLERANCE
        print(f"  {'PASS' if passed else 'FAIL'} b. {name} games: counts and hunter states "
              f"{'equal' if exact else 'DIFFER'}; largest marginal difference {gap:.1e} (tolerance {MARGINAL_TOLERANCE:.0e})")
        same = all(torch.equal(new[k], old[k]) for k in ("cell", "heading", "live"))
        soft_gap = float((new["soft"] - old["soft"]).abs().max())
        passed_c = same and soft_gap <= SOFT_TOLERANCE
        print(f"  {'PASS' if passed_c else 'FAIL'} c. {name} games: cell, heading and live {'equal' if same else 'DIFFER'}; "
              f"largest soft-target difference {soft_gap:.1e} (tolerance {SOFT_TOLERANCE:.0e})")
        ok &= passed and passed_c
    return ok, timings


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]))
        return
    torch.set_num_threads(1)
    commit = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], check=True, capture_output=True,
                            text=True).stdout.strip()
    print(f"commit {commit} (plus the working tree); {GAMES} games of {STEPS} steps per (risk, seed), seeds {SEEDS}, "
          f"{CHUNK} games per call; RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS', 'all')}")
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", "python-final", "src"], check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        out = Path(tmp) / "record.pt"
        run_probe(out, str(Path(tmp) / "src"))
        record = torch.load(out, weights_only=False)
    print("== this tree against python-final")
    decisions_ok, play_timings = check_decisions(record)
    filter_ok, filter_timings = check_filter(record)
    print("     d. seconds (python-final on one torch thread / Rust):")
    for (threshold, seed), (old, new) in zip(record["play"], play_timings):
        print(f"        play, risk {threshold}, seed {seed}, {GAMES} games x {STEPS} steps: {old:.1f} / {new:.2f} "
              f"(x{old / new:.0f})")
    for name, old, new in filter_timings:
        print(f"        filter_episodes, {name} games: {old:.2f} / {new:.3f} (x{old / new:.0f})")
    ok = decisions_ok and filter_ok
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    print(f"exit {0 if ok else 1}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
