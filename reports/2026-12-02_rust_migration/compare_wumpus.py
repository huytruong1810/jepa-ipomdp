# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_wumpus.py
# ==============================================================================
# THE RUST EXACT-BELIEF WUMPUS PLANNER AGAINST THE TORCH ONE OF python-final: SAME RULES, SAME VALUES, SAME SEARCH
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question (migration plan of 2026-12-02, phase 3, verification): does rust/ipomdp-core/src/wumpus.rs compute
#    what domain/wumpus.py and planning/wumpus_exact_model.py (tag python-final) computed, and how much faster is a
#    decision of the frozen reference configuration?
# 2. Checks, in order of strength:
#    a. the layout table equals domain/wumpus.py's (same order, so layout indices agree);
#    b. the rules: every (layout, hunter state, action) over all 16,380 layouts, the 256 running hunter states and
#       16 finished ones, 5 actions (21.6 M steps): next state, observation and reward EQUAL to step_rules;
#    c. the full-information table V_k, k <= 10: equal bit for bit to python-final's full_information_values
#       (same operations in float64, rounded once to float32);
#    d. expansions at the roots and at one lazy child of 6 games after 5 random steps: R and P to 1e-12, the
#       full_info leaf values to 1e-9 relative (the per-branch sums run in a different order);
#    e. the search itself: root visit counts and Q values of the two planners over independent seeds on the same 4
#       games (50 simulations, full_info leaves, prune 1e-3, no root noise, window 20 so the old table fits the
#       memory cap), Welch z per (game, action) of the games still running, tolerance 5 (CLAUDE.md, conventions);
#       the streams differ, so the comparison is in distribution. A finished game is searched by the torch planner
#       only (planning/wumpus_exact_model.py, header 5): its Q values must be 0 in both;
#    f. speed: one decision of the frozen configuration (1000 simulations) on 128 games at the start of play (the
#       costliest decision: most layouts consistent), against the stored 193 s of the torch planner on the GPU
#       (planning/wumpus_exact_model.py, header 4) and against the torch planner on this CPU at a budget it can
#       finish (8 games, 50 simulations).
# 3. Usage (CPU only, < 3 GB, about 10 minutes):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#        uv run python reports/2026-12-02_rust_migration/compare_wumpus.py
# ==============================================================================

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ipomdp import _core
from ipomdp.domain import WumpusSimulator, WumpusWorld
from ipomdp.domain.wumpus import WumpusState
from ipomdp.planning.wumpus_exact_model import ExactWumpusPlanner, full_information_values

ROOT = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")
torch.set_num_threads(1)
WORLD = WumpusWorld(CPU)


def old_module(path: str, name: str, replacements: dict[str, str]):
    """A module of tag python-final, loaded under its own name."""
    source = subprocess.run(["git", "-C", str(ROOT), "show", f"python-final:{path}"], check=True, capture_output=True,
                            text=True).stdout
    for a, b in replacements.items():
        source = source.replace(a, b)
    file = Path(__file__).with_name(f"_old_{name}.py")
    file.write_text(source)
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    file.unlink()
    return module


OLD_MODEL = old_module("src/ipomdp/planning/wumpus_exact_model.py", "old_wumpus_exact_model",
                       {"from ..domain.wumpus import": "from ipomdp.domain.wumpus import",
                        "from .search_model import": "from ipomdp.planning.search_model import"})
OLD_TREE = old_module("src/ipomdp/planning/mcts.py", "old_mcts",
                      {"from .search_model import SearchModel": "from ipomdp.planning.search_model import SearchModel"})


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    return ok


def layouts() -> bool:
    pit, wumpus, gold = _core.wumpus_layouts()
    bits = torch.from_numpy(pit.astype(np.int64)).unsqueeze(1) >> torch.arange(16) & 1
    ok = (torch.equal(bits.bool(), WORLD.pit) and torch.equal(torch.from_numpy(wumpus.astype(np.int64)), WORLD.wumpus)
          and torch.equal(torch.from_numpy(gold.astype(np.int64)), WORLD.gold))
    return check("a. layout table", ok, f"{len(wumpus)} layouts")


def rules() -> bool:
    hunters = [(h // 16, (h // 4) % 4, (h // 2) % 2, h % 2, 0) for h in range(256)]
    rng = np.random.default_rng(0)
    hunters += [(int(rng.integers(16)), int(rng.integers(4)), int(rng.integers(2)), int(rng.integers(2)), 1)
                for _ in range(16)]
    mismatches, total = 0, 0
    for start in range(0, len(hunters), 16):
        block = torch.tensor(hunters[start:start + 16])                                          # (16, 5)
        lay = torch.arange(WORLD.num_layouts).repeat_interleave(16 * 5)
        hun = block.repeat_interleave(5, 0).repeat(WORLD.num_layouts, 1)
        act = torch.arange(5).repeat(WORLD.num_layouts * 16)
        state = WumpusState(lay, hun[:, 0], hun[:, 1], hun[:, 2].bool(), hun[:, 3].bool(), hun[:, 4].bool())
        nxt, obs, rew = WORLD.step_rules(state, act)
        expected = torch.stack([nxt.cell, nxt.heading, nxt.arrow.long(), nxt.wumpus_alive.long(), nxt.done.long()], 1)
        r_next, r_obs, r_rew = _core.wumpus_step(lay.numpy(), hun.contiguous().numpy(), act.numpy())
        bad = ((torch.from_numpy(r_next) != expected).any(1) | (torch.from_numpy(r_obs) != obs)
               | (torch.from_numpy(r_rew) != rew.double()))
        mismatches += int(bad.sum())
        total += lay.numel()
    return check("b. rules", mismatches == 0, f"{mismatches} mismatches in {total:,} (layout, state, action) steps")


def values() -> bool:
    old = OLD_MODEL.full_information_values(WORLD, 10)
    new = full_information_values(WORLD, 10)
    return check("c. full-information table, k <= 10", torch.equal(old, new),
                 f"max |diff| {float((old - new).abs().max()):.3g} over {old.numel():,} entries")


def random_play(games: int, steps: int, seed: int):
    sim = WumpusSimulator(WORLD, games, 50, seed, CPU)
    first = sim.reset()
    gen = torch.Generator().manual_seed(seed)
    actions, observations = [torch.zeros(games, 0, dtype=torch.int64)], [torch.zeros(games, 0, dtype=torch.int64)]
    for _ in range(steps):
        a = torch.randint(0, 5, (games,), generator=gen)
        actions.append(a[:, None])
        observations.append(sim.step(a).observation[:, None])
    return first, torch.cat(actions, 1), torch.cat(observations, 1)


def expansions() -> bool:
    games, steps, window = 6, 5, 20
    first, actions, observations = random_play(games, steps, seed=3)
    old = OLD_MODEL.ExactWumpusSearchModel(WORLD, games, num_simulations=4, max_steps=window, leaf="full_info",
                                           rollouts=0, seed=0)
    new = ExactWumpusPlanner(WORLD, games, 4, window, "full_info", 0, 1.25, 1e-3, seed=0)
    states = old.initial_states(games, first)
    new.reset(first)
    for t in range(steps):
        states = old.update(states, actions[:, t], observations[:, t])
        new.update(actions[:, t], observations[:, t])
    root = old.expand(states)
    best = root.observation_probs[:, 0].argmax(1)                       # most likely o after FORWARD: a lazy child
    children = root.next_states[torch.arange(games), 0, best]
    child = old.expand(children)
    worst_rp, worst_v = 0.0, 0.0
    for g in range(games):
        mask, hunter = new.planner.game(g)
        old_mask = old._unpack(old.bank[old.bank_row[states[g]]])[0].numpy()
        if not np.array_equal(mask, old_mask):
            return check("d. expansions", False, f"game {g}: the filtered layout sets differ")
        nodes = [(root, g, mask, hunter, window - steps)]
        c_mask = old._unpack(old.bank[old.bank_row[children[g]]])[0].numpy()
        c_hunter = [int(old.own[f][children[g, 0]]) for f in ("cell", "heading", "arrow", "alive", "done")]
        nodes.append((child, g, c_mask, c_hunter, window - steps - 1))
        for expansion, row, m, h, k in nodes:
            e = new.planner.expand(np.ascontiguousarray(m), h, k, 0)
            worst_rp = max(worst_rp, float(np.abs(e["rewards"] - expansion.rewards[row].numpy()).max()),
                           float(np.abs(e["probabilities"] - expansion.observation_probs[row].numpy()).max()))
            ref = expansion.next_values[row].numpy()
            worst_v = max(worst_v, float((np.abs(e["values"] - ref) / np.maximum(np.abs(ref), 1.0)).max()))
    return check("d. expansions (roots and lazy children)", worst_rp < 1e-12 and worst_v < 1e-9,
                 f"max |R|,|P| diff {worst_rp:.2g}, max relative value diff {worst_v:.2g}")


def welch_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    se = np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))
    diff = a.mean(axis=0) - b.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, diff / se, np.where(diff == 0, 0.0, np.inf))


def search_distribution(seeds: int = 100) -> bool:
    games, steps, window, sims = 4, 3, 20, 50
    first, actions, observations = random_play(games, steps, seed=7)
    old = OLD_MODEL.ExactWumpusSearchModel(WORLD, games, sims, window, "full_info", 0, seed=0)
    new = ExactWumpusPlanner(WORLD, games, sims, window, "full_info", 0, 1.25, 1e-3, seed=0)
    states = old.initial_states(games, first)
    new.reset(first)
    for t in range(steps):
        states = old.update(states, actions[:, t], observations[:, t])
        new.update(actions[:, t], observations[:, t])
    samples = {"python": ([], []), "rust": ([], [])}
    for s in range(seeds):
        tree = OLD_TREE.BeliefTreeSearch(old, sims, 1.25, 0.3, 0.0, s, observation_prune=1e-3)
        tree.search(old._reset_registry(), 0.0)
        samples["python"][0].append(np.asarray(tree.statistics.visit_counts, dtype=np.float64))
        samples["python"][1].append(np.asarray(tree.statistics.q_values, dtype=np.float64))
        new.planner.set_rng_state(10_000 + s, 0)
        result = new.planner.search(0.0)
        samples["rust"][0].append(result["visit_counts"])
        samples["rust"][1].append(result["q_values"])
    # A game that is already over is absorbing: the torch planner searched it (every Q is 0), the Rust planner does
    # not (Q 0, no visits; planning/wumpus_exact_model.py, header 5). Those games are checked for Q = 0 in both and
    # left out of the z test.
    running = result["searched"]
    finished_q = np.abs(np.stack(samples["python"][1])[:, ~running]).max(initial=0.0)
    print(f"    finished games {np.flatnonzero(~running).tolist()}: max |Q| python {finished_q:.3g}, rust "
          f"{np.abs(np.stack(samples['rust'][1])[:, ~running]).max(initial=0.0):.3g}")
    worst = 0.0 if finished_q == 0.0 else np.inf
    for i, label in enumerate(("visit counts", "root Q")):
        a, b = np.stack(samples["python"][i])[:, running], np.stack(samples["rust"][i])[:, running]
        z = welch_z(a, b)
        worst = max(worst, float(np.abs(z).max()))
        print(f"    {label}: max |z| {np.abs(z).max():.2f}")
        for g in range(int(running.sum())):
            print(f"      game {np.flatnonzero(running)[g]}: python " + " ".join(f"{v:8.2f}" for v in a[:, g].mean(0))
                  + " | rust " + " ".join(f"{v:8.2f}" for v in b[:, g].mean(0)))
    return check("e. search distribution", worst < 5.0, f"largest |z| {worst:.2f} over {seeds} seeds each (tolerance 5)")


def speed() -> None:
    first, _, _ = random_play(128, 0, seed=11)
    threads = os.environ.get("RAYON_NUM_THREADS", "all cores")
    start = time.perf_counter()
    planner = ExactWumpusPlanner(WORLD, 128, 1000, 50, "full_info", 0, 1.25, 1e-3, seed=0)
    built = time.perf_counter() - start
    planner.reset(first)
    start = time.perf_counter()
    planner.act()
    decision = time.perf_counter() - start
    print(f"  f. frozen configuration, 128 games x 1000 simulations, first decision: rust {decision:.1f} s on "
          f"{threads} threads (table build {built:.1f} s); torch on the GPU 193 s (stored, 2026-10-19): "
          f"x{193 / decision:.0f}; max depth {planner.statistics['max_depth']}", flush=True)
    del planner
    first8, _, _ = random_play(8, 0, seed=12)
    old = OLD_MODEL.ExactWumpusSearchModel(WORLD, 8, 50, 50, "full_info", 0, seed=0)
    states = old.initial_states(8, first8)
    tree = OLD_TREE.BeliefTreeSearch(old, 50, 1.25, 0.3, 0.0, 0, observation_prune=1e-3)
    start = time.perf_counter()
    tree.search(states, 0.0)
    old_time = time.perf_counter() - start
    del old, tree
    new = ExactWumpusPlanner(WORLD, 8, 50, 50, "full_info", 0, 1.25, 1e-3, seed=0)
    new.reset(first8)
    start = time.perf_counter()
    new.act()
    new_time = time.perf_counter() - start
    print(f"     8 games x 50 simulations on this CPU: torch {old_time:.2f} s, rust {new_time:.3f} s "
          f"(x{old_time / new_time:.0f})", flush=True)


def main() -> int:
    print("== Rust exact Wumpus planner against python-final", flush=True)
    ok = [layouts(), rules(), values(), expansions(), search_distribution()]
    speed()
    print("\nALL PASS" if all(ok) else "\nSOME CHECK FAILED")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
