# ABSOLUTE PATH: reports/2026-12-10_review_checks/wumpus_declined_heldout.py
# ==============================================================================
# THE DECLINED-DECISION ANALYSIS ON THE HELD-OUT WUMPUS RUNS OF C-v, ON THE MIGRATED CODE (the internal review, A11)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why (the internal review's ICANN 2027 review, items M7 and M10; ordered by the ruling of 2026-12-12, to run after
#    C-v):
#    - The paper's mechanism rests on the decisions the planner declines. At the states where the exact-belief
#      heuristic turns towards a provably safe unvisited cell (or known gold) two actions away and the planner does
#      not, the learned observation head predicts glitter after "turn, then FORWARD" far too rarely, and swapping
#      the exact one-step model into a depth-2 backup flips the ranking towards the turn. After the turn, the latent
#      misreads "cell ahead unvisited" and "gold ahead".
#    - Every one of these numbers comes from the five DEVELOPMENT seeds of runs/sweeps/wumpus_retrain on tag
#      python-final, analysis seed 12345:
#        q_localise_diag.py (section 4, and section 5 for the control sets): share of Q_mac > Q2(chosen) at the
#          declined states, arm M 7.6-14.4%, EP 41.5-62.2%, EPR 47.9-80.9% (EPR - M +34 to +70 points); learned /
#          exact P(glitter) at the turned child 0.22-0.44 (declined), 0.96-1.84 (accepted), 0.33-0.55 (all);
#        feature_localise.py (section 4): MLP probe at the turned latents, "cell ahead unvisited" accuracy 0.65-0.81
#          (0.90-0.96 at the declined roots), P(gold ahead) calibration 0.51-0.59.
#    - The held-out runs of C-v (training seeds 5-14, migrated code) are the place to measure them once more, on ten
#      seeds with an interval over seeds. The two python-final scripts cannot run on the migrated code (section 2).
#
# 2. What is ported, and what changed (nothing else; the two scripts' sections 2 are the specification):
#    - ONE script, ONE replay per run: the two scripts replayed the same 512 games each, once per state set; here a
#      single replay records every distance-2 near-turn state with the planner's choice, and the three state sets of
#      q_localise_diag.py section 5 / feature_localise.py section 7 are subsets of it (section 3). The selection rule
#      per state is the old one, so the sets equal those three separate replays would give.
#    - The exact belief of the selection. The Python reference agent exposed its tracker, consistent-layout mask,
#      hunter state and visited cells (s._tracker, s._consistent, s._own, s._visited); its Rust port
#      (agents/wumpus_reference.py, phase 5) does not. This script therefore runs its own WumpusBeliefTracker
#      (start / update / marginals, the same exact filter) and its own visited list (the start cell visited, then
#      every cell the exact hunter state enters, as the python-final agent did). The heuristic's ACTION still comes
#      from WumpusReferenceAgent(world, n, 0.4), as before. _ZERO, _ahead and _first_actions are copied from
#      python-final's agents/wumpus_reference.py, unchanged.
#    - The tree. The Python tree's root objects (planner.planner.roots, with each child's leaf value) are gone; the
#      Rust tree exports a root with export_root(b, 1): per edge the reward, the kept observations, their
#      renormalised probabilities and per child its value, which is the LEAF value only for an unvisited child (an
#      expanded child carries its backed-up value). The old checks against macro_reach.npz and q_localise.npz have
#      no held-out counterpart. They are replaced by: a fresh expansion of the recorded latent must reproduce, at the
#      turn's and the comparison action's edges, the edge reward, the kept observation set, the renormalised
#      probabilities and every unvisited child's leaf value (section 5).
#    - Dropped: the --networks arms and the history-filter (transformer) branch; C-v trains the GRU recipe.
#    - Outputs go to runs/interpretability/review_checks/declined_heldout/, never into the run directory.
#
# 3. State sets (all three from the one replay; a row is a distance-2 near-turn state):
#    - declined: the planner's action is not the heuristic's turn; the comparison action ("chosen") is the planner's.
#    - accepted: the planner took the turn AND its next action was FORWARD; the comparison action is the tree's best
#      root action other than the turn.
#    - all: every row; at a turn-taken row the comparison action is the best other root action, as in "accepted".
#
# 4. Quantities, per run (each over the rows of a set; unchanged definitions):
#    - Flip shares (q_localise_diag.py section 2): depth-2 expectimax with learned frontier values; arms M (every
#      part learned, pruned as the search prunes), EP (exact observation probabilities and terminal flags, learned
#      rewards), EPR (exact probabilities and rewards). Share of rows with Q_mac > Q2(chosen); EP - M and EPR - M in
#      points; the same over rows of unfinished games. At turn-taken rows (sets accepted, all): the reverse flip.
#    - The glitter ratio at the turned child: mean learned P(glitter | turned latent, FORWARD) over mean exact
#      P(glitter | turned belief, FORWARD); also the joint head's total variation there (median), learned P(death)
#      there (exact 0), learned minus exact R(FORWARD) there.
#    - Probes (feature_localise.py section 2): the 8 exact factors of the cell ahead; MLP, linear and random-filter
#      probes fitted on the buffer of latest.pt up to best.pt's collection, 10% of games held out (seed 0); metrics on
#      (a) held-out buffer states, (b) the set's root latents, (c) its turned latents; the composed, direct and joint
#      glitter ratios at (c). Section 3 of feature_localise.py's "decodable" rule is printed, not used for a verdict.
#    - Intervals (section 10). Every quantity above is a ratio sum(num) / sum(den) over a run's rows, and all ten runs play
#      the same 512 games. The cited 95% interval is therefore crossed over runs x games (C-q.9's `_crossed`, C-v's rule):
#      a run's row of the table is ratio + (num_g - ratio den_g) / mean_g(den_g) for each game g, the ratio's
#      linearisation, whose mean over the games is the ratio itself. Student-t over the runs, which treats the games as
#      fixed, is printed beside it. The median total variation and the diagnostics of section 9 have Student-t only.
#
# 5. Checks (asserted; a failure raises, nothing is skipped):
#    - Full size (512 games): the replay's per-game discounted returns equal <run>/<output>/games.npz
#      "learned_planner.return" within 1e-6, and their mean equals report.json's; report.json's analysis seed is the
#      one given.
#    - Every row's re-expansion reproduces its exported root edges (section 2): same kept observations, except where a
#      probability lies within 1e-6 of the prune threshold (rounding can differ between the tree's batch and this one;
#      such edges are counted); reward and unvisited leaf values within 1e-2; probabilities within 1e-4. The largest
#      deviations are written out.
#    - Full size: report.json names the checkpoint collection that is replayed.
#    - Readout: every ratio recomputed from a run's rows equals the one its run stored (1e-9). Nothing is printed before
#      every file has passed.
#    - The acting filter unrolled over the replayed histories reproduces the recorded root latents (1e-4).
#    - Exact P(o' | b, a) sums to 1; exact P(GAME_OVER | turn, FORWARD) = 0 at every row (the selection guarantees
#      a safe target); the glitter identity of feature_localise.py; the factor-based exact glitter at (c) equals the
#      outcome-based one (1e-9).
#    - The turn's exact outcome is deterministic (one observation).
#
# 6. Stated before any run (2026-12-12 by the internal review; put on section 4's crossed interval at the registration,
#    PROTOCOL.md C-ac, 2026-12-21). The number of runs on the stated side is printed beside each:
#    - E1: the glitter ratio at the declined rows is below 0.67 (feature_localise.py section 3's bar for a calibrated
#      ratio): its interval lies below 0.67.
#    - E2: the accepted rows' ratio minus the declined rows' is positive: its interval lies above 0.
#    - E3: EPR - M at the declined rows is positive: its interval lies above 0.
#    - E4: the MLP probe's "cell ahead unvisited" accuracy at (c) minus the one at (b) is negative (the shift after the
#      turn): its interval lies below 0.
#    - If E1 or E3 fails, the paper's mechanism is a development-seed result and must be worded so.
#
# 7. Use (GPU through the week queue for the registered runs; a CPU rehearsal on a development run is allowed):
#      uv run python <this> run <run dir> [--analysis-seed S] [--analysis-output NAME] [--games N] [--device D]
#          [--rehearsal] [--out DIR]
#      uv run python <this> readout <run dir> ... [--analysis-seed S] [--out DIR]
#    - run: one run directory (e.g. runs/sweeps/rust_wumpus_heldout/seed5), its best.pt, analysis seed S (default
#      20261019, C-v's set 1) with the planner streams of experiments/wumpus.py (simulator 1, tree 2, agent 3).
#      --games below 512 skips the saved-file checks. --rehearsal also caps the buffer at 256 games and every probe
#      fit at 500 steps (a code test, not a result). --out DIR writes elsewhere than the registered folder; a
#      rehearsal must use it, so that the registered folder is empty when the registered runs start.
#    - readout: per run and over runs (mean, Student-t 95%), with the development ranges of section 1 beside them.
#      It refuses rehearsal files and files of fewer than 512 games. --out DIR reads a scratch folder instead of the
#      registered one; it is only for testing this code on synthetic full-size files.
#    - Cost (estimated from the two scripts' logs, 10-15 min per seed each on the GPU): about 15-20 min per seed,
#      2.5-3.5 GPU-hours for ten seeds; host memory about 2 GB (latest.pt's buffer).
#
# 8. Seen before any registration (the internal review's CPU rehearsals of 2026-12-12 on the DEVELOPMENT run
#    runs/sweeps/rust_wumpus_dev/seed0, scratch analysis seed 424242, --rehearsal --device cpu, one thread, written to
#    a scratch folder; read for their check and timing fields only):
#    - 16 games: the replay took 1,840 s for 50 decisions (50 distance-2 rows), the analysis 18 s, and the root check
#      passed (largest deviations: reward 0, probabilities 0, leaf 0). The run was then stopped at a 1.8 GB RSS cap in
#      buffer_factors, whose chunk was cut from 128 to 32 games.
#    - 8 games, to the end (exit 0, 636 s, peak RSS 1.16 GB): the replay took 464 s (21 distance-2 rows), the root
#      check passed (reward 2.4e-7, probabilities 1.1e-7, leaf 0), the buffer factors took 64 s (256 games), and the
#      probe fits took 47 s (MLP), 5 s (linear) and 40 s (random filter). Every check in the script passed.
#    - Not exercised by them: the saved-file checks against games.npz and report.json (512 games only) and the readout.
#      The first step of the registered stage runs the whole path at full size on this development run; the readout was
#      tested on synthetic files (section 10).
#    - No A11 quantity of a held-out run at any size.
#
# 9. Edits after the 16:01 handover (2026-12-12, by the internal review; for the manager before registration):
#    - Read-once blindness in `run`: removed `replay return`, `held_loss`, `glitter ratio`, `shares`, `unvisited acc`
#      and `gold calibration` from `run` stdout (now prints progress, timings, state counts, root-check deviations and
#      `DONE <path>` only; all numeric results print in `readout` alone).
#    - Atomic writes and overwrite refusal: `run` refuses to overwrite an existing output file (FileExistsError) and
#      writes `.npz` and `.json` via `.partial.*` + `os.replace`.
#    - Zero-extra-replay `unfinished_diagnostics` (descriptive, printed in `readout` only): records `(cell, heading,
#      arrow, done)` during the existing 512-game replay to report (a) unfinished-game action-loop / idle-step
#      diagnostics (Stuck in Place, arXiv 2611.25415; games.npz stores returns and flags only) and (b) outcome rates
#      split by initial breeze (Minor Issue 3). No extra replay or GPU cost; core A11 quantities and checks unchanged.
#
# 10. Changes before the registration (2026-12-21), after comparing the port line by line with the two python-final
#     scripts: every ported function and both exact arms are equal to theirs apart from what section 2 lists.
#    - The kept-observation check allows for rounding at the prune threshold (section 5). An exact comparison would stop a
#      sound run now and then: ten runs compare tens of thousands of pruned edges.
#    - The crossed intervals and the expectations on them (sections 4 and 6).
#    - The readout recomputes every ratio from the rows, prints only after all checks and writes readout_a<seed>.json.
#    - Tested on synthetic files: the linearised rows' means equal the ratios, the readout refuses a missing file, a
#      rehearsal file, a changed row and an incomplete game count without printing a number.
# ==============================================================================

import copy
import importlib.util
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from ipomdp.agents import PlanningAgent, WumpusReferenceAgent
from ipomdp.domain import WumpusSimulator, game_outcome_flags
from ipomdp.domain.wumpus import (GAME_OVER, GRID, NUM_CELLS, Percept, WumpusAction, WumpusBeliefTracker,
                                  WumpusState)
from ipomdp.experiments.runs import load_trained_run
from ipomdp.experiments.wumpus import WumpusAnalysisSettings
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training import discounted_returns, play_episodes, stream_seed
from ipomdp.training.checkpointing import load_checkpoint

OUT = Path("runs/interpretability/review_checks/declined_heldout")
SET1 = 20261019
SETS = ("declined", "accepted", "all")
FACTORS = ("wall", "unvisited", "gold", "pit", "wumpus", "glitter", "breeze", "stench")
BINARY = {"wall", "unvisited"}
CHUNK = 128
DEV_RANGES = {                                     # section 1: development seeds 0-4, python-final
    "glitter_ratio/declined": "0.22-0.44", "glitter_ratio/accepted": "0.96-1.84", "glitter_ratio/all": "0.33-0.55",
    "share_M/declined": "0.076-0.144", "share_EP/declined": "0.415-0.622", "share_EPR/declined": "0.479-0.809",
    "EPR_minus_M/declined": "+34 to +70 points", "EP_minus_M/declined": "+27 to +51 points",
    "mlp_c_unvisited_acc/declined": "0.65-0.81", "mlp_b_unvisited_acc/declined": "0.90-0.96",
    "mlp_c_gold_calibration/declined": "0.51-0.59"}

# --- python-final's agents/wumpus_reference.py helpers, copied unchanged (section 2) ---
_DELTA = ((1, 0), (0, 1), (-1, 0), (0, -1))          # E, N, W, S (domain/wumpus.py, Heading)
_ZERO = 1e-12                                          # exact-zero test for enumerated probabilities


def _ahead(cell: int, heading: int) -> int | None:
    """The cell in front of the hunter, or None at a wall."""
    x, y = cell % GRID + _DELTA[heading][0], cell // GRID + _DELTA[heading][1]
    return x + GRID * y if 0 <= x < GRID and 0 <= y < GRID else None


def _first_actions(cell: int, heading: int, passable: list[bool]) -> dict[tuple[int, int], WumpusAction]:
    """BFS over (cell, heading) through passable cells: the first action of a shortest path to each node."""
    start = (cell, heading)
    first: dict[tuple[int, int], WumpusAction] = {}
    queue = deque([start])
    seen = {start}
    while queue:
        node = queue.popleft()
        c, h = node
        ahead = _ahead(c, h)
        moves = ((WumpusAction.FORWARD, (ahead, h) if ahead is not None and passable[ahead] else None),
                 (WumpusAction.TURN_LEFT, (c, (h + 1) % 4)),
                 (WumpusAction.TURN_RIGHT, (c, (h + 3) % 4)))
        for action, nxt in moves:
            if nxt is None or nxt in seen:
                continue
            seen.add(nxt)
            first[nxt] = first.get(node, action)
            queue.append(nxt)
    return first


def target_distance(cell: int, heading: int, safe: list[bool], is_target) -> int:
    """Fewest actions (FORWARD through safe cells, turns) until the hunter stands on a target cell (unchanged)."""
    if is_target(cell):
        return 0
    queue, seen = deque([(cell, heading, 0)]), {(cell, heading)}
    while queue:
        c, h, d = queue.popleft()
        ahead = _ahead(c, h)
        for nxt in ((ahead, h) if ahead is not None and safe[ahead] else None, (c, (h + 1) % 4), (c, (h + 3) % 4)):
            if nxt is None or nxt in seen:
                continue
            if nxt[0] != c and is_target(nxt[0]):
                return d + 1
            seen.add(nxt)
            queue.append((*nxt, d + 1))
    return 10 ** 6


def decodable(m: dict, name: str, key: str) -> bool:
    """feature_localise.py section 3's per-factor rule (printed only; the majority margin on set (a) only)."""
    if name in BINARY:
        return m["acc"] >= 0.90 and (key != "a" or m["acc"] >= m["acc_majority"] + 0.05)
    return m["mae"] <= 0.05 and m["mae"] <= 0.5 * m["mae_constant"]


def student_t(values: list[float]) -> tuple[float, float, float]:
    """Mean and Student-t 95% interval over runs."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float(v.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def tag(run_dir: Path, seed: int) -> str:
    return f"{run_dir.parent.name}_{run_dir.name}_a{seed}"


def crossed_function():
    """C-q.9's analysis of two crossed random factors without replication (runs x games here), from its own script."""
    path = Path(__file__).resolve().parent.parent / "2026-11-15_interpretability" / "tiger_reanalysis.py"
    spec = importlib.util.spec_from_file_location("tiger_reanalysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._crossed


def game_row(game: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Section 4: the ratio sum(num) / sum(den) of a run's rows as one value per game; the values' mean is the ratio."""
    games = WumpusAnalysisSettings().episodes
    num_g, den_g = (np.bincount(game, weights=x, minlength=games) for x in (num, den))
    if not den_g.sum() > 0:
        raise RuntimeError("a quantity of section 4 has no row in this run")
    ratio = num_g.sum() / den_g.sum()
    return ratio + (num_g - ratio * den_g) / den_g.mean()


def run_rows(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Section 4's ratios of one run, recomputed from its rows; "<quantity>/<set>" -> its values per game."""
    game, taken = d["game"], d["chose_turn"].astype(bool)
    masks = {"declined": ~taken, "accepted": taken & d["next_forward"].astype(bool), "all": np.ones(len(game), dtype=bool)}
    flip = {arm: (d[f"q_mac_{arm}"] > d[f"q_cho_{arm}"]).astype(float) for arm in ("M", "EP", "EPR")}
    unvisited, gold = FACTORS.index("unvisited"), FACTORS.index("gold")
    right = {key: ((d[f"mlp_{key}"][:, unvisited] > 0.5) == (d[f"factors_{where}"][:, unvisited] > 0.5)).astype(float)
             for key, where in (("b", "root"), ("c", "turn"))}
    one, out = np.ones(len(game)), {}

    def add(key: str, st: str, num: np.ndarray, den: np.ndarray = one) -> None:
        out[f"{key}/{st}"] = game_row(game[masks[st]], num[masks[st]], den[masks[st]])

    for st in SETS:
        add("glitter_ratio", st, d["p_glitter_fwd_model"], d["p_glitter_fwd_exact"])
    for arm in ("M", "EP", "EPR"):
        add(f"share_{arm}", "declined", flip[arm])
    for arm in ("EP", "EPR"):
        add(f"{arm}_minus_M", "declined", 100 * (flip[arm] - flip["M"]))
    for key in ("b", "c"):
        add(f"mlp_{key}_unvisited_acc", "declined", right[key])
    add("mlp_c_gold_calibration", "declined", d["mlp_c"][:, gold], d["factors_turn"][:, gold])
    for st in ("accepted", "all"):                                       # the reverse flip, over the turn-taken rows
        add("reverse_flip_EPR", st, taken * flip["M"] * (1.0 - flip["EPR"]), taken * flip["M"])
    return out


# ============================== readout ==============================
def load_run(run_dir: Path, seed: int, out_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """One run's summary and its ratios per game, checked against each other (section 5)."""
    s = json.loads((out_dir / f"{tag(run_dir, seed)}.json").read_text())
    if s["games"] != WumpusAnalysisSettings().episodes or s["rehearsal"]:
        raise RuntimeError(f"{run_dir}: not a full-size run ({s['games']} games, rehearsal {s['rehearsal']}).")
    if s["run"] != str(run_dir) or s["analysis_seed"] != seed:
        raise RuntimeError(f"{run_dir}: the file is of {s['run']}, analysis seed {s['analysis_seed']}.")
    with np.load(out_dir / f"{tag(run_dir, seed)}.npz") as stored:
        rows = run_rows({k: stored[k] for k in stored.files})
    for key, row in rows.items():
        quantity, st = key.split("/")
        if not abs(row.mean() - s["sets"][st][quantity]) <= 1e-9 * max(1.0, abs(row.mean())):
            raise RuntimeError(f"{run_dir}: {key} from the rows is not the stored one.")
    return s, rows


def readout(run_dirs: list[Path], seed: int, out_dir: Path = OUT) -> None:
    # out_dir is OUT for the registered readout; a scratch folder only to test this code on synthetic full-size files.
    if len(run_dirs) < 2 or len(set(run_dirs)) != len(run_dirs):
        raise ValueError("the readout needs at least two different runs")
    loaded = {d: load_run(d, seed, out_dir) for d in run_dirs}
    summaries, crossed, n = [s for s, _ in loaded.values()], crossed_function(), len(run_dirs)
    tables = {key: np.stack([rows[key] for _, rows in loaded.values()]) for key in next(iter(loaded.values()))[1]}
    tables["glitter_ratio/accepted_minus_declined"] = tables["glitter_ratio/accepted"] - tables["glitter_ratio/declined"]
    tables["mlp_unvisited_acc_c_minus_b/declined"] = (tables["mlp_c_unvisited_acc/declined"]
                                                      - tables["mlp_b_unvisited_acc/declined"])
    values, lines = {}, [f"== A11 readout, analysis seed {seed}, {n} runs (95% intervals; the crossed one is cited)"]
    for d, (s, _) in loaded.items():
        lines.append(f"  {d}: rows " + ", ".join(f"{st} {s['sets'][st]['states']}" for st in SETS)
                     + f"; replay return {s['replay_return']:.2f}; collection {s['collection']}; root check "
                     + ", ".join(f"{k} {v:.2g}" for k, v in s["root_check"].items()))
    for key, table in tables.items():
        c, per_run = crossed(table), table.mean(axis=1)
        mean, lo, hi = student_t(per_run)
        values[key] = {"mean": c["mean"], "lo": c["mean"] - c["half"], "hi": c["mean"] + c["half"], "df": c["df"],
                       "sd_run": c["sd_run"], "sd_game": c["sd_set"], "t_lo": lo, "t_hi": hi, "per_run": per_run.tolist()}
        v, dev = values[key], DEV_RANGES.get(key, "")
        lines.append(f"  {key}: {mean:.3f}, crossed runs x games [{v['lo']:.3f}, {v['hi']:.3f}] (df {v['df']:.0f}); "
                     f"Student-t over the runs [{lo:.3f}, {hi:.3f}]; per run " + " ".join(f"{x:.3f}" for x in per_run)
                     + (f"; development (python-final, seeds 0-4) {dev}" if dev else ""))

    def expectation(name: str, key: str, bound: float, below: bool) -> None:
        v = values[key]
        side = (lambda x: x < bound) if below else (lambda x: x > bound)
        holds = bool(side(v["hi"] if below else v["lo"]))
        values[name] = {"holds": holds, "runs": sum(map(side, v["per_run"]))}
        lines.append(f"  {name} ({key} {'below' if below else 'above'} {bound:g}): {'HOLDS' if holds else 'DOES NOT HOLD'}, "
                     f"[{v['lo']:.3f}, {v['hi']:.3f}]; on that side on {values[name]['runs']} of {n} runs")

    expectation("E1", "glitter_ratio/declined", 0.67, below=True)
    expectation("E2", "glitter_ratio/accepted_minus_declined", 0.0, below=False)
    expectation("E3", "EPR_minus_M/declined", 0.0, below=False)
    expectation("E4", "mlp_unvisited_acc_c_minus_b/declined", 0.0, below=True)
    rnd = sum(all(s["probes"]["random"]["a"][f]["decodable"] for f in ("wall", "unvisited", "gold")) for s in summaries)
    lines.append(f"  random-filter control decodable on (a) for every glitter driver on {rnd} of {n} runs "
                 "(any > 0: the probe metric does not select for learned information there)")
    lines.append("  -- descriptive, Student-t over the runs only (the games count as fixed) --")
    descriptive = {"joint_tv_median/declined": [s["sets"]["declined"]["joint_tv_median"] for s in summaries]}
    for key in (
            "breeze_start_share", "breeze_start_unfinished_rate", "no_breeze_start_unfinished_rate",
            "breeze_start_won_rate", "no_breeze_start_won_rate", "unfinished_with_breeze_start_share",
            "unfinished_unique_cells_mean", "unfinished_stayed_at_start_share", "unfinished_tail_same_cell_10_share",
            "unfinished_no_new_cell_last_20_share", "unfinished_repeated_pose_action_share",
            "unfinished_noop_step_share", "unfinished_grab_step_share", "unfinished_empty_shoot_step_share",
            "unfinished_bump_step_share", "unfinished_turn_step_share", "unfinished_move_step_share"):
        descriptive[f"diagnostics/{key}"] = [s["unfinished_diagnostics"][key] for s in summaries]
    for key, per_run in descriptive.items():
        if not np.isfinite(per_run).all():
            lines.append(f"  {key}: undefined on some run: {per_run}")
            continue
        mean, lo, hi = student_t(per_run)
        values[key] = {"mean": mean, "t_lo": lo, "t_hi": hi, "per_run": list(per_run)}
        lines.append(f"  {key}: {mean:.3f} [{lo:.3f}, {hi:.3f}]; per run " + " ".join(f"{v:.3f}" for v in per_run))
    (out_dir / f"readout_a{seed}.json").write_text(json.dumps({"runs": [str(d) for d in run_dirs], "values": values}, indent=2))
    print("\n".join(lines))


if len(sys.argv) > 1 and sys.argv[1] == "readout":
    args = sys.argv[2:]
    seed_ = SET1
    if "--analysis-seed" in args:
        i = args.index("--analysis-seed")
        seed_ = int(args[i + 1])
        del args[i:i + 2]
    out_ = OUT
    if "--out" in args:
        i = args.index("--out")
        out_ = Path(args[i + 1])
        del args[i:i + 2]
    readout([Path(a) for a in args], seed_, out_)
    sys.exit(0)

if len(sys.argv) < 3 or sys.argv[1] != "run":
    raise SystemExit("usage: <this> run <run dir> [options] | <this> readout <run dir> ... (header section 7)")


# ============================== run ==============================
def option(args: list[str], name: str, default, kind=str):
    if name in args:
        i = args.index(name)
        value = kind(args[i + 1])
        del args[i:i + 2]
        return value
    return default


args = sys.argv[2:]
REHEARSAL = "--rehearsal" in args
if REHEARSAL:
    args.remove("--rehearsal")
analysis_seed = option(args, "--analysis-seed", SET1, int)
analysis_output = option(args, "--analysis-output", "analysis_heldout")
out_dir = option(args, "--out", OUT, Path)      # a rehearsal writes to a scratch folder (section 7)
dev = torch.device(option(args, "--device", "cuda"))
settings = WumpusAnalysisSettings(seed=analysis_seed, output=analysis_output)
n = option(args, "--games", settings.episodes, int)
if len(args) != 1:
    raise SystemExit(f"unexpected arguments {args}")
run_dir = Path(args[0])
full = n == settings.episodes and not REHEARSAL
if REHEARSAL and n > 256:
    raise ValueError("a rehearsal plays at most 256 games")
out_name = tag(run_dir, analysis_seed) + ("_rehearsal" if REHEARSAL else "" if full else f"_games{n}")
for ext in (".json", ".npz"):
    if (out_dir / f"{out_name}{ext}").exists():
        raise FileExistsError(f"{out_dir / f'{out_name}{ext}'} exists: this script never overwrites a finished output.")
trained = load_trained_run(run_dir, dev)
world, run, cfg = trained.setup.domain, trained.run, trained.cfg
model = run.eval_agent.model
if cfg.model.filter != "gru":
    raise ValueError(f"the port covers the GRU filter only (section 2), got {cfg.model.filter}")
FWD, TURNS = int(WumpusAction.FORWARD), (int(WumpusAction.TURN_LEFT), int(WumpusAction.TURN_RIGHT))
NUM_A, NUM_O = world.num_actions, world.num_observations
PRUNE, GAMMA = cfg.mcts.observation_prune, model.discount
BITS = {name: np.array([bool(o & bit) and o != GAME_OVER for o in range(NUM_O)])
        for name, bit in (("glitter", Percept.GLITTER), ("breeze", Percept.BREEZE), ("stench", Percept.STENCH))}
AHEAD = np.array([[-1 if _ahead(c, h) is None else _ahead(c, h) for h in range(4)] for c in range(NUM_CELLS)])
planner = PlanningAgent(                                # experiments/wumpus.py, analyze_wumpus_run: streams 2 and 3
    model, BeliefTreeSearch(model, cfg.mcts.num_simulations, cfg.mcts.c_puct, cfg.mcts.dirichlet_alpha,
                            dirichlet_epsilon=0.0, seed=stream_seed(settings.seed, 2),
                            observation_prune=cfg.mcts.observation_prune),
    n, temperature=0.0, seed=stream_seed(settings.seed, 3), device=dev)


def pruned(probs: np.ndarray) -> np.ndarray:
    """The search's branch weights over all |O| (tree.rs section 1: keep P >= eps, renormalise), along the last axis."""
    if PRUNE == 0.0:
        return probs
    kept = np.where(probs >= PRUNE, probs, 0.0)
    return kept / kept.sum(-1, keepdims=True)


class Recorder:
    """The greedy planner, a shadow heuristic (its action) and this script's exact belief (section 2)."""

    def __init__(self):
        self.batch_size = n
        self.shadow = WumpusReferenceAgent(world, n, 0.4)
        self.tracker = WumpusBeliefTracker(world)
        self.consistent: torch.Tensor | None = None
        self.own: WumpusState | None = None
        self.visited: list[list[bool]] = []
        self.rows: list[dict] = []
        self.trace_cell: list[list[int]] = []
        self.trace_heading: list[list[int]] = []
        self.trace_arrow: list[list[bool]] = []
        self.trace_done: list[list[bool]] = []
        self.t, self.start = 0, time.time()

    def reset(self, initial_observation):
        planner.reset(initial_observation)
        self.shadow.reset(initial_observation)
        self.consistent, self.own = self.tracker.start(initial_observation)
        self.visited = [[c == 0 for c in range(NUM_CELLS)] for _ in range(n)]

    def update(self, action, observation):
        planner.update(action, observation)
        self.shadow.update(action, observation)
        self.consistent, self.own = self.tracker.update(self.consistent, self.own, action, observation)
        for row, cell in enumerate(self.own.cell.tolist()):
            self.visited[row][cell] = True

    def act(self):
        m = self.tracker.marginals(self.consistent, self.own)
        heuristic = self.shadow.act().tolist()
        state = planner.state.clone()
        action = planner.act()
        chosen = action.tolist()
        q_values = planner.planner.statistics.q_values
        pit, wumpus, gold = m.pit.cpu().tolist(), m.wumpus.cpu().tolist(), m.gold.cpu().tolist()
        alive, done = m.wumpus_alive.tolist(), m.done.tolist()
        own = self.own
        self.trace_cell.append(own.cell.cpu().tolist())
        self.trace_heading.append(own.heading.cpu().tolist())
        self.trace_arrow.append(own.arrow.cpu().tolist())
        self.trace_done.append(own.done.cpu().tolist())
        for b in range(n):
            if done[b] or heuristic[b] not in TURNS:
                continue
            took_turn = chosen[b] == heuristic[b]
            cell, heading = int(m.cell[b]), int(m.heading[b])
            if gold[b][cell] > 1.0 - _ZERO:
                continue
            danger = [pit[b][c] + (wumpus[b][c] if alive[b] else 0.0) for c in range(NUM_CELLS)]
            safe = [d < _ZERO for d in danger]
            reachable = {c for c, _ in _first_actions(cell, heading, safe)} | {cell}
            known = [c for c in reachable if gold[b][c] > 1.0 - _ZERO]               # rule (b) prefers known gold
            visited = self.visited[b]
            goal = (lambda c: c in known) if known else (lambda c: safe[c] and not visited[c] and c in reachable)
            if not (known or any(goal(c) for c in range(NUM_CELLS))):
                continue
            if target_distance(cell, heading, safe, goal) != 2:
                continue
            other = chosen[b]
            if took_turn:                                              # section 3: best root action other than the turn
                q_root = np.array(q_values[b], dtype=np.float64)
                q_root[heuristic[b]] = -np.inf
                other = int(q_root.argmax())
            root = planner.planner.export_root(b, 1)
            if root["edges"] is None:
                raise RuntimeError("an exported root has no edges")
            self.rows.append({"game": b, "t": self.t, "chosen": other, "turn": heuristic[b], "z": state[b],
                              "chose_turn": int(took_turn),
                              "layouts": torch.nonzero(self.consistent[b]).squeeze(1),
                              "own": (int(own.cell[b]), int(own.heading[b]), bool(own.arrow[b]),
                                      bool(own.wumpus_alive[b])),
                              "visited": list(visited),
                              "edges": {a: root["edges"][a] for a in {heuristic[b], other}}})
        self.t += 1
        if self.t % 10 == 0:
            print(f"   [{time.strftime('%H:%M:%S')}] decision {self.t}/{cfg.env.max_steps}, {len(self.rows)} "
                  f"distance-2 states, {time.time() - self.start:.0f}s", flush=True)
        return action


def exact_outcomes(layouts: torch.Tensor, own: tuple, action: int) -> tuple[float, dict]:
    """Exact one-step model at a belief (uniform over `layouts`, hunter state `own`): E[r], {o: (P, layouts', own', done')}."""
    k = layouts.shape[0]
    full_ = lambda v, dtype: torch.full((k,), v, dtype=dtype, device=dev)  # noqa: E731
    state = WumpusState(layouts, full_(own[0], torch.int64), full_(own[1], torch.int64), full_(own[2], torch.bool),
                        full_(own[3], torch.bool), full_(False, torch.bool))
    nxt, obs, reward = world.step_rules(state, full_(action, torch.int64))
    out = {}
    for o in torch.unique(obs).tolist():
        sel = obs == o
        i = int(torch.nonzero(sel)[0])
        out[o] = (float(sel.double().mean()), layouts[sel],
                  (int(nxt.cell[i]), int(nxt.heading[i]), bool(nxt.arrow[i]), bool(nxt.wumpus_alive[i])), bool(nxt.done[i]))
    if abs(sum(v[0] for v in out.values()) - 1.0) > 1e-9:
        raise RuntimeError("Exact observation probabilities do not sum to 1.")
    return float(reward.double().mean()), out


def expand_np(latents_: torch.Tensor):
    """model.expand, chunked; numpy rewards (N, A), probs (N, A, O), values (N, A, O) and the child latents."""
    rs, ps, vs, zs = [], [], [], []
    for i in range(0, latents_.shape[0], CHUNK):
        with torch.no_grad():
            e = model.expand(latents_[i:i + CHUNK])
        rs.append(e.rewards.double().cpu().numpy())
        ps.append(e.observation_probs.double().cpu().numpy())
        vs.append(e.next_values.double().cpu().numpy())
        zs.append(e.next_states)
    return np.concatenate(rs), np.concatenate(ps), np.concatenate(vs), torch.cat(zs)


def analyse(rows: list[dict]) -> tuple[dict[str, np.ndarray], torch.Tensor, dict[str, float]]:
    """Arms M, EP, EPR (q_localise_diag.py section 2) per row, the turned latents, and the root-edge check (section 5)."""
    out = {k: [] for k in ("q_mac_M", "q_cho_M", "q_mac_EP", "q_cho_EP", "q_mac_EPR", "q_cho_EPR", "tv_fwd",
                           "p_death_fwd_model", "p_glitter_fwd_model", "p_glitter_fwd_exact", "v_step", "v_chosen",
                           "dr_chosen", "dr_turn", "dr_fwd2", "o_turn", "p_joint")}
    z_turn, worst = [], {"reward": 0.0, "prob": 0.0, "leaf": 0.0, "edges_at_threshold": 0}
    for start in range(0, len(rows), CHUNK):
        batch = rows[start:start + CHUNK]
        r1, p1, v1, z1 = expand_np(torch.stack([r["z"] for r in batch]))
        jobs, child_z, exact1 = [], [], []
        for i, row in enumerate(batch):
            for a, edge in row["edges"].items():                                     # section 5: the root edges
                obs = np.asarray(edge["observations"], dtype=np.int64)
                kept = np.zeros(NUM_O, dtype=bool)
                kept[obs] = True
                flipped = kept != (p1[i, a] >= PRUNE)                                # rounding at the threshold
                if np.abs(p1[i, a][flipped] - PRUNE).max(initial=0.0) > 1e-6:
                    raise RuntimeError(f"row {start + i}, action {a}: the tree kept {sorted(obs.tolist())}, a fresh "
                                       f"expansion keeps {np.flatnonzero(p1[i, a] >= PRUNE).tolist()}")
                worst["edges_at_threshold"] += int(flipped.any())
                w = p1[i, a] if PRUNE == 0.0 else np.where(kept, p1[i, a], 0.0) / p1[i, a][kept].sum()
                worst["reward"] = max(worst["reward"], abs(edge["reward"] - r1[i, a]))
                worst["prob"] = max(worst["prob"], float(np.abs(np.asarray(edge["probabilities"]) - w[obs]).max()))
                for o, child in zip(obs, edge["children"]):
                    if child["visits"] == 0:
                        worst["leaf"] = max(worst["leaf"], abs(child["value"] - v1[i, a, o]))
            ex = {a1: exact_outcomes(row["layouts"], row["own"], a1) for a1 in (row["turn"], row["chosen"])}
            exact1.append(ex)
            for a1 in ex:
                kept = set(np.flatnonzero(p1[i, a1] >= PRUNE).tolist()) | set(ex[a1][1])
                for o1 in sorted(kept):
                    jobs.append((i, a1, o1))
                    child_z.append(z1[i, a1, o1])
        if worst["reward"] > 1e-2 or worst["prob"] > 1e-4 or worst["leaf"] > 1e-2:
            raise RuntimeError(f"a fresh expansion does not reproduce the exported roots: {worst}")
        r2, p2, v2, _ = expand_np(torch.stack(child_z))
        child = {job: j for j, job in enumerate(jobs)}
        for i, row in enumerate(batch):
            a_t, a_c = row["turn"], row["chosen"]
            ex = exact1[i]
            res = {}
            for a1, macro in ((a_t, True), (a_c, False)):                            # arm M
                w = pruned(p1[i, a1])
                total = 0.0
                for o1 in np.flatnonzero(w > 0):
                    j = child[(i, a1, int(o1))]
                    inner = r2[j] + GAMMA * (pruned(p2[j]) * v2[j]).sum(-1)
                    total += w[o1] * (inner[FWD] if macro else inner.max())
                res[("M", macro)] = r1[i, a1] + GAMMA * total
            for a1, macro in ((a_t, True), (a_c, False)):                            # arms EP, EPR
                exact_r1, branches = ex[a1]
                total = {"EP": 0.0, "EPR": 0.0}
                for o1, (p, lay, own1, done1) in branches.items():
                    if done1:
                        continue                                                     # exact terminal child: worth 0
                    j = child[(i, a1, o1)]
                    inner = {"EP": np.full(NUM_A, -np.inf), "EPR": np.full(NUM_A, -np.inf)}
                    for a2 in ([FWD] if macro else range(NUM_A)):
                        exact_r2, b2 = exact_outcomes(lay, own1, a2)
                        pv = sum(pp * (0.0 if d2 else v2[j, a2, o2]) for o2, (pp, _, _, d2) in b2.items())
                        inner["EP"][a2] = r2[j, a2] + GAMMA * pv
                        inner["EPR"][a2] = exact_r2 + GAMMA * pv
                    for arm in total:
                        total[arm] += p * (inner[arm][FWD] if macro else inner[arm].max())
                res[("EP", macro)] = r1[i, a1] + GAMMA * total["EP"]
                res[("EPR", macro)] = exact_r1 + GAMMA * total["EPR"]
            for arm in ("M", "EP", "EPR"):
                out[f"q_mac_{arm}"].append(res[(arm, True)])
                out[f"q_cho_{arm}"].append(res[(arm, False)])
            if len(ex[a_t][1]) != 1:
                raise RuntimeError("the turn's exact outcome is not deterministic")
            (o_t, (_, lay_t, own_t, _)), = ex[a_t][1].items()
            j = child[(i, a_t, o_t)]
            z_turn.append(z1[i, a_t, o_t])
            exact_r_fwd2, b2 = exact_outcomes(lay_t, own_t, FWD)
            pe = np.zeros(NUM_O)
            for o2, (pp, _, _, _) in b2.items():
                pe[o2] = pp
            if pe[GAME_OVER] > 0.0:
                raise RuntimeError("Exact P(GAME_OVER | turn, FORWARD) > 0 at a provably safe distance-2 target.")
            pm = p2[j, FWD]
            out["o_turn"].append(o_t)
            out["p_joint"].append(pm)
            out["dr_fwd2"].append(r2[j, FWD] - exact_r_fwd2)
            out["tv_fwd"].append(0.5 * np.abs(pm - pe).sum())
            out["p_death_fwd_model"].append(pm[GAME_OVER])
            out["p_glitter_fwd_model"].append(pm[BITS["glitter"]].sum())
            out["p_glitter_fwd_exact"].append(pe[BITS["glitter"]].sum())
            out["v_step"].append(float((pe * v2[j, FWD]).sum()))
            out["v_chosen"].append(float((pruned(p1[i, a_c]) * v1[i, a_c]).sum()))
            out["dr_chosen"].append(r1[i, a_c] - ex[a_c][0])
            out["dr_turn"].append(r1[i, a_t] - ex[a_t][0])
        print(f"   [{time.strftime('%H:%M:%S')}] analysed {min(start + CHUNK, len(rows))}/{len(rows)}", flush=True)
    return {k: np.array(v) for k, v in out.items()}, torch.stack(z_turn), worst


def factors_from(p_fwd, pit, wumpus, gold, alive, cell, heading, visited, live) -> np.ndarray:
    """feature_localise.py's 8 factors (N, 8), unchanged, with its glitter identity asserted."""
    ahead = AHEAD[cell, heading]
    wall = ahead < 0
    idx = np.where(wall, 0, ahead)
    rows = np.arange(len(cell))
    pick = lambda m: np.where(wall, 0.0, m[rows, idx])  # noqa: E731
    out = np.stack([wall.astype(float), np.where(wall, 0.0, ~visited[rows, idx]).astype(float), pick(gold), pick(pit),
                    pick(wumpus * alive[:, None]), *(p_fwd[:, BITS[k]].sum(1) for k in ("glitter", "breeze", "stench"))], 1)
    glitter_identity = (1.0 - out[:, 0]) * out[:, 2] + out[:, 0] * gold[rows, cell]
    check = live & ((out[:, 0] > 0.5) | (out[:, 3] + out[:, 4] < 1e-12))
    if np.abs(glitter_identity - out[:, 5])[check].max(initial=0.0) > 1e-6:
        raise RuntimeError("P(glitter | FORWARD) != (1 - wall) P(gold ahead) + wall P(gold here).")
    return out


def row_factors(layouts: torch.Tensor, own: tuple, visited: list[bool]) -> np.ndarray:
    """The 8 factors (8,) at one recorded belief."""
    p = np.zeros(NUM_O)
    for o, (pp, _, _, _) in exact_outcomes(layouts, own, FWD)[1].items():
        p[o] = pp
    pit = world.pit[layouts].double().mean(0).cpu().numpy()
    wum = F.one_hot(world.wumpus[layouts], NUM_CELLS).double().mean(0).cpu().numpy()
    gold = F.one_hot(world.gold[layouts], NUM_CELLS).double().mean(0).cpu().numpy()
    return factors_from(p[None], pit[None], wum[None], gold[None], np.array([float(own[3])]), np.array([own[0]]),
                        np.array([own[1]]), np.array([visited]), np.array([True]))[0]


# --- 1. Replay and checks ---
print(f"== {run_dir} best.pt (collection {trained.checkpoint_collection}), {n} games, analysis seed {analysis_seed}"
      f"{', REHEARSAL' if REHEARSAL else ''} on {dev}", flush=True)
t0 = time.time()
rec = Recorder()
episodes, _ = play_episodes(WumpusSimulator(world, n, cfg.env.max_steps, stream_seed(settings.seed, 1), dev), rec)
returns = discounted_returns(episodes.rewards, world.discount).double().cpu().numpy()
print(f"  replay done: {len(rec.rows)} distance-2 states, {time.time() - t0:.0f} s", flush=True)
if full:
    report = json.loads((run_dir / analysis_output / "report.json").read_text())
    if report["settings"]["seed"] != analysis_seed:
        raise RuntimeError(f"report.json's analysis seed is {report['settings']['seed']}, not {analysis_seed}.")
    if report["checkpoint_collection"] != trained.checkpoint_collection:
        raise RuntimeError(f"report.json is of collection {report['checkpoint_collection']}, best.pt of "
                           f"{trained.checkpoint_collection}.")
    stored = np.load(run_dir / analysis_output / "games.npz")["learned_planner.return"].astype(np.float64)
    if stored.shape != returns.shape or np.abs(stored - returns).max() > 1e-6:
        raise RuntimeError("Replay is not faithful to games.npz.")
    if abs(report["returns"]["learned_planner"]["discounted_return"] - returns.mean()) > 1e-6:
        raise RuntimeError("Replay is not faithful to report.json.")
del planner
rows = rec.rows
if not rows:
    raise RuntimeError("no distance-2 near-turn state in the replay")
actions_np = episodes.actions.cpu().numpy()
chose_turn = np.array([r["chose_turn"] for r in rows], dtype=bool)
next_fwd = np.array([r["t"] + 1 < actions_np.shape[1] and actions_np[r["game"], r["t"] + 1] == FWD for r in rows])
masks = {"declined": ~chose_turn, "accepted": chose_turn & next_fwd, "all": np.ones(len(rows), dtype=bool)}
won, died = (x.cpu().numpy() for x in game_outcome_flags(episodes.rewards))
outcome = np.where(won, "win", np.where(died, "death", "unfinished"))[[r["game"] for r in rows]]
init_obs_np = episodes.initial_observations.cpu().numpy()
obs_np = episodes.observations.cpu().numpy()
if (init_obs_np == GAME_OVER).any():
    raise RuntimeError("initial observation is GAME_OVER")
breeze_start = (init_obs_np & int(Percept.BREEZE)) != 0
unfinished_games = ~(won | died)
tr_cell = np.asarray(rec.trace_cell, dtype=np.int64).T
tr_head = np.asarray(rec.trace_heading, dtype=np.int64).T
tr_arrow = np.asarray(rec.trace_arrow, dtype=bool).T
tr_done = np.asarray(rec.trace_done, dtype=bool).T
if tr_cell.shape != actions_np.shape:
    raise RuntimeError(f"trace shape {tr_cell.shape} disagrees with actions shape {actions_np.shape}")
if tr_done[unfinished_games].any():
    raise RuntimeError("an unfinished game has a done step in the exact tracker trace")


def _rate(mask: np.ndarray, subset: np.ndarray) -> float:
    return float(mask[subset].mean()) if subset.any() else float("nan")


unfinished_diagnostics: dict[str, float | int] = {
    "games": int(n),
    "unfinished_count": int(unfinished_games.sum()),
    "breeze_start_share": float(breeze_start.mean()),
    "breeze_start_unfinished_rate": _rate(unfinished_games, breeze_start),
    "breeze_start_won_rate": _rate(won, breeze_start),
    "breeze_start_died_rate": _rate(died, breeze_start),
    "no_breeze_start_unfinished_rate": _rate(unfinished_games, ~breeze_start),
    "no_breeze_start_won_rate": _rate(won, ~breeze_start),
    "no_breeze_start_died_rate": _rate(died, ~breeze_start),
    "unfinished_with_breeze_start_share": _rate(breeze_start, unfinished_games),
}
if unfinished_games.any():
    u_idx = np.flatnonzero(unfinished_games)
    n_steps = actions_np.shape[1]
    u_acts, u_obs, u_cell, u_head, u_arrow = (
        actions_np[u_idx], obs_np[u_idx], tr_cell[u_idx], tr_head[u_idx], tr_arrow[u_idx])
    grab_mask = u_acts == int(WumpusAction.GRAB)
    empty_shoot_mask = (u_acts == int(WumpusAction.SHOOT)) & (~u_arrow)
    bump_mask = (u_obs != GAME_OVER) & ((u_obs & int(Percept.BUMP)) != 0)
    noop_mask = grab_mask | empty_shoot_mask | bump_mask
    turn_mask = (u_acts == int(WumpusAction.TURN_LEFT)) | (u_acts == int(WumpusAction.TURN_RIGHT))
    move_mask = (u_acts == int(WumpusAction.FORWARD)) & (~bump_mask)
    tail_k = min(10, n_steps)
    unfinished_diagnostics.update({
        "unfinished_unique_cells_mean": float(np.mean([len(set(row.tolist())) for row in u_cell])),
        "unfinished_stayed_at_start_share": float(np.mean([bool(np.all(row == 0)) for row in u_cell])),
        "unfinished_tail_same_cell_10_share": float(np.mean([len(set(row[-tail_k:].tolist())) == 1 for row in u_cell])),
        "unfinished_no_new_cell_last_20_share": (
            float(np.mean([set(row[-20:].tolist()).issubset(set(row[:-20].tolist())) for row in u_cell]))
            if n_steps > 20 else float("nan")),
        "unfinished_repeated_pose_action_share": float(np.mean([
            len(set(zip(c_row.tolist(), h_row.tolist(), a_row.tolist()))) < n_steps
            for c_row, h_row, a_row in zip(u_cell, u_head, u_acts)])),
        "unfinished_noop_step_share": float(noop_mask.mean()),
        "unfinished_grab_step_share": float(grab_mask.mean()),
        "unfinished_empty_shoot_step_share": float(empty_shoot_mask.mean()),
        "unfinished_bump_step_share": float(bump_mask.mean()),
        "unfinished_turn_step_share": float(turn_mask.mean()),
        "unfinished_move_step_share": float(move_mask.mean()),
    })
else:
    for k in ("unfinished_unique_cells_mean", "unfinished_stayed_at_start_share",
              "unfinished_tail_same_cell_10_share", "unfinished_no_new_cell_last_20_share",
              "unfinished_repeated_pose_action_share", "unfinished_noop_step_share", "unfinished_grab_step_share",
              "unfinished_empty_shoot_step_share", "unfinished_bump_step_share", "unfinished_turn_step_share",
              "unfinished_move_step_share"):
        unfinished_diagnostics[k] = float("nan")
z_root = torch.stack([r["z"] for r in rows])
with torch.no_grad():
    hist = run.acting_filter.unroll(F.one_hot(episodes.actions, NUM_A).float(),
                                    F.one_hot(episodes.observations, NUM_O).float(),
                                    F.one_hot(episodes.initial_observations, NUM_O).float()).float()
games_idx = torch.tensor([r["game"] for r in rows], device=dev)
steps_idx = torch.tensor([r["t"] for r in rows], device=dev)
if (hist[games_idx, steps_idx] - z_root).abs().max() > 1e-4:
    raise RuntimeError("Unrolled history latents do not reproduce the planner's own at the recorded states.")
del hist

# --- 2. Arms, turned latents, factors ---
res, z_turn, worst = analyse(rows)
print(f"  root check, largest deviations: {worst}", flush=True)
root_f = np.array([row_factors(r["layouts"], r["own"], r["visited"]) for r in rows])
turn_f = []
for r in rows:
    (_, (_, lay_t, own_t, _)), = exact_outcomes(r["layouts"], r["own"], r["turn"])[1].items()
    turn_f.append(row_factors(lay_t, own_t, r["visited"]))
turn_f = np.array(turn_f)
if np.abs(turn_f[:, 5] - res["p_glitter_fwd_exact"]).max() > 1e-9:
    raise RuntimeError("the factor-based exact glitter at (c) differs from the outcome-based one")

# --- 3. Probe data: the buffer of latest.pt up to best.pt's collection (feature_localise.py section 2) ---
buf = load_checkpoint(run_dir / "checkpoints" / "latest.pt")["buffer"]
size, t_cfg, c = buf["size"], cfg.training, trained.checkpoint_collection
if size != buf["actions"].shape[0] and buf["next"] != size:
    raise RuntimeError("the buffer wrapped around; insertion-order reconstruction does not apply.")
start = c * t_cfg.env_batch_size + (c // t_cfg.eval_every - 1) * t_cfg.eval_episodes
end = start + t_cfg.eval_episodes
if "greedy" in buf and (not bool(buf["greedy"][start:end].all()) or bool(buf["greedy"][start - 1])):
    raise RuntimeError(f"slot {start}..{end} is not collection {c}'s greedy block.")
cap = 256 if REHEARSAL else end
actions, observations, initial = (buf[k][:min(end, cap)].to(dev) for k in ("actions", "observations",
                                                                             "initial_observations"))
del buf
games, steps = actions.shape


def latents(filt: nn.Module, chunk: int = 512) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, games, chunk):
            a = F.one_hot(actions[i:i + chunk], NUM_A).float()
            o = F.one_hot(observations[i:i + chunk], NUM_O).float()
            z0 = F.one_hot(initial[i:i + chunk], NUM_O).float()
            out.append(filt.unroll(a, o, z0)[:, :-1].float())
    return torch.cat(out)


def buffer_factors(chunk: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    # 32 games per chunk, not feature_localise.py's 128: step_rules and the tracker allocate (games x 16,380 layouts)
    # tensors, some per cell, and at 128 the CPU rehearsal of 2026-12-12 passed 1.8 GB RSS here (from 0.94 GB after the
    # replay). Every quantity is computed row by row, so the chunk changes memory and time only, not the factors.
    tracker, out, live = WumpusBeliefTracker(world), [], []
    layouts = torch.arange(world.num_layouts, device=dev)
    for i in range(0, games, chunk):
        a_c, o_c = actions[i:i + chunk], observations[i:i + chunk]
        consistent, own = tracker.start(initial[i:i + chunk])
        g, num_l = consistent.shape
        visited = F.one_hot(own.cell, NUM_CELLS).bool()
        per_t, live_t = [], []
        for t in range(steps):
            expand = lambda v: v.unsqueeze(1).expand(g, num_l)  # noqa: E731
            hyp = WumpusState(layouts.expand(g, -1), expand(own.cell), expand(own.heading), expand(own.arrow),
                              expand(own.wumpus_alive), expand(own.done))
            weights = consistent.double()
            _, obs, _ = world.step_rules(hyp, torch.full((g, 1), FWD, dtype=torch.int64, device=dev))
            p = torch.zeros(g, NUM_O, dtype=torch.float64, device=dev).scatter_add_(1, obs, weights)
            p = p / weights.sum(1, keepdim=True)
            m = tracker.marginals(consistent, own)
            per_t.append(torch.from_numpy(factors_from(
                p.cpu().numpy(), m.pit.cpu().numpy(), m.wumpus.cpu().numpy(), m.gold.cpu().numpy(),
                m.wumpus_alive.cpu().numpy().astype(float), own.cell.cpu().numpy(), own.heading.cpu().numpy(),
                visited.cpu().numpy(), ~own.done.cpu().numpy())).float())
            live_t.append(~own.done.cpu())
            consistent, own = tracker.update(consistent, own, a_c[:, t], o_c[:, t])
            visited = visited | F.one_hot(own.cell, NUM_CELLS).bool()
        out.append(torch.stack(per_t, 1))
        live.append(torch.stack(live_t, 1))
    return torch.cat(out).to(dev), torch.cat(live).to(dev)


t0 = time.time()
z_all = latents(run.acting_filter)
f_all, live = buffer_factors()
torch.manual_seed(0)
random_filter = copy.deepcopy(run.acting_filter)
for module in random_filter.modules():
    if module is not random_filter and hasattr(module, "reset_parameters"):
        module.reset_parameters()
z_random = latents(random_filter)
split = torch.Generator().manual_seed(0)
held = torch.zeros(games, dtype=torch.bool)
held[torch.randperm(games, generator=split)[: games // 10]] = True
held = held.to(dev)[:, None] & live
train = (~held.any(1, keepdim=True)) & live
print(f"  buffer: {games} games x {steps} steps at collection {c}, {int(train.sum())} train / {int(held.sum())} "
      f"held-out live states; factors in {time.time() - t0:.0f} s", flush=True)


def fit_probe(z: torch.Tensor, kind: str, seed: int = 0, batch: int = 4096, every: int = 250,
              patience: int = 6) -> tuple[nn.Module, int, float]:
    max_steps = 500 if REHEARSAL else 12000
    torch.manual_seed(seed)
    d, h = z.shape[-1], cfg.model.hidden_dim
    probe = (nn.Linear(d, len(FACTORS)) if kind == "linear" else
             nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, len(FACTORS)))).to(dev)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-3)
    g = torch.Generator(device=dev).manual_seed(seed)
    zt, ft, zh, fh = z[train], f_all[train], z[held], f_all[held]
    best, best_state, best_step, bad = float("inf"), None, 0, 0
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, len(zt), (batch,), device=dev, generator=g)
        loss = F.binary_cross_entropy_with_logits(probe(zt[idx]), ft[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0:
            with torch.no_grad():
                held_loss = float(F.binary_cross_entropy_with_logits(probe(zh), fh))
            if held_loss < best - 1e-5:
                best, best_state, best_step, bad = held_loss, copy.deepcopy(probe.state_dict()), step, 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is None:
        raise RuntimeError("the probe fit never evaluated its held-out loss")
    probe.load_state_dict(best_state)
    return probe.eval().requires_grad_(False), best_step, best


train_mean = f_all[train].mean(0).cpu().numpy()


def metrics(pred: np.ndarray, target: np.ndarray, key: str) -> dict:
    out = {}
    for k, name in enumerate(FACTORS):
        p, y = pred[:, k], target[:, k]
        m = {"exact_mean": float(y.mean()), "pred_mean": float(p.mean()),
             "calibration": float(p.mean() / y.mean()) if y.mean() > 0 else float("nan")}
        if name in BINARY:
            majority = float(train_mean[k] >= 0.5)
            m |= {"acc": float(((p > 0.5) == (y > 0.5)).mean()), "acc_majority": float((y == majority).mean())}
        else:
            m |= {"mae": float(np.abs(p - y).mean()), "mae_constant": float(np.abs(train_mean[k] - y).mean())}
        m["decodable"] = decodable(m, name, key)
        out[name] = m
    return out


def predict(probe: nn.Module, z: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(probe(z.float())).double().cpu().numpy()


# --- 4. Probes, per-set summaries, outputs ---
probes, per_row = {}, {}
for name, z in (("mlp", z_all), ("linear", z_all), ("random", z_random)):
    t0 = time.time()
    probe, step, held_loss = fit_probe(z, "linear" if name == "linear" else "mlp")
    probes[name] = {"fit_step": step, "held_loss": held_loss, "a": metrics(predict(probe, z[held]),
                                                                          f_all[held].double().cpu().numpy(), "a")}
    if name != "random":
        per_row[f"{name}_b"] = predict(probe, z_root)
        per_row[f"{name}_c"] = predict(probe, z_turn)
    print(f"  {name}: early-stopped at step {step}, {time.time() - t0:.0f} s", flush=True)

summary = {"run": str(run_dir), "analysis_seed": analysis_seed, "analysis_output": analysis_output, "games": n,
           "rehearsal": REHEARSAL, "collection": c, "replay_return": float(returns.mean()), "root_check": worst,
           "probes": probes, "unfinished_diagnostics": unfinished_diagnostics, "sets": {}}
for st, mask in masks.items():
    s: dict = {"states": int(mask.sum())}
    summary["sets"][st] = s
    if not mask.any():
        continue
    s["glitter_ratio"] = float(res["p_glitter_fwd_model"][mask].mean() / res["p_glitter_fwd_exact"][mask].mean())
    s["joint_tv_median"] = float(np.median(res["tv_fwd"][mask]))
    s["p_death_fwd_model_mean"] = float(res["p_death_fwd_model"][mask].mean())
    s["dr_fwd2_mean"] = float(res["dr_fwd2"][mask].mean())
    for arm in ("M", "EP", "EPR"):
        s[f"share_{arm}"] = float((res[f"q_mac_{arm}"][mask] > res[f"q_cho_{arm}"][mask]).mean())
        unf = mask & (outcome == "unfinished")
        s[f"share_{arm}_unfinished"] = (float((res[f"q_mac_{arm}"][unf] > res[f"q_cho_{arm}"][unf]).mean())
                                        if unf.any() else float("nan"))
    s["EP_minus_M"] = 100 * (s["share_EP"] - s["share_M"])
    s["EPR_minus_M"] = 100 * (s["share_EPR"] - s["share_M"])
    turn_rows = mask & chose_turn
    if turn_rows.any():
        m_turn = res["q_mac_M"][turn_rows] > res["q_cho_M"][turn_rows]
        for arm in ("EP", "EPR"):
            reverse = (res[f"q_mac_{arm}"][turn_rows] <= res[f"q_cho_{arm}"][turn_rows]) & m_turn
            s[f"reverse_flip_{arm}"] = float(reverse.sum() / max(m_turn.sum(), 1))
    for name in ("mlp", "linear"):
        s[f"{name}_b"] = metrics(per_row[f"{name}_b"][mask], root_f[mask], "b")
        s[f"{name}_c"] = metrics(per_row[f"{name}_c"][mask], turn_f[mask], "c")
    s["mlp_b_unvisited_acc"] = s["mlp_b"]["unvisited"]["acc"]
    s["mlp_c_unvisited_acc"] = s["mlp_c"]["unvisited"]["acc"]
    s["mlp_c_gold_calibration"] = s["mlp_c"]["gold"]["calibration"]
    mlp_c = per_row["mlp_c"][mask]
    exact_glitter = turn_f[mask, 5].mean()
    s["composed_glitter_ratio_c"] = float(((1.0 - mlp_c[:, 0]) * mlp_c[:, 2]).mean() / exact_glitter)
    s["direct_glitter_ratio_c"] = float(mlp_c[:, 5].mean() / exact_glitter)
    print(f"  {st}: {s['states']} rows", flush=True)

out_dir.mkdir(parents=True, exist_ok=True)
npz_tmp = out_dir / f"{out_name}.partial.npz"
np.savez(npz_tmp, game=np.array([r["game"] for r in rows]), t=np.array([r["t"] for r in rows]),
         chosen=np.array([r["chosen"] for r in rows]), turn=np.array([r["turn"] for r in rows]),
         chose_turn=chose_turn, next_forward=next_fwd, outcome=outcome, factors_root=root_f, factors_turn=turn_f,
         **res, **per_row)
os.replace(npz_tmp, out_dir / f"{out_name}.npz")
json_tmp = out_dir / f"{out_name}.partial.json"
json_tmp.write_text(json.dumps(summary, indent=2))
os.replace(json_tmp, out_dir / f"{out_name}.json")
print(f"DONE {out_dir / out_name}.json", flush=True)
