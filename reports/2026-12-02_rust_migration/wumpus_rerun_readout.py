# ABSOLUTE PATH: reports/2026-12-02_rust_migration/wumpus_rerun_readout.py
# ==============================================================================
# C-v READOUT: THE HELD-OUT WUMPUS NUMBERS ON THE MIGRATED CODE, CROSSED OVER FIVE ANALYSIS SETS, AND THE RERUN
# AGAINST THE STORED C-o SET
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. What Is Read:
#    - PROTOCOL.md C-v reruns the held-out Wumpus design of C-a/C-o (the frozen recipe on training seeds 5-14, 512
#      games per analysis set, best.pt) on the migrated code, with every reference played again on the migrated
#      simulator, and CROSSES the ten training seeds with five analysis sets (ruling of 2026-12-09, after the
#      internal review's item M2: C-u.4, C-u.5 and C-q.9 showed that the analysis episode set moves a return or a gap
#      by more than the interval over training seeds, so one shared set conditions every interval on it).
#      Set 1 is analysis seed 20261019 (C-o's seed number; the migrated simulator draws other games from it, so it
#      gives no pairing with C-o's games), sets 2-5 are 20261210-20261213.
#    - Per set and training seed (files of the stages m0 and m1; section 3 lists every one):
#      the full analysis on set 1 (returns and probes, written by the sweep) and the returns-only play on sets 2-5
#      (wumpus_returns_play.py), both at best.pt; the same at the last checkpoint (latest.pt's networks as
#      checkpoints/final_retrain.pt, by final_retrain_checkpoint.py; probes on set 1 by
#      wumpus_analyze_checkpoint.py); EPR, the exact one-step model in play, and the learned planner at 1 and 10
#      simulations (exact_model_play.py); the model-free baseline (recurrent_dqn_baseline.py, its best and final
#      networks). Per set: the exact-belief planner at 1000 simulations (the frozen configuration) and at 50 (the
#      learned planner's budget; exact_planner_play.py --sims=50). On set 1: the constant predictors of the probes.
#      Per training seed: the training evaluations in main.log and the baseline's in final.pt (learning curves).
#    - The quantities (C-v.1 to C-v.4 = C-o.1 to C-o.4 on the crossed design, plus the rows added on 2026-12-11):
#        C-v.1  the recipe's return, outcome rates, and its gaps to the heuristic, to the exact-belief planner at
#               1000 and at 50 simulations;
#        C-v.2  the recipe minus the model-free baseline; the baseline's return;
#        C-v.3  EPR minus the recipe (the prediction of C-o.3, on set 1 and crossed), EPR's deaths, and EPR minus the
#               exact-belief planner at 50 simulations (both use the exact model at the same budget; they differ in
#               the leaf, the learned value against the full-information bound, and the exact planner also knows
#               the steps left; the internal review's item of 2026-12-11);
#        C-v.4  the MLP probes on set 1 (best.pt and latest.pt) and the constant predictors;
#        search the recipe at 50 simulations minus itself at 1 and at 10 (does the tree search help at all; the
#               internal review's item of 2026-12-11; N = 1 is the root's one-step lookahead plus one deeper
#               expansion, as rust/ipomdp-core/src/tree.rs runs steps 0 to N);
#        latest latest.pt minus best.pt (the reviewer's item M3);
#        curves the learning curves, descriptive.
#      The references' returns per set (random, heuristic, exact planner at 1000 and 50) are printed with an interval
#      over games.
#    - C-v.5, rerun against stored (C-u.3's statistic, stated in advance), on set 1 only: for every per-seed quantity
#      of C-o's readout, the difference of the two designs' means with Welch's 95% interval and p-value. Gaps, rates
#      and probes, not the raw return (ours.return is left out): the two implementations play different layouts on
#      the same analysis seed. A quantity that is constant in both designs (EPR's deaths can be 0 on every seed) has
#      no Welch interval: its difference is printed alone, and flagged when it is not zero. No pass rule and no
#      correction for multiplicity; an interval that excludes zero is reported as a discrepancy and looked into
#      before the rerun's number is used.
#    - --check runs the stored C-o design through report() and requires every value of runs/wumpus/w11/readout.json
#      ("all ten seeds") to come out again within 1e-9, so the code that reads set 1 is the code that read C-o.
#
# 2. Statistics:
#    - The interval to cite (C-v, registered 2026-12-11): the crossed interval over training seeds x GAMES, two
#      crossed random factors without replication (y_sg = mu + a_s + b_g + e_sg), computed by _crossed() of
#      reports/2026-11-15_interpretability/tiger_reanalysis.py (C-q.9's function, imported, not copied) on the
#      (10 seeds, 2,560 games) table of per-game values or paired per-game differences, Satterthwaite degrees of
#      freedom. Games, not sets, are the second factor (the internal review's comment of 2026-12-11, accepted): an
#      analysis set is 512 independent games (layouts keyed per row, the planner's streams per game and search), so
#      it is no unit of its own, and over five set means the game noise would have 4 degrees of freedom instead of
#      2,559.
#    - Printed beside it and labelled: the same function over seeds x SETS (the 10 x 5 table of per-set means, as
#      C-q.9 crossed runs and episode sets); the crossed bootstrap over seeds x games (experiments/aggregate.py,
#      section 7); per set, the Student-t 95% interval on the per-seed means (the C-o statistic). Per-seed values
#      (means over the five sets) are always printed.
#    - The references are played once per set (random and the heuristic inside every seed's analysis, identical
#      across seeds and checkpoints, which is checked on every set of the crossed design): their interval is the
#      Student-t interval over the 2,560 games, with the one over the five set means beside it.
#
# 3. No Partial Read, and the Checks of the Data:
#    - Without --check the script prints nothing unless every file of every seed and set exists (cv_required_files,
#      the stored C-o design's files of C-v.5 included); a missing file is listed on stderr and the script exits with
#      status 2.
#    - Everything is computed, every check run and readout.json's content built while the printed lines are held in a
#      buffer; only then are they printed and the file written (added 2026-12-11 after a review found a crash that
#      would have come after every held-out value was printed). If anything raises before that, the script prints no
#      value: it names the exception's type and place, and its message only when the message holds no decimal number.
#    - Every seed played the same games on each set: the heuristic's and the random agent's per-game returns are
#      compared across seeds and checkpoints, the heuristic's against the exact planners' and the baseline's files
#      (game_metric_rows); every EPR and low-budget file must name the set it was played on and its budget.
#    - Where latest.pt holds the networks of best.pt (the same collection; best.pt is often the last collection,
#      right after the last whole-buffer retrain), every per-game row of the two must be equal (np.array_equal),
#      or the script raises: a free test that a replay of the same networks is exact.
#
# 4. Usage (CPU only, from the repository root):
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-02_rust_migration/wumpus_rerun_readout.py --check
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-02_rust_migration/wumpus_rerun_readout.py \
#          > reports/2026-12-02_rust_migration/wumpus_rerun_readout.log
#    The second form also writes every printed value to runs/wumpus/rust_heldout/readout.json.
# ==============================================================================

import argparse
import contextlib
import importlib.util
import io
import json
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats
import torch

from ipomdp.domain import game_outcome_flags
from ipomdp.experiments import crossed_bootstrap, game_metric_rows, hierarchical_bootstrap, seed_statistic

RUNS = Path("runs")
SEEDS = tuple(range(5, 15))
SETS = (20261019, 20261210, 20261211, 20261212, 20261213)       # section 1: set 1 is C-o's seed number
LOW_BUDGETS = (1, 10)                                              # the learned planner's other search budgets
FROZEN_SIMS, EQUAL_BUDGET = 1000, 50                               # the exact-belief planner's two budgets
SWEEP, BASELINE = "rust_wumpus_heldout", "r2d2_rust_heldout"
HERE = Path(__file__).resolve().parent


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _welch():
    return _module(HERE / "rerun_against_stored.py", "rerun_against_stored").welch


def _crossed():
    """C-q.9's crossed analysis of two random factors without replication (section 2)."""
    return _module(HERE.parent / "2026-11-15_interpretability" / "tiger_reanalysis.py", "tiger_reanalysis")._crossed


# ---------------------------------------------------------------------------------------------------------------
# Set 1 in C-o's form: the stored design (--check) and the rerun's set 1 (C-v.5).
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Design:
    """Where one implementation's held-out Wumpus files of analysis seed 20261019 live."""
    label: str
    sweeps: dict[int, str]            # training seed -> sweep name under runs/sweeps
    baseline: str                     # run name under runs/baselines
    exact_planner: Path               # games.npz of the exact-belief planner on analysis seed 20261019
    constants: Path                   # the constant predictors of the probes on that seed's random histories

    def recipe_dir(self, seed: int) -> Path:
        return RUNS / "sweeps" / self.sweeps[seed] / f"seed{seed}" / "analysis_heldout"

    def baseline_dir(self, seed: int) -> Path:
        return RUNS / "baselines" / self.baseline / f"seed{seed}" / "analysis_heldout"


STORED = Design("stored (C-o, the Python code)",
                {**{s: "wumpus_retrain_heldout" for s in range(5, 10)}, **{s: "wumpus_retrain_heldout_w11" for s in range(10, 15)}},
                "r2d2_heldout", RUNS / "references" / "wumpus_exact_planner" / "seed20261019" / "games.npz",
                RUNS / "wumpus" / "w7" / "median_constant.json")
RERUN = Design("rerun (C-v, the migrated code), set 1 alone", {s: SWEEP for s in SEEDS},
               BASELINE, RUNS / "references" / "wumpus_exact_planner_rust" / "seed20261019" / "games.npz",
               RUNS / "wumpus" / "rust_heldout" / "median_constant.json")
STORED_READOUT = RUNS / "wumpus" / "w11" / "readout.json"
OUTPUT = RUNS / "wumpus" / "rust_heldout" / "readout.json"
PROBES = {"probe.cell_random_pct": ("mlp_random", ("cell_accuracy",), 100),
          "probe.heading_random_pct": ("mlp_random", ("heading_accuracy",), 100),
          "probe.pit_error": ("mlp_random", ("hazard_error", "pit"), 1),
          "probe.cell_agent_pct": ("mlp_agent", ("cell_accuracy",), 100),
          "probe.heading_agent_pct": ("mlp_agent", ("heading_accuracy",), 100),
          "probe.pit_error_agent": ("mlp_agent", ("hazard_error", "pit"), 1)}


def npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def played(path: Path, analysis_seed: int, simulations: int) -> dict[str, np.ndarray]:
    """An exact_model_play.py output of the crossed design, which must name its set and budget (section 3). EPR plays
    at the recipe's own budget, which is the equal budget of the exact planner's second row."""
    data = npz(path)
    if int(data["analysis_seed"]) != analysis_seed or int(data["simulations"]) != simulations:
        raise ValueError(f"{path} was played on set {int(data['analysis_seed'])} at {int(data['simulations'])} "
                         f"simulations, not on set {analysis_seed} at {simulations} (section 3).")
    return data


def interval(table: np.ndarray) -> dict[str, float]:
    """Mean and the three 95% intervals of one (seeds, games) table (C-o's statistics)."""
    student = seed_statistic([float(v) for v in table.mean(axis=1)])
    nested, crossed = hierarchical_bootstrap(table), crossed_bootstrap(table)
    return {"mean": student.mean, "t_lo": student.mean - student.ci95, "t_hi": student.mean + student.ci95,
            "lo": nested.ci95[0], "hi": nested.ci95[1], "crossed_lo": crossed.ci95[0], "crossed_hi": crossed.ci95[1]}


def show(label: str, table: np.ndarray) -> dict[str, float]:
    row = interval(table)
    print(f"  {label}: {row['mean']:+.2f}; per seed " + ", ".join(f"{v:+.1f}" for v in table.mean(axis=1)))
    print(f"      Student-t 95% on the per-seed means [{row['t_lo']:+.2f}, {row['t_hi']:+.2f}] (the interval C-o cited); "
          f"hierarchical bootstrap [{row['lo']:+.2f}, {row['hi']:+.2f}]; crossed bootstrap "
          f"[{row['crossed_lo']:+.2f}, {row['crossed_hi']:+.2f}]")
    return row


def probe_values(reports: list[dict]) -> dict[str, list[float]]:
    """C-o.4: the MLP probes of each seed's report, scaled as the ledger keys are."""
    out = {}
    for key, (split, path, scale) in PROBES.items():
        seed_values = []
        for seed_report in reports:
            value = seed_report["probes"][split]
            for name in path:
                value = value[name]
            seed_values.append(scale * float(value))
        out[key] = seed_values
    return out


def report(design: Design, seeds: tuple[int, ...]) -> tuple[dict[str, float], dict[str, list[float]]]:
    """C-o.1 to C-o.4 for one design on analysis seed 20261019: (every value under the ledger's key names, the
    per-seed values per quantity)."""
    games = [npz(design.recipe_dir(seed) / "games.npz") for seed in seeds]
    baseline = [npz(design.baseline_dir(seed) / "games.npz") for seed in seeds]
    plays = [npz(design.recipe_dir(seed) / "exact_play_EPR.npz") for seed in seeds]
    reports = [json.loads((design.recipe_dir(seed) / "report.json").read_text()) for seed in seeds]
    for seed, seed_games in zip(seeds, games):
        if not np.array_equal(seed_games["reference_risk0.4.return"], games[0]["reference_risk0.4.return"]):
            raise ValueError(f"seed {seed} was not analysed on the games of seed {seeds[0]} (section 3).")
    exact = npz(design.exact_planner)
    rows = game_metric_rows(games, exact, baseline)
    values: dict[str, float] = {}
    per_seed: dict[str, list[float]] = {}

    def keep(key: str, table: np.ndarray, label: str) -> None:
        values.update({f"{key}.{suffix}": value for suffix, value in show(label, table).items()})
        per_seed[key] = [float(v) for v in table.mean(axis=1)]

    print(f"\n=== {design.label}: training seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} seeds x "
          f"{rows['return/learned_planner'].shape[1]} games)")
    print("references on these games (one play per analysis seed; per-game means)")
    references = {"random": float(games[0]["random.return"].mean()),
                  "heuristic": float(games[0]["reference_risk0.4.return"].mean()),
                  "exact_planner": float(exact["exact_planner.return"].mean())}
    print("  " + ", ".join(f"{k} {v:.1f}" for k, v in references.items()))
    values.update({f"reference.{k}": v for k, v in references.items()})
    print("C-o.1 the recipe")
    keep("ours.return", rows["return/learned_planner"], "return per game")
    won = np.stack([g["learned_planner.won"].astype(float) for g in games])
    died = np.stack([g["learned_planner.died"].astype(float) for g in games])
    values.update({"ours.won_pct": 100 * won.mean(), "ours.died_pct": 100 * died.mean(),
                   "ours.unfinished_pct": 100 * (1 - won - died).mean()})
    per_seed.update({"ours.won_pct": list(100 * won.mean(axis=1)), "ours.died_pct": list(100 * died.mean(axis=1))})
    print(f"  games won {values['ours.won_pct']:.1f}%, died {values['ours.died_pct']:.1f}%, unfinished "
          f"{values['ours.unfinished_pct']:.1f}%; per seed won " + ", ".join(f"{100 * v:.1f}" for v in won.mean(axis=1))
          + "; died " + ", ".join(f"{100 * v:.1f}" for v in died.mean(axis=1)))
    keep("ours_minus_heuristic", rows["gap/learned_planner - reference_risk0.4"], "recipe minus the heuristic (risk 0.4), paired")
    keep("ours_minus_exact_planner", rows["gap/learned_planner - exact_planner"], "recipe minus the exact-belief planner, paired")
    print("C-o.2 the model-free baseline")
    keep("ours_minus_baseline", rows["gap/learned_planner - recurrent_dqn"], "recipe minus the baseline, paired")
    print("C-o.3 the exact one-step model in play (EPR)")
    keep("exact_model_minus_ours", np.stack([p["returns"] for p in plays]) - rows["return/learned_planner"],
         "EPR minus the learned planner, paired")
    deaths = [100 * float(p["death_rate"]) for p in plays]
    values["exact_model.died_pct"] = float(np.mean(deaths))
    values["exact_model.seeds_positive"] = int((np.array(per_seed["exact_model_minus_ours"]) > 0).sum())
    per_seed["exact_model.died_pct"] = deaths
    print(f"  EPR deaths {values['exact_model.died_pct']:.2f}% (per seed " + ", ".join(f"{d:.2f}" for d in deaths)
          + f"); the gain is positive on {values['exact_model.seeds_positive']} of {len(seeds)} seeds")
    print("C-o.4 the probes of the latent (MLP probe; mean over seeds, per-seed values beside it)")
    for key, seed_values in probe_values(reports).items():
        values[key], per_seed[key] = float(np.mean(seed_values)), seed_values
        student = seed_statistic(seed_values)
        print(f"  {key}: {values[key]:.4g}; per seed " + ", ".join(f"{v:.4g}" for v in seed_values)
              + f"; Student-t 95% [{student.mean - student.ci95:.4g}, {student.mean + student.ci95:.4g}]")
    constants = json.loads(design.constants.read_text())
    values.update({"constant.mean_pit": float(constants["mean_constant"]["pit"]),
                   "constant.median_pit": float(constants["median_constant"]["pit"])})
    print(f"  constant predictors of the pit hazard on random histories: median {values['constant.median_pit']:.4g}, "
          f"mean {values['constant.mean_pit']:.4g} ({design.constants})")
    return values, per_seed


def check() -> None:
    """Section 1: the stored C-o design through this code must give C-o's read values ("all ten seeds")."""
    stored = json.loads(STORED_READOUT.read_text())["all"]
    mine, _ = report(STORED, SEEDS)
    bad = [(key, value, mine.get(key)) for key, value in stored.items()
           if key not in mine or abs(float(mine[key]) - float(value)) > 1e-9]
    for row in bad:
        print("  DIFFERENT:", row)
    print(f"\nCHECK {'PASSED' if not bad else 'FAILED'}: {len(stored) - len(bad)} of {len(stored)} values of C-o "
          f"({STORED_READOUT}, all ten seeds) come out again")
    sys.exit(1 if bad else 0)


# ---------------------------------------------------------------------------------------------------------------
# The crossed design of C-v (sections 1 to 3).
# ---------------------------------------------------------------------------------------------------------------

def output_name(analysis_seed: int, latest: bool = False) -> str:
    """The directory of one analysis set under a run: analysis_heldout[_<set>][_latest] (set 1 has no set suffix)."""
    base = "analysis_heldout" if analysis_seed == SETS[0] else f"analysis_heldout_{analysis_seed}"
    return base + ("_latest" if latest else "")


def recipe_dir(seed: int, analysis_seed: int, latest: bool = False) -> Path:
    return RUNS / "sweeps" / SWEEP / f"seed{seed}" / output_name(analysis_seed, latest)


def baseline_dir(seed: int, analysis_seed: int) -> Path:
    return RUNS / "baselines" / BASELINE / f"seed{seed}" / output_name(analysis_seed)


def exact_planner_file(analysis_seed: int, sims: int = FROZEN_SIMS) -> Path:
    home = "wumpus_exact_planner_rust" if sims == FROZEN_SIMS else f"wumpus_exact_planner_rust_sims{sims}"
    return RUNS / "references" / home / f"seed{analysis_seed}" / "games.npz"


def cv_required_files() -> list[Path]:
    """Section 3: every file the crossed read needs."""
    files = [RERUN.constants]
    for s in SETS:
        files += [exact_planner_file(s), exact_planner_file(s, EQUAL_BUDGET)]
        for k in SEEDS:
            best, latest = recipe_dir(k, s), recipe_dir(k, s, latest=True)
            files += [best / "games.npz", best / "report.json", best / "exact_play_EPR.npz",
                      *(best / f"exact_play_learned_sims{n}.npz" for n in LOW_BUDGETS),
                      latest / "games.npz", latest / "report.json", baseline_dir(k, s) / "games.npz"]
    for k in SEEDS:
        files += [RUNS / "sweeps" / SWEEP / f"seed{k}" / "main.log", RUNS / "baselines" / BASELINE / f"seed{k}" / "final.pt"]
    return files + design_files(STORED, SEEDS)                        # C-v.5 reads the stored C-o design too


def design_files(design: Design, seeds: tuple[int, ...]) -> list[Path]:
    """Every file report() reads for one design on set 1."""
    files = [design.exact_planner, design.constants]
    for k in seeds:
        files += [design.recipe_dir(k) / name for name in ("games.npz", "report.json", "exact_play_EPR.npz")]
        files.append(design.baseline_dir(k) / "games.npz")
    return files


def crossed_row(table: np.ndarray, crossed) -> dict[str, float]:
    """Section 2 for one (seeds, sets x games) table whose columns run set by set."""
    seeds, total = table.shape
    games = total // len(SETS)
    if games * len(SETS) != total:
        raise ValueError(f"{total} columns do not split into {len(SETS)} sets.")
    by_games = crossed(table)
    set_means = table.reshape(seeds, len(SETS), games).mean(axis=2)
    by_sets = crossed(set_means)
    boot = crossed_bootstrap(table)
    row = {"mean": by_games["mean"], "lo": by_games["mean"] - by_games["half"], "hi": by_games["mean"] + by_games["half"],
           "df": by_games["df"], "sd_seed": by_games["sd_run"], "sd_game": by_games["sd_set"], "sd_res": by_games["sd_res"],
           "sets_lo": by_sets["mean"] - by_sets["half"], "sets_hi": by_sets["mean"] + by_sets["half"],
           "sets_df": by_sets["df"], "sd_set": by_sets["sd_set"], "boot_lo": boot.ci95[0], "boot_hi": boot.ci95[1]}
    for index in range(len(SETS)):
        student = seed_statistic([float(v) for v in set_means[:, index]])
        row.update({f"set{index + 1}.mean": student.mean, f"set{index + 1}.t_lo": student.mean - student.ci95,
                    f"set{index + 1}.t_hi": student.mean + student.ci95})
    return row


def show_crossed(label: str, table: np.ndarray, crossed) -> dict[str, float]:
    row = crossed_row(table, crossed)
    print(f"  {label}: {row['mean']:+.2f}; per seed (mean over the five sets) "
          + ", ".join(f"{v:+.1f}" for v in table.mean(axis=1)))
    print(f"      crossed over seeds x games, Satterthwaite 95% [{row['lo']:+.2f}, {row['hi']:+.2f}] (df {row['df']:.1f}; "
          f"sd seed {row['sd_seed']:.2f}, game {row['sd_game']:.2f}, residual {row['sd_res']:.2f}) (the interval to cite)")
    print(f"      beside it: crossed over seeds x sets [{row['sets_lo']:+.2f}, {row['sets_hi']:+.2f}] (df {row['sets_df']:.1f}, "
          f"sd set {row['sd_set']:.2f}); crossed bootstrap over seeds x games [{row['boot_lo']:+.2f}, {row['boot_hi']:+.2f}]")
    print("      per set, Student-t 95% over the seeds: " + "; ".join(
        f"set {i + 1} {row[f'set{i + 1}.mean']:+.1f} [{row[f'set{i + 1}.t_lo']:+.1f}, {row[f'set{i + 1}.t_hi']:+.1f}]"
        for i in range(len(SETS))))
    return row


def show_reference(label: str, per_set: list[np.ndarray]) -> dict[str, float]:
    """Section 2: an agent played once per set; Student-t over the 2,560 games, and over the five set means beside it."""
    values = np.concatenate(per_set)
    half = float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    means = np.array([float(v.mean()) for v in per_set])
    set_half = float(stats.t.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means)))
    row = {"mean": float(values.mean()), "lo": float(values.mean()) - half, "hi": float(values.mean()) + half,
           "sets_lo": float(means.mean()) - set_half, "sets_hi": float(means.mean()) + set_half,
           **{f"set{i + 1}.mean": float(m) for i, m in enumerate(means)}}
    print(f"  {label}: {row['mean']:.1f}, Student-t 95% over {len(values)} games [{row['lo']:.1f}, {row['hi']:.1f}]; "
          f"over the five set means [{row['sets_lo']:.1f}, {row['sets_hi']:.1f}]; per set "
          + ", ".join(f"{m:.1f}" for m in means))
    return row


def learning_curves() -> dict:
    """Section 1, 'curves': the training evaluations of every seed (main.log) and of the baseline (final.pt)."""
    pattern = re.compile(r"collection (\d+): greedy eval discounted return (-?[0-9.]+)")
    recipe, baseline = {}, {}
    for k in SEEDS:
        # A seed restarted after a driver fault may append a second sequence to main.log; a collection number that
        # does not increase starts a new sequence, and the curve is the last (complete) one's.
        points: dict[int, float] = {}
        restarts, previous = 0, -1
        for collection, value in pattern.findall((RUNS / "sweeps" / SWEEP / f"seed{k}" / "main.log").read_text()):
            if int(collection) <= previous:
                points, restarts = {}, restarts + 1
            points[int(collection)] = float(value)
            previous = int(collection)
        if restarts:
            print(f"  seed {k}: main.log holds {restarts + 1} training sequences; the last one is used")
        recipe[k] = points
        final = torch.load(RUNS / "baselines" / BASELINE / f"seed{k}" / "final.pt", map_location="cpu", weights_only=True)
        baseline[k] = {int(c): float(v) for c, v in final["evaluations"]}
    for label, curves in (("recipe (main.log, 128 evaluation games per point)", recipe),
                          ("model-free baseline (final.pt)", baseline)):
        collections = sorted(set.intersection(*(set(c) for c in curves.values())))
        print(f"  {label}: collections {collections[0]}-{collections[-1]} ({len(collections)} points)")
        for k, points in curves.items():
            print(f"    seed {k}: " + ", ".join(f"{points[c]:.0f}" for c in collections))
        print("    mean:   " + ", ".join(f"{np.mean([curves[k][c] for k in curves]):.0f}" for c in collections))
    return {"recipe": {str(k): v for k, v in recipe.items()}, "baseline": {str(k): v for k, v in baseline.items()}}


def cv_crossed() -> dict:
    """Sections 1 to 3 on the crossed design; returns every printed value."""
    crossed = _crossed()
    tables: dict[str, list[np.ndarray]] = {}
    references: dict[str, list[np.ndarray]] = {}
    coinciding: set[int] = set()

    def add(key: str, table: np.ndarray) -> None:
        tables.setdefault(key, []).append(np.asarray(table, dtype=np.float64))

    for s in SETS:
        games = [npz(recipe_dir(k, s) / "games.npz") for k in SEEDS]
        latest_games = [npz(recipe_dir(k, s, latest=True) / "games.npz") for k in SEEDS]
        heuristic, random_rows = games[0]["reference_risk0.4.return"], games[0]["random.return"]
        for k, best_rows, latest_rows in zip(SEEDS, games, latest_games):
            for rows_of, what in ((best_rows, "best.pt"), (latest_rows, "latest.pt")):
                if not np.array_equal(rows_of["reference_risk0.4.return"], heuristic):
                    raise ValueError(f"seed {k}, set {s}, {what}: not the games of seed {SEEDS[0]} (section 3).")
                if not np.array_equal(rows_of["random.return"], random_rows):
                    raise ValueError(f"seed {k}, set {s}, {what}: the random agent's games are not seed {SEEDS[0]}'s "
                                     "(section 3).")
            best_report = json.loads((recipe_dir(k, s) / "report.json").read_text())
            latest_report = json.loads((recipe_dir(k, s, latest=True) / "report.json").read_text())
            for rep, expected in ((best_report, "best.pt"), (latest_report, "final_retrain.pt")):
                if rep["settings"]["seed"] != s or rep["checkpoint"] != expected:
                    raise ValueError(f"seed {k}, set {s}: a report of seed {rep['settings']['seed']} at {rep['checkpoint']}, "
                                     f"expected {expected} (section 3).")
            if best_report["checkpoint_collection"] == latest_report["checkpoint_collection"]:
                coinciding.add(k)
                unequal = [key for key in best_rows if not np.array_equal(best_rows[key], latest_rows[key])]
                if unequal:
                    raise RuntimeError(f"seed {k}, set {s}: best.pt and latest.pt hold the same collection, but the rows "
                                       f"{unequal} differ (section 3).")
        exact, exact50 = npz(exact_planner_file(s)), npz(exact_planner_file(s, EQUAL_BUDGET))
        baseline = [npz(baseline_dir(k, s) / "games.npz") for k in SEEDS]
        rows = game_metric_rows(games, exact, baseline)          # pairs the exact planner and the baseline, or raises
        rows50 = game_metric_rows(games, exact50)                # pairs the 50-simulation planner, or raises
        learned = rows["return/learned_planner"]
        epr_files = [played(recipe_dir(k, s) / "exact_play_EPR.npz", s, EQUAL_BUDGET) for k in SEEDS]
        epr = np.stack([f["returns"] for f in epr_files])
        epr_died = np.stack([game_outcome_flags(torch.from_numpy(f["rewards"]))[1].numpy() for f in epr_files])
        latest = np.stack([g["learned_planner.return"] for g in latest_games])
        add("ours.return", learned)
        add("ours.won", rows["win_rate/learned_planner"])
        add("ours.died", rows["death_rate/learned_planner"])
        add("ours.unfinished", rows["unfinished_rate/learned_planner"])
        add("ours_minus_heuristic", rows["gap/learned_planner - reference_risk0.4"])
        add("ours_minus_exact_planner", rows["gap/learned_planner - exact_planner"])
        add("ours_minus_exact_planner_sims50", rows50["gap/learned_planner - exact_planner"])
        add("ours_minus_baseline", rows["gap/learned_planner - recurrent_dqn"])
        add("baseline.return", rows["return/recurrent_dqn"])
        add("baseline_final.return", np.stack([b["recurrent_dqn_final.return"] for b in baseline]))
        add("exact_model_minus_ours", epr - learned)
        add("exact_model.died", epr_died)
        add("exact_model_minus_exact_planner_sims50", epr - exact50["exact_planner.return"][None, :])
        for n in LOW_BUDGETS:
            low = np.stack([played(recipe_dir(k, s) / f"exact_play_learned_sims{n}.npz", s, n)["returns"] for k in SEEDS])
            add(f"ours_minus_ours_sims{n}", learned - low)
        add("latest.return", latest)
        add("latest_minus_best", latest - learned)
        references.setdefault("random", []).append(games[0]["random.return"])
        references.setdefault("heuristic", []).append(heuristic)
        references.setdefault("exact_planner", []).append(exact["exact_planner.return"])
        references.setdefault("exact_planner_sims50", []).append(exact50["exact_planner.return"])
    table = {key: np.concatenate(per_set, axis=1) for key, per_set in tables.items()}
    values: dict = {}

    def keep(key: str, label: str) -> None:
        values[key] = show_crossed(label, table[key], crossed)

    print(f"\n=== C-v, crossed: training seeds {SEEDS[0]}-{SEEDS[-1]} x analysis sets {', '.join(map(str, SETS))} "
          f"({len(SEEDS)} seeds x {table['ours.return'].shape[1]} games)")
    print("references (played once per set)")
    for key, label in (("random", "random"), ("heuristic", "heuristic (risk 0.4)"),
                       ("exact_planner", f"exact-belief planner, {FROZEN_SIMS} simulations"),
                       ("exact_planner_sims50", f"exact-belief planner, {EQUAL_BUDGET} simulations")):
        values[f"reference.{key}"] = show_reference(label, references[key])
    print("C-v.1 the recipe")
    keep("ours.return", "return per game")
    for key in ("ours.won", "ours.died", "ours.unfinished"):
        keep(key, f"{key.split('.')[1]} rate")
    keep("ours_minus_heuristic", "recipe minus the heuristic (risk 0.4), paired")
    keep("ours_minus_exact_planner", f"recipe minus the exact-belief planner at {FROZEN_SIMS} simulations, paired")
    keep("ours_minus_exact_planner_sims50", f"recipe minus the exact-belief planner at {EQUAL_BUDGET} simulations "
                                            "(the equal budget), paired")
    print("C-v.2 the model-free baseline")
    keep("ours_minus_baseline", "recipe minus the baseline (best network), paired")
    keep("baseline.return", "the baseline's return (best network)")
    keep("baseline_final.return", "the baseline's return (final network)")
    print("C-v.3 the exact one-step model in play (EPR)")
    keep("exact_model_minus_ours", "EPR minus the learned planner, paired")
    set1 = table["exact_model_minus_ours"][:, :table["ours.return"].shape[1] // len(SETS)].mean(axis=1)
    values["exact_model.seeds_positive_set1"] = int((set1 > 0).sum())
    values["exact_model.seeds_positive"] = int((table["exact_model_minus_ours"].mean(axis=1) > 0).sum())
    print(f"  the gain is positive on {values['exact_model.seeds_positive_set1']} of {len(SEEDS)} seeds on set 1 (C-o.3's "
          f"prediction: at least 8, with the set-1 interval above 0) and on {values['exact_model.seeds_positive']} of "
          f"{len(SEEDS)} over the five sets")
    keep("exact_model.died", "EPR's death rate")
    keep("exact_model_minus_exact_planner_sims50", f"EPR minus the exact-belief planner at {EQUAL_BUDGET} simulations "
                                                   "(learned value against the full-information leaf), paired")
    print("search budget of the recipe")
    for n in LOW_BUDGETS:
        keep(f"ours_minus_ours_sims{n}", f"the recipe at 50 simulations minus itself at {n}, paired")
    print(f"the last checkpoint (latest.pt; on {len(coinciding)} of {len(SEEDS)} seeds it is best.pt's collection, "
          "and their rows are equal)")
    values["latest.seeds_same_collection"] = sorted(coinciding)
    keep("latest.return", "latest.pt's return per game")
    keep("latest_minus_best", "latest.pt minus best.pt, paired")
    print("C-v.4 the probes of the latent on set 1 (MLP probe; best.pt, latest.pt, and latest minus best per seed)")
    best_probes = probe_values([json.loads((recipe_dir(k, SETS[0]) / "report.json").read_text()) for k in SEEDS])
    latest_probes = probe_values([json.loads((recipe_dir(k, SETS[0], True) / "report.json").read_text()) for k in SEEDS])
    for key in PROBES:
        for label, seed_values in (("best", best_probes[key]), ("latest", latest_probes[key]),
                                   ("latest minus best", list(np.subtract(latest_probes[key], best_probes[key])))):
            student = seed_statistic(seed_values)
            values[f"{key}.{label.replace(' ', '_')}"] = {"mean": student.mean, "t_lo": student.mean - student.ci95,
                                                          "t_hi": student.mean + student.ci95, "per_seed": seed_values}
            print(f"  {key}, {label}: {student.mean:.4g}; Student-t 95% [{student.mean - student.ci95:.4g}, "
                  f"{student.mean + student.ci95:.4g}]; per seed " + ", ".join(f"{v:.4g}" for v in seed_values))
    constants = json.loads(RERUN.constants.read_text())
    values["constant.mean_pit"] = float(constants["mean_constant"]["pit"])
    values["constant.median_pit"] = float(constants["median_constant"]["pit"])
    print(f"  constant predictors of the pit hazard on set 1's random histories: median {values['constant.median_pit']:.4g}, "
          f"mean {values['constant.mean_pit']:.4g}")
    print("learning curves (descriptive)")
    values["learning_curves"] = learning_curves()
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="the stored C-o design against its read values (section 1)")
    args = parser.parse_args()
    if args.check:
        check()
    missing = [path for path in cv_required_files() if not path.exists()]
    if missing:
        print(f"C-v is not read: {len(missing)} files are missing (section 3), the first being {missing[0]}", file=sys.stderr)
        sys.exit(2)
    buffer = io.StringIO()                       # section 3: nothing is printed until every value and check is done
    try:
        with contextlib.redirect_stdout(buffer):
            text = json.dumps(read(), indent=2)
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        message = str(error)
        shown = "[withheld: it holds a decimal number]" if re.search(r"\d\.\d", message) else message
        print(f"C-v is not read: the readout raised {type(error).__name__} in {frame.name} "
              f"({Path(frame.filename).name}:{frame.lineno}) before printing any value: {shown}", file=sys.stderr)
        sys.exit(3)
    sys.stdout.write(buffer.getvalue())
    sys.stdout.flush()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text)


def rerun_minus_stored(new: list[float], old: list[float], welch) -> dict:
    """C-v.5 for one quantity (section 1): Welch's interval, or the bare difference when both designs are constant."""
    rerun, stored = float(np.mean(new)), float(np.mean(old))
    if np.ptp(new) == 0.0 and np.ptp(old) == 0.0:
        return {"rerun": rerun, "stored": stored, "difference": rerun - stored, "lo": None, "hi": None, "p": None,
                "constant": True}
    difference, low, high, p = welch(new, old)
    return {"rerun": rerun, "stored": stored, "difference": float(difference), "lo": float(low), "hi": float(high),
            "p": float(p), "constant": False}


def read() -> dict:
    """The crossed read and C-v.5 (sections 1 to 3), printing into main's buffer; returns readout.json's content."""
    crossed = cv_crossed()
    new, new_seeds = report(RERUN, SEEDS)
    old, old_seeds = report(STORED, SEEDS)
    welch = _welch()
    print(f"\nC-v.5 rerun minus stored, set 1 only, Welch 95% on the per-seed values (training seeds {SEEDS[0]}-{SEEDS[-1]} "
          "in each; gaps, rates and probes, not the raw return)")
    comparison = {}
    for key in new_seeds:
        if key == "ours.return":                 # section 1: the two implementations play different games
            continue
        row = comparison[key] = rerun_minus_stored(new_seeds[key], old_seeds[key], welch)
        head = f"  {key}: rerun {row['rerun']:+.3f}, stored {row['stored']:+.3f}, difference {row['difference']:+.3f}"
        if row["constant"]:
            flag = "" if row["difference"] == 0.0 else "   <-- DISCREPANCY: constant in both designs, at different values"
            print(f"{head} (constant in both designs: no interval){flag}")
        else:
            flag = "" if row["lo"] <= 0.0 <= row["hi"] else "   <-- DISCREPANCY: the interval excludes zero"
            print(f"{head}, Welch 95% [{row['lo']:+.3f}, {row['hi']:+.3f}], p = {row['p']:.3f}{flag}")
    print("  references (one play each; no test): " + ", ".join(
        f"{k[len('reference.'):]} {new[k]:.1f} (stored {old[k]:.1f})" for k in new if k.startswith("reference.")))
    return {"crossed": crossed, "set1": new, "stored": old, "rerun_minus_stored": comparison}


if __name__ == "__main__":
    main()
