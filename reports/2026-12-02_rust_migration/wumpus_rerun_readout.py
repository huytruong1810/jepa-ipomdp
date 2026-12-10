# ABSOLUTE PATH: reports/2026-12-02_rust_migration/wumpus_rerun_readout.py
# ==============================================================================
# C-v READOUT: THE HELD-OUT WUMPUS NUMBERS ON THE MIGRATED CODE, AND THE RERUN AGAINST THE STORED C-o SET
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. What Is Read:
#    - PROTOCOL.md C-v reruns the held-out Wumpus design of C-a/C-o (the frozen recipe on training seeds 5-14, analysis
#      seed 20261019, 512 games, best.pt) on the migrated code, with its references played again on the migrated
#      simulator: the exact-belief planner (one play per analysis seed), the model-free baseline at its defaults,
#      the exact one-step model in play (EPR) on every recipe seed, and the constant predictors of the probes.
#      Random and the heuristic are played inside every seed's analysis.
#    - The quantities are C-o's (C-v.1 to C-v.4 = C-o.1 to C-o.4), computed by the same functions as w11_readout.py
#      (reports/2026-10-19_eval_protocol/), which this script generalises from fixed paths to a design. --check runs
#      the stored C-o design through this code and requires every value of runs/wumpus/w11/readout.json ("all ten
#      seeds") to come out again within 1e-9, so the code that reads the rerun is the code that read C-o.
#    - C-v.5, rerun against stored (C-u.3's statistic, stated in advance): for every per-seed quantity, the difference
#      of the two designs' means with Welch's 95% interval and p-value. Gaps and probes, not raw returns: the two
#      implementations play different layouts on the same analysis seed (keyed simulator streams), and a gap is paired
#      within its own games. No pass rule and no correction for multiplicity; an interval that excludes zero is
#      reported as a discrepancy and looked into before the rerun's number is used. The references' own returns (one
#      value per analysis seed, not per training seed) are printed beside it without a test.
#
# 2. Statistics:
#    - Per-seed values are always printed. The interval to cite is Student-t 95% on the per-seed means (per-seed paired
#      means for gaps); the hierarchical bootstrap (seeds, then games) and the crossed bootstrap are printed beside it
#      and labelled.
#
# 3. No Partial Read:
#    - Without --check the script prints nothing unless every file of every rerun seed exists (the recipe's games and
#      report, the baseline's games, the EPR play, the exact planner's games, the constants). A missing file is listed
#      on stderr and the script exits with status 2.
#    - Every seed must have played the same games: the heuristic's per-game returns are compared across seeds and
#      against the exact planner's and the baseline's files (game_metric_rows).
#
# 4. Usage (CPU only, from the repository root):
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-02_rust_migration/wumpus_rerun_readout.py --check
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-02_rust_migration/wumpus_rerun_readout.py \
#          > reports/2026-12-02_rust_migration/wumpus_rerun_readout.log
#    The second form also writes every printed value to runs/wumpus/rust_heldout/readout.json.
# ==============================================================================

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ipomdp.experiments import crossed_bootstrap, game_metric_rows, hierarchical_bootstrap, seed_statistic

RUNS = Path("runs")
SEEDS = tuple(range(5, 15))
HERE = Path(__file__).resolve().parent


def _welch():
    spec = importlib.util.spec_from_file_location("rerun_against_stored", HERE / "rerun_against_stored.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.welch


@dataclass(frozen=True)
class Design:
    """Where one implementation's held-out Wumpus files live."""
    label: str
    sweeps: dict[int, str]            # training seed -> sweep name under runs/sweeps
    baseline: str                     # run name under runs/baselines
    exact_planner: Path               # games.npz of the exact-belief planner on analysis seed 20261019
    constants: Path                   # the constant predictors of the probes on that seed's random histories

    def recipe_dir(self, seed: int) -> Path:
        return RUNS / "sweeps" / self.sweeps[seed] / f"seed{seed}" / "analysis_heldout"

    def baseline_dir(self, seed: int) -> Path:
        return RUNS / "baselines" / self.baseline / f"seed{seed}" / "analysis_heldout"

    def required_files(self, seeds: tuple[int, ...]) -> list[Path]:
        per_seed = [path for seed in seeds for path in (
            self.recipe_dir(seed) / "games.npz", self.recipe_dir(seed) / "report.json",
            self.recipe_dir(seed) / "exact_play_EPR.npz", self.baseline_dir(seed) / "games.npz")]
        return [self.exact_planner, self.constants, *per_seed]


STORED = Design("stored (C-o, the Python code)",
                {**{s: "wumpus_retrain_heldout" for s in range(5, 10)}, **{s: "wumpus_retrain_heldout_w11" for s in range(10, 15)}},
                "r2d2_heldout", RUNS / "references" / "wumpus_exact_planner" / "seed20261019" / "games.npz",
                RUNS / "wumpus" / "w7" / "median_constant.json")
RERUN = Design("rerun (C-v, the migrated code)", {s: "rust_wumpus_heldout" for s in SEEDS},
               "r2d2_rust_heldout", RUNS / "references" / "wumpus_exact_planner_rust" / "seed20261019" / "games.npz",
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


def interval(table: np.ndarray) -> dict[str, float]:
    """Mean and the three 95% intervals of one (seeds, games) table (section 2)."""
    student = seed_statistic([float(v) for v in table.mean(axis=1)])
    nested, crossed = hierarchical_bootstrap(table), crossed_bootstrap(table)
    return {"mean": student.mean, "t_lo": student.mean - student.ci95, "t_hi": student.mean + student.ci95,
            "lo": nested.ci95[0], "hi": nested.ci95[1], "crossed_lo": crossed.ci95[0], "crossed_hi": crossed.ci95[1]}


def show(label: str, table: np.ndarray) -> dict[str, float]:
    row = interval(table)
    print(f"  {label}: {row['mean']:+.2f}; per seed " + ", ".join(f"{v:+.1f}" for v in table.mean(axis=1)))
    print(f"      Student-t 95% on the per-seed means [{row['t_lo']:+.2f}, {row['t_hi']:+.2f}] (the interval to cite); "
          f"hierarchical bootstrap [{row['lo']:+.2f}, {row['hi']:+.2f}]; crossed bootstrap "
          f"[{row['crossed_lo']:+.2f}, {row['crossed_hi']:+.2f}]")
    return row


def report(design: Design, seeds: tuple[int, ...]) -> tuple[dict[str, float], dict[str, list[float]]]:
    """C-o.1 to C-o.4 for one design: (every value under the ledger's key names, the per-seed values per quantity)."""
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
    for key, (split, path, scale) in PROBES.items():
        seed_values = []
        for seed_report in reports:
            value = seed_report["probes"][split]
            for name in path:
                value = value[name]
            seed_values.append(scale * float(value))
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="the stored C-o design against its read values (section 1)")
    args = parser.parse_args()
    if args.check:
        check()
    missing = [path for path in RERUN.required_files(SEEDS) if not path.exists()]
    if missing:
        print(f"C-v is not read: {len(missing)} files are missing (section 3), the first being {missing[0]}", file=sys.stderr)
        sys.exit(2)
    new, new_seeds = report(RERUN, SEEDS)
    old, old_seeds = report(STORED, SEEDS)
    welch = _welch()
    print(f"\nC-v.5 rerun minus stored, Welch 95% on the per-seed values (training seeds {SEEDS[0]}-{SEEDS[-1]} in each)")
    comparison = {}
    for key in new_seeds:
        difference, low, high, p = welch(new_seeds[key], old_seeds[key])
        comparison[key] = {"rerun": float(np.mean(new_seeds[key])), "stored": float(np.mean(old_seeds[key])),
                           "difference": difference, "lo": low, "hi": high, "p": p}
        flag = "" if low <= 0.0 <= high else "   <-- DISCREPANCY: the interval excludes zero"
        print(f"  {key}: rerun {comparison[key]['rerun']:+.3f}, stored {comparison[key]['stored']:+.3f}, difference "
              f"{difference:+.3f}, Welch 95% [{low:+.3f}, {high:+.3f}], p = {p:.3f}{flag}")
    print("  references (one play each; no test): " + ", ".join(
        f"{k[len('reference.'):]} {new[k]:.1f} (stored {old[k]:.1f})" for k in new if k.startswith("reference.")))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"rerun": new, "stored": old, "rerun_minus_stored": comparison}, indent=2))


if __name__ == "__main__":
    main()
