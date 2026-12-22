# ABSOLUTE PATH: reports/2026-12-10_review_checks/r2d2_tenfold_readout.py
# ==============================================================================
# THE MODEL-FREE BASELINE AT TEN TIMES ITS INTERACTION, HELD-OUT WUMPUS (PROTOCOL.md C-ad; the internal review, A14)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. What is read, once, after stage n3_r2d2_tenfold: runs/baselines/r2d2_tenfold_heldout/seed<k> (training seeds 5-14,
#    recurrent_dqn_baseline.py with total_episodes=64000, every other setting C-v's) on C-v's five analysis sets, 512
#    games each, beside C-v's own files (the baseline at 6400 games and the recipe at best.pt).
#
# 2. Quantities, each a (10 seeds, 5 x 512 games) table with C-v's cited interval, crossed over seeds x games
#    (wumpus_rerun_readout.py, show_crossed): the tenfold baseline's return, won rate and died rate; tenfold minus C-v's
#    baseline; C-v's recipe minus tenfold; tenfold minus the random agent, won rate. Pairs share the training seed (the
#    same layouts in training) and the analysis game. Each is of the best network; the three returns also of the final one.
#    Both count (amendment of 2026-12-21, before any run): the best network is the best of 200 evaluations of 128 games
#    here and of 20 in C-v. One evaluation has a standard error of 27 per game (C-v's files), so among equal networks the
#    best of 200 looks 75 better by luck (of 20: 51), and the pick can miss a late gain. The final network has no pick.
#    The learning curve: the greedy evaluation (128 games) every 5 collections, 200 per seed, from train.log. "Still
#    rising" is the mean over collections 805-1000 minus the mean over 605-800, Student-t over the seeds.
#
# 3. Checks, all before anything is printed (each raises): every seed's config is C-v's except total_episodes; every
#    file names its set; the heuristic's rows equal C-v's on every set (the same games); 200 evaluations per curve.
#    Reported, not asserted: on how many seeds the first 20 evaluations equal C-v's (same seeds and streams, and the
#    replay is not yet full, so the runs coincide as far as the GPU's arithmetic repeats).
#
# 4. Usage: uv run python <this> [--tenfold <directory>]   (CPU, seconds; the option is for rehearsals on synthetic files)
# ==============================================================================

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "wumpus_rerun_readout", Path(__file__).resolve().parent.parent / "2026-12-02_rust_migration" / "wumpus_rerun_readout.py")
cv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cv)

TENFOLD, EPISODES, EVERY, EVALUATIONS = Path("runs/baselines/r2d2_tenfold_heldout"), 64000, 5, 200
LINE = re.compile(r"^collection (\d+): greedy eval\s+(-?\d+\.\d+) ")


def curve(run: Path) -> np.ndarray:
    """The greedy evaluations of a run's train.log, in order; their collections must be 5, 10, ..."""
    found = [LINE.match(line) for line in (run / "train.log").read_text().splitlines()]
    points = [(int(m[1]), float(m[2])) for m in found if m]
    if [c for c, _ in points] != [EVERY * (i + 1) for i in range(len(points))]:
        raise ValueError(f"{run}: the evaluations are not at collections 5, 10, ...")
    return np.array([v for _, v in points])


def load(root: Path) -> tuple[dict[str, np.ndarray], np.ndarray, list[int]]:
    """Section 2's tables, the curves (10, 200) and the seeds whose first 20 evaluations are C-v's; section 3's checks."""
    curves, repeats, tables = [], [], {}
    for k in cv.SEEDS:
        run, reference = root / f"seed{k}", cv.baseline_dir(k, cv.SETS[0]).parent
        condition, stored = (json.loads((p / "config.json").read_text()) for p in (run, reference))
        if condition != {"config": {**stored["config"], "total_episodes": EPISODES}, "seed": k}:
            raise ValueError(f"{run}: not C-v's configuration at {EPISODES} episodes (section 3).")
        curves.append(curve(run))
        if len(curves[-1]) != EVALUATIONS:
            raise ValueError(f"{run}: {len(curves[-1])} evaluations, expected {EVALUATIONS} (section 3).")
        if np.array_equal(curves[-1][:len(curve(reference))], curve(reference)):
            repeats.append(k)
    per_set: dict[str, list[np.ndarray]] = {}
    for s in cv.SETS:
        tenfold = [cv.npz(root / f"seed{k}" / cv.output_name(s) / "games.npz") for k in cv.SEEDS]
        baseline = [cv.npz(cv.baseline_dir(k, s) / "games.npz") for k in cv.SEEDS]
        recipe = [cv.npz(cv.recipe_dir(k, s) / "games.npz") for k in cv.SEEDS]
        for k, ten, one, ours in zip(cv.SEEDS, tenfold, baseline, recipe):
            if int(ten["analysis_seed"]) != s or int(one["analysis_seed"]) != s:
                raise ValueError(f"seed {k}: a baseline file of another set than {s} (section 3).")
            for other in (one, ours):
                if not np.array_equal(ten["reference_risk0.4.return"], other["reference_risk0.4.return"]):
                    raise ValueError(f"seed {k}, set {s}: the tenfold run did not play C-v's games (section 3).")
        stack = lambda files, key: np.stack([np.asarray(f[key], dtype=np.float64) for f in files])  # noqa: E731
        ten, final = stack(tenfold, "recurrent_dqn.return"), stack(tenfold, "recurrent_dqn_final.return")
        for key, table in {
                "tenfold.return": ten,
                "tenfold.won": 100 * stack(tenfold, "recurrent_dqn.won"),
                "tenfold.died": 100 * stack(tenfold, "recurrent_dqn.died"),
                "tenfold_final.return": final,
                "tenfold_minus_baseline.return": ten - stack(baseline, "recurrent_dqn.return"),
                "tenfold_final_minus_baseline_final.return": final - stack(baseline, "recurrent_dqn_final.return"),
                "tenfold_minus_baseline.won": 100 * (stack(tenfold, "recurrent_dqn.won") - stack(baseline, "recurrent_dqn.won")),
                "recipe_minus_tenfold.return": stack(recipe, "learned_planner.return") - ten,
                "recipe_minus_tenfold_final.return": stack(recipe, "learned_planner.return") - final,
                "recipe_minus_tenfold.won": 100 * (stack(recipe, "learned_planner.won") - stack(tenfold, "recurrent_dqn.won")),
                "tenfold_minus_random.won": 100 * (stack(tenfold, "recurrent_dqn.won") - stack(recipe, "random.won"))}.items():
            per_set.setdefault(key, []).append(table)
    tables = {key: np.concatenate(blocks, axis=1) for key, blocks in per_set.items()}
    return tables, np.stack(curves), repeats


def main(root: Path) -> None:
    tables, curves, repeats = load(root)
    crossed, values = cv._crossed(), {}
    late = cv.seed_statistic([float(v) for v in curves[:, 160:].mean(1) - curves[:, 120:160].mean(1)])
    print(f"C-ad: the model-free baseline at {EPISODES} collected games (C-v: 6400), training seeds {cv.SEEDS[0]}-{cv.SEEDS[-1]}, "
          f"{len(cv.SETS)} x 512 games; 95% intervals")
    print(f"the first 20 evaluations equal C-v's on {len(repeats)} of {len(cv.SEEDS)} seeds {repeats}\n")
    for key, label in (("tenfold.return", "tenfold baseline, return (best network)"),
                       ("tenfold_final.return", "tenfold baseline, return (final network)"),
                       ("tenfold.won", "tenfold baseline, won rate, points"),
                       ("tenfold.died", "tenfold baseline, died rate, points"),
                       ("tenfold_minus_baseline.return", "tenfold minus C-v's baseline, return (best networks)"),
                       ("tenfold_final_minus_baseline_final.return", "tenfold minus C-v's baseline, return (final networks)"),
                       ("tenfold_minus_baseline.won", "tenfold minus C-v's baseline, won rate, points"),
                       ("recipe_minus_tenfold.return", "C-v's recipe minus the tenfold baseline, return (its best network)"),
                       ("recipe_minus_tenfold_final.return", "C-v's recipe minus the tenfold baseline, return (its final network)"),
                       ("recipe_minus_tenfold.won", "C-v's recipe minus the tenfold baseline, won rate, points"),
                       ("tenfold_minus_random.won", "tenfold baseline minus random play, won rate, points")):
        values[key] = cv.show_crossed(label, tables[key], crossed)
    blocks = curves.reshape(len(cv.SEEDS), 10, 20).mean(axis=2)                       # one block: 100 collections
    print("\nthe learning curve, greedy evaluation, mean over the seeds per 100 collections: "
          + " ".join(f"{v:.1f}" for v in blocks.mean(axis=0)))
    print(f"  collections 805-1000 minus 605-800: {late.mean:+.1f} [{late.mean - late.ci95:+.1f}, {late.mean + late.ci95:+.1f}] "
          "(Student-t over the seeds)")
    values["curve"] = {"blocks": blocks.tolist(), "late": late.mean, "late_lo": late.mean - late.ci95,
                       "late_hi": late.mean + late.ci95}
    print("\nREADINGS (PROTOCOL.md C-ad):")
    gaps = {name: values[f"recipe_minus_tenfold{key}.return"] for name, key in (("best", ""), ("final", "_final"))}
    reached = [name for name, gap in gaps.items() if not gap["lo"] > 0]
    print("  the recipe against ten times the interaction: " + (
        "it returns more than both networks of the baseline" if not reached
        else f"the baseline reaches it (its {' and its '.join(reached)} network); an advantage in data efficiency only"))
    for name, key in (("best", "tenfold_minus_baseline.return"), ("final", "tenfold_final_minus_baseline_final.return")):
        print(f"  more interaction, {name} networks: " + ("the baseline gains" if values[key]["lo"] > 0 else
                                                          "the baseline loses" if values[key]["hi"] < 0 else "no gain is shown"))
    print("  the curve at the end: " + ("still rising" if late.mean - late.ci95 > 0 else "no rise is shown"))
    (root / "readout.json").write_text(json.dumps(values, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="C-ad's single read (header).")
    parser.add_argument("--tenfold", type=Path, default=TENFOLD)
    main(parser.parse_args().tenfold)
