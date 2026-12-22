# ABSOLUTE PATH: reports/2026-12-02_rust_migration/cv5_game_draw.py
# ==============================================================================
# C-v.5's FOUR DISCREPANCIES, POST HOC: HOW MUCH OF "RERUN MINUS STORED" THE DRAW OF THE GAMES CAN EXPLAIN
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question:
#    - C-v.5 (PROTOCOL.md, registered) compared the held-out Wumpus rerun with the stored C-o design on analysis set 1
#      and flagged four of twelve quantities: the won rate, the recipe's gaps to the heuristic and to the exact-belief
#      planner, and the pit probe's error on the agents' own histories. By the registration a flag is looked into
#      before the rerun's number is used. This script looks into them from the stored files alone: no run, no new data.
#    - It is POST HOC: written after both designs were read. It decides nothing by itself; C-v.6 is the direct test.
#
# 2. Why the Registered Statistic Flags Too Often Here:
#    - The two implementations draw different games from analysis seed 20261019 (domain/wumpus.py, header 4). All ten
#      training seeds of a design play the SAME 512 games, so a draw of games that happens to suit the recipe moves all
#      ten per-seed means together. Welch's test on the per-seed means sees only their spread and misses that part.
#    - The full variance of a design's mean is the crossed one that C-v itself cites (two crossed random factors,
#      training seeds x games: _crossed of 2026-11-15_interpretability/tiger_reanalysis.py, imported). The two designs
#      share neither seeds' networks nor games, so the variance of their difference is the sum of the two, with
#      Satterthwaite degrees of freedom (v1 + v2)^2 / (v1^2 / df1 + v2^2 / df2).
#    - Printed beside it: the chance that the registered 5% test flags a quantity when nothing but the two draws is at
#      work, 2 P(T > t_crit SE_welch / SE_crossed) with T on the crossed degrees of freedom (an approximation).
#
# 3. The Objection from the References:
#    - The heuristic and the exact-belief planner score nearly the same on both sets of games, which seems to say that
#      the sets are equally hard. It says so only as far as a game that is easy for a reference is easy for the
#      recipe. Printed: the correlation over games between the recipe's return (mean over its ten networks) and each
#      reference's, and the difference of the two designs with both references as covariates (ordinary least squares
#      on the per-game means, one pooled slope per reference; the variance of the training seeds is added to the
#      squared standard error, because the regression sees the game part only).
#
# 4. The Pit Probe on the Agents' Histories:
#    - Its data set is the agent's own play, so the two designs' probes are scored on different states. The number of
#      states (a game that ends sooner leaves fewer) is taken as a covariate over the twenty networks. It is itself a
#      result of the networks, so the adjusted difference says what the error is consistent with, not what caused it.
#
# 5. What C-v.6 Should Find (stated before it runs):
#    - Rerun minus stored on set 1 splits exactly into N (the rerun's networks minus the stored networks, both on the
#      rerun's games) and G (the stored networks on the rerun's games minus on the stored games). If only the two
#      draws are at work, N and G are normal around zero with the variance components of section 2, and given
#      their observed sum their expectations and standard deviations follow (split() below).
#
# 6. Use (CPU, one thread, about 6 seconds and 0.75 GB):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 .venv/bin/python reports/2026-12-02_rust_migration/cv5_game_draw.py \
#          > reports/2026-12-02_rust_migration/cv5_game_draw.log
# ==============================================================================

import json
import math

import numpy as np
from scipy import stats

from ipomdp.experiments import game_metric_rows
import wumpus_rerun_readout as cv                    # C-v's registered readout: its designs, paths and statistics

CROSSED, WELCH = cv._crossed(), cv._welch()
REFERENCES = ("heuristic", "exact-belief planner")


def design(recipe_dirs, exact_file, baseline_dirs) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """One design on one analysis set: ((10 seeds, 512 games) table per quantity, (512, 2) returns of the references)."""
    games = [cv.npz(path / "games.npz") for path in recipe_dirs]
    exact = cv.npz(exact_file)
    rows = game_metric_rows(games, exact, [cv.npz(path / "games.npz") for path in baseline_dirs])   # pairs, or raises
    epr = np.stack([cv.npz(path / "exact_play_EPR.npz")["returns"] for path in recipe_dirs])
    learned = rows["return/learned_planner"]
    return ({"return": learned,
             "won rate, points": 100.0 * rows["win_rate/learned_planner"],
             "died rate, points": 100.0 * rows["death_rate/learned_planner"],
             "minus the heuristic": rows["gap/learned_planner - reference_risk0.4"],
             "minus the exact-belief planner": rows["gap/learned_planner - exact_planner"],
             "minus the baseline": rows["gap/learned_planner - recurrent_dqn"],
             "EPR minus the recipe": epr - learned},
            np.column_stack([games[0]["reference_risk0.4.return"], exact["exact_planner.return"]]))


def variance(table: np.ndarray) -> tuple[float, float, dict[str, float]]:
    """(variance of the grand mean, its Satterthwaite degrees of freedom, the variance components) of one design."""
    row = CROSSED(table)
    if not row["df"] > 0.0:
        raise ValueError("the crossed variance is estimated at or below zero: no interval (section 2).")
    return (row["half"] / stats.t.ppf(0.975, row["df"])) ** 2, row["df"], row


def compare(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    """Section 2 for one quantity: the registered Welch interval and the one that holds the draw of the games."""
    difference, low, high, p_welch = WELCH(list(new.mean(axis=1)), list(old.mean(axis=1)))
    (v1, df1, _), (v2, df2, _) = variance(new), variance(old)
    se, df = math.sqrt(v1 + v2), (v1 + v2) ** 2 / (v1 ** 2 / df1 + v2 ** 2 / df2)
    half = float(stats.t.ppf(0.975, df)) * se
    return {"difference": difference, "welch_lo": low, "welch_hi": high, "welch_p": p_welch, "se": se, "df": df,
            "lo": difference - half, "hi": difference + half, "p": float(2 * stats.t.sf(abs(difference) / se, df)),
            "false_alarm": float(2 * stats.t.sf((high - difference) / se, df))}      # the Welch half-width against the full SE


def show(title: str, new: dict[str, np.ndarray], old: dict[str, np.ndarray]) -> None:
    print(f"\n{title}")
    print("  quantity: difference | registered Welch over seeds | with the draw of the games (crossed, Satterthwaite) | "
          "chance that Welch flags with no real difference")
    for name in new:
        r = compare(new[name], old[name])
        print(f"  {name:31s} {r['difference']:+7.2f} | [{r['welch_lo']:+7.2f}, {r['welch_hi']:+7.2f}] p = {r['welch_p']:.3f} | "
              f"[{r['lo']:+7.2f}, {r['hi']:+7.2f}] p = {r['p']:.3f} (SE {r['se']:.2f}, df {r['df']:.0f}) | {100 * r['false_alarm']:.0f}%")


def adjusted(new: np.ndarray, old: np.ndarray, x_new: np.ndarray, x_old: np.ndarray) -> None:
    """Section 3: the recipe's return with the games' difficulty for the two references taken out."""
    y = np.concatenate([new.mean(axis=0), old.mean(axis=0)])                       # per game, mean over the ten networks
    x = np.concatenate([x_new, x_old])
    rerun = np.concatenate([np.ones(new.shape[1]), np.zeros(old.shape[1])])
    for index, reference in enumerate(REFERENCES):
        pairs = [np.corrcoef(table.mean(axis=0), side[:, index])[0, 1] for table, side in ((new, x_new), (old, x_old))]
        print(f"  correlation over games, recipe and {reference}: rerun {pairs[0]:+.2f}, stored {pairs[1]:+.2f}; the "
              f"reference's own mean: rerun {x_new[:, index].mean():.1f}, stored {x_old[:, index].mean():.1f}")
    columns = np.column_stack([np.ones(len(y)), rerun, x])
    beta, *_ = np.linalg.lstsq(columns, y, rcond=None)
    residual = y - columns @ beta
    dof = len(y) - columns.shape[1]
    game_part = residual @ residual / dof * np.linalg.inv(columns.T @ columns)[1, 1]
    seed_parts = [CROSSED(table)["sd_run"] ** 2 / table.shape[0] for table in (new, old)]
    total = game_part + sum(seed_parts)
    df = total ** 2 / (game_part ** 2 / dof + sum(v ** 2 / (table.shape[0] - 1) for v, table in zip(seed_parts, (new, old))))
    half = float(stats.t.ppf(0.975, df)) * math.sqrt(total)
    p = float(2 * stats.t.sf(abs(beta[1]) / math.sqrt(total), df))
    print(f"  the return's difference with both references as covariates: {beta[1]:+.2f} [{beta[1] - half:+.2f}, "
          f"{beta[1] + half:+.2f}] p = {p:.3f} (SE {math.sqrt(total):.2f}, df {df:.0f}); slopes {beta[2]:+.2f} and {beta[3]:+.2f}")


def split(new: np.ndarray, old: np.ndarray) -> None:
    """Section 5: what C-v.6 should find on set 1 if only the two draws are at work."""
    (_, _, n), (_, _, o) = variance(new), variance(old)
    seeds, games = new.shape
    if old.shape != new.shape:
        raise ValueError("section 5 is about set 1: both designs have ten networks and 512 games.")
    residual_new, residual_old = n["sd_res"] ** 2 / (seeds * games), o["sd_res"] ** 2 / (seeds * games)
    networks = (n["sd_run"] ** 2 + o["sd_run"] ** 2) / seeds
    draw = (n["sd_set"] ** 2 + o["sd_set"] ** 2) / games
    # N = new networks - old networks on the new games, G = old networks on the new games - on the old games. The old
    # networks' residual on the new games enters both with opposite signs; the old design's residual variance is used for it.
    total = networks + draw + residual_new + residual_old
    observed = float(new.mean() - old.mean())
    print(f"  observed sum N + G = {observed:+.2f}; standard error of N alone {math.sqrt(networks + residual_new + residual_old):.1f}, "
          f"of G alone {math.sqrt(draw + 2 * residual_old):.1f}")
    for name, own, shared in (("N, the networks", networks + residual_new + residual_old, networks + residual_new),
                              ("G, the games  ", draw + 2 * residual_old, draw + residual_old)):
        mean, sd = observed * shared / total, math.sqrt(own - shared ** 2 / total)
        print(f"  {name}: expected {mean:+.1f}, standard deviation {sd:.1f}, 95% [{mean - 1.96 * sd:+.1f}, {mean + 1.96 * sd:+.1f}]")


def least_squares(label: str, y: np.ndarray, columns: dict[str, np.ndarray]) -> None:
    x = np.column_stack([np.ones(len(y)), *columns.values()])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ beta
    dof = len(y) - x.shape[1]
    error = np.sqrt(np.diag(residual @ residual / dof * np.linalg.inv(x.T @ x)))
    half = float(stats.t.ppf(0.975, dof)) * error
    print(f"  {label} on " + "; ".join(
        f"{name} {b:+.4g} [{b - h:+.4g}, {b + h:+.4g}] p = {2 * stats.t.sf(abs(b / e), dof):.3f}"
        for name, b, h, e in zip(columns, beta[1:], half[1:], error[1:])))


def main() -> None:
    old, x_old = design([cv.STORED.recipe_dir(k) for k in cv.SEEDS], cv.STORED.exact_planner,
                        [cv.STORED.baseline_dir(k) for k in cv.SEEDS])
    sets = [design([cv.recipe_dir(k, s) for k in cv.SEEDS], cv.exact_planner_file(s), [cv.baseline_dir(k, s) for k in cv.SEEDS])
            for s in cv.SETS]
    new, x_new = sets[0]
    print("C-v.5's discrepancies, POST HOC, from the stored files (PROTOCOL.md C-v result; header sections 1 to 5)")
    heuristic_new, heuristic_old = x_new[:, 0], x_old[:, 0]
    print(f"the two sets of 512 games called set 1 (analysis seed {cv.SETS[0]}): the heuristic's returns are equal on "
          f"{100 * float((heuristic_new == heuristic_old).mean()):.0f}% of the games and correlate "
          f"{np.corrcoef(heuristic_new, heuristic_old)[0, 1]:+.2f}, so they are different games")
    show("rerun minus stored, set 1 (10 networks x 512 games in each design), 95%", new, old)
    show("rerun on its five sets (10 x 2,560) minus stored on its one (10 x 512), 95%",
         {name: np.concatenate([tables[name] for tables, _ in sets], axis=1) for name in new}, old)
    print("\nthe references' equal scores (header section 3), rerun on set 1 minus stored on set 1")
    adjusted(new["return"], old["return"], x_new, x_old)
    print("the same with the rerun on its five sets (the sharpest comparison the stored files allow)")
    adjusted(np.concatenate([tables["return"] for tables, _ in sets], axis=1), old["return"],
             np.concatenate([x for _, x in sets]), x_old)
    print("\nwhat C-v.6 should find on set 1 if only the two draws are at work (header section 5), return per game")
    split(new["return"], old["return"])

    reports = [json.loads((d / "report.json").read_text())
               for d in [cv.STORED.recipe_dir(k) for k in cv.SEEDS] + [cv.recipe_dir(k, cv.SETS[0]) for k in cv.SEEDS]]
    rerun = np.repeat([0.0, 1.0], len(cv.SEEDS))
    pit = np.array([r["probes"]["mlp_agent"]["hazard_error"]["pit"] for r in reports])
    constant = np.array([r["probes"]["mlp_agent"]["constant_error"]["pit"] for r in reports])
    states = np.array([r["probes"]["mlp_agent"]["rows"] for r in reports], dtype=np.float64)
    last = np.array([r["checkpoint_collection"] == 100 for r in reports], dtype=np.float64)
    returns = np.concatenate([old["return"].mean(axis=1), new["return"].mean(axis=1)])
    print("\nthe pit probe's error on the agents' own histories (header section 4), twenty networks, 95%")
    print(f"  states per network: stored {states[rerun == 0].min():.0f} to {states[rerun == 0].max():.0f}, rerun "
          f"{states[rerun == 1].min():.0f} to {states[rerun == 1].max():.0f}")
    least_squares("the error", pit, {"rerun": rerun})
    least_squares("the error divided by the constant predictor's", pit / constant, {"rerun": rerun})
    least_squares("the error", pit, {"rerun": rerun, "states / 1000": (states - states.mean()) / 1000})
    print("\nthe selected checkpoint (best.pt), return on set 1, twenty networks, 95% (seeds only: no draw of games in it)")
    print(f"  best.pt is the last retrain (collection 100) in {int(last[rerun == 0].sum())} of 10 stored and "
          f"{int(last[rerun == 1].sum())} of 10 rerun networks")
    least_squares("the return", returns, {"rerun": rerun, "best.pt is the last retrain": last})


if __name__ == "__main__":
    main()
