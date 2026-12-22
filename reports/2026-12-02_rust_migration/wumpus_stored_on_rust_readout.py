# ABSOLUTE PATH: reports/2026-12-02_rust_migration/wumpus_stored_on_rust_readout.py
# ==============================================================================
# C-v.6 READOUT (POST HOC): THE STORED HELD-OUT WUMPUS NETWORKS PLAYED BY THE MIGRATED CODE ON THE RERUN'S GAMES
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question and Design:
#    - The rerun's recipe (C-v) returns 37 more per game on analysis set 1 than the stored one (C-o). Both its games and
#      its networks differ from C-o's, so C-v.5 cannot say which carries the difference. The stage
#      n1_wumpus_stored_on_rust lets the ten STORED networks (training seeds 5-14 of the Python code) play the rerun's
#      games: best.pt and the last checkpoint, returns and probes on set 1, returns on sets 2-5. It is the Wumpus
#      counterpart of C-u.4 and C-u.5.
#    - On set 1 the observed difference splits exactly into
#        N, the networks:  rerun's networks - stored networks, both on the rerun's games;
#        G, the games:     stored networks on the rerun's games - on the stored games (with them the simulator and the
#                          search streams of the migrated code: everything on the analysis side).
#      N + G = rerun - stored is checked to 1e-9.
#
# 2. The Last Checkpoint:
#    - Where best.pt holds the last collection, the last checkpoint's networks are best.pt's. --checkpoints verifies
#      that tensor by tensor (torch.equal) and prints the training seeds where the two differ; the stage plays the last
#      checkpoint of those only, and the read takes best.pt's rows for the others. C-v showed on eight seeds x five
#      sets that a replay of the same networks gives the same rows bit for bit.
#
# 3. Statistics:
#    - N: Welch's 95% interval over the ten per-seed means of each group (rerun_against_stored.py, as in C-u.3 to
#      C-u.5). Both groups play the same games, so the draw of the games cancels, and under "the two trainings give
#      networks of the same quality" the twenty networks are exchangeable. THE REGISTERED RULE READS THIS INTERVAL
#      (the return at best.pt over the five sets).
#    - Beside it, shared_difference(): the rows (networks) are independent between the groups, the columns (games) are
#      the same, and a game may suit one group more than the other (group x game). With row means a_i, per-column
#      differences d_j of the group means and the two-way residual mean squares r of each group (R rows, C columns):
#        variance = var(a_new)/R + var(a_old)/R + var(d)/C - (r_new + r_old)/(R C),
#      Satterthwaite degrees of freedom. The last term removes the residual part that both of the others contain.
#    - G: the same function on the transposed tables (the games are independent between the groups, the ten networks are
#      the same). In 600 simulated designs of ten networks its 95% interval covered 93% of the time in either use.
#    - Levels (the stored networks' return and gaps on the rerun's 2,560 games): C-v's crossed interval.
#
# 4. No Partial Read, and the Checks of the Data (as wumpus_rerun_readout.py, section 3):
#    - A missing file: listed on stderr, exit 2, nothing else printed. Everything is computed and checked before the
#      first line is printed; an exception before that names its type and place, and its message only when that
#      holds no decimal number (exit 3).
#    - Every play is on the rerun's games: every reference's and the random agent's rows equal the rerun's, game for
#      game, on every set. Every report names its set and checkpoint, and best.pt's collection is the stored run's.
#
# 5. Use (CPU, from the repository root):
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-02_rust_migration/wumpus_stored_on_rust_readout.py --checkpoints
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-02_rust_migration/wumpus_stored_on_rust_readout.py \
#          > reports/2026-12-02_rust_migration/wumpus_stored_on_rust_readout.log
#    The second form reads once and writes every value to <root>/readout.json. --root names another tree (the rehearsal
#    on synthetic files).
# ==============================================================================

import argparse
import contextlib
import io
import json
import math
import re
import sys
import traceback
from pathlib import Path

import numpy as np
from scipy import stats
import torch

from ipomdp.experiments import game_metric_rows
from ipomdp.training import load_checkpoint
import wumpus_rerun_readout as cv                    # C-v's registered readout: its designs, paths and statistics

ROOT = Path("runs") / "wumpus" / "stored_on_rust"
DIFFERS = "last_checkpoint_differs.json"
OUTCOMES = {"return": ("return/learned_planner", 1.0), "won rate, points": ("win_rate/learned_planner", 100.0),
            "died rate, points": ("death_rate/learned_planner", 100.0)}


def analysis(root: Path, seed: int, analysis_seed: int, latest: bool = False) -> Path:
    return root / f"seed{seed}" / cv.output_name(analysis_seed, latest)


def checkpoints(root: Path) -> None:
    """Section 2: prints the training seeds whose last checkpoint is not best.pt, and stores them for the read."""
    different = []
    for seed in cv.SEEDS:
        home = root / f"seed{seed}" / "checkpoints"
        best, last = load_checkpoint(home / "best.pt"), load_checkpoint(home / "final_retrain.pt")
        if best["collection"] != last["collection"]:
            different.append(seed)
            continue
        for name in best["networks"].keys() | last["networks"].keys():
            one, other = best["networks"][name], last["networks"][name]
            if one.keys() != other.keys() or not all(torch.equal(one[key], other[key]) for key in one):
                raise RuntimeError(f"seed {seed}: best.pt and the last checkpoint are of the same collection, but their "
                                   f"network {name} differs (section 2).")
    (root / DIFFERS).write_text(json.dumps(different))
    print(" ".join(map(str, different)))


def shared_difference(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    """Section 3: mean(new) - mean(old) for (rows, columns) tables with independent rows and the same columns."""
    if new.shape[1] != old.shape[1]:
        raise ValueError(f"the two tables do not share their columns: {new.shape} and {old.shape}.")
    columns = new.shape[1]
    between = new.mean(axis=0) - old.mean(axis=0)
    terms = [(between.var(ddof=1) / columns, columns - 1)]
    for table in (new, old):
        rows = table.shape[0]
        residual = table - table.mean(axis=1, keepdims=True) - table.mean(axis=0, keepdims=True) + table.mean()
        dof = (rows - 1) * (columns - 1)
        terms += [(table.mean(axis=1).var(ddof=1) / rows, rows - 1), (-(residual ** 2).sum() / dof / (rows * columns), dof)]
    variance = sum(value for value, _ in terms)
    if variance <= 0.0:
        raise ValueError("the variance of the difference is estimated at or below zero: no interval (section 3).")
    df = variance ** 2 / sum(value ** 2 / dof for value, dof in terms)
    mean, half = float(new.mean() - old.mean()), float(stats.t.ppf(0.975, df)) * math.sqrt(variance)
    return {"mean": mean, "lo": mean - half, "hi": mean + half, "df": float(df),
            "p": float(2 * stats.t.sf(abs(mean) / math.sqrt(variance), df))}


def required_files(root: Path, different: list[int]) -> list[Path]:
    files = cv.design_files(cv.STORED, cv.SEEDS)
    for s in cv.SETS:
        files.append(cv.exact_planner_file(s))
        for k in cv.SEEDS:
            homes = [analysis(root, k, s), cv.recipe_dir(k, s), cv.recipe_dir(k, s, latest=True)]
            homes += [analysis(root, k, s, latest=True)] if k in different else []
            files += [home / name for home in homes for name in ("games.npz", "report.json")]
    return files


def load(root: Path, different: list[int]) -> tuple[dict, dict, dict]:
    """The per-game tables and the set-1 reports, after every check of section 4."""
    tables: dict[tuple, dict[int, dict[str, np.ndarray]]] = {}
    reports: dict[str, list[dict]] = {}
    references: dict[int, dict[str, np.ndarray]] = {}
    for s in cv.SETS:
        exact = cv.npz(cv.exact_planner_file(s))
        rerun_first = cv.npz(cv.recipe_dir(cv.SEEDS[0], s) / "games.npz")
        for latest in (False, True):
            homes = {"rerun": [cv.recipe_dir(k, s, latest) for k in cv.SEEDS],
                     "stored": [analysis(root, k, s, latest and k in different) for k in cv.SEEDS]}
            for group, paths in homes.items():
                games = [cv.npz(path / "games.npz") for path in paths]
                read = [json.loads((path / "report.json").read_text()) for path in paths]
                for k, rows, rep in zip(cv.SEEDS, games, read):
                    expected = "final_retrain.pt" if latest and (group == "rerun" or k in different) else "best.pt"
                    if rep["settings"]["seed"] != s or rep["checkpoint"] != expected:
                        raise ValueError(f"{group} seed {k}, set {s}: a report of seed {rep['settings']['seed']} at "
                                         f"{rep['checkpoint']}, expected {expected} (section 4).")
                    unequal = [key for key in rows if not key.startswith("learned_planner")
                               and not np.array_equal(rows[key], rerun_first[key])]
                    if unequal or rows.keys() != rerun_first.keys():
                        raise ValueError(f"{group} seed {k}, set {s}: not the rerun's games, {unequal} differ (section 4).")
                    if group == "stored" and not latest:
                        source = json.loads((cv.STORED.recipe_dir(k) / "report.json").read_text())
                        if rep["checkpoint_collection"] != source["checkpoint_collection"]:
                            raise ValueError(f"seed {k}, set {s}: collection {rep['checkpoint_collection']} was played, the "
                                             f"stored run's best.pt is {source['checkpoint_collection']} (section 4).")
                tables.setdefault((group, latest), {})[s] = game_metric_rows(games, exact)      # pairs the exact planner, or raises
                if s == cv.SETS[0] and not latest:
                    reports[group] = read
        references[s] = {"heuristic": rerun_first["reference_risk0.4.return"], "exact": exact["exact_planner.return"]}
    return tables, reports, references


def networks(tables: dict, latest: bool, welch, values: dict) -> None:
    """N of section 1, per outcome over the five sets, then per set."""
    where = "last" if latest else "best"
    for name, (key, scale) in OUTCOMES.items():
        new, old = ([scale * tables[group, latest][s][key] for s in cv.SETS] for group in ("rerun", "stored"))
        pooled_new, pooled_old = np.concatenate(new, axis=1), np.concatenate(old, axis=1)
        difference, low, high, p = welch(list(pooled_new.mean(axis=1)), list(pooled_old.mean(axis=1)))
        beside = shared_difference(pooled_new, pooled_old)
        values[f"networks.{where}.{name}"] = {"rerun": float(pooled_new.mean()), "stored": float(pooled_old.mean()),
                                              "difference": difference, "lo": low, "hi": high, "p": p, "beside": beside}
        print(f"  {name}: rerun {pooled_new.mean():.2f}, stored {pooled_old.mean():.2f}, difference {difference:+.2f} "
              f"[{low:+.2f}, {high:+.2f}] p = {p:.3f} (Welch over the networks); beside it, with a group x game part "
              f"[{beside['lo']:+.2f}, {beside['hi']:+.2f}] (df {beside['df']:.0f})")
        if name == "return":
            print("      per network, rerun " + ", ".join(f"{v:.1f}" for v in pooled_new.mean(axis=1)))
            print("      per network, stored " + ", ".join(f"{v:.1f}" for v in pooled_old.mean(axis=1)))
            per_set = [welch(list(a.mean(axis=1)), list(b.mean(axis=1))) for a, b in zip(new, old)]
            values[f"networks.{where}.return.per_set"] = per_set
            print("      per set " + "; ".join(f"set {i + 1} {d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                                               for i, (d, lo, hi, _) in enumerate(per_set)))


def games_part(tables: dict, references: dict, values: dict) -> None:
    """G of section 1 on set 1 at best.pt, and the exact split of rerun - stored."""
    first = cv.SETS[0]
    old_games = [cv.npz(cv.STORED.recipe_dir(k) / "games.npz") for k in cv.SEEDS]
    old = game_metric_rows(old_games, cv.npz(cv.STORED.exact_planner))
    new, rerun = tables["stored", False][first], tables["rerun", False][first]
    rows = {**OUTCOMES, "minus the heuristic": ("gap/learned_planner - reference_risk0.4", 1.0),
            "minus the exact-belief planner": ("gap/learned_planner - exact_planner", 1.0)}
    for name, (key, scale) in rows.items():
        part = shared_difference(scale * new[key].T, scale * old[key].T)
        network_part = scale * float(rerun[key].mean() - new[key].mean())
        total = scale * float(rerun[key].mean() - old[key].mean())
        if abs(network_part + part["mean"] - total) > 1e-9:
            raise ArithmeticError(f"N + G is not rerun - stored for {name} (section 1).")
        values[f"games.{name}"] = {**part, "networks": network_part, "total": total}
        print(f"  {name}: rerun - stored {total:+.2f} = networks {network_part:+.2f} + games {part['mean']:+.2f} "
              f"[{part['lo']:+.2f}, {part['hi']:+.2f}] (df {part['df']:.0f}, p = {part['p']:.3f})")


def read(root: Path, different: list[int]) -> dict:
    tables, reports, references = load(root, different)
    welch, crossed = cv._welch(), cv._crossed()
    values: dict = {"last_checkpoint_differs": different}
    print("C-v.6 (POST HOC): the ten stored held-out Wumpus networks played by the migrated code on the rerun's games")
    print(f"training seeds {cv.SEEDS[0]}-{cv.SEEDS[-1]}, sets {', '.join(map(str, cv.SETS))}, 512 games each; every reference's "
          "and the random agent's rows equal the rerun's game for game")
    print("\nN, THE NETWORKS: rerun's minus stored ones on the same 2,560 games, best.pt, 95%")
    networks(tables, False, welch, values)
    print("\nG, THE GAMES: the stored networks on the rerun's set 1 minus on the stored set 1, best.pt, 95% (games and networks "
          "both random)")
    games_part(tables, references, values)
    print(f"\nN at the last checkpoint (free of the selection of best.pt); it is best.pt except on the stored seeds "
          f"{', '.join(map(str, different)) or 'none'}")
    networks(tables, True, welch, values)
    print("\nthe stored networks' levels on the rerun's five sets, best.pt, crossed over networks x games, 95%")
    for name, key in (("return", "return/learned_planner"), ("minus the heuristic", "gap/learned_planner - reference_risk0.4"),
                      ("minus the exact-belief planner", "gap/learned_planner - exact_planner")):
        row = crossed(np.concatenate([tables["stored", False][s][key] for s in cv.SETS], axis=1))
        values[f"level.{name}"] = {"mean": row["mean"], "lo": row["mean"] - row["half"], "hi": row["mean"] + row["half"], "df": row["df"]}
        print(f"  {name}: {row['mean']:+.2f} [{row['mean'] - row['half']:+.2f}, {row['mean'] + row['half']:+.2f}] (df {row['df']:.1f})")
    print("\nthe MLP probes on set 1, best.pt: rerun's networks minus stored ones, both analysed by the migrated code on the same "
          "games, Welch 95%")
    probes = {group: cv.probe_values(reports[group]) for group in ("rerun", "stored")}
    for group in probes:
        probes[group]["agent states"] = [float(rep["probes"]["mlp_agent"]["rows"]) for rep in reports[group]]
    for name in probes["rerun"]:
        new, old = probes["rerun"][name], probes["stored"][name]
        difference, low, high, p = welch(new, old)
        values[f"probe.{name}"] = {"rerun": float(np.mean(new)), "stored": float(np.mean(old)), "difference": difference,
                                   "lo": low, "hi": high, "p": p}
        print(f"  {name}: rerun {np.mean(new):.4g}, stored {np.mean(old):.4g}, difference {difference:+.4g} [{low:+.4g}, "
              f"{high:+.4g}] p = {p:.3f}")
    decision = values["networks.best.return"]
    contains = decision["lo"] <= 0.0 <= decision["hi"]
    values["rule.contains_zero"] = contains
    print("\nTHE REGISTERED RULE (the return at best.pt over the five sets, Welch): the interval "
          + ("CONTAINS zero. The paper's primary numbers become C-v's, with C-o's as the record of the Python code. A difference "
             f"of the networks between {decision['lo']:+.1f} and {decision['hi']:+.1f} per game stays possible." if contains else
             "EXCLUDES zero. The networks differ: the paper keeps C-o's numbers until the cause is found."))
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT, help="the tree of the stage's runs (section 5)")
    parser.add_argument("--checkpoints", action="store_true", help="which last checkpoints differ from best.pt (section 2)")
    args = parser.parse_args()
    if args.checkpoints:
        checkpoints(args.root)
        return
    if not (args.root / DIFFERS).exists():
        print(f"C-v.6 is not read: {args.root / DIFFERS} is missing (section 2)", file=sys.stderr)
        sys.exit(2)
    different = json.loads((args.root / DIFFERS).read_text())
    missing = [path for path in required_files(args.root, different) if not path.exists()]
    if missing:
        print(f"C-v.6 is not read: {len(missing)} files are missing (section 4), the first being {missing[0]}", file=sys.stderr)
        sys.exit(2)
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            text = json.dumps(read(args.root, different), indent=2)
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        message = str(error)
        shown = "[withheld: it holds a decimal number]" if re.search(r"\d\.\d", message) else message
        print(f"C-v.6 is not read: the readout raised {type(error).__name__} in {frame.name} "
              f"({Path(frame.filename).name}:{frame.lineno}) before printing any value: {shown}", file=sys.stderr)
        sys.exit(3)
    sys.stdout.write(buffer.getvalue())
    sys.stdout.flush()
    (args.root / "readout.json").write_text(text)


if __name__ == "__main__":
    main()
