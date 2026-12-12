# ABSOLUTE PATH: reports/2026-12-10_review_checks/tiger_regret_sum_latest.py
# ==============================================================================
# C-z.2: A2'S REGRET SUM AT THE LAST CHECKPOINT OF THE CANONICAL TIGER RUNS, AND LAST MINUS BEST (CPU, STORED RUNS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why (proposed by the internal review on 2026-12-11, after C-w's A2 and A3 were read):
#    - A3 compared best.pt with the last checkpoint by the paired return gap on one episode set; every last-minus-best
#      interval contained 0, but that estimator carries the episode-set noise (PROTOCOL "C-w result, A3").
#    - A2's regret sum removes the episode-set effect (set sd 0.000 to 0.034 against 0.42 to 0.77 for the paired gap;
#      "C-w result, A2"). At the last checkpoint it gives the sharpest statement of how far the learned planner is
#      from the optimal agent, free of best.pt's selection; last minus best by the regret sum says whether that
#      selection matters.
#
# 2. Method: A2's play, unchanged, on A3's scratch runs.
#    - runs/tiger/rerun/latest/<sweep>/seed<k> (tiger_latest_checkpoint.py convert): .hydra links the run's own, and
#      checkpoints/best.pt is the selection file of the run's latest.pt (collection 40, the end of training), so
#      load_trained_run reads the last checkpoint's acting networks.
#    - tiger_regret_sum.py is loaded as a module and its play is called with its two path tables, SWEEPS and OUT,
#      pointed at those runs and at this script's output folder (play reads both when it is called). Everything else
#      is A2's: the certified solution and its backup check, the probes refitted on the last checkpoint's filter as A2
#      fits them, the four agents on stream 5 of the five episode sets, the identity check, one file per run and set.
#
# 3. Quantities (`readout`, once, after all 100 files exist beside A2's 100; it refuses otherwise), per sweep:
#    - at the last checkpoint: per agent (decoded MLP, decoded linear, learned planner, each minus the optimal agent)
#      and estimator (the regret sum, cited; the paired return gap beside it), Student-t 95% over the seeds within each
#      set and C-q.9's crossed analysis over runs and sets (A2's functions);
#    - last minus best, paired per run and set against A2's files (the same streams), the same two ways, with each
#      seed's mean over the sets;
#    - the identity check's largest |z|, the pooled per-episode sds and the share of episodes off argmax.
#    - Per agent, the one-sided 95% upper confidence bound on its loss to the optimal agent (minus the regret-sum gap),
#      per episode: Student-t over the per-seed means over the sets (df 9), and beside it the crossed analysis's (its
#      Satterthwaite df), at the last checkpoint and, beside it, at best.pt from A2's files. C-z registers no
#      equivalence margin (one chosen now would be chosen after A2 and A3 were read), so C-z.2 supports no claim that
#      the planner matches the optimal agent; it supports "the planner loses at most X per episode (95% upper
#      confidence bound)". The regret sum is a loss by construction: its main term is minus a discounted sum of
#      one-step regrets, none negative, and its correction term was within 0.006 of 0 in every row of A2. (Added
#      before any run, on a comment of the internal review.)
#    - Last minus best is exactly 0 by construction in the runs whose best.pt is collection 40 too (four JEPA runs,
#      three decoder runs): its intervals rest on the other six and seven runs, and the readout says so.
#    - Checks (the readout raises): every last-checkpoint row is at collection 40; in every run whose best.pt is
#      collection 40 too (C-u.1 JEPA seeds 3, 4, 6 and 9, decoder seeds 3, 4 and 9, as A3 found), every value of every
#      agent on every set equals A2's exactly (the same networks, probes and streams).
#    - No pass rule. The learned planner's crossed interval at the last checkpoint is its distance from the optimal
#      agent at the regret sum's resolution; last minus best says whether best.pt's selection changes it.
#
# 4. Use (from the repository root; one thread, the GPU hidden; the C-z runner runs the plays):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 .venv/bin/python \
#          reports/2026-12-10_review_checks/tiger_regret_sum_latest.py play --sweep rust_tiger_jepa --seeds 0,1,2
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-10_review_checks/tiger_regret_sum_latest.py readout \
#          > reports/2026-12-10_review_checks/tiger_regret_sum_latest.log
#    Output: runs/interpretability/review_checks/regret_sum_latest/<sweep>/seed<k>_set<E>.json, written atomically by
#    A2's play; a file that exists is skipped. `--episodes` with `--out` gives a rehearsal at a small size.
# ==============================================================================

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent


def _module(name: str):
    """A sibling check script as a module (each runs its main() only as __main__, so importing it does nothing else)."""
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A2 = _module("tiger_regret_sum")
LATEST = {"rust_tiger_jepa": Path("runs/tiger/rerun/latest/rust_tiger_jepa"),
          "rust_tiger_decoder": Path("runs/tiger/rerun/latest/rust_tiger_decoder")}
BEST_OUT = A2.OUT                                           # A2's files: the same runs at best.pt
OUT = Path("runs/interpretability/review_checks/regret_sum_latest")
LAST_COLLECTION = 40
SEEDS, SETS, AGENTS = A2.SEEDS, list(A2.EVALUATION_SEEDS), A2.AGENTS
ESTIMATORS = (("regret_sum_gap", "regret sum (cited)"), ("paired_gap", "paired return gap"))


def play(sweep: str, seeds: list[int], sets: list[int], episodes: int, out: Path | None) -> None:
    missing = [seed for seed in seeds if not (LATEST[sweep] / f"seed{seed}" / "checkpoints" / "best.pt").exists()]
    if missing:
        raise SystemExit(f"{LATEST[sweep]} lacks the last-checkpoint runs of seeds {missing} (tiger_latest_checkpoint.py convert)")
    A2.SWEEPS = dict(LATEST)                                # section 2: A2's play reads both tables when it is called
    A2.OUT = OUT
    A2.play(sweep, seeds, sets, episodes, out)


def _estimator_lines(label: str, table: np.ndarray, digits: int = 3) -> None:
    """A2's printing: Student-t per set over the seeds, then the crossed analysis over runs and sets."""
    print(f"    {label}")
    for column, e in enumerate(SETS):
        print(f"      episode set {e:<9} {A2._interval(table[:, column].tolist(), digits)}")
    c = A2._crossed(table)
    interval = (f"[{c['mean'] - c['half']:.{digits}f}, {c['mean'] + c['half']:.{digits}f}] (Satterthwaite df {c['df']:.1f})"
                if not math.isnan(c["half"]) else "[variance of the grand mean estimated at or below 0]")
    print(f"      crossed: {c['mean']:.{digits}f} {interval}; sd run {c['sd_run']:.3f}, episode set {c['sd_set']:.3f}, "
          f"residual {c['sd_res']:.3f}")


def _loss_bound(table: np.ndarray) -> str:
    """Section 3: one-sided 95% upper confidence bounds on the loss, minus a runs x sets table of gaps."""
    per_seed = table.mean(axis=1)
    n = len(per_seed)
    bound = -(per_seed.mean() - stats.t.ppf(0.95, n - 1) * per_seed.std(ddof=1) / math.sqrt(n))
    c = A2._crossed(table)
    if math.isnan(c["half"]):
        crossed = "crossed: variance of the grand mean estimated at or below 0"
    else:
        se = c["half"] / stats.t.ppf(0.975, c["df"])           # A2's half-width is t(0.975, df) times the standard error
        crossed = f"crossed {-(c['mean'] - stats.t.ppf(0.95, c['df']) * se):.3f} (Satterthwaite df {c['df']:.1f})"
    return f"{bound:.3f} (Student-t over the per-seed means over the sets, df {n - 1}); {crossed}"


def readout() -> None:
    files = {(sweep, seed, e): (OUT / sweep / f"seed{seed}_set{e}.json", BEST_OUT / sweep / f"seed{seed}_set{e}.json")
             for sweep in LATEST for seed in SEEDS for e in SETS}
    missing = [key for key, pair in files.items() if not all(path.exists() for path in pair)]
    if missing:
        raise SystemExit(f"not read: {len(missing)} of {len(files)} (sweep, seed, set) lack a last or a best file, the "
                         f"first {missing[0]}")
    for sweep in LATEST:
        latest = {(seed, e): json.loads(files[(sweep, seed, e)][0].read_text()) for seed in SEEDS for e in SETS}
        best = {(seed, e): json.loads(files[(sweep, seed, e)][1].read_text()) for seed in SEEDS for e in SETS}
        if any(row["episodes"] != A2.SETTINGS.episodes for row in [*latest.values(), *best.values()]):
            raise SystemExit(f"not read: a {sweep} file is not of the registered size")
        wrong = sorted({seed for (seed, e), row in latest.items() if row["checkpoint_collection"] != LAST_COLLECTION})
        if wrong:
            raise SystemExit(f"not read: {sweep} seeds {wrong} are not at collection {LAST_COLLECTION} (section 3)")
        same = sorted({seed for (seed, e), row in best.items() if row["checkpoint_collection"] == LAST_COLLECTION})
        for seed in same:
            for e in SETS:
                if latest[(seed, e)]["agents"] != best[(seed, e)]["agents"]:
                    raise SystemExit(f"{sweep} seed {seed} set {e}: best.pt is collection {LAST_COLLECTION} too, yet the "
                                     "rows differ (section 3)")
        print(f"\n=== C-z.2, {LATEST[sweep]}: A2's estimators at the last checkpoint (collection {LAST_COLLECTION}) and last "
              f"minus best ({len(SEEDS)} runs x {len(SETS)} episode sets {SETS}, {A2.SETTINGS.episodes} episodes each; "
              f"commits {sorted({row['commit'][:7] for row in latest.values()})})")
        print(f"  checks passed: every last row at collection {LAST_COLLECTION}; seeds {same}, whose best.pt is collection "
              f"{LAST_COLLECTION} too, equal A2's rows exactly on every set")
        print(f"  best.pt collections: {[best[(seed, SETS[0])]['checkpoint_collection'] for seed in SEEDS]}; last minus "
              f"best is exactly 0 by construction in seeds {same}, so its intervals rest on the other "
              f"{len(SEEDS) - len(same)} runs")
        worst = {a: round(max(abs(row["agents"][a]["identity_z"]) for row in latest.values()), 2) for a in AGENTS}
        print(f"  identity check (A2 section 2), largest |z| per agent at the last checkpoint: {worst}")
        for agent in AGENTS[1:]:
            print(f"\n  {agent} - optimal, at the last checkpoint")
            for key, label in ESTIMATORS:
                _estimator_lines(label, np.array([[latest[(s, e)]["agents"][agent][key] for e in SETS] for s in SEEDS]))
            print("    one-sided 95% upper confidence bound on the loss to the optimal agent (minus the regret-sum gap), "
                  "per episode; no equivalence claim (section 3)")
            for name, rows in (("last checkpoint", latest), ("best.pt, A2's files", best)):
                gaps = np.array([[rows[(s, e)]["agents"][agent]["regret_sum_gap"] for e in SETS] for s in SEEDS])
                print(f"      {name}: {_loss_bound(gaps)}")
            print(f"  {agent}: last minus best, paired per run and set")
            for key, label in ESTIMATORS:
                table = np.array([[latest[(s, e)]["agents"][agent][key] - best[(s, e)]["agents"][agent][key] for e in SETS]
                                  for s in SEEDS])
                _estimator_lines(label, table)
                print(f"      per seed, mean over the sets: {np.round(table.mean(axis=1), 3).tolist()}")
            for key in ("paired_gap_sd", "regret_sum_gap_sd"):
                pooled = math.sqrt(np.mean([latest[k]["agents"][agent][key] ** 2 for k in latest]))
                print(f"    per-episode sd at the last checkpoint, pooled over runs and sets, {key[:-3]}: {pooled:.3f}")
            print(f"    share of episodes with a step off argmax Q at the last checkpoint: "
                  f"{np.mean([latest[k]['agents'][agent]['steps_off_argmax'] for k in latest]):.4f}")
        cost = [row["seconds"]["set"] for row in latest.values()]
        fits = [latest[(seed, e)]["seconds"]["probe_fit"] for seed in SEEDS for e in SETS[:1]]
        print(f"\n  cost: {np.mean(cost) / 60:.1f} min per run and set on one CPU thread, plus {np.mean(fits) / 60:.1f} min "
              "for the probe fit once per run")


def main() -> None:
    parser = argparse.ArgumentParser(description="C-z.2: A2's regret sum at the last checkpoint (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--sweep", required=True, choices=sorted(LATEST))
    p.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    p.add_argument("--sets", type=lambda text: [int(k) for k in text.split(",")], default=SETS)
    p.add_argument("--episodes", type=int, default=A2.SETTINGS.episodes)
    p.add_argument("--out", type=Path, default=None)
    sub.add_parser("readout")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): this analysis runs on the CPU (section 4).")
    if args.command == "play":
        play(args.sweep, args.seeds, args.sets, args.episodes, args.out)
    else:
        readout()


if __name__ == "__main__":
    main()
