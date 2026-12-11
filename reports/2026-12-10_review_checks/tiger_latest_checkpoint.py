# ABSOLUTE PATH: reports/2026-12-10_review_checks/tiger_latest_checkpoint.py
# ==============================================================================
# A3: EVERY CANONICAL TIGER RUN AT ITS LAST CHECKPOINT, BESIDE best.pt (GPU ANALYSIS THROUGH THE QUEUE)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - best.pt holds the networks of the training evaluation with the highest return (128 games every five
#      collections; main.py, section 5). On the canonical Tiger the selected evaluation returns are 20.9 to 25.2
#      against V*(b0) = 19.37, so the selection is largely the maximum of eight noisy means, and the worst run of
#      C-u.1 (JEPA seed 7, gap -1.79 to the optimal agent) is the earliest selection (collection 15). The internal
#      review's item M3 (ICANN 2027 review, 2026-12-09) asks whether the Tiger numbers survive a selection rule that
#      takes no maximum, and its question Q2 whether seed 7's loss is a selection effect; this check
#      (A3) was ordered on 2026-12-09.
#    - The last checkpoint takes no maximum. Every canonical Tiger run ends at collection 40 (2,560 episodes in batches
#      of 64); main.py writes latest.pt after that collection's evaluation, and nothing trains after it.
#
# 2. Method:
#    - The 40 runs: the reruns of C-u.1 (runs/sweeps/rust_tiger_jepa and rust_tiger_decoder, the migrated code) and
#      the stored runs of the Python code (runs/sweeps/polyak and decoder), ten training seeds each.
#    - `convert <run> <scratch>` writes <scratch>/checkpoints/best.pt, a selected-networks file (collection,
#      eval_return, networks; experiments/runs.py, load_trained_run) holding latest.pt's networks, and links
#      <scratch>/.hydra to the run's. analyze_run always reads best.pt and takes no checkpoint argument (it is frozen
#      during the reruns), and final_retrain_checkpoint.py refuses these runs (they have no whole-buffer retrain), so
#      the scratch run directory carries the last checkpoint under best.pt's name, as stage k1a carried the stored
#      runs (runs/tiger/rerun/stored_on_rust). Nothing is written into a run directory, and convert never overwrites.
#      eval_return is main.log's evaluation of collection 40 (a label only: the analysis plays its own episodes);
#      <scratch>/latest_source.json records the source file and its SHA-256.
#    - `analyze.py <scratch>` (stage runs/week/stages.d/l3_tiger_latest.sh, one GPU process through the queue): the
#      analysis that made the best.pt reports, with the same settings (analysis seed 12345, 512 episodes, 3,000 probe
#      steps), the same device (the GPU) and the same code state, so the exact optimal agent plays the same episodes
#      and every return difference is paired within a run.
#    - best.pt's side: C-u.1's reports for the reruns (runs/sweeps/<sweep>/seed<k>/analysis) and C-u.4's for the
#      stored runs (runs/tiger/rerun/stored_on_rust/<sweep>/seed<k>/analysis), both made by the migrated code's
#      analysis on the GPU.
#
# 3. Exact checks (`readout` raises on any): both reports of a run have the registered settings; the optimal agent's
#    return is equal in both (the same episodes); the last checkpoint is collection 40; where best.pt is collection 40
#    as well (nine runs), the learned planner's return is equal in both (the same networks on the same episodes).
#
# 4. Quantities (`readout`, once, after all 40 analyses; registered in PROTOCOL C-w before the run), per sweep, the
#    mean with a Student-t 95% interval over the ten training seeds and the per-seed values, at best.pt, at the last
#    checkpoint, and their paired difference (last minus best):
#    - the learned planner's gap to the optimal agent (the Tiger headline row of the paper);
#    - the decoded-belief agents' gaps to the optimal agent (linear and MLP probe);
#    - the probes' mean L1 and mean KL (linear and MLP, random and agent histories);
#    - C-u.1's JEPA seed 7 printed alone (Q2).
#    No pass rule.
#
# 5. Use (from the repository root):
#      .venv/bin/python reports/2026-12-10_review_checks/tiger_latest_checkpoint.py convert <run> <scratch>   # CPU
#      .venv/bin/python analyze.py <scratch>                                                     # GPU, queue only
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-10_review_checks/tiger_latest_checkpoint.py readout \
#          > reports/2026-12-10_review_checks/tiger_latest_checkpoint.log
#    Stage l3_tiger_latest does the first two for every run, into runs/tiger/rerun/latest/<sweep>/seed<k>; the readout
#    refuses to read while any of the 40 analyses is missing, and writes runs/tiger/rerun/latest/readout.json.
# ==============================================================================

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy import stats

from ipomdp.experiments import AnalysisSettings
from ipomdp.training import load_checkpoint, save_checkpoint

SOURCE = {"rust_tiger_jepa": Path("runs/sweeps/rust_tiger_jepa"), "rust_tiger_decoder": Path("runs/sweeps/rust_tiger_decoder"),
          "polyak": Path("runs/sweeps/polyak"), "decoder": Path("runs/sweeps/decoder")}
BEST = {"rust_tiger_jepa": Path("runs/sweeps/rust_tiger_jepa"), "rust_tiger_decoder": Path("runs/sweeps/rust_tiger_decoder"),
        "polyak": Path("runs/tiger/rerun/stored_on_rust/polyak"),
        "decoder": Path("runs/tiger/rerun/stored_on_rust/decoder")}         # section 2: best.pt, migrated analysis
LABEL = {"rust_tiger_jepa": "C-u.1 JEPA (migrated code)", "rust_tiger_decoder": "C-u.1 decoder (migrated code)",
         "polyak": "stored JEPA runs (Python code; C-u.4 analysis)", "decoder": "stored decoder runs (Python code; C-u.4 analysis)"}
SCRATCH = Path("runs/tiger/rerun/latest")
OUTPUT = SCRATCH / "readout.json"
SEEDS = tuple(range(10))
LAST = 40                                          # section 1: 2,560 episodes / 64 per collection
SETTINGS = AnalysisSettings()                      # 512 episodes, tolerance 0.01, 3,000 probe steps, seed 12345
PROBES = ("linear/random", "linear/agent", "mlp/random", "mlp/agent")
GAPS = {"learned planner": "learned_planner", "decoded-belief agent, MLP probe": "decoded_mlp",
        "decoded-belief agent, linear probe": "decoded_linear"}
QUESTION_SWEEP, QUESTION_SEED = "rust_tiger_jepa", 7  # section 4: Q2


def convert(run: Path, scratch: Path) -> None:
    """Section 2: <scratch>/checkpoints/best.pt from <run>/checkpoints/latest.pt, and <scratch>/.hydra -> <run>/.hydra."""
    target = scratch / "checkpoints" / "best.pt"
    if target.exists():
        raise FileExistsError(f"{target} exists: convert never overwrites (section 2).")
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    if cfg.env.name != "tiger":
        raise ValueError(f"{run} is a {cfg.env.name} run; A3 covers the canonical Tiger only.")
    total = cfg.training.total_episodes // cfg.training.env_batch_size
    if total != LAST:
        raise ValueError(f"{run} has {total} collections, not the canonical {LAST}.")
    source = run / "checkpoints" / "latest.pt"
    latest = load_checkpoint(source)
    if latest["collection"] != total:
        raise ValueError(f"{source} is at collection {latest['collection']}, not the last ({total}).")
    labels = re.findall(rf"collection {total}: greedy eval discounted return (-?[0-9.]+)", (run / "main.log").read_text())
    if len(labels) != 1:
        raise ValueError(f"{run}: expected one evaluation line of collection {total} in main.log, found {len(labels)}.")
    hydra, wanted = scratch / ".hydra", (run / ".hydra").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if hydra.is_symlink() or hydra.exists():
        if hydra.resolve() != wanted:
            raise ValueError(f"{hydra} points to {hydra.resolve()}, not {wanted}.")
    else:
        hydra.symlink_to(wanted)
    (scratch / "latest_source.json").write_text(json.dumps(
        {"source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "collection": total}, indent=2))
    save_checkpoint(target, {"collection": total, "eval_return": float(labels[0]), "networks": latest["networks"]})
    print(f"{target}: the networks of {source} (collection {total})", flush=True)   # written last: it marks the end


def _interval(values: list[float]) -> dict:
    x = np.asarray(values, dtype=np.float64)
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return {"mean": float(x.mean()), "lo": float(x.mean()) - half, "hi": float(x.mean()) + half,
            "per_seed": [float(v) for v in x]}


def _line(label: str, row: dict, digits: int) -> str:
    return (f"    {label:<44} {row['mean']:+.{digits}f} [{row['lo']:+.{digits}f}, {row['hi']:+.{digits}f}]  per seed "
            + ", ".join(f"{v:+.{digits}f}" for v in row["per_seed"]))


def _quantities(report: dict) -> dict[str, float]:
    """Section 4: the per-run values of one report."""
    returns = report["returns"]
    values = {f"gap/{key}": returns[key]["mean"] - returns["optimal"]["mean"] for key in GAPS.values()}
    for probe in PROBES:
        for key in ("mean_l1", "mean_kl"):
            values[f"probe/{probe}/{key}"] = report["probes"][probe][key]
    return values


def _checked_pair(sweep: str, seed: int) -> tuple[dict, dict]:
    """Section 3: best.pt's and the last checkpoint's reports of one run, after the exact checks."""
    best = json.loads((BEST[sweep] / f"seed{seed}" / "analysis" / "report.json").read_text())
    last = json.loads((SCRATCH / sweep / f"seed{seed}" / "analysis" / "report.json").read_text())
    where = f"{sweep} seed {seed}"
    for name, report in (("best.pt", best), ("last", last)):
        if report["settings"] != asdict(SETTINGS):
            raise SystemExit(f"{where}: the {name} report has settings {report['settings']}, not {asdict(SETTINGS)}.")
    if last["checkpoint_collection"] != LAST:
        raise SystemExit(f"{where}: the last checkpoint's report is of collection {last['checkpoint_collection']}.")
    if best["returns"]["optimal"] != last["returns"]["optimal"]:
        raise SystemExit(f"{where}: the optimal agent's return differs between the reports: not the same episodes.")
    if best["checkpoint_collection"] == LAST and best["returns"]["learned_planner"] != last["returns"]["learned_planner"]:
        raise SystemExit(f"{where}: best.pt is collection {LAST} too, but the learned planner's returns differ.")
    return best, last


def readout() -> None:
    missing = [SCRATCH / sweep / f"seed{seed}" / "analysis" / "report.json" for sweep in SOURCE for seed in SEEDS
               if not (SCRATCH / sweep / f"seed{seed}" / "analysis" / "report.json").exists()]
    if missing:
        raise SystemExit(f"not read: {len(missing)} of {len(SOURCE) * len(SEEDS)} analyses are missing ({missing[0]}).")
    values: dict = {}
    print(f"=== A3: every canonical Tiger run at its last checkpoint (collection {LAST}) beside best.pt; analysis seed "
          f"{SETTINGS.seed}, {SETTINGS.episodes} episodes, the same episodes for both (section 3); Student-t 95% over the "
          f"{len(SEEDS)} training seeds")
    for sweep in SOURCE:
        pairs = [_checked_pair(sweep, seed) for seed in SEEDS]
        collections = [best["checkpoint_collection"] for best, _ in pairs]
        same = [seed for seed, c in zip(SEEDS, collections) if c == LAST]
        print(f"\n{LABEL[sweep]}: best.pt collections {collections} (on seeds {same} best.pt is the last checkpoint, "
              "and their planner returns are equal)")
        per_run = [(_quantities(best), _quantities(last)) for best, last in pairs]
        values[sweep] = {"best_collections": collections}
        for key in per_run[0][0]:
            best_values = [b[key] for b, _ in per_run]
            last_values = [lst[key] for _, lst in per_run]
            rows = {"best": _interval(best_values), "last": _interval(last_values),
                    "last_minus_best": _interval([lst - b for b, lst in zip(best_values, last_values)])}
            values[sweep][key] = rows
            digits = 3 if key.startswith("gap/") else 5
            label = next((name for name, field in GAPS.items() if key == f"gap/{field}"), key[len("probe/"):])
            if key.startswith("gap/"):
                label += " minus optimal"
            for which, row in rows.items():
                print(_line(f"{label}, {which.replace('_', ' ')}", row, digits))
    best, last = _checked_pair(QUESTION_SWEEP, QUESTION_SEED)
    question = {"best_collection": best["checkpoint_collection"],
                "gap_best": _quantities(best)["gap/learned_planner"], "gap_last": _quantities(last)["gap/learned_planner"]}
    values["question_seed7"] = question
    print(f"\nQ2 ({LABEL[QUESTION_SWEEP]}, seed {QUESTION_SEED}): the learned planner minus optimal is "
          f"{question['gap_best']:+.3f} at best.pt (collection {question['best_collection']}) and {question['gap_last']:+.3f} "
          f"at the last checkpoint (collection {LAST}); difference {question['gap_last'] - question['gap_best']:+.3f}")
    OUTPUT.write_text(json.dumps(values, indent=2))
    print(f"\nreadout: {OUTPUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description="A3: every canonical Tiger run at its last checkpoint (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("convert", help="section 2: a scratch run whose best.pt holds the run's latest.pt networks")
    p.add_argument("run", type=Path)
    p.add_argument("scratch", type=Path)
    sub.add_parser("readout", help="section 4: once, after all 40 analyses")
    args = parser.parse_args()
    if args.command == "convert":
        convert(args.run, args.scratch)
    else:
        readout()


if __name__ == "__main__":
    main()
