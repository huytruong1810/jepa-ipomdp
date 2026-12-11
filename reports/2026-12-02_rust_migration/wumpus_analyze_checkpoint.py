# ABSOLUTE PATH: reports/2026-12-02_rust_migration/wumpus_analyze_checkpoint.py
# ==============================================================================
# THE FULL WUMPUS ANALYSIS (RETURNS AND PROBES) OF A NAMED CHECKPOINT: analyze.py WITH A --checkpoint
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - PROTOCOL C-v reports a run's last checkpoint beside best.pt, with probes on analysis set 1 (ruling of
#      2026-12-11, within the ruling of 2026-12-09; the internal review's item M3: best.pt is a noisy maximum of the
#      training evaluations and may select undertrained networks). experiments/wumpus.py analyze_wumpus_run takes
#      the checkpoint's file name (WumpusAnalysisSettings.checkpoint, section 3 of that module), but analyze.py
#      exposes no option for it, and analyze.py is frozen during the reruns. This script is analyze.py's Wumpus
#      branch with that one setting added; nothing else differs (episodes, probe steps and thresholds stay the
#      settings' defaults, as analyze.py passes them).
#    - The last checkpoint's networks are written as checkpoints/final_retrain.pt by
#      reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py (the selected-checkpoint payload of latest.pt
#      after the last whole-buffer retrain), which load_trained_run reads like best.pt.
#
# 2. Outputs and Blindness:
#    - <run>/<output>/ as analyze_wumpus_run writes it (report.json with "checkpoint", games.npz, two figures).
#      The script refuses an output directory that already holds a report.json or a games.npz.
#    - Off the development analysis seed 12345 it prints the output path only (no return, no probe value): the
#      held-out numbers are read once, by reports/2026-12-02_rust_migration/wumpus_rerun_readout.py.
#
# 3. Use (one GPU process through the queue):
#      .venv/bin/python reports/2026-12-02_rust_migration/wumpus_analyze_checkpoint.py <run> --seed S --output D \
#          --checkpoint final_retrain.pt
# ==============================================================================

import argparse
from pathlib import Path

import torch

from ipomdp.experiments import WumpusAnalysisSettings, analyze_wumpus_run

DEVELOPMENT_SEED = 12345


def main() -> None:
    parser = argparse.ArgumentParser(description="analyze.py's Wumpus analysis of a named checkpoint (section 1).")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", type=int, required=True, help="the analysis seed")
    parser.add_argument("--output", required=True, help="directory under the run (section 2)")
    parser.add_argument("--checkpoint", required=True, help="file under <run>/checkpoints/, e.g. final_retrain.pt")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The analysis device of the reruns is CUDA: run with the GPU visible.")
    out = args.run_dir / args.output
    for name in ("games.npz", "report.json"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists: this script never overwrites an analysis (section 2).")
    settings = WumpusAnalysisSettings(seed=args.seed, output=args.output, checkpoint=args.checkpoint)
    report = analyze_wumpus_run(args.run_dir, settings, torch.device("cuda"))
    if args.seed == DEVELOPMENT_SEED:
        for name, summary in report["returns"].items():
            print(f"  {name:<20} discounted return {summary['discounted_return']:8.2f}", flush=True)
    print(f"report: {out / 'report.json'} (checkpoint {args.checkpoint}, collection {report['checkpoint_collection']})",
          flush=True)


if __name__ == "__main__":
    main()
