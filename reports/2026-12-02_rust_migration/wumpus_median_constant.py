# ABSOLUTE PATH: reports/2026-12-02_rust_migration/wumpus_median_constant.py
# ==============================================================================
# THE CONSTANT PREDICTORS OF THE WUMPUS PROBES ON ONE ANALYSIS SEED, ON THE MIGRATED SIMULATOR
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question:
#    - The held-out Wumpus probes (C-b, C-o.4) report the pit hazard error beside two constant predictors of the
#      analysis seed's random histories: the fit-set MEAN per cell (stored in every report.json as constant_error)
#      and the fit-set MEDIAN per cell (the best constant under the L1 error, median_constant_error; added by the
#      submission audit's W7, reports/2026-11-14_submission_audit/w7_median_constant.py).
#    - The analysis does not store the median constant. W7 computed it once for analysis seed 20261019 on the torch
#      simulator (runs/wumpus/w7/median_constant.json). The migrated simulator draws other layouts from keyed streams
#      (domain/wumpus.py, header 4), so the random histories of the same analysis seed differ and the constants must
#      be recomputed for every rerun that reads the probes (PROTOCOL C-v).
# 2. Method (W7's, parameterised):
#    - The random-history probe data depend only on the analysis seed (simulator stream 1, uniform agent stream 4;
#      experiments/wumpus.py analyze_wumpus_run), so their exact hazard targets and both constants are the same for
#      every training seed. They are recomputed once with the analysis's own code path (_halves,
#      build_wumpus_dataset, evaluate_wumpus_probe). The filter of one given run builds the latents, which neither
#      constant uses.
#    - Check: the recomputed MEAN constant must equal the constant_error of every report.json given, exactly (same
#      device as the analysis, CUDA); otherwise these are not the reported data and the script raises.
# 3. Blindness:
#    - It prints the row count and the check only. The constants go to the output file, which the registered
#      readout reads; they are no return and depend on no training seed, but the script keeps to the stage's
#      rule that a held-out step prints nothing of its results.
# 4. Usage (GPU, about a minute; from the repository root):
#      .venv/bin/python reports/2026-12-02_rust_migration/wumpus_median_constant.py <analysis seed> <analysis output> \
#          <output json> <run dir> [<run dir> ...]
#    The first run's filter builds the latents; every run's <analysis output>/report.json is checked.
# ==============================================================================

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from ipomdp.agents import UniformRandomAgent
from ipomdp.domain import WumpusSimulator
from ipomdp.experiments.runs import load_trained_run
from ipomdp.experiments.wumpus import WumpusAnalysisSettings, _halves
from ipomdp.interpretability import build_wumpus_dataset, evaluate_wumpus_probe, fit_linear_wumpus_probe
from ipomdp.training import play_episodes, stream_seed


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit("usage: wumpus_median_constant.py <analysis seed> <analysis output> <output json> <run dir> ...")
    seed, output, target, runs = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), [Path(p) for p in sys.argv[4:]]
    dev = torch.device("cuda")
    settings = replace(WumpusAnalysisSettings(seed=seed), output=output)
    stored = {run: json.loads((run / output / "report.json").read_text()) for run in runs}
    for run, report in stored.items():
        if report["settings"]["seed"] != settings.seed or report["settings"]["episodes"] != settings.episodes:
            raise ValueError(f"{run}: not analysed with analysis seed {settings.seed} and {settings.episodes} episodes.")
    trained = load_trained_run(runs[0], dev)
    world, run, cfg = trained.setup.domain, trained.run, trained.cfg
    n = settings.episodes
    random_episodes, _ = play_episodes(WumpusSimulator(world, n, cfg.env.max_steps, stream_seed(settings.seed, 1), dev),
                                       UniformRandomAgent(world.num_actions, n, stream_seed(settings.seed, 4), dev))
    fit_episodes, held_episodes = _halves(random_episodes)
    fit = build_wumpus_dataset(world, run.acting_filter, fit_episodes)
    held = build_wumpus_dataset(world, run.acting_filter, held_episodes)
    probe = evaluate_wumpus_probe(fit_linear_wumpus_probe(fit), fit, held)      # constants do not depend on the probe
    for path, report in stored.items():
        if report["probes"]["mlp_random"]["constant_error"] != probe.constant_error:
            raise RuntimeError(f"{path}: the recomputed mean constant differs from the stored one; not the reported "
                               "probe data.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"analysis_seed": seed, "held_out_rows": probe.rows,
                                  "mean_constant": probe.constant_error,
                                  "median_constant": probe.median_constant_error,
                                  "checked_reports": [str(r / output / "report.json") for r in runs]}, indent=2))
    print(f"{probe.rows} held-out random-history rows; the recomputed mean constant equals the stored one in "
          f"{len(runs)} reports; written {target}")


if __name__ == "__main__":
    main()
