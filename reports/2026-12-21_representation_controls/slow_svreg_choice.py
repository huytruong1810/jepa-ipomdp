# ABSOLUTE PATH: reports/2026-12-21_representation_controls/slow_svreg_choice.py
# ==============================================================================
# C-af: THE CHOICE OF SLOW SVREG'S WEIGHT LAMBDA ON DEVELOPMENT SEEDS
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. The Rule (PROTOCOL.md, C-af; fixed before any run):
#      1. lambda = 0.1, 1, 10 and 100 on training seed 100;
#      2. if the best is 0.1 or 100, one value beyond it (0.01 or 1000) on seed 100;
#      3. the two best on seed 101; the lower mean over both seeds is chosen, a tie goes to the smaller value.
#    - The score is the share of the history's information about agent j's node that the MLP probe does not recover, on
#      RANDOM histories: probe KL / history-free KL from the run's analysis report (0: all recovered, 1: none).
#    - Random histories are the same for every lambda (same analysis seed, a uniform agent), so no lambda can win by a
#      policy that makes easy histories.
#    - A run that ended in a non-finite loss counts as the worst. Its directory then holds a file DIVERGED, made by
#      hand after the stage has stopped.
# 2. A Function of the Files:
#    - The script reads which reports exist and prints the next thing to do on one line: `run <lambda> <seed>` or
#      `chosen <lambda>`. The stage n5_slow_svreg loops over it, so an interrupted screen goes on where it stopped, and
#      the readout applies the same rule again to check the choice.
#    - The table of scores goes to stderr. These are development runs, so it may be read at any time.
# 3. Standard library only: it runs in the stage without the project's environment.
#
# Use (from the repository root):  python3 reports/2026-12-21_representation_controls/slow_svreg_choice.py
# ==============================================================================

import json
import math
import sys
from pathlib import Path

GRID = (0.1, 1.0, 10.0, 100.0)
BEYOND = {0.1: 0.01, 100.0: 1000.0}
FIRST, SECOND = 100, 101
SETTINGS = {"episodes": 512, "mlp_probe_steps": 3000, "seed": 20261222}      # the screen's analysis
SWEEPS = Path("runs/sweeps")


def run_dir(weight: float, seed: int, sweeps: Path = SWEEPS) -> Path:
    return sweeps / f"rust_itiger_l1_slow_svreg_dev_w{weight:g}" / f"seed{seed}"


def score(weight: float, seed: int, sweeps: Path = SWEEPS) -> float | None:
    """Section 1's score of one run; None while it has no report, infinity for a run that diverged."""
    folder = run_dir(weight, seed, sweeps)
    if (folder / "DIVERGED").exists():
        return math.inf
    path = folder / "analysis" / "report.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if report["settings"] != SETTINGS:
        raise ValueError(f"{path} was analysed with {report['settings']}, not {SETTINGS}.")
    return (report["marginals"]["mlp/random"]["other_node"]["kl_mean"]
            / report["history_free"]["random"]["other_node"]["kl_mean"])


def decide(sweeps: Path = SWEEPS) -> tuple[str, float, int | None, dict[tuple[float, int], float]]:
    """Section 1's rule on the reports that exist: ("run", lambda, seed, scores) or ("chosen", lambda, None, scores)."""
    scores: dict[tuple[float, int], float] = {}

    def known(weight: float, seed: int) -> bool:
        value = score(weight, seed, sweeps)
        if value is not None:
            scores[(weight, seed)] = value
        return value is not None

    weights = list(GRID)
    for weight in GRID:
        if not known(weight, FIRST):
            return "run", weight, FIRST, scores
    order = lambda: sorted(weights, key=lambda w: (scores[(w, FIRST)], w))  # noqa: E731
    if order()[0] in BEYOND:
        extra = BEYOND[order()[0]]
        weights.append(extra)
        if not known(extra, FIRST):
            return "run", extra, FIRST, scores
    finalists = order()[:2]
    for weight in finalists:
        if not known(weight, SECOND):
            return "run", weight, SECOND, scores
    chosen = min(finalists, key=lambda w: (scores[(w, FIRST)] + scores[(w, SECOND)], w))
    if math.isinf(scores[(chosen, FIRST)] + scores[(chosen, SECOND)]):
        raise RuntimeError("both finalists diverged on a seed: the rule chooses nothing (section 1).")
    return "chosen", chosen, None, scores


def main() -> None:
    what, weight, seed, scores = decide()
    for (w, k), value in sorted(scores.items()):
        print(f"lambda {w:<6g} seed {k}: share of agent j's node not recovered, random histories {value:.4f}",
              file=sys.stderr)
    print(f"{what} {weight:g}" + ("" if seed is None else f" {seed}"))


if __name__ == "__main__":
    main()
