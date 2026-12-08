# ABSOLUTE PATH: reports/2026-12-02_rust_migration/tiger_rerun_readout.py
# ==============================================================================
# READOUT OF THE CANONICAL TIGER RERUN (PROTOCOL.md C-u.1): THE LEARNED PLANNER AGAINST THE OPTIMAL AGENT
# ==============================================================================
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS
# 1. What Is Read:
#    - Two sweeps of ten training seeds each on the canonical Tiger at the default configuration: the JEPA
#      representation and the decoder representation (`model.representation=decoder`). Each seed's analysis
#      (`analyze.py`, run by `sweep.py`) plays the optimal agent, the decoded-belief agents and the greedy learned
#      planner on common simulator seeds and writes `seed<k>/analysis/report.json`.
#    - The quantities are those the submission ledger computes for the stored Python-tree sweeps
#      (`reports/2026-11-14_submission_audit/ledger.py`, function `tiger`), so the rerun's numbers stand beside the
#      stored ones without a change of definition:
#        returns and paired gaps to the optimal agent of the learned planner and of both decoded-belief agents;
#        the equivalence statement of PROTOCOL.md C-q.1 for the learned planner's gap, for the decoder's gap and
#        for decoder minus JEPA;
#        the MLP and linear probes' mean L1 error and the share of suboptimal decoded decisions.
# 2. Statistics:
#    - The interval to cite is Student-t 95% on the ten per-seed values (`ipomdp.experiments.seed_statistic`). All
#      seeds of both sweeps share one analysis seed, so the optimal agent's return is one number and a gap's
#      per-seed values are paired by construction. The script raises when the reports disagree on the optimal
#      agent's return or on the analysis settings.
#    - Equivalence (two one-sided tests; Schuirmann 1987, Lakens 2017): the smallest margin at which |mean| < margin
#      holds at alpha = 0.05 is the larger absolute bound of the 90% Student-t interval. No margin is chosen; the
#      p-value at a reference margin of 1% of V*(b0) is printed beside it.
# 3. One Read:
#    - The script prints nothing unless all ten reports of both sweeps exist: a partly finished arm is not read.
#    - `--check` prints only which reports exist (no number), for use while a sweep runs.
# Usage:
#    .venv/bin/python reports/2026-12-02_rust_migration/tiger_rerun_readout.py <jepa sweep> <decoder sweep>
#        [--seeds 0,1,...,9] [--check]
# ==============================================================================

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from ipomdp.experiments import seed_statistic


def equivalence(values: list[float], margin: float) -> tuple[float, float]:
    """(Smallest equivalence margin at alpha = 0.05; TOST p-value at `margin`) for per-seed values (section 2)."""
    x = np.asarray(values, dtype=np.float64)
    mean, se, dof = x.mean(), x.std(ddof=1) / math.sqrt(len(x)), len(x) - 1
    half = stats.t.ppf(0.95, dof) * se
    p = max(stats.t.sf((mean + margin) / se, dof), stats.t.sf((margin - mean) / se, dof))
    return max(abs(mean - half), abs(mean + half)), float(p)


def report_paths(sweep: Path, seeds: list[int]) -> list[Path]:
    return [sweep / f"seed{seed}" / "analysis" / "report.json" for seed in seeds]


def returns(reports: list[dict], agent: str) -> list[float]:
    return [report["returns"][agent]["mean"] for report in reports]


def per_seed(values: list[float]) -> str:
    return " ".join(f"{value:+.3f}" for value in values)


def statistic_line(name: str, values: list[float]) -> str:
    stat = seed_statistic(values)
    return (f"  {name}: mean {stat.mean:+.4f}, Student-t 95% [{stat.mean - stat.ci95:+.4f}, {stat.mean + stat.ci95:+.4f}] "
            f"(n = {stat.n}, sd {stat.std:.4f})\n      per seed: {per_seed(values)}")


def equivalence_line(name: str, values: list[float], v_star: float) -> str:
    margin, p = equivalence(values, 0.01 * v_star)
    return (f"  {name}: equivalent within {margin:.4f} per episode at alpha = 0.05 ({100 * margin / v_star:.2f}% of V*(b0)); "
            f"TOST p = {p:.2e} at a margin of 1% of V*(b0)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Readout of the canonical Tiger rerun (PROTOCOL.md C-u.1).")
    parser.add_argument("jepa", type=Path, help="Sweep directory of the JEPA representation.")
    parser.add_argument("decoder", type=Path, help="Sweep directory of the decoder representation.")
    parser.add_argument("--seeds", type=lambda s: [int(k) for k in s.split(",")], default=list(range(10)))
    parser.add_argument("--check", action="store_true", help="Print which reports exist and no number.")
    args = parser.parse_args()

    paths = {name: report_paths(sweep, args.seeds) for name, sweep in (("jepa", args.jepa), ("decoder", args.decoder))}
    missing = [str(path) for group in paths.values() for path in group if not path.exists()]
    if args.check:
        for name, group in paths.items():
            print(f"{name}: {sum(path.exists() for path in group)} of {len(group)} reports")
        return
    if missing:
        sys.exit(f"{len(missing)} reports are missing (first: {missing[0]}); nothing is read before both sweeps are complete.")

    jepa, decoder = ([json.loads(path.read_text()) for path in group] for group in (paths["jepa"], paths["decoder"]))
    optimal = returns(jepa + decoder, "optimal")
    settings = {json.dumps(report["settings"], sort_keys=True) for report in jepa + decoder}
    if len(set(optimal)) != 1 or len(settings) != 1:
        raise ValueError("The seeds were not analysed on one common set of episodes (section 2).")
    v_star = jepa[0]["optimal_value_b0"]
    print(f"Canonical Tiger rerun, seeds {args.seeds}; analysis settings {settings.pop()}")
    print(f"V*(b0) = {v_star:.4f}; the optimal agent's return on the analysis episodes: {optimal[0]:.4f}")

    for label, reports in (("JEPA", jepa), ("Decoder", decoder)):
        print(f"\n{label} ({len(reports)} seeds)")
        for agent in ("learned_planner", "decoded_mlp", "decoded_linear"):
            print(statistic_line(f"return, {agent}", returns(reports, agent)))
            print(statistic_line(f"gap, {agent} - optimal", [value - optimal[0] for value in returns(reports, agent)]))
        print(equivalence_line("learned planner against the optimal agent",
                               [value - optimal[0] for value in returns(reports, "learned_planner")], v_star))
        for probe in ("mlp/agent", "linear/agent", "mlp/random"):
            print(statistic_line(f"probe {probe}, mean L1", [report["probes"][probe]["mean_l1"] for report in reports]))
        print(statistic_line("suboptimal decoded decisions (mlp/agent), %",
                             [100 * report["bounds"]["mlp/agent"]["suboptimal_decision_rate"] for report in reports]))

    difference = [d - j for d, j in zip(returns(decoder, "learned_planner"), returns(jepa, "learned_planner"))]
    print("\nDecoder minus JEPA (the learned planner's return, paired by training seed)")
    print(statistic_line("difference", difference))
    print(equivalence_line("decoder against JEPA", difference, v_star))


if __name__ == "__main__":
    main()
