# ABSOLUTE PATH: reports/2026-12-02_rust_migration/rerun_against_stored.py
# ==============================================================================
# A RERUN ON THE MIGRATED CODE AGAINST THE STORED PYTHON-TREE SWEEP OF THE SAME DESIGN (PROTOCOL.md C-u.3)
# ==============================================================================
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS
# 1. The Question:
#    - A rerun repeats a registered design on a new implementation (the Rust tree search and domain code). Its random
#      streams differ from the Python code's (the tree draws from keyed streams per seed, search and root), so a
#      rerun is a fresh sample of the same design and not a bit-for-bit replay. If the migration changed nothing
#      that matters, the two samples agree within sampling error.
#    - Compared: every paired gap of the domain's aggregate (`ipomdp.experiments.DOMAIN_METRICS`), e.g. the learned
#      planner's return minus the optimal agent's (Tiger) or minus the reference agent's (Interactive Tiger). Gaps,
#      not returns: the analysis episodes of the two implementations differ, and a gap is paired within its own
#      episodes.
# 2. The Statistic:
#    - The two sweeps are independent samples of training seeds (the same seed numbers give different streams), so
#      the difference of their means gets Welch's interval: standard error sqrt(s1^2/n1 + s2^2/n2) and the
#      Welch-Satterthwaite degrees of freedom. Printed per gap: both means, the difference (rerun minus stored), its
#      95% interval and the two-sided p-value. There is no pass rule: an interval that excludes zero is reported as a
#      discrepancy between the implementations and is looked into before the rerun's numbers are used.
#    - Several gaps are tested per comparison and nothing is corrected for that: the table is a screen for a
#      discrepancy, not a claim.
#    - Interactive Tiger only: the two sweeps were analysed against different benchmark files (the rebuilt file's
#      lower bound at level 1 is 16.5526 against 16.5510), so their reference agents are two near-identical policies
#      and not one. The script prints both brackets.
# 3. One Read:
#    - Nothing is printed unless every report of the rerun exists (the stored sweep is complete by definition).
# Usage:
#    .venv/bin/python reports/2026-12-02_rust_migration/rerun_against_stored.py <tiger|itiger> <rerun sweep>
#        <stored sweep> [--seeds 0,...,9] [--analysis-output <dir name, default analysis>]
# ==============================================================================

import argparse
import json
import math
import sys
from pathlib import Path

from scipy import stats

from ipomdp.experiments import DOMAIN_METRICS, aggregate_reports


def welch(new: list[float], old: list[float]) -> tuple[float, float, float, float]:
    """(Difference of means new - old, lower and upper end of its 95% Welch interval, two-sided p-value)."""
    def moments(values: list[float]) -> tuple[float, float, int]:
        n = len(values)
        mean = sum(values) / n
        return mean, sum((v - mean) ** 2 for v in values) / (n - 1), n

    (mean_new, var_new, n_new), (mean_old, var_old, n_old) = moments(new), moments(old)
    a, b = var_new / n_new, var_old / n_old
    if a + b == 0.0:
        raise ValueError("Both samples are constant: Welch's interval is undefined.")
    se = math.sqrt(a + b)
    dof = (a + b) ** 2 / (a ** 2 / (n_new - 1) + b ** 2 / (n_old - 1))
    difference = mean_new - mean_old
    half = stats.t.ppf(0.975, dof) * se
    return difference, difference - half, difference + half, float(2 * stats.t.sf(abs(difference) / se, dof))


def load(sweep: Path, seeds: list[int], output: str) -> list[dict]:
    paths = [sweep / f"seed{seed}" / output / "report.json" for seed in seeds]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        sys.exit(f"{len(missing)} reports of {sweep} are missing (first: {missing[0]}); nothing is read.")
    return [json.loads(path.read_text()) for path in paths]


def main() -> None:
    parser = argparse.ArgumentParser(description="A rerun against the stored sweep of the same design (C-u.3).")
    parser.add_argument("domain", choices=("tiger", "itiger"))
    parser.add_argument("rerun", type=Path)
    parser.add_argument("stored", type=Path)
    parser.add_argument("--seeds", type=lambda s: [int(k) for k in s.split(",")], default=list(range(10)))
    parser.add_argument("--analysis-output", default="analysis")
    args = parser.parse_args()

    new, old = (load(sweep, args.seeds, args.analysis_output) for sweep in (args.rerun, args.stored))
    print(f"{args.rerun} (rerun) against {args.stored} (stored), {args.domain}, seeds {args.seeds}")
    if args.domain == "itiger":
        for label, reports in (("rerun", new), ("stored", old)):
            brackets = {(round(r["bracket"]["lower"], 4), round(r["bracket"]["upper"], 4)) for r in reports}
            print(f"  benchmark bracket of the {label} sweep: {sorted(brackets)}")
    stat_new, stat_old = aggregate_reports(new, args.domain), aggregate_reports(old, args.domain)
    _, gaps = DOMAIN_METRICS[args.domain]
    for name in gaps:
        difference, low, high, p = welch(stat_new[name].values, stat_old[name].values)
        flag = "" if low <= 0.0 <= high else "   <-- DISCREPANCY: the interval excludes zero"
        print(f"  {name}: rerun {stat_new[name].mean:+.4f}, stored {stat_old[name].mean:+.4f}, "
              f"difference {difference:+.4f}, Welch 95% [{low:+.4f}, {high:+.4f}], p = {p:.3f}{flag}")


if __name__ == "__main__":
    main()
