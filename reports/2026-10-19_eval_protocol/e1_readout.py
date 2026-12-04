# ABSOLUTE PATH: reports/2026-10-19_eval_protocol/e1_readout.py
# ==============================================================================
# C-s READOUT: THE LEARNED AGENT ON THE NESTED INTERACTIVE TIGER (E1)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. What Is Read (PROTOCOL.md, C-s), per arm, from the ten analysis reports of its sweep:
#      C-s.1  the learned planner's return, its paired gap to the reference agent of the benchmark file, the smallest
#             margin at which the two one-sided tests of that gap hold at alpha = 0.05, and the return against the
#             certified bracket [L, U];
#      C-s.3  the probe divergences (KL and L1) of the decoded interactive belief and of its two marginals (the
#             tiger's side, the other agent's controller node) on random and on the agent's own histories, each beside
#             the same probe on the run's untrained filter where that control exists, and each as a share of the
#             history-free control (the best constant, which reads no latent; experiments/interactive_analysis.py,
#             section 6): probe KL / history-free KL per seed is the share of the history's information about that
#             variable which the decoded belief does not recover (0 exact, 1 nothing, above 1 worse than the constant);
#      C-s.4  the span-Hoelder bounds beside their measured counterparts. On a fold they are statements about the
#             certified lower bound (interpretability/error_bounds.py, section 4): the policy form bounds
#             L(b0) - V^psi(b0), so its measured counterpart is L(b0) minus the decoded-belief agent's return. Each
#             bound is printed in its global form (the largest span of the set) and in its local form (the spans of
#             the vectors active at the two beliefs; section 5 of that module);
#      C-s.6  wall-clock and peak memory per seed.
#    `compare` reads C-s.5: the per-seed difference of two arms on the same training seeds and the same episodes.
#    C-s.2 (BA-POMCP on its 256 paired episodes) is read by paired_episodes.py readout (itiger_paired_episodes.py on
#    the numpy tree of tag python-final, which read the first campaign's arms).
#
# 2. The Reference Agent Is Not the Optimum:
#    - The fold has no exact solution. The reference agent plays the action of the best lower-bound vector at the
#      exact belief; its value is at least L, and the bracket's width U - L bounds what it may lose to the optimum
#      (experiments/interactive_analysis.py, section 2). Every gap printed here is a gap to that agent, and the width
#      is printed with it. "Optimal" appears nowhere.
#    - The level-2 cut rule of the registration is printed as a comparison of two numbers, the bracket's width and
#      the absolute measured gap; the reader applies the rule.
#
# 3. Statistics:
#    - The seed is the unit (experiments/aggregate.py, sections 1-3 and 8): every seed is analysed on the same
#      episodes, per-seed values are always printed, and the interval is Student-t 95% on the per-seed (paired) values.
#    - The equivalence margin is the larger absolute bound of the 90% Student-t interval (two one-sided tests;
#      Schuirmann 1987), as the submission audit's ledger computes it for the canonical Tiger. No margin is chosen.
#
# 4. No Partial Read:
#    - The script prints nothing unless every requested seed has its report. Every report must have been analysed
#      with the same settings and against the given benchmark file (bounds and fold digest), or the script raises.
#
# 5. Usage (CPU only, from the repository root; each arm is read ONCE, after its ten seeds):
#      uv run python reports/2026-10-19_eval_protocol/e1_readout.py arm runs/sweeps/itiger_l1_jepa \
#          --benchmark runs/benchmarks/rust/itiger_level1.pt > runs/itiger/e1/itiger_l1_jepa/readout.log
#      uv run python reports/2026-10-19_eval_protocol/e1_readout.py compare runs/sweeps/itiger_l1_decoder \
#          runs/sweeps/itiger_l1_jepa --benchmark runs/benchmarks/rust/itiger_level1.pt
#    - The benchmark files of runs/benchmarks/rust/ were rebuilt on the Rust core (migration phase 4); the first
#      campaign's arms were analysed and read against runs/benchmarks/itiger_level<l>.pt. A report analysed against one
#      file is refused with the other (section 4).
#    - `arm` also writes every printed statistic to <sweep>/e1_readout.json, for the ledger's ids.
# ==============================================================================

import argparse
import glob
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import stats
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ipomdp.experiments import ITIGER_GAPS, aggregate_reports, seed_statistic
from ipomdp.experiments.interactive_analysis import InteractiveBenchmark

SEEDS = tuple(range(10))
PROBES = [(kind, source) for kind in ("mlp", "linear") for source in ("random", "agent")]


def load_reports(sweep: Path, seeds: list[int], benchmark: InteractiveBenchmark) -> list[dict]:
    """Section 4: every seed's report, analysed with one set of settings against `benchmark`; exits 2 if one is missing."""
    paths = [sweep / f"seed{seed}" / "analysis" / "report.json" for seed in seeds]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        print("not read: these reports do not exist yet\n  " + "\n  ".join(missing), file=sys.stderr)
        raise SystemExit(2)
    reports = [json.loads(path.read_text()) for path in paths]
    for path, report in zip(paths, reports):
        if report["settings"] != reports[0]["settings"]:
            raise ValueError(f"{path} was analysed with other settings than {paths[0]}.")
        bracket = report["bracket"]
        if (bracket["lower"], bracket["upper"], bracket["digest"]) != (benchmark.lower, benchmark.upper, benchmark.digest):
            raise ValueError(f"{path} was analysed against another benchmark.")
    return reports


def equivalence_margin(values: list[float]) -> float:
    """Section 3: the smallest margin at which |mean| < margin holds by two one-sided tests at alpha = 0.05."""
    x = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return float(max(abs(x.mean() - half), abs(x.mean() + half)))


def line(name: str, stat, digits: int = 3) -> str:
    return (f"  {name:<44} {stat.mean:+.{digits}f} [{stat.mean - stat.ci95:+.{digits}f}, {stat.mean + stat.ci95:+.{digits}f}]"
            f"  per seed {np.round(stat.values, digits).tolist()}")


def cost(sweep: Path, seeds: list[int]) -> dict[str, list[float]]:
    """C-s.6: training seconds (sweep.py's TRAINED marker) and the peaks of the run's own system monitor."""
    out: dict[str, list[float]] = {"training_hours": [], "peak_process_rss_mb": [], "peak_vram_allocated_mb": []}
    for seed in seeds:
        run = sweep / f"seed{seed}"
        out["training_hours"].append(float((run / "TRAINED").read_text().split()[0]) / 3600.0)
        events = EventAccumulator(glob.glob(str(run / "tensorboard" / "*"))[0], size_guidance={"scalars": 0})
        events.Reload()
        tags = events.Tags()["scalars"]
        peak = lambda tag: max(e.value for e in events.Scalars(tag)) if tag in tags else float("nan")  # noqa: E731
        out["peak_process_rss_mb"].append(peak("System/sys/process_rss_mb"))
        out["peak_vram_allocated_mb"].append(peak("System/gpu/vram_max_allocated_mb"))     # absent on a CPU run
    return out


def arm(sweep: Path, seeds: list[int], benchmark_path: Path) -> None:
    benchmark = InteractiveBenchmark.load(benchmark_path)
    reports = load_reports(sweep, seeds, benchmark)
    s = aggregate_reports(reports, "itiger")
    width = benchmark.upper - benchmark.lower
    settings = reports[0]["settings"]
    print(f"C-s readout of {sweep}: seeds {seeds}; analysis seed {settings['seed']}, {settings['episodes']} episodes; "
          f"checkpoints of collections {[r['checkpoint_collection'] for r in reports]}")
    print(f"certified bracket of V*(b0): [{benchmark.lower:.4f}, {benchmark.upper:.4f}], width {width:.4f} "
          f"({benchmark.source})")
    print("Student-t 95% on the per-seed (paired) values; every gap is to the REFERENCE agent (value >= L), which may "
          f"itself lose up to {width:.4f} to the optimum")

    print("\nC-s.1 return")
    print(f"  reference agent on the analysis episodes     {s['return/reference'].mean:.3f} (the same episodes for every seed)")
    for name in ("return/learned_planner", "gap/learned_planner - reference", "gap/decoded_mlp - reference",
                 "gap/decoded_linear - reference", "gap/learned_planner - decoded_mlp"):
        print(line(name, s[name]))
    gap = s["gap/learned_planner - reference"]
    margin = equivalence_margin(gap.values)
    print(f"  equivalence to the reference agent: the two one-sided tests hold at alpha = 0.05 for every margin above "
          f"{margin:.3f} (no margin was chosen)")
    planner = s["return/learned_planner"]
    print(f"  the learned planner's mean return {planner.mean:.3f} against the bracket [{benchmark.lower:.4f}, "
          f"{benchmark.upper:.4f}]: {planner.mean - benchmark.lower:+.3f} from L, {planner.mean - benchmark.upper:+.3f} from U "
          "(a return on finite episodes, not a value: compare through the paired gap)")
    print(f"  cut rule: bracket width {width:.4f}; absolute measured gap {abs(gap.mean):.4f}")

    print("\nC-s.3 representation: divergence of the decoded from the exact belief (lower is closer); 'gain' is trained "
          "minus the run's untrained filter on the same histories; 'share' is a KL divided per seed by the history-free "
          "control's (0: the exact belief; 1: nothing of the history recovered)")
    shares: dict[str, object] = {}

    def share(name: str, probe: str, control: str) -> str:
        shares[name] = seed_statistic([x / y for x, y in zip(s[probe].values, s[control].values)])
        return line(f"  share: {name}", shares[name], 3)

    print("  history-free control (the fit histories' mean exact posterior; it reads no latent)")
    for variable in ("state", "physical", "other_node"):
        for source in ("random", "agent"):
            print(line(f"  history-free KL {variable}/{source}", s[f"history_free/{variable}_kl/{source}"], 4))
            print(line(f"  history-free L1 {variable}/{source}", s[f"history_free/{variable}_l1/{source}"], 4))
    for kind, source in PROBES:
        print(line(f"interactive state KL {kind}/{source}", s[f"probe_kl/{kind}_{source}"], 4))
        print(line(f"interactive state L1 {kind}/{source}", s[f"probe_l1/{kind}_{source}"], 4))
        # The state probes read other episodes of the same history law than the control (not paired within the seed).
        print(share(f"state KL {kind}/{source}", f"probe_kl/{kind}_{source}", f"history_free/state_kl/{source}"))
        if source == "random":                                 # the control cannot replay the agent's histories
            print(line(f"  untrained KL {kind}/random", s[f"untrained/probe_kl/{kind}_random"], 4))
            print(line(f"  gain KL {kind}/random", s[f"gain/probe_kl/{kind}_random"], 4))
            print(share(f"untrained state KL {kind}/random", f"untrained/probe_kl/{kind}_random",
                        "history_free/state_kl/random"))
    for marginal in ("physical", "other_node"):
        for kind, source in PROBES:
            print(line(f"{marginal} KL {kind}/{source}", s[f"{marginal}_kl/{kind}_{source}"], 4))
            print(line(f"{marginal} L1 {kind}/{source}", s[f"{marginal}_l1/{kind}_{source}"], 4))
            print(share(f"{marginal} KL {kind}/{source}", f"{marginal}_kl/{kind}_{source}",
                        f"history_free/{marginal}_kl/{source}"))
            print(line(f"  untrained KL {kind}/{source}", s[f"untrained/{marginal}_kl/{kind}_{source}"], 4))
            print(line(f"  gain KL {kind}/{source}", s[f"gain/{marginal}_kl/{kind}_{source}"], 4))
            print(share(f"untrained {marginal} KL {kind}/{source}", f"untrained/{marginal}_kl/{kind}_{source}",
                        f"history_free/{marginal}_kl/{source}"))

    print("\nC-s.4 span-Hoelder bounds on the certified lower bound L, beside the measured values (agent histories); "
          "the policy form bounds L(b0) - V^psi(b0)")
    for kind in ("mlp", "linear"):
        print(line(f"{kind}: half-span of the active vector (mean)", s[f"active_half_span_mean/{kind}_agent"], 2))
        for measured, local, bound in (("value_error_mean", "value_error_bound_local_mean", "value_error_bound_mean"),
                                       ("regret_mean", "regret_bound_local_mean", "regret_bound_mean")):
            print(line(f"{kind}: {measured}", s[f"{measured}/{kind}_agent"], 4))
            print(line(f"{kind}:   its local bound", s[f"{local}/{kind}_agent"], 4))
            print(line(f"{kind}:   its global bound", s[f"{bound}/{kind}_agent"], 4))
        print(line(f"{kind}: suboptimal decision rate", s[f"suboptimal_decision_rate/{kind}_agent"], 4))
        print(line(f"{kind}: policy form, local (estimate)", s[f"policy_loss_bound_local_mean/{kind}_agent"], 2))
        print(line(f"{kind}: policy form, global (estimate)", s[f"policy_loss_bound_mean/{kind}_agent"], 2))
        decoded, loss = s[f"return/decoded_{kind}"], s[f"gap/decoded_{kind} - reference"]
        print(f"  {kind}:   measured: L(b0) minus the decoded-belief agent's return {benchmark.lower - decoded.mean:+.3f} "
              f"(a return on finite episodes); its paired loss to the reference agent {-loss.mean:+.3f} per episode")

    costs = cost(sweep, seeds)
    print("\nC-s.6 cost per seed")
    for name, values in costs.items():
        if all(math.isnan(value) for value in values):
            print(f"  {name:<28} not recorded (a run on the CPU logs no GPU memory)")
            continue
        print(f"  {name:<28} mean {np.nanmean(values):.2f}  per seed {np.round(values, 2).tolist()}")

    output = {"sweep": str(sweep), "seeds": seeds, "bracket": reports[0]["bracket"], "settings": settings,
              "equivalence_margin": margin, "metrics": {name: asdict(stat) for name, stat in s.items()},
              "shares_of_history_free_kl": {name: asdict(stat) for name, stat in shares.items()}, "cost": costs}
    (sweep / "e1_readout.json").write_text(json.dumps(output, indent=2))
    print(f"\nwritten: {sweep / 'e1_readout.json'} ({len(s)} statistics, of which {len(ITIGER_GAPS)} paired differences)")


def compare(first: Path, second: Path, seeds: list[int], benchmark_path: Path) -> None:
    """C-s.5: arm `first` minus arm `second` per training seed, both analysed on the same episodes."""
    benchmark = InteractiveBenchmark.load(benchmark_path)
    a, b = load_reports(first, seeds, benchmark), load_reports(second, seeds, benchmark)
    if a[0]["settings"] != b[0]["settings"]:
        raise ValueError("the two arms were analysed with different settings: their episodes differ.")
    returns = lambda reports: [r["reference"]["returns"]["learned_planner"]["mean"] for r in reports]  # noqa: E731
    difference = seed_statistic([x - y for x, y in zip(returns(a), returns(b))])
    print(f"C-s.5: {first} minus {second}, the learned planner's return per training seed (seeds {seeds}; the same "
          f"analysis episodes, analysis seed {a[0]['settings']['seed']})")
    print(line("difference", difference))
    print(f"  equivalence of the two arms: the two one-sided tests hold at alpha = 0.05 for every margin above "
          f"{equivalence_margin(difference.values):.3f} (no margin was chosen)")


def main() -> None:
    parser = argparse.ArgumentParser(description="C-s readout (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("arm")
    one.add_argument("sweep", type=Path)
    two = sub.add_parser("compare")
    two.add_argument("first", type=Path)
    two.add_argument("second", type=Path)
    for p in (one, two):
        p.add_argument("--benchmark", type=Path, required=True)
        p.add_argument("--seeds", type=lambda text: [int(k) for k in text.split(",")], default=list(SEEDS))
    args = parser.parse_args()
    if args.command == "arm":
        arm(args.sweep, args.seeds, args.benchmark)
    else:
        compare(args.first, args.second, args.seeds, args.benchmark)


if __name__ == "__main__":
    main()
