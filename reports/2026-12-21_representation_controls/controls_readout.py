# ABSOLUTE PATH: reports/2026-12-21_representation_controls/controls_readout.py
# ==============================================================================
# READOUT OF THE REPRESENTATION CONTROLS: THE FROZEN FILTER (C-ae) AND SLOW SVREG (C-af)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Four Reads, Each Once (PROTOCOL.md, C-ae and C-af):
#      frozen reports       after stage n4: the frozen arm's analysis reports beside the trained arms' (descriptive)
#      frozen returns       after the CPU plays: C-ae's primary quantities, trained minus frozen, by the regret sums
#      slow-svreg reports   after stage n5: C-af's primary quantity, the gain on agent j's node, and its diagnostics
#      slow-svreg returns   after the CPU plays: the learned planner by the regret sum, minus the JEPA arm's
#    The registered reading of each primary interval is printed beside it, so nobody words it after seeing the number.
#
# 2. Nothing Is Printed Before Every File Exists and Every Registered Check Has Passed (`require` ends the script):
#    - All arms of a domain were analysed with the same settings, and the optimal (reference) agent returned the same on
#      the same episodes.
#    - The frozen filter: frozen_filters.json (controls_checks.py) covers each run's best.pt, by its hash. On the fold every
#      MLP probe equals its untrained control exactly. The linear probes start from the generator's state and do not.
#    - The fold: the untrained filter's probes on the random histories equal C-u.2's for the same seed. On stored
#      reports this holds bit for bit in 20 re-analyses that ran in processes of their own (C-u.5, checked 2026-12-21).
#    - Slow SVReg: slow_svreg_choice.py, applied again to the screen's reports, gives the lambda in every run's
#      configuration.
#    - The regret sums: registered sizes, the same optimal (reference) agent, C-aa's reproduction of set B.
#
# 3. Intervals:
#    - Student-t 95% over the per-seed values, paired by training seed where two arms are compared.
#    - The regret sums: also crossed over runs x episode sets (Tiger, A2's function) or runs x episodes (the fold, C-aa's).
#      The crossed interval decides, as registered.
#    - A share is a probe's KL over the history-free control's on the same histories: 0 is the exact belief, 1 a latent
#      that says nothing. The agent's own histories differ between arms, so there each arm has its own control.
#
# 4. `reports` needs no torch. `returns` loads the two estimators' scripts for their interval functions, and torch with
#    them.
#
# Use (from the repository root, the GPU hidden; the output is the record):
#   D=reports/2026-12-21_representation_controls
#   CUDA_VISIBLE_DEVICES= .venv/bin/python $D/controls_readout.py frozen reports > $D/frozen_reports.log
# ==============================================================================

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy import stats

HERE = Path(__file__).resolve().parent
SWEEPS = Path("runs/sweeps")
PLAYS = Path("runs/interpretability/representation_controls")      # controls_regret_sum.py's and controls_checks.py's files
STORED = Path("runs/interpretability/review_checks")               # A2's and C-aa's files of the trained arms
SEEDS = tuple(range(10))
SETS = (12345, 20261127, 20261128, 20261129, 20261130)             # A2's episode sets
TIGER = {"frozen": "rust_tiger_frozen", "jepa": "rust_tiger_jepa", "decoder": "rust_tiger_decoder"}
FOLD = {"frozen": "rust_itiger_l1_frozen", "jepa": "rust_itiger_l1_jepa", "decoder": "rust_itiger_l1_decoder"}
SLOW = "rust_itiger_l1_slow_svreg"
PROBES = ("mlp/agent", "mlp/random", "linear/agent", "linear/random")
VARIABLES = {"other_node": "agent j's node", "physical": "the tiger's side"}
LAST_COLLECTIONS = 5                                               # C-af's diagnostics


def require(condition: bool, text: str) -> None:
    if not condition:
        raise SystemExit(f"not read: {text}")


def module(path: Path):
    """A script as a module (each runs its main() only as __main__)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def interval(values) -> tuple[float, float, float]:
    """Mean and Student-t 95% bounds over the per-seed values."""
    x = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def line(name: str, values, digits: int = 4) -> tuple[float, float, float]:
    mean, low, high = interval(values)
    print(f"  {name:<62} {mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]  per seed "
          f"{np.round(values, digits).tolist()}")
    return mean, low, high


# ---------------------------------------------------------------------------------------------------------------------
# The analysis reports.
# ---------------------------------------------------------------------------------------------------------------------

def load_reports(sweep: str, seeds) -> list[dict]:
    paths = [SWEEPS / sweep / f"seed{k}" / "analysis" / "report.json" for k in seeds]
    missing = [str(p) for p in paths if not p.exists()]
    require(not missing, f"{len(missing)} reports are missing, the first {missing[:1]}")
    return [json.loads(p.read_text()) for p in paths]


def check_same_analysis(arms: dict[str, list[dict]], returns, fields: tuple[str, ...]) -> None:
    """Section 2: one set of settings and one reference on one set of episodes over all arms and seeds."""
    first = next(iter(arms.values()))[0]
    for arm, reports in arms.items():
        for k, report in enumerate(reports):
            require(all(report[f] == first[f] for f in ("settings", *fields)), f"{arm}, report {k}: another analysis")
            require(returns(report)["optimal"] == returns(first)["optimal"], f"{arm}, report {k}: other episodes")


def check_untrained(reports: list[dict], stored: list[dict], arm: str) -> None:
    """Section 2: the untrained filter's probes on the random histories, against C-u.2's report of the same seed."""
    for k, (new, old) in enumerate(zip(reports, stored, strict=True)):
        for part in ("probes", "marginals"):
            for probe in ("linear/random", "mlp/random"):
                require(new["untrained"][part][probe] == old["untrained"][part][probe],
                        f"{arm}, report {k}: the untrained {part} {probe} differ from C-u.2's")


def check_frozen_filters() -> None:
    path = PLAYS / "frozen_filters.json"
    require(path.exists(), f"{path} is missing (controls_checks.py frozen)")
    checked = json.loads(path.read_text())
    for sweep in (TIGER["frozen"], FOLD["frozen"]):
        for k in SEEDS:
            best = SWEEPS / sweep / f"seed{k}" / "checkpoints" / "best.pt"
            require(checked.get(f"{sweep}/seed{k}") == hashlib.sha256(best.read_bytes()).hexdigest(),
                    f"{best} is not the file whose filter was checked")


def kl(report: dict, variable: str, probe: str, untrained: bool = False) -> float:
    return (report["untrained"] if untrained else report)["marginals"][probe][variable]["kl_mean"]


def share(report: dict, variable: str, probe: str, untrained: bool = False) -> float:
    return kl(report, variable, probe, untrained) / report["history_free"][probe.split("/")[1]][variable]["kl_mean"]


def difference(a: list[dict], b: list[dict], value) -> list[float]:
    return [value(x) - value(y) for x, y in zip(a, b, strict=True)]


def print_returns(arms: dict[str, list[dict]], returns, reference: str) -> None:
    print(f"  plain returns on the analysis's 512 episodes, minus the {reference} (one episode set: the regret sums decide)")
    for agent in ("learned_planner", "decoded_mlp", "decoded_linear"):
        gap = lambda r: returns(r)[agent]["mean"] - returns(r)["optimal"]["mean"]  # noqa: B023, E731
        for arm, reports in arms.items():
            line(f"  {agent}, {arm}", [gap(r) for r in reports], 3)
        for arm in ("jepa", "decoder"):
            line(f"  {agent}, {arm} minus frozen", difference(arms[arm], arms["frozen"], gap), 3)


def print_decisions(arms: dict[str, list[dict]], bounds) -> None:
    print("  decisions on the decoded belief, the agent's held-out histories")
    for probe in ("mlp/agent", "linear/agent"):
        for quantity in ("suboptimal_decision_rate", "regret_mean", "value_error_mean"):
            for arm, reports in arms.items():
                line(f"  {probe} {quantity}, {arm}", [bounds(r)[probe][quantity] for r in reports])


def frozen_reports() -> None:
    tiger = {arm: load_reports(sweep, SEEDS) for arm, sweep in TIGER.items()}
    fold = {arm: load_reports(sweep, SEEDS) for arm, sweep in FOLD.items()}
    fold_returns = lambda r: r["reference"]["returns"]  # noqa: E731
    check_frozen_filters()
    check_same_analysis(tiger, lambda r: r["returns"], ("optimal_value_b0",))
    check_same_analysis(fold, fold_returns, ("bracket",))
    for arm in ("jepa", "decoder"):
        check_untrained(fold["frozen"], fold[arm], "frozen")
    for k, report in enumerate(fold["frozen"]):
        same = (all(report["marginals"][p] == report["untrained"]["marginals"][p] for p in ("mlp/random", "mlp/agent"))
                and report["reference"]["probes"]["mlp/random"] == report["untrained"]["probes"]["mlp/random"])
        require(same, f"the fold, seed {k}: an MLP probe on the frozen filter differs from its untrained control")

    print("C-ae, the analysis reports: the frozen filter beside the trained arms (descriptive; Student-t 95% over ten "
          "training seeds). Every registered check passed.")
    print(f"\n=== canonical Tiger ({', '.join(TIGER.values())})")
    print_returns(tiger, lambda r: r["returns"], "optimal agent")
    print("  belief probes")
    for probe in PROBES:
        for metric in ("mean_l1", "mean_kl"):
            for arm, reports in tiger.items():
                line(f"  {probe} {metric}, {arm}", [r["probes"][probe][metric] for r in reports], 5)
    print_decisions(tiger, lambda r: r["bounds"])
    print(f"\n=== Interactive Tiger, level 1 ({', '.join(FOLD.values())})")
    print_returns(fold, fold_returns, "reference agent")
    print("  share of the history's information that the probe does not recover (section 3)")
    for variable, label in VARIABLES.items():
        for probe in PROBES:
            for arm, reports in fold.items():
                line(f"  {label}, {probe}, {arm}", [share(r, variable, probe) for r in reports], 3)
    print_decisions(fold, lambda r: r["reference"]["bounds"])


def slow_reports() -> None:
    choice = module(HERE / "slow_svreg_choice.py")
    what, weight, _, scores = choice.decide(SWEEPS)
    require(what == "chosen", "the choice of lambda is not finished")
    diverged = [k for k in SEEDS if (SWEEPS / SLOW / f"seed{k}" / "DIVERGED").exists()]
    seeds = [k for k in SEEDS if k not in diverged]
    require(len(seeds) > 1, "fewer than two seeds ended")
    for k in seeds:
        cfg = OmegaConf.load(SWEEPS / SLOW / f"seed{k}" / ".hydra" / "config.yaml")
        require((cfg.seed, cfg.model.representation, cfg.model.slow_svreg_weight, cfg.model.frozen_filter)
                == (k, "jepa", weight, False), f"seed {k} was not trained with the registered settings, lambda {weight:g}")
    arms = {"slow svreg": load_reports(SLOW, seeds), "jepa": load_reports(FOLD["jepa"], seeds),
            "decoder": load_reports(FOLD["decoder"], seeds)}
    check_same_analysis(arms, lambda r: r["reference"]["returns"], ("bracket",))
    for arm in ("jepa", "decoder"):
        check_untrained(arms["slow svreg"], arms[arm], "slow svreg")
    diagnostics = [_diagnostics(SWEEPS / SLOW / f"seed{k}", weight) for k in seeds]

    print(f"C-af, the analysis reports: Slow SVReg on Interactive Tiger level 1 ({SLOW}, lambda {weight:g}). Student-t 95% "
          f"over {len(seeds)} training seeds{f'; seeds {diverged} diverged and are not replaced' if diverged else ''}. "
          "Every registered check passed.")
    print("  the choice of lambda, share of agent j's node not recovered on random histories: "
          + ", ".join(f"{w:g} (seed {k}) {s:.3f}" for (w, k), s in sorted(scores.items())))

    gain = lambda variable, probe: lambda r: kl(r, variable, probe) - kl(r, variable, probe, True)  # noqa: E731
    print("\n=== PRIMARY: agent j's node, the agent's own histories, MLP probe, KL trained minus untrained")
    primary = gain("other_node", "mlp/agent")
    mean, low, high = line("  gain, slow svreg", [primary(r) for r in arms["slow svreg"]])
    others = {arm: line(f"  gain, {arm}", [primary(r) for r in arms[arm]])[0] for arm in ("jepa", "decoder")}
    if high < 0:
        print("  READING (registered): below zero. This recipe keeps information about agent j that the EMA recipe does not. "
              f"The statement is restricted to the EMA recipe. {100 * mean / others['decoder']:.0f}% of the decoder's gain.")
    else:
        print(f"  READING (registered): {'contains zero' if low <= 0 else 'above zero'}. The loss is not special to the EMA "
              f"recipe; both recipes are named, no other was tested. The interval's lower end, the most this one can have "
              f"gained: {low:+.4f} nats, {100 * low / others['decoder']:.0f}% of the decoder's gain.")
    for variable, label in VARIABLES.items():
        print(f"\n=== {label}, MLP probe")
        for source in ("agent", "random"):
            probe = f"mlp/{source}"
            for arm, reports in arms.items():
                line(f"  {source} histories, share not recovered, {arm}", [share(r, variable, probe) for r in reports], 3)
            line(f"  {source} histories, share not recovered, untrained filter",         # on this arm's own histories
                 [share(r, variable, probe, True) for r in arms["slow svreg"]], 3)
            for arm, reports in arms.items():
                line(f"  {source} histories, KL gain, {arm}", [gain(variable, probe)(r) for r in reports])
        for arm in ("jepa", "decoder"):
            line(f"  random histories, KL, slow svreg minus {arm}",
                 difference(arms["slow svreg"], arms[arm], lambda r: kl(r, variable, "mlp/random")))  # noqa: B023
    print("\n=== plain returns on the analysis's 512 episodes, minus the reference agent (the regret sum follows)")
    planner = lambda r: (r["reference"]["returns"]["learned_planner"]["mean"]  # noqa: E731
                         - r["reference"]["returns"]["optimal"]["mean"])
    for arm, reports in arms.items():
        line(f"  learned planner, {arm}", [planner(r) for r in reports], 3)
    print(f"\n=== diagnostics, mean over the last {LAST_COLLECTIONS} collections")
    for name in diagnostics[0]:
        line(f"  {name}", [d[name] for d in diagnostics])


def _diagnostics(run: Path, weight: float) -> dict[str, float]:
    """C-af's diagnostics from the run's own log of the loss terms."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    files = list((run / "tensorboard").glob("*"))
    require(len(files) == 1, f"{run} has {len(files)} event files")
    events = EventAccumulator(str(files[0]), size_guidance={"scalars": 0})
    events.Reload()
    last = lambda name: float(np.mean([e.value for e in events.Scalars(f"Train/loss_{name}")[-LAST_COLLECTIONS:]]))  # noqa: E731
    return {"floor over lambda (0 met, 1 collapsed)": last("variance_floor") / weight,
            "slowness ratio of the slow channels (1 white noise)": last("slowness") * weight,
            "prediction error, units of 0.5 squared": last("prediction")}


# ---------------------------------------------------------------------------------------------------------------------
# The regret sums.
# ---------------------------------------------------------------------------------------------------------------------

def crossed_reading(crossed: dict[str, float]) -> str:
    """C-ae's registered reading of a trained-minus-frozen difference."""
    if math.isnan(crossed["half"]):
        return "the crossed variance is estimated at or below zero: the Student-t interval over the seeds decides"
    low, high = crossed["mean"] - crossed["half"], crossed["mean"] + crossed["half"]
    if low > 0:
        return f"above zero: training the filter raises the return by {crossed['mean']:.3f} [{low:.3f}, {high:.3f}]"
    if high < 0:
        return "below zero: the frozen agent returns more; the trained filter is credited with no return on this domain"
    return ("contains zero: the return on this domain does not show that the filter has to be trained; the claim rests on "
            "the probes and the decoded decisions")


def tiger_table(folder: Path, sweep: str) -> dict[tuple[int, int], dict]:
    paths = {(k, e): folder / sweep / f"seed{k}_set{e}.json" for k in SEEDS for e in SETS}
    missing = [p for p in paths.values() if not p.exists()]
    require(not missing, f"{len(missing)} files of {sweep} are missing, the first {missing[:1]}")
    rows = {key: json.loads(p.read_text()) for key, p in paths.items()}
    require(all(r["episodes"] == 512 for r in rows.values()), f"{sweep}: a file of another size")
    return rows


def fold_arrays(folder: Path, arm: str, seeds) -> tuple[np.ndarray, list[dict]]:
    """The planner's regret sum X on set A, then set B: (runs, 768); and the files' meta data."""
    paths = [folder / "runs" / f"l1_{arm}_seed{k}.npz" for k in seeds]
    missing = [p for p in paths if not p.exists()]
    require(not missing, f"{len(missing)} files of the {arm} arm are missing, the first {missing[:1]}")
    files = [np.load(p) for p in paths]
    metas = [json.loads(str(f["meta"])) for f in files]
    for k, meta in zip(seeds, metas, strict=True):
        require(meta["episodes"] == {"A": 512, "B": 256, "fit": 512} and meta["set_b_planner_reproduced"] is True,
                f"{arm} seed {k}: another size, or set B was not reproduced")
    return np.stack([np.concatenate([f["A__planner__X"], f["B__planner__X"]]) for f in files]), metas


def frozen_returns() -> None:
    a2 = module(HERE.parent / "2026-12-10_review_checks" / "tiger_regret_sum.py")
    caa = module(HERE.parent / "2026-12-10_review_checks" / "itiger_counter_regret_sum.py")
    check_frozen_filters()
    tiger = {arm: tiger_table(PLAYS / "tiger_regret_sum" if arm == "frozen" else STORED / "regret_sum", sweep)
             for arm, sweep in TIGER.items()}
    for key in tiger["frozen"]:
        first = tiger["frozen"][key]
        require(all(rows[key]["v0"] == first["v0"]
                    and rows[key]["agents"]["optimal"]["return"] == first["agents"]["optimal"]["return"]
                    for rows in tiger.values()), f"Tiger, seed and set {key}: the arms were not played on the same episodes")
    fold, metas = {}, {}
    for arm in FOLD:
        folder = PLAYS / "counter_regret_sum" if arm == "frozen" else STORED / "counter_regret_sum"
        fold[arm], metas[arm] = fold_arrays(folder, arm, SEEDS)
    require(len({(m["counter"], m["analysis_seed"]) for arm in FOLD for m in metas[arm]}) == 1,
            "the fold: the arms were played against different counters or on other episodes")

    print("C-ae, PRIMARY: the learned planner at best.pt, trained minus frozen, by the regret sums (ten training seeds). "
          "The crossed interval decides.")
    print("\n=== canonical Tiger, A2's regret sum: the gap to the optimal agent (five episode sets of 512)")
    table = lambda arm, estimator: np.array([[tiger[arm][(k, e)]["agents"]["learned_planner"][estimator]  # noqa: E731
                                              for e in SETS] for k in SEEDS])
    for arm in TIGER:
        crossed = a2._crossed(table(arm, "regret_sum_gap"))
        print(f"  {arm} minus the optimal agent: {crossed['mean']:+.3f} [{crossed['mean'] - crossed['half']:+.3f}, "
              f"{crossed['mean'] + crossed['half']:+.3f}] crossed")
    for arm in ("jepa", "decoder"):
        for estimator, label in (("regret_sum_gap", "PRIMARY"), ("paired_gap", "plain paired return, beside it")):
            gap = table(arm, estimator) - table("frozen", estimator)
            crossed = a2._crossed(gap)
            print(f"  {arm} minus frozen, {label}: {crossed['mean']:+.3f} [{crossed['mean'] - crossed['half']:+.3f}, "
                  f"{crossed['mean'] + crossed['half']:+.3f}] crossed (df {crossed['df']:.1f})")
            line("    Student-t over the seeds", gap.mean(axis=1), 3)
            if estimator == "regret_sum_gap":
                print(f"    READING (registered): {crossed_reading(crossed)}")

    print("\n=== Interactive Tiger, level 1, C-aa's regret sum against the growl counter (768 episodes)")
    references = [np.load(STORED / "counter_regret_sum" / "references" / f"level1_set{s}.npz") for s in ("A", "B")]
    for other in ("counter", "reference"):
        baseline = np.concatenate([r[f"{other}__X"] for r in references])
        for arm in FOLD:
            print(f"  {arm} minus the {other} agent: {caa._both(fold[arm] - baseline[None, :])}")
    for arm in ("jepa", "decoder"):
        gap = fold[arm] - fold["frozen"]
        print(f"  {arm} minus frozen, PRIMARY: {caa._both(gap)}")
        print(f"    per seed {np.round(gap.mean(axis=1), 3).tolist()}")
        print(f"    READING (registered): {crossed_reading(caa._crossed(gap))}")


def slow_returns() -> None:
    caa = module(HERE.parent / "2026-12-10_review_checks" / "itiger_counter_regret_sum.py")
    seeds = [k for k in SEEDS if not (SWEEPS / SLOW / f"seed{k}" / "DIVERGED").exists()]
    slow, slow_meta = fold_arrays(PLAYS / "counter_regret_sum", "slow_svreg", seeds)
    jepa, jepa_meta = fold_arrays(STORED / "counter_regret_sum", "jepa", seeds)
    require(len({(m["counter"], m["analysis_seed"]) for m in slow_meta + jepa_meta}) == 1,
            "the two arms were played against different counters or on other episodes")
    print("C-af, the return: the learned planner by C-aa's regret sum on 768 episodes (it decides nothing; "
          f"{len(seeds)} training seeds)")
    print(f"  slow svreg minus jepa: {caa._both(slow - jepa)}")
    print(f"    per seed {np.round((slow - jepa).mean(axis=1), 3).tolist()}")
    references = [np.load(STORED / "counter_regret_sum" / "references" / f"level1_set{s}.npz") for s in ("A", "B")]
    for other in ("counter", "reference"):
        baseline = np.concatenate([r[f"{other}__X"] for r in references])
        print(f"  slow svreg minus the {other} agent: {caa._both(slow - baseline[None, :])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Readout of the representation controls (module header).")
    parser.add_argument("item", choices=("frozen", "slow-svreg"))
    parser.add_argument("part", choices=("reports", "returns"))
    args = parser.parse_args()
    {("frozen", "reports"): frozen_reports, ("frozen", "returns"): frozen_returns,
     ("slow-svreg", "reports"): slow_reports, ("slow-svreg", "returns"): slow_returns}[(args.item, args.part)]()


if __name__ == "__main__":
    main()
