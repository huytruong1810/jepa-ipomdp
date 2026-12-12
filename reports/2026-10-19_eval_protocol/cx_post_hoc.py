# ABSOLUTE PATH: reports/2026-10-19_eval_protocol/cx_post_hoc.py
# ==============================================================================
# C-x POST HOC DIAGNOSTICS: THE BA-POMCP CAMPAIGN ON THE MIGRATED CODE AGAINST C-r, AND THE EPISODE-SET NOISE
# (written after C-x was read on 2026-12-12, not registered; PROTOCOL "C-x result", section "Post hoc")
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. The learned listening model of every Tiger run, read from the runs' agent files (observation counts, one table
#    per particle). The accuracy of a particle is its posterior mean of P(o = s | s, LISTEN), averaged over the two
#    states. C-r's diagnostics found its one catastrophic run of the weak prior at the MIRRORED model (0.148 on every
#    particle): with rewards unobserved, a weakly oriented prior can tip into the mirror image and lock in. This
#    checks the catastrophic runs of C-x the same way.
# 2. C-x minus C-r per arm: Welch's test on the per-run gaps, parsed from the two campaigns' readout logs (the
#    numpy campaign's agents are numpy objects that the Rust agent refuses, so its logs are the record). The
#    migrated simulator draws other episodes from simulator seed 11 (the optimal agent scores 20.071 on C-x's
#    episodes and 22.375 on C-r's), so the two campaigns are not paired.
# 3. The episode-set noise that a Student-t interval over runs leaves out. Every run of a campaign, and every seed of
#    ours, plays the same 256 episodes, so the part of the per-episode gap common to all runs is shared by all of
#    them and drops out of the spread over runs. Its variance is estimated as the variance over episodes of the
#    per-episode mean over runs, minus the run noise left in that mean (the mean over episodes of the variance over
#    runs, divided by the number of runs), floored at 0. Its square root over sqrt(256) is the standard deviation
#    with which one set of 256 episodes moves the mean gap. A difference between two campaigns on two sets carries
#    sqrt(2) times it, beside the runs' own Welch standard error. BA-POMCP's per-episode gaps come from its
#    evaluation files (returns and episode rows, minus the reference agent's return on that episode); ours from the
#    paired files (learned minus reference, per episode). Each run's mean gap is checked against the readout's
#    per-run value first, so the rows are known to line up.
# 4. CPU, a few seconds; prints only. It reads C-x's and C-r's readout logs, C-x's evaluation and paired files and
#    the agents' observation counts: nothing that changes or extends a registered quantity.
#
# Use (from the repository root; the GPU hidden):
#   CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-10-19_eval_protocol/cx_post_hoc.py \
#       > reports/2026-10-19_eval_protocol/cx_post_hoc.log
# ==============================================================================

import pickle
import re
from pathlib import Path

import numpy as np
from scipy import stats

from ipomdp.domain.tiger import TigerAction

HERE = Path(__file__).resolve().parent
CX, CR = Path("runs/baselines/ba_pomcp_rust"), "_rust"
ARMS = {"tiger": ("main", "matched", "uniform", "weak"), "itiger": ("main", "known_t")}
OURS = {"tiger": ("rust_tiger_jepa", "rust_tiger_decoder"), "itiger": ("rust_itiger_l1_jepa", "rust_itiger_l1_decoder")}
RUNS, CHUNKS, EPISODES = 10, 8, 256


def per_run(log: Path) -> dict[str, np.ndarray]:
    """Section 2: '<domain>/<arm>: ... per run [...]' lines of a campaign readout."""
    found = re.findall(r"^(\w+/\w+): return .*?per run \[([^\]]+)\]", log.read_text(), flags=re.M)
    return {key: np.array([float(x) for x in values.split(",")]) for key, values in found}


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(a.mean() - b.mean()), float(np.sqrt(va + vb)), float(df), float(stats.t.ppf(0.975, df))


def set_sd(gaps: np.ndarray) -> float:
    """Section 3: runs x episodes per-episode gaps -> the standard deviation one episode set adds to the mean gap."""
    mean = gaps.mean(axis=0)
    run_noise = gaps.var(axis=0, ddof=1).mean() / gaps.shape[0]
    return float(np.sqrt(max(mean.var(ddof=1) - run_noise, 0.0) / gaps.shape[1]))


def main() -> None:
    listen = int(TigerAction.LISTEN)
    print("1. Tiger: learned listening accuracy per run (particle mean, min, max; truth 0.85)")
    for arm in ARMS["tiger"]:
        rows = []
        for run in range(RUNS):
            with open(CX / "tiger" / arm / f"run{run}_agent.pkl", "rb") as handle:
                counts = pickle.load(handle).observation_counts[:, listen]          # (K, S, Z)
            accuracy = np.stack([counts[:, s, s] / counts[:, s].sum(-1) for s in range(counts.shape[1])], 1).mean(1)
            rows.append((round(float(accuracy.mean()), 3), round(float(accuracy.min()), 3), round(float(accuracy.max()), 3)))
        print(f"   {arm:8s} {rows}")

    cx_logs = {d: per_run(HERE / f"ba_pomcp_{d}_readout{CR}.log") for d in ARMS}
    cr_logs = {d: per_run(HERE / f"ba_pomcp_{d}_readout.log") for d in ARMS}
    sds = {}
    print("\n3. The episode-set standard deviation of each mean gap (component common to all runs), C-x")
    for domain, arms in ARMS.items():
        reference = np.load(Path("runs/sweeps") / OURS[domain][0] / "seed0" / "paired_seed11.npz")["reference"]
        for arm in arms:
            gaps = np.full((RUNS, EPISODES), np.nan)
            for run in range(RUNS):
                for chunk in range(CHUNKS):
                    part = np.load(CX / domain / arm / f"run{run}_eval{chunk}.npz")
                    gaps[run, part["rows"]] = part["returns"] - reference[part["rows"]]
            logged = cx_logs[domain][f"{domain}/{arm}"]
            if np.isnan(gaps).any() or not np.allclose(gaps.mean(axis=1), logged, atol=6e-4):
                raise RuntimeError(f"{domain}/{arm}: the evaluation files do not reproduce the readout's per-run gaps")
            sds[f"{domain}/{arm}"] = set_sd(gaps)
            print(f"   BA-POMCP {domain}/{arm:8s} gap {gaps.mean():+9.3f}; per-episode sd {gaps.std(ddof=1):6.2f}; "
                  f"episode-set sd {sds[f'{domain}/{arm}']:.3f}")
        for sweep in OURS[domain]:
            files = [np.load(Path("runs/sweeps") / sweep / f"seed{k}" / "paired_seed11.npz") for k in range(RUNS)]
            if any(not np.array_equal(f["reference"], reference) for f in files):
                raise RuntimeError(f"{sweep}: the reference agent's returns differ between the paired files")
            gaps = np.stack([f["learned"] - f["reference"] for f in files])
            print(f"   ours {sweep:24s} gap {gaps.mean():+9.3f}; per-episode sd {gaps.std(ddof=1):6.2f}; episode-set sd "
                  f"{set_sd(gaps):.3f}; reference agent {reference.mean():.3f} per episode")

    print("\n2. C-x minus C-r per arm (Welch on the per-run gaps; not paired: other episodes), and the difference in "
          "standard deviations once the episode set's noise is counted for both campaigns (section 3)")
    for domain, arms in ARMS.items():
        for arm in arms:
            key = f"{domain}/{arm}"
            d, se, df, t = welch(cx_logs[domain][key], cr_logs[domain][key])
            total = np.sqrt(se ** 2 + 2 * sds[key] ** 2)
            print(f"   {key:16s} {d:+8.3f} [{d - t * se:+8.3f}, {d + t * se:+8.3f}] (Welch, {df:4.1f} df, p "
                  f"{2 * stats.t.sf(abs(d) / se, df):.3f}); with the episode sets: {d / total:+.2f} sd")
    weak = {name: logs["tiger"]["tiger/weak"] for name, logs in (("C-x", cx_logs), ("C-r", cr_logs))}
    print("   weak prior without its catastrophic runs (gap above -100): "
          + "; ".join(f"{name} {v[v > -100].mean():+.3f} over {int((v > -100).sum())} runs" for name, v in weak.items()))


if __name__ == "__main__":
    main()
