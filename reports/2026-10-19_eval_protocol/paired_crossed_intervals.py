# ABSOLUTE PATH: reports/2026-10-19_eval_protocol/paired_crossed_intervals.py
# ==============================================================================
# THE PAIRED GAPS OF C-x AND C-s.2 WITH A CROSSED SEEDS x EPISODES INTERVAL BESIDE THE REGISTERED ONE
# (post hoc: written 2026-12-12, after both were read, on the internal review's advice of that day; PROTOCOL
# "C-x and C-s.2, post hoc: crossed seeds x episodes intervals")
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why. Every run of a campaign, and every training seed of ours, plays the same 256 paired episodes of simulator
#    seed 11. The registered interval (Student-t over the per-run means) treats those episodes as fixed: it says how
#    far the mean gap would move with other runs on THESE episodes, not how far it would move on another draw of 256
#    episodes. cx_post_hoc.py (section 3) estimated the second component; this script puts it into an interval.
# 2. The interval. Runs (rows) and episodes (columns) are two crossed random factors without replication. The
#    function is C-q.9's (`_crossed` of reports/2026-11-15_interpretability/tiger_reanalysis.py, loaded by path; that
#    module defines constants and functions only), applied to the runs x 256 table of per-episode gaps:
#    variance of the grand mean (MS_run + MS_episode - MS_residual) / (runs x episodes), Student-t with
#    Satterthwaite's df. Episodes are independent within a set (each episode row has its own keyed streams), so the
#    episode factor has 255 df, where five sets of episodes would give it 4: the argument of the internal review's
#    comment 3 on C-v, which made the crossed seeds x games interval C-v's cited one.
#    Its episode component, divided by sqrt(256), is the standard deviation with which one set moves the mean gap.
#    cx_post_hoc.py's estimate of it subtracts the whole within-episode variance over runs (run effect included), this
#    one only the residual mean square, so the two differ slightly.
# 3. The gaps.
#    - Ours: learned minus reference per episode, from the paired files (paired_seed11.npz). C-x's four sweeps (Tiger
#      and the Interactive Tiger at level 1, migrated code) and C-s.2's two (level 1, the Python code, other episodes,
#      the first benchmark file).
#    - BA-POMCP: C-x's arms, from their evaluation files (returns and episode rows), minus the reference agent's return
#      on that episode, as in cx_post_hoc.py. C-r's arms are left out: the paper cites the migrated campaign only.
# 4. Checks, all before anything is printed:
#    - the reference agent's returns are identical across a sweep's paired files;
#    - ours: the per-seed means and the Student-t interval reproduce the paired readout's (printed to 3 decimals, so
#      within 6e-4);
#    - BA-POMCP: the per-run means reproduce the campaign readout's.
# 5. CPU, seconds; prints only. Nothing registered changes, and the registered interval stays printed first.
#
# Use (from the repository root; the GPU hidden):
#   CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-10-19_eval_protocol/paired_crossed_intervals.py \
#       > reports/2026-10-19_eval_protocol/paired_crossed_intervals.log
# ==============================================================================

import importlib.util
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
SWEEPS, BA = Path("runs/sweeps"), Path("runs/baselines/ba_pomcp_rust")
RUNS, CHUNKS, EPISODES = 10, 8, 256
OURS = {  # (label, sweep, its paired readout log)
    "tiger": [("C-x ours, JEPA", "rust_tiger_jepa", "rust_tiger_jepa_paired_readout.log"),
              ("C-x ours, decoder", "rust_tiger_decoder", "rust_tiger_decoder_paired_readout.log")],
    "itiger": [("C-x ours, JEPA", "rust_itiger_l1_jepa", "rust_itiger_l1_jepa_paired_readout.log"),
               ("C-x ours, decoder", "rust_itiger_l1_decoder", "rust_itiger_l1_decoder_paired_readout.log"),
               ("C-s.2 ours, JEPA (Python code)", "itiger_l1_jepa", "e1_l1_jepa_paired_readout.log"),
               ("C-s.2 ours, decoder (Python code)", "itiger_l1_decoder", "e1_l1_decoder_paired_readout.log")],
}
ARMS = {"tiger": ("main", "matched", "uniform", "weak"), "itiger": ("main", "known_t")}
NAMES = {"tiger": "Tiger, gap to the exact optimal agent", "itiger": "Interactive Tiger level 1, gap to the reference agent"}


def _load_crossed():
    """Section 2: C-q.9's function, by path."""
    path = Path("reports/2026-11-15_interpretability/tiger_reanalysis.py")
    spec = importlib.util.spec_from_file_location("tiger_reanalysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._crossed


def student(per_run: np.ndarray) -> tuple[float, float]:
    """The registered interval: Student-t 95% over the per-run means."""
    n = len(per_run)
    return float(per_run.mean()), float(stats.t.ppf(0.975, n - 1) * per_run.std(ddof=1) / math.sqrt(n))


def ours_table(sweep: str, log: str) -> tuple[np.ndarray, np.ndarray]:
    """Section 3 and 4: the seeds x episodes gaps of one sweep, checked against its paired readout."""
    files = [np.load(SWEEPS / sweep / f"seed{k}" / "paired_seed11.npz") for k in range(RUNS)]
    reference = files[0]["reference"]
    if any(not np.array_equal(f["reference"], reference) for f in files) or len(reference) != EPISODES:
        raise RuntimeError(f"{sweep}: the reference agent's returns differ between the paired files")
    gaps = np.stack([f["learned"] - f["reference"] for f in files])
    line = next(l for l in (HERE / log).read_text().splitlines() if l.startswith(f"ours ({SWEEPS / sweep},"))
    found = re.search(r"(-?\d+\.\d+) \[([-+]?\d+\.\d+), ([-+]?\d+\.\d+)\] \(Student-t over 10 seeds\); "
                      r"per seed \[([^\]]+)\]", line)
    logged = np.array([float(x) for x in found.group(4).split(",")])
    mean, half = student(gaps.mean(axis=1))
    if (not np.allclose(gaps.mean(axis=1), logged, atol=6e-4)
            or abs(mean - float(found.group(1))) > 6e-4
            or abs(mean - half - float(found.group(2))) > 6e-4 or abs(mean + half - float(found.group(3))) > 6e-4):
        raise RuntimeError(f"{sweep}: the paired files do not reproduce {log}")
    return gaps, reference


def ba_table(domain: str, arm: str, reference: np.ndarray, logged: np.ndarray) -> np.ndarray:
    """Section 3 and 4: the runs x episodes gaps of one C-x arm, checked against the campaign readout."""
    gaps = np.full((RUNS, EPISODES), np.nan)
    for run in range(RUNS):
        for chunk in range(CHUNKS):
            part = np.load(BA / domain / arm / f"run{run}_eval{chunk}.npz")
            gaps[run, part["rows"]] = part["returns"] - reference[part["rows"]]
    if np.isnan(gaps).any() or not np.allclose(gaps.mean(axis=1), logged, atol=6e-4):
        raise RuntimeError(f"{domain}/{arm}: the evaluation files do not reproduce the readout's per-run gaps")
    return gaps


def row(label: str, gaps: np.ndarray, crossed) -> tuple[str, dict]:
    mean, half = student(gaps.mean(axis=1))
    c = crossed(gaps)
    if math.isnan(c["half"]):
        text = "crossed: variance of the grand mean estimated at or below 0"
    else:
        text = (f"crossed seeds x episodes [{c['mean'] - c['half']:+8.3f}, {c['mean'] + c['half']:+8.3f}] "
                f"(+-{c['half']:.3f}, Satterthwaite df {c['df']:.0f}; {c['half'] / half:5.1f} x the registered half-width)")
    return (f"  {label:34s} gap {mean:+9.3f}; registered (Student-t over the {RUNS} runs) [{mean - half:+8.3f}, "
            f"{mean + half:+8.3f}] (+-{half:.3f}); {text}\n  {'':34s} components: sd run {c['sd_run']:.3f}, sd episode "
            f"{c['sd_set']:.2f} (one set of {EPISODES}: {c['sd_set'] / math.sqrt(EPISODES):.3f}), sd residual "
            f"{c['sd_res']:.2f}"), c


def main() -> None:
    crossed = _load_crossed()
    found = {}
    for domain in ARMS:                                 # section 4: every check before anything is printed
        logs = dict(re.findall(r"^(\w+/\w+): return .*?per run \[([^\]]+)\]",
                               (HERE / f"ba_pomcp_{domain}_readout_rust.log").read_text(), flags=re.M))
        cx_reference = None
        for label, sweep, log in OURS[domain]:
            gaps, reference = ours_table(sweep, log)
            found[(domain, label)] = gaps
            if sweep.startswith("rust_"):
                if cx_reference is not None and not np.array_equal(reference, cx_reference):
                    raise RuntimeError(f"{domain}: C-x's sweeps disagree on the reference agent's returns")
                cx_reference = reference
        for arm in ARMS[domain]:
            logged = np.array([float(x) for x in logs[f"{domain}/{arm}"].split(",")])
            found[(domain, f"C-x BA-POMCP {arm}")] = ba_table(domain, arm, cx_reference, logged)
    print("Paired gaps of C-x and C-s.2: the registered interval and, beside it, the crossed seeds x episodes interval "
          "(post hoc; C-q.9's function; checks passed: the files reproduce every readout's per-run values)")
    contains = []
    for domain in ARMS:
        print(f"\n{NAMES[domain]}, per episode, on the {EPISODES} paired episodes of simulator seed 11")
        for (d, label), gaps in found.items():
            if d != domain:
                continue
            text, c = row(label, gaps, crossed)
            print(text)
            if domain == "itiger" and "ours" in label and not math.isnan(c["half"]):
                contains.append(f"{label}: {'contains 0' if abs(c['mean']) <= c['half'] else 'excludes 0'}")
    print("\nInteractive Tiger, ours: does the crossed interval contain 0?  " + "; ".join(contains))


if __name__ == "__main__":
    main()
