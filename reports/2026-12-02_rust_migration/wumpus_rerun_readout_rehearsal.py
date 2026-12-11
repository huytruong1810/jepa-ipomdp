# ABSOLUTE PATH: reports/2026-12-02_rust_migration/wumpus_rerun_readout_rehearsal.py
# ==============================================================================
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - wumpus_rerun_readout.py reads the Wumpus held-out rerun (C-v) once. Its --check runs only the set-1 code
#      (report()) on the stored C-o files. The crossed read (cv_crossed, crossed_row, show_reference,
#      learning_curves), C-v.5 and the write of readout.json would otherwise run for the first time at the one read.
#      A review of the C-v stages (2026-12-11) found a crash there that would have come after every held-out value
#      was printed: Welch's interval on a quantity that is constant in both designs (EPR's deaths).
#    - This script runs the whole read, at the real size (10 training seeds x 5 analysis sets x 512 games), on
#      synthetic files that hold no result of any run, and the readout's failure paths beside it.
#
# 2. The synthetic tree:
#    - Built under <root>/runs/ with the readout's own path functions, after a chdir to <root>: the readout's RUNS is
#      the relative path "runs", so nothing under the repository's runs/ is read or written.
#    - Every file the read opens, for both designs (the crossed rerun, and the stored C-o design that C-v.5 reads),
#      with the keys, shapes and dtypes of the real files: games.npz (per-game rows of the learned planner, the
#      heuristic and the random agent), report.json (checkpoint, its collection, the analysis seed; probes on set 1),
#      exact_play_*.npz (the rerun's files name their set and budget, the stored ones do not, as on disk), the exact
#      planners' games.npz, the baseline's games.npz and final.pt, main.log (the training log's evaluation lines),
#      median_constant.json.
#    - Degenerate cases on purpose: EPR never dies in either design (C-v.5's constant quantity; the crossed table of
#      EPR's deaths is all zero, where the crossed interval is NaN); latest.pt holds best.pt's collection on seeds
#      5-9 (the row-equality check runs) and another on seeds 10-14; seed 7's main.log holds a restarted sequence.
#    - The learned returns are 200 + a_seed + b_game + e with known standard deviations (SD_SEED, SD_GAME, SD_RES):
#      the crossed analysis must find the game effect much larger than the seed effect, which a transposed table
#      would reverse.
#
# 3. Runs (each must end as stated, or the script raises):
#    - a file missing: exit status 2, nothing on stdout;
#    - an EPR file of another set: exit status 3, nothing on stdout, the stderr line names the function that raised;
#    - an exception whose message holds a decimal number: exit status 3, nothing on stdout, the message withheld;
#    - the full read: exit status 0, readout.json with the crossed, set-1, stored and C-v.5 blocks, the raw return
#      left out of C-v.5, EPR's deaths reported as constant, seeds 5-9 found at best.pt's collection, the variance
#      components oriented; its wall time and peak RSS are printed (the read's cost at the real size).
#
# 4. Usage (CPU only, from the repository root; <root> must not exist, it is created and kept for inspection):
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-02_rust_migration/wumpus_rerun_readout_rehearsal.py <root>
# ==============================================================================

import argparse
import contextlib
import importlib.util
import io
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GAMES, STEPS, RECIPE_SIMS = 512, 50, 50
COINCIDING = tuple(range(5, 10))                   # latest.pt holds best.pt's collection on these seeds
RESTARTED = 7                                      # this seed's main.log holds a restarted sequence
SD_SEED, SD_GAME, SD_RES = 60.0, 300.0, 200.0      # section 2: the learned returns' generating components


def load_readout():
    spec = importlib.util.spec_from_file_location("wumpus_rerun_readout", HERE / "wumpus_rerun_readout.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def agent_rows(name: str, returns: np.ndarray) -> dict[str, np.ndarray]:
    return {f"{name}.return": returns, f"{name}.won": returns > 500.0, f"{name}.died": returns < -500.0}


def probes(rng: np.random.Generator) -> dict:
    def split() -> dict:
        return {"cell_accuracy": float(rng.uniform(0.6, 0.9)), "heading_accuracy": float(rng.uniform(0.8, 1.0)),
                "hazard_error": {"pit": float(rng.uniform(0.05, 0.2))}}
    return {"mlp_random": split(), "mlp_agent": split()}


def play_file(rng: np.random.Generator, analysis_seed: int | None, simulations: int) -> dict[str, np.ndarray]:
    """An exact_model_play.py output in which no game ends in a death (section 2); the stored files name no set."""
    rewards = rng.choice(np.array([-1.0, -1.0, -1.0, 999.0], dtype=np.float32), size=(GAMES, STEPS))
    won = (rewards > 0).any(axis=1)
    out = {"returns": rng.normal(400.0, 300.0, GAMES), "rewards": rewards,
           "actions": rng.integers(0, 5, size=(GAMES, STEPS)), "win_rate": float(won.mean()), "death_rate": 0.0,
           "unfinished_rate": float(1.0 - won.mean())}
    if analysis_seed is not None:
        out.update(analysis_seed=analysis_seed, simulations=simulations)
    return out


def build(readout, rng: np.random.Generator) -> None:
    """Section 2: every file of both designs, under the current directory's runs/."""
    sets, seeds = readout.SETS, readout.SEEDS
    seed_effect = {k: float(rng.normal(0.0, SD_SEED)) for k in seeds}
    for s in sets:
        common = {"reference_risk0.4.return": rng.normal(580.0, 300.0, GAMES),
                  "random.return": rng.normal(-420.0, 200.0, GAMES)}
        game_effect = rng.normal(0.0, SD_GAME, GAMES)
        for sims in (readout.FROZEN_SIMS, readout.EQUAL_BUDGET):
            save_npz(readout.exact_planner_file(s, sims), **common,
                     **agent_rows("exact_planner", rng.normal(494.0, 300.0, GAMES)))
        for k in seeds:
            learned = 200.0 + seed_effect[k] + game_effect + rng.normal(0.0, SD_RES, GAMES)
            best = {**common, **agent_rows("learned_planner", learned)}
            latest = best if k in COINCIDING else {**common, **agent_rows("learned_planner",
                                                                          learned + rng.normal(0.0, 50.0, GAMES))}
            for rows, is_latest, checkpoint, collection in ((best, False, "best.pt", 100 if k in COINCIDING else 85),
                                                            (latest, True, "final_retrain.pt", 100)):
                directory = readout.recipe_dir(k, s, is_latest)
                save_npz(directory / "games.npz", **rows)
                report = {"checkpoint": checkpoint, "checkpoint_collection": collection, "settings": {"seed": s}}
                if s == sets[0]:
                    report["probes"] = probes(rng)
                save_json(directory / "report.json", report)
            directory = readout.recipe_dir(k, s)
            save_npz(directory / "exact_play_EPR.npz", **play_file(rng, s, RECIPE_SIMS))
            for n in readout.LOW_BUDGETS:
                save_npz(directory / f"exact_play_learned_sims{n}.npz", **play_file(rng, s, n))
            save_npz(readout.baseline_dir(k, s) / "games.npz", **common,
                     **agent_rows("recurrent_dqn", rng.normal(60.0, 300.0, GAMES)),
                     **{"recurrent_dqn_final.return": rng.normal(40.0, 300.0, GAMES)})
    for k in seeds:
        lines = []
        sequences = [range(5, 45, 5), range(5, 105, 5)] if k == RESTARTED else [range(5, 105, 5)]
        for sequence in sequences:
            lines += [f"[2026-12-12 10:00:00,000][ipomdp][INFO] - collection {c}: greedy eval discounted return "
                      f"{rng.normal(150.0, 80.0):.2f} +- 30.00 (best 0.00), win_rate 0.100" for c in sequence]
        path = readout.RUNS / "sweeps" / readout.SWEEP / f"seed{k}" / "main.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        final = readout.RUNS / "baselines" / readout.BASELINE / f"seed{k}" / "final.pt"
        torch.save({"state": {}, "evaluations": [(c, float(rng.normal(50.0, 40.0))) for c in range(10, 210, 10)],
                    "best_collection": 100}, final)
    save_json(readout.RERUN.constants, {"mean_constant": {"pit": 0.21}, "median_constant": {"pit": 0.17}})
    stored = readout.STORED                                                  # set 1 of C-o, read by C-v.5
    common = {"reference_risk0.4.return": rng.normal(580.0, 300.0, GAMES),
              "random.return": rng.normal(-420.0, 200.0, GAMES)}
    save_npz(stored.exact_planner, **common, **agent_rows("exact_planner", rng.normal(494.0, 300.0, GAMES)))
    for k in seeds:
        directory = stored.recipe_dir(k)
        save_npz(directory / "games.npz", **common, **agent_rows("learned_planner", rng.normal(196.0, 400.0, GAMES)))
        save_json(directory / "report.json", {"checkpoint": "best.pt", "checkpoint_collection": 100,
                                              "settings": {"seed": sets[0]}, "probes": probes(rng)})
        save_npz(directory / "exact_play_EPR.npz", **play_file(rng, None, RECIPE_SIMS))
        save_npz(stored.baseline_dir(k) / "games.npz", **common,
                 **agent_rows("recurrent_dqn", rng.normal(60.0, 300.0, GAMES)))
    save_json(stored.constants, {"mean_constant": {"pit": 0.2}, "median_constant": {"pit": 0.16}})


def run(readout) -> tuple[int, str, str]:
    """The readout's main() without --check: (exit status, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    sys.argv = [str(HERE / "wumpus_rerun_readout.py")]
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            readout.main()
        except SystemExit as stop:
            code = stop.code if isinstance(stop.code, int) else 1
    return code, out.getvalue(), err.getvalue()


def expect(condition: bool, what: str) -> None:
    if not condition:
        raise RuntimeError(f"REHEARSAL FAILED: {what}")
    print(f"  ok: {what}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="a directory that does not exist yet")
    root = parser.parse_args().root.resolve()
    root.mkdir(parents=True)                       # raises if it exists: a rehearsal never reuses a tree
    readout = load_readout()
    os.chdir(root)
    began = time.time()
    build(readout, np.random.default_rng(20261211))
    print(f"synthetic tree under {root}/runs built in {time.time() - began:.0f} s", flush=True)
    output = readout.OUTPUT

    print("a file missing", flush=True)
    missing = readout.recipe_dir(readout.SEEDS[-1], readout.SETS[-1]) / f"exact_play_learned_sims{readout.LOW_BUDGETS[-1]}.npz"
    missing.rename(missing.with_suffix(".away"))
    code, out, err = run(readout)
    missing.with_suffix(".away").rename(missing)
    expect(code == 2 and out == "" and "missing" in err and not output.exists(), "exit 2, nothing printed, no readout.json")

    print("an EPR file of another set", flush=True)
    epr = readout.recipe_dir(readout.SEEDS[0], readout.SETS[0]) / "exact_play_EPR.npz"
    original = epr.read_bytes()
    with np.load(epr) as data:
        arrays = {key: data[key] for key in data.files}
    save_npz(epr, **{**arrays, "analysis_seed": readout.SETS[1]})
    code, out, err = run(readout)
    epr.write_bytes(original)
    expect(code == 3 and out == "" and "played" in err and not output.exists(),
           "exit 3, nothing printed, the stderr line names played()")

    print("an exception whose message holds a decimal number", flush=True)
    kept = readout._crossed

    def boom():
        raise ValueError("a value 231.25 that must not reach the log")
    readout._crossed = boom
    code, out, err = run(readout)
    readout._crossed = kept
    expect(code == 3 and out == "" and "withheld" in err and "231.25" not in err and not output.exists(),
           "exit 3, nothing printed, the message withheld")

    print("the full read", flush=True)
    began = time.time()
    code, out, err = run(readout)
    seconds = time.time() - began
    (root / "readout_rehearsal.log").write_text(out + ("\n--- stderr ---\n" + err if err else ""))
    expect(code == 0 and output.exists(), f"exit 0 and readout.json written (stderr: {err[-300:]!r})")
    result = json.loads(output.read_text())
    expect(set(result) == {"crossed", "set1", "stored", "rerun_minus_stored"}, "the four blocks of readout.json")
    expect("ours.return" not in result["rerun_minus_stored"], "the raw return left out of C-v.5")
    died = result["rerun_minus_stored"]["exact_model.died_pct"]
    expect(died["constant"] is True and died["lo"] is None, "EPR's deaths constant in both designs, no interval")
    expect("constant in both designs" in out, "the constant quantity printed as such")
    expect(result["crossed"]["latest.seeds_same_collection"] == list(COINCIDING),
           f"seeds {COINCIDING[0]}-{COINCIDING[-1]} found at best.pt's collection, their rows equal")
    row = result["crossed"]["ours.return"]
    print(f"  ours.return: sd seed {row['sd_seed']:.1f} (generated {SD_SEED:.0f}), game {row['sd_game']:.1f} "
          f"({SD_GAME:.0f}), residual {row['sd_res']:.1f} ({SD_RES:.0f}); df {row['df']:.1f}", flush=True)
    expect(abs(row["sd_game"] - SD_GAME) < 0.1 * SD_GAME and abs(row["sd_res"] - SD_RES) < 0.05 * SD_RES
           and 20.0 < row["sd_seed"] < 120.0, "the variance components oriented (seeds are rows, games columns)")
    expect(np.isnan(result["crossed"]["exact_model.died"]["lo"]), "the all-zero table's crossed interval is NaN")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"the full read took {seconds:.0f} s; peak RSS of this process {peak:.0f} MB; its output is in "
          f"{root / 'readout_rehearsal.log'}")
    print("REHEARSAL PASSED")


if __name__ == "__main__":
    main()
