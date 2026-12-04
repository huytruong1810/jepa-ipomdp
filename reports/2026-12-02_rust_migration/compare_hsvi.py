# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_hsvi.py
# ==============================================================================
# THE RUST HSVI AGAINST python-final's AFTER CHECK f OF compare_bounds.py FAILED: WHERE THE TWO SEARCHES PART, AND
# WHETHER THEY ARE THE SAME ALGORITHM (MIGRATION PHASE 4)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why this script exists: compare_bounds.py, check f (fixed before its run), required the unseeded level-1
#    searches of the two implementations to agree within 1e-9 at every report over 100 trials. They did not: the
#    largest difference was 0.37 and the final vectors differ (compare_bounds.log). This script was written after
#    that failure, to find its cause and to test the claim check f stood for, and is reported as such.
# 2. Part A, where the searches part (the level-1 fold, trial 1):
#    - Width 0.5, as check f. python-final's trial-1 descent is replayed with the margin of every decision: the
#      action is the upper bound's argmax, the observation the argmax of the probability-weighted excess gap
#      (bounds.py, section 4). Trial 1's descent reads only the initial bounds, so the replay is the trial.
#    - Rust's trial 1 is run, and its stored points (every belief where U improved) show which branches it took. The
#      first depth whose python-final belief is not among them is where the paths part; the script prints the margin
#      of python-final's observation choice one level above, and which sibling Rust's points hold.
#    - Expected from rust/ipomdp-core/src/hsvi.rs, section 6: two observations whose weighted excesses are equal in
#      exact arithmetic, by the fold's left-right symmetry right after the tiger is reset, and differ by about an ulp
#      in each implementation's floating point. Each implementation then takes its own first maximiser.
# 3. Part B, the same algorithm where nothing is tied: random POMDPs with dense rows (Dirichlet(1) transition and
#    observation rows, rewards uniform on [-10, 10], a Dirichlet(1) initial belief, gamma 0.95; one model with a third
#    of the transition and observation entries set to 0), so that no two decisions tie exactly. Both implementations
#    run hsvi_vector_bracket for TRIALS trials toward width EPSILON with a report after every trial. Pass: every
#    report agrees (the same vector count, L(b0) and U(b0) within 1e-9) and the final vectors, actions and successor
#    pointers agree (vectors within 1e-9).
# 4. Part C, the level-1 searches as two valid runs: both run 100 trials (as check f did) and report every 10. Both
#    brackets are proofs; the script prints them side by side and the mean of L(b0)_Rust - L(b0)_python-final over
#    the reports, as a description. Nothing is claimed from it beyond "neither is a bug of the other" (parts A, B).
# 5. Usage (CPU only, under 1 GB, about 6 minutes, almost all of it python-final):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#          uv run python reports/2026-12-02_rust_migration/compare_hsvi.py
# ==============================================================================

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EPSILON = 0.05
TRIALS = 40
LEVEL_ONE_EPSILON = 0.5
LEVEL_ONE_TRIALS = 100
LEVEL_ONE_EVERY = 10
# (seed, states, actions, observations, fraction of zero entries)
RANDOM_MODELS = ((1, 4, 3, 3, 0.0), (2, 6, 3, 4, 0.0), (3, 8, 4, 4, 0.0), (4, 12, 3, 5, 0.0), (5, 10, 3, 4, 1 / 3))


def random_model(seed: int, s: int, a: int, o: int, zeros: float):
    """A random dense (or sparsified) POMDP with no symmetry (section 3), drawn identically in both probes."""
    from ipomdp.domain.pomdp import FinitePOMDP

    rng = np.random.default_rng(seed)

    def rows(shape):
        table = rng.dirichlet(np.ones(shape[-1]), size=shape[:-1])
        if zeros:
            table = table * (rng.random(table.shape) >= zeros)
            dead = table.sum(-1) == 0
            table[dead, rng.integers(0, shape[-1], size=int(dead.sum()))] = 1.0
            table = table / table.sum(-1, keepdims=True)
        return torch.from_numpy(table)

    transition, observation = rows((a, s, s)), rows((a, s, o))
    reward = torch.from_numpy(rng.uniform(-10.0, 10.0, size=(a, s)))
    initial = torch.from_numpy(rng.dirichlet(np.ones(s)))
    return FinitePOMDP(transition, observation, reward, initial, 0.95, tuple(f"s{i}" for i in range(s)),
                       tuple(f"a{i}" for i in range(a)), tuple(f"o{i}" for i in range(o)))


def level_one():
    from ipomdp.domain.interactive import TIGER_LEVEL_ZERO_NOISE, nested_problem, tiger_growl_counters
    from ipomdp.domain.multiagent_tiger import Agent, build_multiagent_tiger
    from ipomdp.domain.tiger import TigerAction

    physics = build_multiagent_tiger(0.95)
    return nested_problem(physics, Agent.I, 1, TIGER_LEVEL_ZERO_NOISE, 0.05, 0.5, int(TigerAction.LISTEN),
                          tiger_growl_counters()).pomdp


def first_trial_python_final(model) -> dict:
    """Part A on python-final: the trial-1 descent with every decision's margin (its _SeededHSVI, unseeded)."""
    from ipomdp.domain import bounds

    search = bounds._SeededHSVI(model, None, None, None)
    span = (search.R.max() - search.R.min()) / (1 - search.gamma)
    search.max_depth = int(np.ceil(np.log(LEVEL_ONE_EPSILON / span) / np.log(search.gamma))) + 1
    belief, threshold, depth, steps = model.initial_belief.numpy(), LEVEL_ONE_EPSILON, 0, []
    while search.upper(belief[None])[0] - search.lower(belief[None])[0] > threshold and depth <= search.max_depth:
        probs, posteriors = search.children(belief)
        q = search.upper_q(belief, probs, posteriors)
        a = int(q.argmax())
        gaps = search.upper(posteriors[a]) - search.lower(posteriors[a])
        excess = np.where(probs[a] > 0, probs[a] * (gaps - threshold / search.gamma), -np.inf)
        o = int(excess.argmax())
        steps.append({"belief": belief, "action": a, "observation": o, "excess": excess, "posteriors": posteriors[a]})
        if excess[o] <= 0:
            break
        belief, threshold, depth = posteriors[a, o], threshold / search.gamma, depth + 1
    return {"steps": steps}


def first_trial_rust(model) -> dict:
    """Part A on the Rust core: trial 1 and the points it stored."""
    from ipomdp import _core

    search = _core.Hsvi(model.native, LEVEL_ONE_EPSILON)
    search.trial(LEVEL_ONE_EPSILON)
    return {"points": search.state()["points"].reshape(-1, model.num_states).copy()}


def probe(out: Path, rust: bool) -> None:
    """Everything this comparison reads, computed by whichever ipomdp package comes first on the path."""
    import ipomdp
    from ipomdp.domain.bounds import hsvi_vector_bracket

    torch.set_num_threads(1)
    result = {"package": ipomdp.__file__}
    fold = level_one()
    result["first trial"] = first_trial_rust(fold) if rust else first_trial_python_final(fold)
    for spec in RANDOM_MODELS:
        rows = []
        bracket = hsvi_vector_bracket(random_model(*spec), EPSILON, TRIALS, every=1,
                                      report=lambda *row: rows.append(row))
        result[spec] = (rows, bracket.lower_vectors, bracket.actions, bracket.successors)
    rows = []
    hsvi_vector_bracket(fold, LEVEL_ONE_EPSILON, LEVEL_ONE_TRIALS, every=LEVEL_ONE_EVERY,
                        report=lambda *row: rows.append(row))
    result["level 1"] = rows
    torch.save(result, out)


def run_probe(name: str, out: Path, pythonpath: str | None) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    env.setdefault("RAYON_NUM_THREADS", "4")
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    print(f"== probe: {name}", flush=True)
    subprocess.run([sys.executable, __file__, "--probe", str(out), "rust" if pythonpath is None else "python-final"],
                   check=True, env=env)


def compare(old: dict, new: dict) -> bool:
    print(f"== python-final ({old['package']}) against Rust ({new['package']})")
    ok = True
    # A. Where the level-1 searches part.
    steps, points = old["first trial"]["steps"], new["first trial"]["points"]
    near = lambda b: float(np.abs(points - b).max(axis=1).min())                   # noqa: E731
    print("  A. level-1 fold, trial 1 (python-final's descent; is each belief among Rust's stored points?)")
    for depth, step in enumerate(steps):
        top = np.sort(step["excess"])[::-1]
        print(f"     depth {depth}: action {step['action']}, observation {step['observation']} (margin over the next "
              f"{top[0] - top[1]:.1e}); distance to Rust's points {near(step['belief']):.1e}")
        if near(step["belief"]) > 1e-12:
            above = steps[depth - 1]
            tied = np.flatnonzero(np.abs(above["excess"] - above["excess"].max()) <= 1e-12 * abs(above["excess"].max()))
            held = [int(o) for o in tied if near(above["posteriors"][o]) <= 1e-12]
            print(f"     -> the paths part here. One level up, python-final took observation {above['observation']}; "
                  f"observations within a relative 1e-12 of its excess: {tied.tolist()}; Rust's points hold the "
                  f"child of {held}")
            ok &= len(tied) > 1 and above["observation"] not in held and len(held) == 1
            break
    else:
        print("     the paths do not part in trial 1")
    # B. Random POMDPs without ties.
    for spec in RANDOM_MODELS:
        (orows, ovec, oact, osucc), (nrows, nvec, nact, nsucc) = old[spec], new[spec]
        counts = len(orows) == len(nrows) and all(x[0] == y[0] and x[3] == y[3] for x, y in zip(orows, nrows))
        worst = max(max(abs(x[1] - y[1]), abs(x[2] - y[2])) for x, y in zip(orows, nrows))
        final = (ovec.shape == nvec.shape and torch.equal(oact, nact) and torch.equal(osucc, nsucc)
                 and float((ovec - nvec).abs().max()) <= 1e-9)
        passed = counts and worst <= 1e-9 and final
        ok &= passed
        print(f"  {'PASS' if passed else 'FAIL'} B. random POMDP (seed {spec[0]}, S {spec[1]}, A {spec[2]}, "
              f"O {spec[3]}, zeros {spec[4]:.2f}): {len(nrows)} trials, {nrows[-1][3]} vectors, "
              f"L(b0) {nrows[-1][1]:.6f}, U(b0) {nrows[-1][2]:.6f}; largest difference of the bounds over every "
              f"trial {worst:.1e}; vector counts "
              f"{'equal' if counts else 'DIFFERENT'}; final vectors, actions, successors "
              f"{'equal' if final else 'DIFFERENT'}")
    # C. The level-1 searches side by side.
    print(f"  C. level-1 fold, unseeded, width {LEVEL_ONE_EPSILON}: (trial, L(b0), U(b0), vectors), "
          "python-final / Rust")
    for x, y in zip(old["level 1"], new["level 1"]):
        print(f"     {x[0]:4d}  L {x[1]:.6f} / {y[1]:.6f}   U {x[2]:.4f} / {y[2]:.4f}   K {x[3]} / {y[3]}")
    gaps = [y[1] - x[1] for x, y in zip(old["level 1"], new["level 1"])]
    print(f"     L(b0) Rust - python-final over the reports: mean {np.mean(gaps):+.4f}, range [{min(gaps):+.4f}, "
          f"{max(gaps):+.4f}]")
    return ok


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]), sys.argv[3] == "rust")
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", "python-final", "src"], check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        old_file, new_file = Path(tmp) / "old.pt", Path(tmp) / "new.pt"
        run_probe("python-final", old_file, str(Path(tmp) / "src"))
        run_probe("Rust (this tree)", new_file, None)
        ok = compare(torch.load(old_file, weights_only=False), torch.load(new_file, weights_only=False))
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
