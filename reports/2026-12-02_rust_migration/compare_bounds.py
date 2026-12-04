# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_bounds.py
# ==============================================================================
# THE RUST SOLVER, BOUNDS, POLICY GRAPHS AND FOLDS AGAINST THE NUMPY/TORCH ONES OF python-final (MIGRATION PHASE 4)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question (migration plan of 2026-12-02, phase 4, verification): do rust/ipomdp-core/src/{solver, lp, hsvi,
#    relaxation, policy_graph, interactive}.rs compute what domain/{solver, bounds, policy_graph, interactive,
#    multiagent_tiger, reduction}.py computed at tag python-final, and at what cost?
# 2. How: the same probe runs twice in subprocesses, once on this tree (the Rust core) and once on tag python-final,
#    whose src/ is extracted with `git archive` into a temporary directory and put first on PYTHONPATH (its domain
#    package is pure Python, so the two never share a module). Each probe saves its numbers and sets; this process
#    compares them. Both run on one numpy/BLAS thread (OMP_NUM_THREADS=1); the Rust side uses RAYON_NUM_THREADS
#    (4 unless set), as the machine's sharing rules allow.
# 3. Checks (tolerances fixed before the run):
#    a. Canonical Tiger, horizons 1-10: V_h(b0) of both against the references (1e-9); the same number of vectors per
#       horizon; the two Gamma_h within 1e-9 of each other in sup norm (computed exactly by the Rust LPs).
#    b. Canonical Tiger, certified infinite horizon (tolerance 1e-3, prune epsilon 1e-6, the slow tests' fixture): the
#       same number of iterations, V*(b0) within 1e-9 of each other and both within their bounds of 19.3713.
#    c. epsilon-pruning of 300 random vectors over 3 states at eps = 1e-9, 1e-2 and 1: both keep a subset within eps of
#       the full set (sup norm); whether the kept sets are the same is reported (an eps-pruned set is not unique; both
#       now seed W with numpy's default_rng(0) draws, solver.py, section 4, but the LPs differ).
#    d. Interactive Tiger, levels 1 and 2 (conf/env/itiger.yaml: j's controller extracted at 0.5, certified at 0.05):
#       the folds' digests equal (bit-equal tables), the level-0 controller's laws bit-equal, the controllers' exact
#       values within 1e-12, the level-0 bracket within 1e-9.
#    e. The information relaxation (bounds.py, section 5) on both folds, delays 0 and 1, with the corners as extra
#       roots: U(b0) within 1e-9 and the same number of enumerated beliefs.
#    f. Unseeded HSVI on the level-1 fold, 100 trials toward width 0.5 (hsvi_vector_bracket, a report every 10
#       trials): L(b0) and U(b0) within 1e-9 and the same number of vectors at every report. The searches are not
#       bit-identical (hsvi.rs, section 6); a near tie can make them part, which this check would show.
#    g. Speed of every step, python-final against Rust.
# 4. Usage (CPU only, under 1 GB, about 9 minutes, almost all of it python-final):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#          uv run python reports/2026-12-02_rust_migration/compare_bounds.py
# ==============================================================================

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TRIALS = 100
REPORT_EVERY = 10
DELAYS = (0, 1)
REFERENCE_VALUES = {1: -1.0, 2: -1.95, 3: 2.3098, 4: 1.7955442187, 5: 2.7630961931, 10: 6.6933684318}
V_STAR = 19.3713


def probe(out: Path) -> None:
    """Everything this comparison reads, computed by whichever ipomdp package comes first on the path."""
    import ipomdp
    from ipomdp.domain import build_tiger_pomdp, solve_finite_horizon, solve_infinite_horizon
    from ipomdp.domain.bounds import hsvi_vector_bracket, revealed_upper_bound
    from ipomdp.domain.interactive import TIGER_LEVEL_ZERO_NOISE, nested_problem, relaxation_reveal, tiger_growl_counters
    from ipomdp.domain.multiagent_tiger import Agent, build_multiagent_tiger
    from ipomdp.domain.solver import prune
    from ipomdp.domain.tiger import TigerAction
    from ipomdp.experiments.interactive_analysis import fold_digest

    torch.set_num_threads(1)
    result, timing = {"package": ipomdp.__file__}, {}

    def timed(name, call):
        start = time.perf_counter()
        value = call()
        timing[name] = time.perf_counter() - start
        print(f"    {name}: {timing[name]:.2f}s", flush=True)
        return value

    tiger = build_tiger_pomdp()
    gammas = timed("tiger, horizons 1-10", lambda: solve_finite_horizon(tiger, 10))
    result["tiger_finite"] = [(g.vectors, g.actions) for g in gammas]
    solution = timed("tiger, certified V* (1e-3)", lambda: solve_infinite_horizon(tiger, 1e-3, 1e-6))
    result["tiger_infinite"] = (solution.value_function.vectors, solution.value_function.actions,
                                solution.iterations, solution.error_bound)
    vectors = torch.randn(300, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    result["random_vectors"] = vectors
    for eps in (1e-9, 1e-2, 1.0):
        result[f"prune {eps}"] = timed(f"prune 300 x 3, eps {eps}", lambda: prune(vectors, torch.arange(300), eps))
    physics = build_multiagent_tiger(0.95)
    listen, doors = int(TigerAction.LISTEN), (int(TigerAction.OPEN_LEFT), int(TigerAction.OPEN_RIGHT))
    for level in (1, 2):
        problem = timed(f"level {level}: nested problem", lambda: nested_problem(
            physics, Agent.I, level, TIGER_LEVEL_ZERO_NOISE, 0.05, 0.5, listen, tiger_growl_counters()))
        m = problem.pomdp
        zero = problem.below[0]
        result[f"level {level}"] = {
            "states": m.num_states, "digest": fold_digest(m),
            "zero": (zero.controller.action_law, zero.controller.successor_law, zero.controller.initial_law,
                     zero.controller_value, zero.bracket.lower, zero.bracket.upper),
            "values": [rung.controller_value for rung in problem.below],
            "names": [rung.controller.node_names for rung in problem.below]}
        for delay in DELAYS:
            reveal, memory = relaxation_reveal(problem.interactive, delay, doors)
            relaxed = timed(f"level {level}: relaxation, delay {delay}", lambda: revealed_upper_bound(
                m, reveal, memory, extra_roots=torch.eye(m.num_states, dtype=torch.float64)))
            result[f"level {level} relaxation {delay}"] = (relaxed.upper, relaxed.values.numel(), relaxed.merge_slack,
                                                           relaxed.root_values)
        if level == 1:
            rows = []
            bracket = timed(f"level 1: HSVI, {TRIALS} trials", lambda: hsvi_vector_bracket(
                m, 0.5, TRIALS, every=REPORT_EVERY, report=lambda *row: rows.append(row)))
            result["hsvi"] = (rows, bracket.lower_vectors, bracket.actions)
    result["timing"] = timing
    torch.save(result, out)


def run_probe(name: str, out: Path, pythonpath: str | None) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    env.setdefault("RAYON_NUM_THREADS", "4")
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    print(f"== probe: {name}", flush=True)
    subprocess.run([sys.executable, __file__, "--probe", str(out)], check=True, env=env)


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    return ok


def compare(old: dict, new: dict) -> bool:
    from ipomdp.domain.solver import AlphaVectorSet, sup_norm_distance

    print(f"== python-final ({old['package']}) against Rust ({new['package']})")
    ok = True
    b0 = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    # a. Finite horizon.
    worst_ref, worst_gap, sizes = 0.0, 0.0, []
    for h in range(1, 11):
        sets = [AlphaVectorSet(*side["tiger_finite"][h - 1]) for side in (old, new)]
        if h in REFERENCE_VALUES:
            worst_ref = max(worst_ref, *(abs(float(s.value(b0)) - REFERENCE_VALUES[h]) for s in sets))
        worst_gap = max(worst_gap, sup_norm_distance(*sets))
        sizes.append((len(sets[0].vectors), len(sets[1].vectors)))
    ok &= check("a. Tiger V_h(b0), h = 1..10", worst_ref <= 1e-9, f"largest error to the references {worst_ref:.1e}")
    ok &= check("a. Tiger |Gamma_h|", all(x == y for x, y in sizes), f"(python-final, Rust) per horizon {sizes}")
    ok &= check("a. Tiger Gamma_h", worst_gap <= 1e-9, f"largest sup-norm distance between the two {worst_gap:.1e}")
    # b. Certified infinite horizon.
    (ov, oa, oi, ob), (nv, na, ni, nb) = old["tiger_infinite"], new["tiger_infinite"]
    old_v, new_v = (float(AlphaVectorSet(v, a).value(b0)) for v, a in ((ov, oa), (nv, na)))
    ok &= check("b. Tiger certified V*", oi == ni and abs(old_v - new_v) <= 1e-9
                and abs(old_v - V_STAR) <= ob + 5e-5 and abs(new_v - V_STAR) <= nb + 5e-5,
                f"iterations {oi} / {ni}, V*(b0) {old_v:.10f} / {new_v:.10f}, bounds {ob:.3e} / {nb:.3e}")
    # c. Pruning.
    full = AlphaVectorSet(new["random_vectors"], torch.arange(300))
    for eps in (1e-9, 1e-2, 1.0):
        kept = [side[f"prune {eps}"] for side in (old, new)]
        gaps = [sup_norm_distance(full, AlphaVectorSet(*k)) for k in kept]
        same = kept[0][0].shape == kept[1][0].shape and torch.equal(kept[0][0], kept[1][0])
        ok &= check(f"c. prune, eps {eps}", all(-1e-12 <= g <= eps + 1e-12 for g in gaps),
                    f"kept {len(kept[0][0])} / {len(kept[1][0])} vectors, sup-norm loss {gaps[0]:.2e} / "
                    f"{gaps[1]:.2e}, {'the same set' if same else 'different sets'}")
    # d. Folds and controllers.
    for level in (1, 2):
        o, n = old[f"level {level}"], new[f"level {level}"]
        ok &= check(f"d. level {level} fold", o["digest"] == n["digest"] and o["states"] == n["states"],
                    f"{n['states']} states, digest {n['digest'][:16]} ({'equal' if o['digest'] == n['digest'] else 'DIFFERENT: ' + o['digest'][:16]})")
        laws_equal = all(torch.equal(x, y) for x, y in zip(o["zero"][:3], n["zero"][:3]))
        values = max(abs(x - y) for x, y in zip(o["values"], n["values"]))
        bracket = max(abs(o["zero"][4] - n["zero"][4]), abs(o["zero"][5] - n["zero"][5]))
        ok &= check(f"d. level {level} controllers", laws_equal and values <= 1e-12 and bracket <= 1e-9
                    and o["names"] == n["names"],
                    f"level-0 laws {'bit-equal' if laws_equal else 'DIFFERENT'} ({n['zero'][0].shape[0]} nodes), "
                    f"values {[round(v, 6) for v in n['values']]} (largest difference {values:.1e}), level-0 bracket "
                    f"[{n['zero'][4]:.6f}, {n['zero'][5]:.6f}] (difference {bracket:.1e})")
        # e. Relaxation.
        for delay in DELAYS:
            (ou, ok_beliefs, os_, _), (nu, nk, ns, _) = (old[f"level {level} relaxation {delay}"],
                                                        new[f"level {level} relaxation {delay}"])
            ok &= check(f"e. level {level} relaxation, delay {delay}", abs(ou - nu) <= 1e-9 and ok_beliefs == nk,
                        f"U(b0) {ou:.10f} / {nu:.10f}, beliefs {ok_beliefs} / {nk}, merge slack {os_:.1e} / {ns:.1e}")
    # f. HSVI.
    (orows, ovec, oact), (nrows, nvec, nact) = old["hsvi"], new["hsvi"]
    worst = max(max(abs(x[1] - y[1]), abs(x[2] - y[2])) for x, y in zip(orows, nrows))
    counts = all(x[0] == y[0] and x[3] == y[3] for x, y in zip(orows, nrows)) and len(orows) == len(nrows)
    same = ovec.shape == nvec.shape and torch.equal(oact, nact) and float((ovec - nvec).abs().max()) <= 1e-9
    ok &= check(f"f. level-1 HSVI, {TRIALS} trials", counts and worst <= 1e-9,
                f"L(b0) {nrows[-1][1]:.6f}, U(b0) {nrows[-1][2]:.4f}, {nrows[-1][3]} vectors; largest difference of "
                f"the bounds over {len(nrows)} reports {worst:.1e}; final vectors {'equal to 1e-9' if same else 'DIFFERENT'}")
    # g. Speed.
    print("  g. speed (python-final, one numpy thread / Rust, RAYON_NUM_THREADS "
          f"{os.environ.get('RAYON_NUM_THREADS', '4')}):")
    for name, seconds in old["timing"].items():
        print(f"     {name}: {seconds:.2f}s / {new['timing'][name]:.2f}s ({seconds / new['timing'][name]:.0f}x)")
    return ok


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]))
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
