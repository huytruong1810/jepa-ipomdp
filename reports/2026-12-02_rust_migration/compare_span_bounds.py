# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_span_bounds.py
# ==============================================================================
# THE SPAN BOUNDS IN TWO PASSES OVER THE VECTORS AGAINST THE PER-SET CALLS AND AGAINST python-final (MIGRATION PHASE 5)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question: does interpretability/error_bounds.py, now evaluated with domain/solver.py best_in_sets (one pass over
#    all the vector sets per belief array, beliefs in tiles; rust/ipomdp-core/src/solver.rs, section 4), report what
#    it reported before, and at what cost?
# 2. Inputs, the same for every implementation (built once on this tree and saved):
#    - canonical Tiger: the certified V* (tolerance 1e-3, prune epsilon 1e-6, the analysis's fixture) and its
#      per-action Q* sets (action_value_functions);
#    - level-1 Interactive Tiger: the reference sets of runs/benchmarks/rust/itiger_level1.pt (the vectors grouped by
#      action, each with the constant floor; experiments/interactive_analysis.py, reference_sets);
#    - belief pairs: the exact beliefs of 512 uniformly random episodes of 100 steps on the DEVELOPMENT simulator seed
#      12345 (51,200 beliefs), and as "decoded" beliefs each mixed with a Dirichlet(1) draw at a weight drawn
#      uniformly in [0, 0.3] (numpy default_rng([12345, 2]);
#      the random actions come from default_rng([12345, 1])), so the decoding errors spread over [0, 0.6] in L1 and some
#      decoded actions differ from the exact ones.
# 3. Three implementations of error_bounds on those inputs:
#    - "two passes": this tree's error_bounds;
#    - "per set": this tree, the formulation before this change (V and its maximiser, then every action set's Q and
#      maximiser, each by its own AlphaVectorSet call), written out below;
#    - "python-final": the tag's error_bounds, run in a subprocess with the tag's src/ first on PYTHONPATH (git
#      archive), so the two packages never share a module. Its AlphaVectorSet evaluated by torch matrix products.
# 4. Checks (tolerances fixed before the run):
#    a. two passes against per set: every field of the report EQUAL (the kernels are bit-identical; solver.rs,
#       section 4, and its unit test);
#    b. two passes against python-final: every float field within 1e-9 (absolute, or relative to the field's size
#       when above 1), the suboptimal-decision rate equal. The values come from other summation orders (BLAS against
#       sequential dot products), so a maximiser may differ at an exact tie; the fields read through spans would then
#       differ, which this check would show.
#    c. Seconds per error_bounds call of each implementation (python-final on one BLAS thread, this tree on
#       RAYON_NUM_THREADS, 4 unless set).
# 5. Usage (CPU only, under 2 GB, a few minutes, most of it python-final):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#          uv run python reports/2026-12-02_rust_migration/compare_span_bounds.py
# ==============================================================================

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "runs/benchmarks/rust/itiger_level1.pt"
EPISODES, STEPS, DEVELOPMENT_SEED = 512, 100, 12345
MAX_MIX = 0.3
TOLERANCE = 1e-9


def exact_beliefs(model) -> torch.Tensor:
    """Section 2: the exact beliefs of EPISODES uniformly random episodes on the development seed, (E * T, S)."""
    from ipomdp.domain import BatchedPOMDPEnv, belief_update
    env = BatchedPOMDPEnv(model, EPISODES, STEPS, DEVELOPMENT_SEED, torch.device("cpu"))
    env.reset()
    actions = np.random.default_rng([DEVELOPMENT_SEED, 1]).integers(model.num_actions, size=(STEPS, EPISODES))
    belief = model.initial_belief.expand(EPISODES, -1).clone()
    rows = []
    for t in range(STEPS):
        rows.append(belief)
        action = torch.from_numpy(actions[t])
        belief = belief_update(model, belief, action, env.step(action).observation)
    return torch.cat(rows)


def decoded_beliefs(exact: torch.Tensor) -> torch.Tensor:
    """Section 2: each exact belief mixed with a Dirichlet(1) draw at a weight uniform in [0, MAX_MIX]."""
    rng = np.random.default_rng([DEVELOPMENT_SEED, 2])
    noise = torch.from_numpy(rng.dirichlet(np.ones(exact.shape[1]), size=exact.shape[0]))
    weight = torch.from_numpy(rng.uniform(0.0, MAX_MIX, size=(exact.shape[0], 1)))
    return (1.0 - weight) * exact + weight * noise


def build_inputs(out: Path) -> None:
    """Section 2, on this tree; saved as plain tensors so that python-final can read them."""
    from ipomdp.domain import action_value_functions, build_tiger_pomdp, solve_infinite_horizon
    from ipomdp.domain.interactive import TIGER_LEVEL_ZERO_NOISE, nested_problem, tiger_growl_counters
    from ipomdp.domain.multiagent_tiger import Agent, build_multiagent_tiger
    from ipomdp.domain.tiger import TigerAction
    from ipomdp.experiments.interactive_analysis import InteractiveBenchmark, reference_sets
    cases = {}
    tiger = build_tiger_pomdp()
    solution = solve_infinite_horizon(tiger, tolerance=1e-3, prune_epsilon=1e-6)
    per_action = action_value_functions(tiger, solution.value_function, 1e-6)
    cases["tiger"] = (tiger, solution.value_function, per_action)
    fold = nested_problem(build_multiagent_tiger(0.95), Agent.I, 1, TIGER_LEVEL_ZERO_NOISE, 0.05, 0.5,
                          int(TigerAction.LISTEN), tiger_growl_counters()).pomdp
    value, per_action = reference_sets(InteractiveBenchmark.load(BENCHMARK), fold)
    cases["itiger_level1"] = (fold, value, per_action)
    payload = {}
    for name, (model, value, per_action) in cases.items():
        exact = exact_beliefs(model)
        payload[name] = {"discount": model.discount, "value": (value.vectors, value.actions),
                         "per_action": [(q.vectors, q.actions) for q in per_action],
                         "exact": exact, "decoded": decoded_beliefs(exact)}
    torch.save(payload, out)


def per_set_report(value, per_action, discount: float, true: torch.Tensor, decoded: torch.Tensor) -> dict:
    """Section 3, "per set": error_bounds as it was written before best_in_sets, one AlphaVectorSet call per set."""
    from ipomdp.interpretability.error_bounds import half_spans, lipschitz_constant
    q = lambda b: torch.stack([s.value(b) for s in per_action], dim=-1)       # noqa: E731
    l_v, l_q = lipschitz_constant(value), max(lipschitz_constant(s) for s in per_action)
    eps = (true - decoded).abs().sum(-1)
    value_error = (value.value(true) - value.value(decoded)).abs()
    q_true, chosen = q(true), q(decoded).argmax(-1)
    regret = q_true.max(-1).values - q_true.gather(1, chosen.unsqueeze(1)).squeeze(1)
    spans = half_spans(value)
    active = spans[value.maximiser(true)]
    local_value = torch.maximum(active, spans[value.maximiser(decoded)]) * eps
    best = q_true.argmax(-1)
    at_true = torch.stack([half_spans(s)[s.maximiser(true)] for s in per_action], dim=-1)
    at_decoded = torch.stack([half_spans(s)[s.maximiser(decoded)] for s in per_action], dim=-1)
    local_regret = (at_true.gather(1, best.unsqueeze(1)).squeeze(1)
                    + at_decoded.gather(1, chosen.unsqueeze(1)).squeeze(1)) * eps
    eps_max, eps_mean = float(eps.max()), float(eps.mean())
    return dict(lipschitz_value=l_v, lipschitz_q=l_q, belief_l1_mean=eps_mean, belief_l1_max=eps_max,
                value_error_bound_max=l_v * eps_max, value_error_max=float(value_error.max()),
                value_error_mean=float(value_error.mean()), value_error_bound_mean=l_v * eps_mean,
                regret_bound_max=2 * l_q * eps_max, regret_max=float(regret.max()), regret_mean=float(regret.mean()),
                regret_bound_mean=2 * l_q * eps_mean, suboptimal_decision_rate=float((regret > 1e-9).double().mean()),
                policy_loss_bound=2 * l_q * eps_max / (1.0 - discount),
                policy_loss_bound_mean=2 * l_q * eps_mean / (1.0 - discount),
                active_half_span_mean=float(active.mean()),
                value_error_bound_local_mean=float(local_value.mean()),
                value_error_bound_local_max=float(local_value.max()),
                regret_bound_local_mean=float(local_regret.mean()), regret_bound_local_max=float(local_regret.max()),
                policy_loss_bound_local_mean=float(local_regret.mean()) / (1.0 - discount))


def probe(inputs: Path, out: Path, with_per_set: bool) -> None:
    """error_bounds of whichever ipomdp package comes first on the path (and, on this tree, the per-set form)."""
    import ipomdp
    from ipomdp.domain import AlphaVectorSet
    from ipomdp.interpretability.error_bounds import error_bounds
    torch.set_num_threads(1)
    result = {"package": ipomdp.__file__}
    for name, case in torch.load(inputs, weights_only=False).items():
        value = AlphaVectorSet(*case["value"])
        per_action = [AlphaVectorSet(*pair) for pair in case["per_action"]]
        start = time.perf_counter()
        report = asdict(error_bounds(value, per_action, case["discount"], case["exact"], case["decoded"]))
        result[name] = {"report": report, "seconds": time.perf_counter() - start}
        if with_per_set:
            start = time.perf_counter()
            result[name]["per_set"] = per_set_report(value, per_action, case["discount"], case["exact"],
                                                     case["decoded"])
            result[name]["per_set_seconds"] = time.perf_counter() - start
        print(f"    {name}: {result[name]['seconds']:.2f} s", flush=True)
    torch.save(result, out)


def run_probe(label: str, inputs: Path, out: Path, pythonpath: str | None) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    env.setdefault("RAYON_NUM_THREADS", "4")
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    print(f"== probe: {label}", flush=True)
    flag = "--per-set" if pythonpath is None else "--no-per-set"
    subprocess.run([sys.executable, __file__, "--probe", str(inputs), str(out), flag], check=True, env=env)


def close(x: float, y: float) -> bool:
    return abs(x - y) <= TOLERANCE * max(1.0, abs(x), abs(y))


def compare(old: dict, new: dict, inputs: dict) -> bool:
    print(f"== python-final ({old['package']}) against this tree ({new['package']})")
    ok = True
    for name in inputs:
        two, per_set, final = new[name]["report"], new[name]["per_set"], old[name]["report"]
        unequal = [field for field in two if two[field] != per_set[field]]
        passed = not unequal
        print(f"  {'PASS' if passed else 'FAIL'} a. {name}: two passes against per set, {len(two)} fields "
              f"{'all equal' if passed else 'unequal: ' + ', '.join(unequal)}")
        ok &= passed
        gaps = {field: abs(two[field] - final[field]) for field in two}
        far = [field for field in two if not close(two[field], final[field])]
        rate = two["suboptimal_decision_rate"] == final["suboptimal_decision_rate"]
        passed = not far and rate
        worst = max(gaps, key=gaps.get)
        print(f"  {'PASS' if passed else 'FAIL'} b. {name}: two passes against python-final, largest difference "
              f"{gaps[worst]:.1e} ({worst}); suboptimal-decision rate {two['suboptimal_decision_rate']:.4f} / "
              f"{final['suboptimal_decision_rate']:.4f}" + (f"; beyond tolerance: {', '.join(far)}" if far else ""))
        ok &= passed
        k = inputs[name]["value"][0].shape[0]
        n = inputs[name]["exact"].shape[0]
        print(f"     {name}: K = {k} value vectors, {len(inputs[name]['per_action'])} action sets, N = {n} pairs; "
              f"belief L1 mean {two['belief_l1_mean']:.4f}, max {two['belief_l1_max']:.4f}; value error mean "
              f"{two['value_error_mean']:.4f} <= local {two['value_error_bound_local_mean']:.4f} <= global "
              f"{two['value_error_bound_mean']:.4f}")
        print(f"     c. seconds per call: python-final {old[name]['seconds']:.2f}, per set {new[name]['per_set_seconds']:.2f}, "
              f"two passes {new[name]['seconds']:.2f} (x{old[name]['seconds'] / new[name]['seconds']:.0f} against "
              f"python-final, x{new[name]['per_set_seconds'] / new[name]['seconds']:.1f} against per set)")
    return ok


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "--per-set")
        return
    torch.set_num_threads(1)
    commit = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], check=True, capture_output=True,
                            text=True).stdout.strip()
    print(f"commit {commit} (plus the working tree); development seed {DEVELOPMENT_SEED}")
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", "python-final", "src"], check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        inputs, old_file, new_file = Path(tmp) / "inputs.pt", Path(tmp) / "old.pt", Path(tmp) / "new.pt"
        build_inputs(inputs)
        run_probe("python-final", inputs, old_file, str(Path(tmp) / "src"))
        run_probe("this tree", inputs, new_file, None)
        ok = compare(torch.load(old_file, weights_only=False), torch.load(new_file, weights_only=False),
                     torch.load(inputs, weights_only=False))
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    print(f"exit {0 if ok else 1}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
