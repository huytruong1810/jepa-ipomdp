# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_ba_pomcp.py
# ==============================================================================
# BAYES-ADAPTIVE POMCP IN RUST AGAINST THE NUMPY IMPLEMENTATION OF python-final, IN DISTRIBUTION (MIGRATION PHASE 5)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question: does rust/ipomdp-core/src/ba_pomcp.rs (behind src/ipomdp/baselines/ba_pomcp.py) behave as the numpy
#    implementation of tag python-final, and at what cost? The two draw different random numbers (a keyed xoshiro
#    stream against a numpy Generator), so the comparison is in distribution: independent agents (seeds 0..n-1 in
#    each implementation), every statistic compared by a z score with the project's tolerance of 5 standard errors.
# 2. How: the same probe runs in two subprocesses, one on this tree and one on tag python-final (src/ extracted with
#    `git archive` and put first on PYTHONPATH), each on one numpy thread; the Rust side uses RAYON_NUM_THREADS
#    (4 unless set). The level-1 Interactive Tiger fold is built once on this tree (its tables equal python-final's
#    bit for bit, compare_bounds.py check d) and handed to both probes as tables.
# 3. Checks (tolerances fixed before the run: every |z| < 5):
#    A. Root decisions on the canonical Tiger with the point-mass prior (the true tables, 1e9 counts per row), the
#       EXPECTED_MDP rollout and 1,000 simulations, at the six beliefs of tests/test_ba_pomcp.py (P(tiger left) 0.5,
#       0.85, 0.15, 0.97, 0.03, 0.9999), SEEDS_A agents per belief: the frequency of each root action
#       (two-proportion z) and the mean root Q of each action (Welch z).
#    B. The same at b0 with the paper's prior (LISTEN's growl 5 / 3; the C-r Tiger arms), for both rollouts.
#    C. Belief updates: (i) the paper's prior, 2,000 particles, three updates (LISTEN, GROWL_LEFT): the share of
#       particles on TIGER_LEFT; (ii) the level-1 Interactive Tiger fold with the C-r "main" prior (T uninformed,
#       oriented O; ba_pomcp_baseline.py, section 2), 1,000 particles, one update (LISTEN, GROWL_LEFT|SILENCE): the share
#       of particles on each interactive state. Welch z per statistic over SEEDS_C agents.
#    D. Root decisions on the level-1 fold at b0 with the C-r "main" and "known_t" priors, EXPECTED_MDP, 1,000
#       simulations, 1,000 particles: action frequencies and mean root Q (SEEDS_D agents per prior).
#    E. Whole episodes (this tree only; python-final's are logged): the point-mass check of
#       reports/2026-10-19_eval_protocol/ba_pomcp_point_mass_check.py, 256 episodes of 100 steps at 1,000 simulations,
#       paired with the exact optimal agent. The Rust simulator draws other episodes than python-final's (phase 2), so
#       the two per-episode gaps (BA-POMCP minus optimal) are compared by Welch's z against the logged
#       -6.22 +- 3.27.
#    F. Seconds per decision and per update, python-final against Rust (one agent; and E's batch on the threads).
# 4. Usage (CPU only, under 1 GB, about 15 minutes, most of it python-final):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#          uv run python reports/2026-12-02_rust_migration/compare_ba_pomcp.py
# ==============================================================================

import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
POINT_MASS_LOG = ROOT / "reports/2026-10-19_eval_protocol/ba_pomcp_point_mass_check.log"
SEEDS_A, SEEDS_B, SEEDS_C, SEEDS_D = 200, 200, 100, 100
BELIEFS = (0.5, 0.85, 0.15, 0.97, 0.03, 0.9999)
SIMULATIONS, PARTICLES, HORIZON, CAP = 1000, 1000, 20, 1000
LISTEN, GROWL_LEFT = 0, 0
ORIENTED_TOTAL, ORIENTED_WEIGHT = 8.0, 5.0 / 14.0          # ba_pomcp_baseline.py, section 2
TOLERANCE = 5.0


def fold_tables() -> dict:
    """The level-1 fold of conf/env/itiger.yaml, as plain tensors (section 2)."""
    from ipomdp.domain.interactive import TIGER_LEVEL_ZERO_NOISE, nested_problem, tiger_growl_counters
    from ipomdp.domain.multiagent_tiger import Agent, build_multiagent_tiger
    from ipomdp.domain.tiger import TigerAction
    m = nested_problem(build_multiagent_tiger(0.95), Agent.I, 1, TIGER_LEVEL_ZERO_NOISE, 0.05, 0.5,
                       int(TigerAction.LISTEN), tiger_growl_counters()).pomdp
    return {"transition": m.transition, "observation": m.observation, "reward": m.reward,
            "initial_belief": m.initial_belief, "discount": m.discount, "state_names": list(m.state_names),
            "action_names": list(m.action_names), "observation_names": list(m.observation_names)}


def probe(inputs: Path, out: Path) -> None:
    """Sections A-D and F with whichever ipomdp package comes first on the path."""
    import ipomdp
    from ipomdp.baselines.ba_pomcp import BAPOMCPAgent, DirichletPrior, Rollout
    from ipomdp.domain import FinitePOMDP, build_tiger_pomdp
    torch.set_num_threads(1)
    t = torch.load(inputs, weights_only=False)
    fold = FinitePOMDP(t["transition"], t["observation"], t["reward"], t["initial_belief"], t["discount"],
                       tuple(t["state_names"]), tuple(t["action_names"]), tuple(t["observation_names"]))
    tiger = build_tiger_pomdp()
    point = DirichletPrior.from_model(tiger, 1e9, 1e9)
    paper = DirichletPrior.from_model(tiger, 1e6, 1e6).with_observation_counts(LISTEN, np.array([[5.0, 3.0],
                                                                                                [3.0, 5.0]]))
    known = DirichletPrior.from_model(fold, 1e6, 1e6)
    oriented = ORIENTED_TOTAL * (ORIENTED_WEIGHT * fold.observation.numpy()
                                 + (1.0 - ORIENTED_WEIGHT) / fold.num_observations)
    fold_priors = {"main": DirichletPrior(np.ones_like(known.transition), oriented),
                   "known_t": DirichletPrior(known.transition, oriented)}
    result: dict = {"package": ipomdp.__file__, "seconds": {}}

    def decisions(model, prior, rollout, belief, seeds, particles=PARTICLES):
        actions, values, seconds = [], [], 0.0
        for seed in range(seeds):
            agent = BAPOMCPAgent(model, prior, particles, SIMULATIONS, HORIZON, rollout, seed, CAP)
            if belief is not None:
                agent.redraw_states(belief)
            start = time.perf_counter()
            actions.append(agent.act(100))
            seconds += time.perf_counter() - start
            values.append(agent.root_values)
        return np.array(actions), np.array(values), seconds / seeds

    for p in BELIEFS:                                                                           # A
        a, v, s = decisions(tiger, point, Rollout.EXPECTED_MDP, np.array([p, 1.0 - p]), SEEDS_A)
        result[f"A.point_mass.p{p}"] = (a, v)
        result["seconds"][f"tiger decision, point mass, p {p}"] = s
    for rollout in (Rollout.EXPECTED_MDP, Rollout.UNIFORM):                                    # B
        a, v, s = decisions(tiger, paper, rollout, None, SEEDS_B)
        result[f"B.paper.{rollout.value}"] = (a, v)
        result["seconds"][f"tiger decision, paper prior, {rollout.value}"] = s
    shares, seconds = [], 0.0                                                                   # C (i)
    for seed in range(SEEDS_C):
        agent = BAPOMCPAgent(tiger, paper, 2000, 10, HORIZON, Rollout.UNIFORM, seed, CAP)
        start = time.perf_counter()
        for _ in range(3):
            agent.update(LISTEN, GROWL_LEFT)
        seconds += (time.perf_counter() - start) / 3
        shares.append([(agent.states == 0).mean()])
    result["C.tiger_updates"] = np.array(shares)
    result["seconds"]["tiger update, 2000 particles"] = seconds / SEEDS_C
    observation = fold.observation_names.index("GROWL_LEFT|SILENCE")
    histograms, seconds = [], 0.0                                                               # C (ii)
    for seed in range(SEEDS_C):
        agent = BAPOMCPAgent(fold, fold_priors["main"], PARTICLES, 10, HORIZON, Rollout.UNIFORM, seed, CAP)
        start = time.perf_counter()
        agent.update(LISTEN, observation)
        seconds += time.perf_counter() - start
        histograms.append(np.bincount(agent.states, minlength=fold.num_states) / agent.num_particles)
    result["C.fold_update"] = np.array(histograms)
    result["seconds"]["I-Tiger update, 1000 particles"] = seconds / SEEDS_C
    for name, prior in fold_priors.items():                                                     # D
        a, v, s = decisions(fold, prior, Rollout.EXPECTED_MDP, None, SEEDS_D)
        result[f"D.fold.{name}"] = (a, v)
        result["seconds"][f"I-Tiger decision, {name} prior"] = s
    torch.save(result, out)


def run_probe(label: str, inputs: Path, out: Path, pythonpath: str | None) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    env.setdefault("RAYON_NUM_THREADS", "4")
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    print(f"== probe: {label}", flush=True)
    start = time.time()
    subprocess.run([sys.executable, __file__, "--probe", str(inputs), str(out)], check=True, env=env)
    print(f"   {time.time() - start:.0f} s", flush=True)


def proportion_z(x1: np.ndarray, x2: np.ndarray) -> float:
    """Two-proportion z of boolean samples; 0 when both are constant and equal."""
    p1, p2, n1, n2 = x1.mean(), x2.mean(), len(x1), len(x2)
    pooled = (x1.sum() + x2.sum()) / (n1 + n2)
    if pooled in (0.0, 1.0):
        return 0.0
    return float((p1 - p2) / math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2)))


def welch_z(x1: np.ndarray, x2: np.ndarray) -> float:
    se = math.sqrt(x1.var(ddof=1) / len(x1) + x2.var(ddof=1) / len(x2))
    if se == 0.0:
        return 0.0 if x1.mean() == x2.mean() else math.inf
    return float((x1.mean() - x2.mean()) / se)


def decision_check(label: str, old: tuple, new: tuple, num_actions: int) -> bool:
    (a_old, v_old), (a_new, v_new) = old, new
    zs = [proportion_z(a_old == a, a_new == a) for a in range(num_actions)]
    zs += [welch_z(v_old[:, a], v_new[:, a]) for a in range(num_actions)]
    worst = max(abs(z) for z in zs)
    passed = worst < TOLERANCE
    freq = lambda a: "/".join(f"{(a == k).mean():.3f}" for k in range(num_actions))  # noqa: E731
    q = lambda v: "/".join(f"{x:.2f}" for x in v.mean(0))  # noqa: E731
    print(f"  {'PASS' if passed else 'FAIL'} {label}: action shares {freq(a_old)} (python-final) vs {freq(a_new)} "
          f"(Rust); mean root Q {q(v_old)} vs {q(v_new)}; largest |z| {worst:.2f}")
    return passed


def episodes_check() -> bool:
    """Section E on this tree, against the logged python-final result."""
    from ipomdp.baselines.ba_pomcp import BAPOMCPAgent, BAPOMCPBatch, DirichletPrior, Rollout
    from ipomdp.domain import BatchedPOMDPEnv, belief_update, build_tiger_pomdp, solve_infinite_horizon
    tiger = build_tiger_pomdp()
    episodes, steps, seed = 256, 100, 11
    text = POINT_MASS_LOG.read_text()
    match = re.search(r"gap ([-+]?[\d.]+) \+- ([\d.]+)", text)
    if match is None:
        raise ValueError(f"{POINT_MASS_LOG} does not hold the logged gap.")
    logged_gap, logged_se = float(match.group(1)), float(match.group(2))
    certified = solve_infinite_horizon(tiger, tolerance=1e-3, prune_epsilon=1e-6)
    point = DirichletPrior.from_model(tiger, 1e9, 1e9)

    def play(act, update):
        env = BatchedPOMDPEnv(tiger, episodes, steps, seed, torch.device("cpu"))
        env.reset()
        total = np.zeros(episodes)
        for t in range(steps):
            action = act(t)
            out = env.step(action)
            update(action, out.observation)
            total += tiger.discount ** t * out.reward.double().numpy()
        return total

    belief = [tiger.initial_belief.expand(episodes, -1).clone()]

    def optimal_update(action, observation):
        belief[0] = belief_update(tiger, belief[0], action, observation)
    optimal = play(lambda t: certified.value_function.greedy_action(belief[0]), optimal_update)
    agents = [BAPOMCPAgent(tiger, point, PARTICLES, SIMULATIONS, HORIZON, Rollout.EXPECTED_MDP, 10_000 + row, CAP)
              for row in range(episodes)]
    batch = BAPOMCPBatch(agents, steps)
    batch.reset(None)
    start = time.perf_counter()
    rust = play(lambda t: batch.act(), batch.update)
    seconds = time.perf_counter() - start
    gaps = rust - optimal
    gap, se = gaps.mean(), gaps.std(ddof=1) / math.sqrt(episodes)
    z = (gap - logged_gap) / math.sqrt(se ** 2 + logged_se ** 2)
    wrong = int((gaps < -50).sum())
    passed = abs(z) < TOLERANCE
    print(f"  {'PASS' if passed else 'FAIL'} E. point-mass episodes, 256 x 100 steps at 1,000 simulations: gap "
          f"(BA-POMCP - optimal) {gap:+.2f} +- {se:.2f} (Rust; {wrong} episodes lose more than 50) against the logged "
          f"{logged_gap:+.2f} +- {logged_se:.2f} (python-final, other episodes); z {z:+.2f}")
    print(f"     F. the 256 agents' play took {seconds:.0f} s on RAYON_NUM_THREADS="
          f"{os.environ.get('RAYON_NUM_THREADS', 'all')} ({seconds / (episodes * steps) * 1e3:.2f} ms per decision)")
    return passed


def compare(old: dict, new: dict) -> bool:
    print(f"== python-final ({old['package']}) against this tree ({new['package']})")
    ok = True
    for p in BELIEFS:
        ok &= decision_check(f"A. Tiger, point mass, P(left) {p}", old[f"A.point_mass.p{p}"], new[f"A.point_mass.p{p}"],
                             3)
    for rollout in ("expected_mdp", "uniform"):
        ok &= decision_check(f"B. Tiger, paper prior, b0, {rollout}", old[f"B.paper.{rollout}"],
                             new[f"B.paper.{rollout}"], 3)
    x_old, x_new = old["C.tiger_updates"][:, 0], new["C.tiger_updates"][:, 0]
    z = welch_z(x_old, x_new)
    passed = abs(z) < TOLERANCE
    # The exact posterior after three left growls under the 5 / 3 prior (Dirichlet-multinomial): (5 6 7) / (8 9 10)
    # against (3 4 5) / (8 9 10), i.e. 210 / 270 = 7 / 9. Rejection sampling is exact in law, so both means estimate it.
    print(f"  {'PASS' if passed else 'FAIL'} C. Tiger, three (LISTEN, GROWL_LEFT) updates: share on TIGER_LEFT "
          f"{x_old.mean():.4f} vs {x_new.mean():.4f} (z {z:+.2f}; the exact posterior is 7/9 = {7 / 9:.4f})")
    ok &= passed
    h_old, h_new = old["C.fold_update"], new["C.fold_update"]
    reached = [s for s in range(h_old.shape[1]) if h_old[:, s].any() or h_new[:, s].any()]
    zs = [welch_z(h_old[:, s], h_new[:, s]) for s in reached]
    passed = max(abs(z) for z in zs) < TOLERANCE
    print(f"  {'PASS' if passed else 'FAIL'} C. I-Tiger, main prior, one (LISTEN, GROWL_LEFT|SILENCE) update: the "
          f"share of particles on each of the {len(reached)} states reached; largest |z| {max(abs(z) for z in zs):.2f}")
    ok &= passed
    for name in ("main", "known_t"):
        ok &= decision_check(f"D. I-Tiger level 1, {name} prior, b0", old[f"D.fold.{name}"], new[f"D.fold.{name}"], 3)
    ok &= episodes_check()
    print("     F. seconds per call (python-final / Rust, one agent):")
    for name, seconds in old["seconds"].items():
        print(f"        {name}: {seconds:.4f} / {new['seconds'][name]:.4f} (x{seconds / new['seconds'][name]:.0f})")
    return ok


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    torch.set_num_threads(1)
    commit = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], check=True, capture_output=True,
                            text=True).stdout.strip()
    print(f"commit {commit} (plus the working tree); seeds A {SEEDS_A}, B {SEEDS_B}, C {SEEDS_C}, D {SEEDS_D} per "
          f"implementation")
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", "python-final", "src"], check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        inputs, old_file, new_file = Path(tmp) / "fold.pt", Path(tmp) / "old.pt", Path(tmp) / "new.pt"
        torch.save(fold_tables(), inputs)
        run_probe("this tree", inputs, new_file, None)
        run_probe("python-final", inputs, old_file, str(Path(tmp) / "src"))
        ok = compare(torch.load(old_file, weights_only=False), torch.load(new_file, weights_only=False))
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    print(f"exit {0 if ok else 1}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
