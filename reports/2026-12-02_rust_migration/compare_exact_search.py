# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_exact_search.py
# ==============================================================================
# THE EXACT SEARCH MODEL IN RUST: NATIVE SEARCH AGAINST THE PYTHON-DRIVEN SEARCH, EXPANSIONS AGAINST python-final
# (MIGRATION PHASE 5)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question: does the exact model of a finite POMDP in Rust (rust/ipomdp-core/src/exact_model.rs) expand beliefs
#    as the torch ExactSearchModel of tag python-final did; does the native search (TreeSearch.search_exact) build
#    exactly the trees that the Python-driven search builds through the same expansions; and what does it save?
# 2. Models (names as printed):
#    - tiger_v3 and tiger_zero: the canonical Tiger with the solver's V_3 leaves and with zero leaves;
#    - tiger_exact_listen: Tiger whose LISTEN hears the true side surely, so that certain beliefs meet
#      zero-probability observations (the rule that their child is the predicted distribution);
#    - itiger1_* and itiger2_*: the level-1 and level-2 I-Tiger folds (26 and 14 states, |O| = 6; built as
#      experiments/interactive_analysis.py builds them), with zero leaves and with 40 random leaf vectors (any finite
#      vectors exercise the leaf evaluation; the benchmark sets' 50,000+ vectors would only make the run slow).
#    Beliefs: 512 per model from a fixed stream (Dirichlet(0.5) draws, a quarter of them with entries zeroed and
#    renormalised, plus b0 and the corners of the simplex).
# 3. Checks (fixed before the run):
#    a. Native against stepwise: per model, 5 roots (b0 and four of the beliefs), budgets 1, 16 and 200, root noise 0
#       and 0.25, pruning 0 and 0.1 (folds: 0.05, below 1/|O|), temperatures 0 and 1, three searches in a row per
#       planner: policies, root visit counts and Q values, depth statistics, pruned mass and every node of the
#       exported trees equal (Python ==, i.e. bit for bit on finite floats), and the planners' random states equal.
#    b. Expansions against python-final (a probe on the tag: src/ extracted with `git archive`, first on PYTHONPATH;
#       it builds its FinitePOMDP from this tree's tables, which equal its own folds bit for bit, README phase 4):
#       rewards, probabilities, children and leaf values of the 512 beliefs per model agree within 1e-12.
#    c. The greedy planning agent with V_3 leaves at N = 128 (planner_budget.py's largest budget) on 64 Tiger
#       episodes of 100 steps: python-final's mean discounted return and this tree's (native) agree within 5
#       standard errors (independent episodes and trees: the simulators and search streams differ). A sanity check
#       of the decisions; the budget curve itself is planner_budget.py's.
#    d. Seconds (python-final on one torch thread; Rust on RAYON_NUM_THREADS): one expand of 4,096 beliefs; one
#       search of 64 roots x 100 simulations (tiger_v3 and itiger1_zero): python-final's tree, this tree driven from
#       Python, native; the play of check c: python-final, this tree driven from Python, native.
# 4. Usage (CPU only, under 1 GB, a few minutes):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 \
#          uv run python reports/2026-12-02_rust_migration/compare_exact_search.py
# ==============================================================================

import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")
NUM_BELIEFS, BELIEF_SEED = 512, 12348          # development stream
TOLERANCE = 1e-12
PLAY_EPISODES, PLAY_STEPS, PLAY_SIMULATIONS, PLAY_SEED = 64, 100, 128, 12349
TIMING_ROOTS, TIMING_SIMULATIONS, TIMING_BELIEFS = 64, 100, 4096


class Stepwise:
    """A pass-through wrapper: not an ExactSearchModel, so BeliefTreeSearch drives it step by step from Python
    (planning/mcts.py, section 4) with the same expansions."""

    def __init__(self, inner):
        self.inner = inner
        self.num_actions, self.num_observations, self.discount = inner.num_actions, inner.num_observations, inner.discount

    def initial_states(self, batch_size, initial_observations):
        return self.inner.initial_states(batch_size, initial_observations)

    def update(self, states, actions, observations):
        return self.inner.update(states, actions, observations)

    def expand(self, states):
        return self.inner.expand(states)


def median_seconds(call, repeats: int) -> float:
    call()
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        runs.append(time.perf_counter() - start)
    return statistics.median(runs)


def play(pomdp, leaf, stepwise: bool) -> tuple[np.ndarray, float]:
    """Discounted returns of the greedy planning agent (check c) and the seconds of the play."""
    from ipomdp.agents import PlanningAgent
    from ipomdp.domain import BatchedPOMDPEnv
    from ipomdp.planning import BeliefTreeSearch, ExactSearchModel
    model = ExactSearchModel(pomdp, leaf, CPU)
    model = Stepwise(model) if stepwise else model
    agent = PlanningAgent(model, BeliefTreeSearch(model, PLAY_SIMULATIONS, 1.25, 0.3, 0.0, seed=0), PLAY_EPISODES,
                          temperature=0.0, seed=0, device=CPU)
    env = BatchedPOMDPEnv(pomdp, PLAY_EPISODES, PLAY_STEPS, PLAY_SEED, CPU)
    start = time.perf_counter()
    env.reset()
    agent.reset(None)
    returns = torch.zeros(PLAY_EPISODES, dtype=torch.float64)
    for t in range(PLAY_STEPS):
        action = agent.act()
        out = env.step(action)
        agent.update(action, out.observation)
        returns += pomdp.discount ** t * out.reward.double()
    return returns.numpy(), time.perf_counter() - start


def search_seconds(model, roots, stepwise: bool) -> float:
    from ipomdp.planning import BeliefTreeSearch
    planner = BeliefTreeSearch(Stepwise(model) if stepwise else model, TIMING_SIMULATIONS, 1.25, 0.3, 0.25, seed=0)
    return median_seconds(lambda: planner.search(roots, 1.0), 5)


def probe(path: Path) -> None:
    """Runs on tag python-final (section 3b and d): its expansions of the recorded beliefs and its timings."""
    from ipomdp.domain import AlphaVectorSet, FinitePOMDP
    from ipomdp.planning import ExactSearchModel
    torch.set_num_threads(1)
    data = torch.load(path, weights_only=False)
    out: dict = {"expansions": {}, "seconds": {}}
    built = {}
    for name, m in data["models"].items():
        pomdp = FinitePOMDP(**m["tables"])
        leaf = None if m["vectors"] is None else AlphaVectorSet(m["vectors"], m["actions"])
        model = ExactSearchModel(pomdp, leaf, CPU)
        built[name] = (pomdp, leaf, model)
        e = model.expand(m["beliefs"])
        out["expansions"][name] = (e.rewards, e.observation_probs, e.next_states, e.next_values)
    for name in ("tiger_v3", "itiger1_zero"):
        pomdp, leaf, model = built[name]
        beliefs = data["timing_beliefs"][name]
        out["seconds"][("expand", name)] = median_seconds(lambda: model.expand(beliefs), 5)
        out["seconds"][("search", name)] = search_seconds(model, beliefs[:TIMING_ROOTS], stepwise=False)
        print(f"   python-final: {name}: expand {out['seconds'][('expand', name)] * 1e3:.1f} ms, search "
              f"{out['seconds'][('search', name)] * 1e3:.1f} ms", flush=True)
    pomdp, leaf, _ = built["tiger_v3"]
    returns, seconds = play(pomdp, leaf, stepwise=False)
    out["play"] = (returns, seconds)
    print(f"   python-final: play {seconds:.1f} s", flush=True)
    torch.save(out, path.with_suffix(".out"))


def models() -> dict:
    """Section 2: name -> (FinitePOMDP, AlphaVectorSet or None)."""
    from omegaconf import OmegaConf

    from ipomdp.domain import AlphaVectorSet, FinitePOMDP, build_tiger_pomdp, solve_finite_horizon
    from ipomdp.experiments.interactive_analysis import interactive_problem
    tiger = build_tiger_pomdp()
    listen = FinitePOMDP(transition=tiger.transition, observation=torch.stack([torch.eye(2, dtype=torch.float64)] * 3),
                         reward=tiger.reward, initial_belief=tiger.initial_belief, discount=tiger.discount,
                         state_names=tiger.state_names, action_names=tiger.action_names,
                         observation_names=tiger.observation_names)
    found = {"tiger_v3": (tiger, solve_finite_horizon(tiger, 3)[-1]), "tiger_zero": (tiger, None),
             "tiger_exact_listen": (listen, None)}
    rng = np.random.default_rng(BELIEF_SEED)
    env_cfg = OmegaConf.load(ROOT / "conf" / "env" / "itiger.yaml").env
    for level in (1, 2):
        env_cfg.level = level
        fold = interactive_problem(env_cfg).pomdp
        vectors = torch.from_numpy(rng.uniform(-100.0, 100.0, (40, fold.num_states)))
        found[f"itiger{level}_zero"] = (fold, None)
        found[f"itiger{level}_random40"] = (fold, AlphaVectorSet(vectors, torch.zeros(40, dtype=torch.int64)))
    return found


def beliefs_for(pomdp, count: int, rng: np.random.Generator) -> torch.Tensor:
    """Section 2: b0, the corners, then Dirichlet(0.5) draws, a quarter of them with entries zeroed."""
    s = pomdp.num_states
    rows = [pomdp.initial_belief.numpy(), *np.eye(s)]
    while len(rows) < count:
        b = rng.dirichlet(np.full(s, 0.5))
        if rng.uniform() < 0.25:
            b = b * (rng.uniform(size=s) < 0.5)
            if b.sum() == 0.0:
                continue
            b = b / b.sum()
        rows.append(b)
    return torch.from_numpy(np.stack(rows[:count]))


def check_native(found: dict, beliefs: dict) -> bool:
    """Check a."""
    from ipomdp.planning import BeliefTreeSearch, ExactSearchModel
    ok = True
    for name, (pomdp, leaf) in found.items():
        roots = beliefs[name][[0, *range(pomdp.num_states + 1, pomdp.num_states + 5)]]
        prune_on = 0.1 if pomdp.num_observations == 2 else 0.05
        configs, failures = 0, []
        for sims in (1, 16, 200):
            for noise in (0.0, 0.25):
                for prune in (0.0, prune_on):
                    for temperature in (0.0, 1.0):
                        seed = 1000 * sims + int(100 * noise) + int(1000 * prune) + int(temperature)
                        native = BeliefTreeSearch(ExactSearchModel(pomdp, leaf, CPU), sims, 1.25, 0.3, noise, seed,
                                                  observation_prune=prune)
                        stepwise = BeliefTreeSearch(Stepwise(ExactSearchModel(pomdp, leaf, CPU)), sims, 1.25, 0.3,
                                                    noise, seed, observation_prune=prune)
                        for _ in range(3):
                            a, b = native.search(roots, temperature), stepwise.search(roots, temperature)
                            sa, sb = native.statistics, stepwise.statistics
                            same = (torch.equal(a, b) and np.array_equal(sa.visit_counts, sb.visit_counts)
                                    and np.array_equal(sa.q_values, sb.q_values)
                                    and (sa.mean_depth, sa.max_depth, sa.max_pruned_mass)
                                    == (sb.mean_depth, sb.max_depth, sb.max_pruned_mass)
                                    and all(native.export_root(i, 10 ** 6) == stepwise.export_root(i, 10 ** 6)
                                            for i in range(len(roots))))
                            if not same:
                                failures.append((sims, noise, prune, temperature))
                        if native.state_dict() != stepwise.state_dict():
                            failures.append((sims, noise, prune, temperature, "random state"))
                        configs += 1
        passed = not failures
        ok &= passed
        print(f"  {'PASS' if passed else 'FAIL'} a. {name}: {configs} configurations x 3 searches of {len(roots)} roots, "
              f"native and Python-driven {'identical' if passed else f'DIFFER at {failures}'}")
    return ok


def check_expansions(found: dict, beliefs: dict, old: dict) -> bool:
    """Check b."""
    from ipomdp.planning import ExactSearchModel
    ok = True
    for name, (pomdp, leaf) in found.items():
        e = ExactSearchModel(pomdp, leaf, CPU).expand(beliefs[name])
        new = (e.rewards, e.observation_probs, e.next_states, e.next_values)
        gaps = [float((n - o).abs().max()) for n, o in zip(new, old[name])]
        zero = int((e.observation_probs == 0).sum())
        passed = max(gaps) <= TOLERANCE
        ok &= passed
        print(f"  {'PASS' if passed else 'FAIL'} b. {name}: largest differences rewards {gaps[0]:.1e}, probabilities "
              f"{gaps[1]:.1e}, children {gaps[2]:.1e}, leaf values {gaps[3]:.1e} (tolerance {TOLERANCE:.0e}); "
              f"{zero} zero-probability branches")
    return ok


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]))
        return
    torch.set_num_threads(1)
    commit = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], check=True, capture_output=True,
                            text=True).stdout.strip()
    print(f"commit {commit} (plus the working tree); RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS', 'all')}")
    found = models()
    rng = np.random.default_rng(BELIEF_SEED + 1)
    beliefs = {name: beliefs_for(pomdp, NUM_BELIEFS, rng) for name, (pomdp, _) in found.items()}
    timing_beliefs = {name: beliefs_for(found[name][0], TIMING_BELIEFS, rng) for name in ("tiger_v3", "itiger1_zero")}
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", "python-final", "src"], check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        path = Path(tmp) / "models.pt"
        torch.save({"models": {name: {"tables": {k: getattr(pomdp, k) for k in (
            "transition", "observation", "reward", "initial_belief", "discount", "state_names", "action_names",
            "observation_names")}, "vectors": None if leaf is None else leaf.vectors,
            "actions": None if leaf is None else leaf.actions, "beliefs": beliefs[name]}
            for name, (pomdp, leaf) in found.items()}, "timing_beliefs": timing_beliefs}, path)
        print("== probe: python-final", flush=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(Path(tmp) / "src"))
        subprocess.run([sys.executable, __file__, "--probe", str(path)], check=True, env=env)
        old = torch.load(path.with_suffix(".out"), weights_only=False)
    print("== this tree")
    ok = check_native(found, beliefs)
    ok &= check_expansions(found, beliefs, old["expansions"])
    from ipomdp.planning import ExactSearchModel
    tiger, v3 = found["tiger_v3"]
    new_returns, native_play = play(tiger, v3, stepwise=False)
    _, stepwise_play = play(tiger, v3, stepwise=True)
    old_returns, old_play = old["play"]
    se = np.sqrt(old_returns.var(ddof=1) / len(old_returns) + new_returns.var(ddof=1) / len(new_returns))
    z = (new_returns.mean() - old_returns.mean()) / se
    passed = abs(z) < 5.0
    ok &= passed
    print(f"  {'PASS' if passed else 'FAIL'} c. greedy agent, V_3 leaves, N = {PLAY_SIMULATIONS}, {PLAY_EPISODES} Tiger "
          f"episodes: mean discounted return python-final {old_returns.mean():.2f} +- {old_returns.std(ddof=1) / np.sqrt(len(old_returns)):.2f}, "
          f"native {new_returns.mean():.2f} +- {new_returns.std(ddof=1) / np.sqrt(len(new_returns)):.2f} (z {z:+.2f}, tolerance 5)")
    print("     d. seconds (python-final on one torch thread / this tree driven from Python / native):")
    for name in ("tiger_v3", "itiger1_zero"):
        pomdp, leaf = found[name]
        model = ExactSearchModel(pomdp, leaf, CPU)
        rows = timing_beliefs[name]
        expand = median_seconds(lambda: model.expand(rows), 5)
        stepwise = search_seconds(model, rows[:TIMING_ROOTS], stepwise=True)
        native = search_seconds(model, rows[:TIMING_ROOTS], stepwise=False)
        old_expand, old_search = old["seconds"][("expand", name)], old["seconds"][("search", name)]
        print(f"        {name}: expand of {TIMING_BELIEFS} beliefs {old_expand * 1e3:.2f} / {expand * 1e3:.2f} ms "
              f"(x{old_expand / expand:.0f}); search of {TIMING_ROOTS} roots x {TIMING_SIMULATIONS} simulations "
              f"{old_search * 1e3:.1f} / {stepwise * 1e3:.1f} / {native * 1e3:.2f} ms (x{old_search / native:.0f} "
              f"against python-final, x{stepwise / native:.0f} against the Python-driven tree)")
    print(f"        play of check c: {old_play:.1f} / {stepwise_play:.1f} / {native_play:.2f} s "
          f"(x{old_play / native_play:.0f} against python-final)")
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    print(f"exit {0 if ok else 1}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
