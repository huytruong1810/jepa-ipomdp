# ABSOLUTE PATH: reports/2026-12-02_rust_migration/compare_domain.py
# ==============================================================================
# THE RUST FINITE-POMDP CORE AGAINST THE TORCH ONE OF python-final: SAME FILTER, SAME SAMPLING LAW, SPEED
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question (migration plan of 2026-12-02, phase 2, verification): do rust/ipomdp-core/src/pomdp.rs and env.rs
#    compute what domain/belief.py and domain/env.py computed at tag python-final, and at what cost?
# 2. Checks:
#    a. Tiger tables equal the old tensors bit for bit.
#    b. Filter: predict, P(o | b, a) and tau(b, a, o) on 4096 random beliefs of canonical Tiger and of 5 random
#       POMDPs (26 states, the size of the level-1 I-Tiger fold; 3 actions, 6 observations; about a third of all
#       table entries exactly 0, so zero-probability branches occur), against the old torch functions:
#       max |difference| (the sums run in another order; tolerance 1e-12). An impossible observation raises in both
#       (tests/test_domain.py, test_impossible_observation_raises).
#    c. Sampling law: on one 26-state random POMDP, 200,000 rows started from b0 and stepped with random actions;
#       the frequencies of (a, s, s') and (a, s', o) against T and O by a chi-square-free test: every cell's
#       binomial z (tolerance 5, CLAUDE.md, conventions). The old env sampled the same law with other numbers, so
#       the law itself is the reference.
#    d. Speed: 512 rows x 100 steps of the Tiger env, and 512 x 100 filter steps, old torch on the CPU against Rust.
# 3. Usage (CPU, < 1 GB, about a minute):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run python reports/2026-12-02_rust_migration/compare_domain.py
# ==============================================================================

import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ipomdp.domain import BatchedPOMDPEnv, FinitePOMDP, belief_update, build_tiger_pomdp, observation_distribution
from ipomdp.domain import predict_state

ROOT = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")
torch.set_num_threads(1)


def old_module(path: str, name: str):
    """A domain module of tag python-final, loaded under its own name (relative imports made absolute)."""
    source = subprocess.run(["git", "-C", str(ROOT), "show", f"python-final:{path}"], check=True, capture_output=True,
                            text=True).stdout
    source = source.replace("from .pomdp import FinitePOMDP", "from ipomdp.domain.pomdp import FinitePOMDP")
    source = source.replace("from .env import", "from ipomdp.domain.env import")
    file = Path(__file__).with_name(f"_old_{name}.py")
    file.write_text(source)
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    file.unlink()
    return module


OLD_BELIEF = old_module("src/ipomdp/domain/belief.py", "old_belief")
OLD_ENV = old_module("src/ipomdp/domain/env.py", "old_env")
OLD_TIGER = subprocess.run(["git", "-C", str(ROOT), "show", "python-final:src/ipomdp/domain/tiger.py"],
                           check=True, capture_output=True, text=True).stdout


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    return ok


def random_pomdp(seed: int, states: int = 26, actions: int = 3, observations: int = 6) -> FinitePOMDP:
    g = torch.Generator().manual_seed(seed)

    def stochastic(*shape):
        x = torch.rand(*shape, generator=g, dtype=torch.float64)
        x = torch.where(torch.rand(*shape, generator=g) < 0.35, 0.0, x)
        x[..., 0] += 1e-3                                          # every row keeps some mass
        return x / x.sum(-1, keepdim=True)

    return FinitePOMDP(stochastic(actions, states, states), stochastic(actions, states, observations),
                       torch.randn(actions, states, generator=g, dtype=torch.float64), stochastic(states), 0.9,
                       tuple(f"s{i}" for i in range(states)), tuple(f"a{i}" for i in range(actions)),
                       tuple(f"o{i}" for i in range(observations)))


def tiger_tables() -> bool:
    namespace: dict = {}
    source = OLD_TIGER.replace("from .pomdp import FinitePOMDP", "from ipomdp.domain.pomdp import FinitePOMDP")
    exec(compile(source, "old_tiger", "exec"), namespace)
    old, new = namespace["build_tiger_pomdp"](), build_tiger_pomdp()
    ok = all(torch.equal(getattr(old, f), getattr(new, f)) for f in ("transition", "observation", "reward",
                                                                       "initial_belief")) and old.discount == new.discount
    return check("a. Tiger tables", ok, "bit-equal to python-final" if ok else "DIFFER")


def filters() -> bool:
    worst = 0.0
    for model in [build_tiger_pomdp()] + [random_pomdp(s) for s in range(5)]:
        g = torch.Generator().manual_seed(1)
        n = 4096
        b = torch.rand(n, model.num_states, generator=g, dtype=torch.float64)
        b = torch.where(torch.rand(n, model.num_states, generator=g) < 0.3, 0.0, b)
        b[:, 0] += 1e-6
        b = b / b.sum(1, keepdim=True)
        a = torch.randint(0, model.num_actions, (n,), generator=g)
        for name, old_f, new_f in (("predict", OLD_BELIEF.predict_state, predict_state),
                                   ("P(o)", OLD_BELIEF.observation_distribution, observation_distribution)):
            worst = max(worst, float((old_f(model, b, a) - new_f(model, b, a)).abs().max()))
        probs = OLD_BELIEF.observation_distribution(model, b, a)
        o = torch.multinomial(probs, 1, generator=g).squeeze(1)
        worst = max(worst, float((OLD_BELIEF.belief_update(model, b, a, o) - belief_update(model, b, a, o)).abs().max()))
    return check("b. filter (Tiger + 5 random 26-state POMDPs, 4096 beliefs each)", worst < 1e-12,
                 f"max |difference| {worst:.2g}")


def sampling_law() -> bool:
    model = random_pomdp(11)
    n, steps = 200_000, 3
    env = BatchedPOMDPEnv(model, n, steps, seed=4, device=CPU)
    g = torch.Generator().manual_seed(2)
    worst = 0.0
    count_sas = torch.zeros(model.num_actions, model.num_states, model.num_states)
    count_aso = torch.zeros(model.num_actions, model.num_states, model.num_observations)
    for _ in range(steps):
        s = env.state
        a = torch.randint(0, model.num_actions, (n,), generator=g)
        out = env.step(a)
        s2 = env.state
        count_sas.index_put_((a, s, s2), torch.ones(n), accumulate=True)
        count_aso.index_put_((a, s2, out.observation), torch.ones(n), accumulate=True)
    for counts, table in ((count_sas, model.transition), (count_aso, model.observation)):
        total = counts.sum(-1, keepdim=True)
        p = table.float()
        se = (p * (1 - p) / total.clamp(min=1)).sqrt()
        freq = counts / total.clamp(min=1)
        z = torch.where(se > 0, (freq - p) / se, torch.where(freq == p, 0.0, torch.inf))
        z = torch.where(total > 0, z, 0.0)
        worst = max(worst, float(z.abs().max()))
    zero_drawn = int(((model.transition == 0) & (count_sas > 0)).sum() + ((model.observation == 0) & (count_aso > 0)).sum())
    return check("c. sampling law (26-state POMDP, 600,000 transitions)", worst < 5 and zero_drawn == 0,
                 f"largest |z| {worst:.2f} over every (a, s, s') and (a, s', o) cell; zero-probability draws {zero_drawn}")


def speed() -> None:
    tiger = build_tiger_pomdp()
    for label, cls in (("torch", OLD_ENV.BatchedPOMDPEnv), ("rust", BatchedPOMDPEnv)):
        env = cls(tiger, 512, 100, 0, CPU)
        actions = torch.zeros(512, dtype=torch.int64)
        start = time.perf_counter()
        for _ in range(100):
            env.step(actions)
        print(f"  d. Tiger env, 512 rows x 100 steps: {label} {(time.perf_counter() - start) * 1e3:.1f} ms", flush=True)
    b = torch.full((512, 2), 0.5, dtype=torch.float64)
    a, o = torch.zeros(512, dtype=torch.int64), torch.zeros(512, dtype=torch.int64)
    for label, f in (("torch", OLD_BELIEF.belief_update), ("rust", belief_update)):
        start = time.perf_counter()
        x = b
        for _ in range(100):
            x = f(tiger, x, a, o)
        print(f"     Tiger filter, 512 beliefs x 100 updates: {label} {(time.perf_counter() - start) * 1e3:.1f} ms",
              flush=True)


def main() -> int:
    print("== Rust finite-POMDP core against python-final", flush=True)
    ok = [tiger_tables(), filters(), sampling_law()]
    speed()
    print("\nALL PASS" if all(ok) else "\nSOME CHECK FAILED")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
