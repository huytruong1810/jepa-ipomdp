# ABSOLUTE PATH: reports/2026-12-10_review_checks/tiger_mixed_probe.py
# ==============================================================================
# C-ab: THE DECODED-BELIEF AGENT WITH A PROBE FITTED ON RANDOM AND PLANNER HISTORIES (CPU, STORED RUNS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - The decoded-belief agent (the learned filter, a probe from latents to beliefs, then argmax Q* on the decoded
#      belief) is the analysis's measure of what the representation supports. Its probe is fitted on RANDOM histories
#      (analyze_beliefs: stream 1, a uniform agent), while the agent acts on its own, policy-like histories.
#    - C-z.1 put the agent's own error rate (decisions off argmax Q*, on the exact belief) at 1.75% (JEPA) and 1.29%
#      (decoder) with the MLP probe: 12.5 and 14.7 times the rate of a probe fitted on the planner's histories and
#      scored there (A1).
#      - In both orders of its split, most of the difference came from the probe's fit set, and a small part from the
#        agent's own histories.
#      - The random-fit MLP probe errs at 0.0144 and 0.0111 on the planner's held-out histories, against 0.0007 and
#        0.0004 on random held-out histories.
#    - If the fit set is what limits the decoded agent, then its loss (A2's regret sum: -0.299 and -0.284 per episode
#      at best.pt) measures the probe's fit set rather than the representation. A probe fitted on random AND planner
#      histories tests that directly: the same latents, the same agent and the same episodes, with only the probe's
#      fit set changed.
#
# 2. Method (per run of C-u.1's 20 at best.pt, which are A2's runs; CPU, one thread; nothing is written into the run):
#    - Histories, played as A1 and C-z.1 play them, so that C-z.1's cells pair with these:
#      - random histories on streams 1 (fit) and 2 (held-out) of the analysis seed 12345, with one uniform agent on
#        stream 6 playing both, in that order;
#      - the trained greedy planner on streams 3 (fit) and 4 (held-out), built as analyze_run builds it (streams 7
#        and 8) and playing both, in that order.
#      - The run's initial acting filter is built first, as C-z.1 builds it (interactive_analysis.initial_acting_filter),
#        so that the global generator's state matches A1's and C-z.1's at every later step.
#    - Probes, fitted as A2 fits them (interpretability/belief_probe.py):
#      - The global generator is set to LINEAR_PROBE_SEED before each linear fit; the MLP fit reseeds itself; the MLP
#        takes 3,000 full-batch steps.
#      - mixed: the first HALF of stream 1's episodes and the first HALF of stream 3's (256 and 256 at the registered
#        size, 512 in all), for both the linear and the MLP probe.
#        - That is the random fit set's size, and the MLP fit is full batch. So against the random-fit probe only the
#          composition of the fit set changes, not its size or the fit's cost.
#        - The halves are row slices of the full fit sets' datasets, not new unrolls, so the random half is exactly
#          the first 256 episodes of A2's fit set.
#      - random: stream 1's 512 episodes (A2's fit set), LINEAR ONLY, as a check (section 3).
#      - planner: stream 3's 512 episodes (A1's fit set), LINEAR ONLY, as a check of the planner histories.
#      - The MLP probe is fitted once per run, on the mixed set. The random-fit MLP agent's values come from A2's and
#        C-z.1's files, which the linear checks tie to these histories and episodes.
#    - Probe accuracy: error_bounds' decision quantities for each probe here, on the random held-out (stream 2) and
#      the planner held-out (stream 4) histories. These are the suboptimal-decision rate, the one-step regret, the
#      value error and the belief L1 of acting on the decoded belief with the exact Q*. The readout sets the mixed
#      probe's beside C-z.1's cells for the random-fit and planner-fit probes on the same histories.
#    - Decoded-belief agents with the mixed probes (linear and MLP), plus the random-fit linear one for the check.
#      - Each plays stream 5 of each of A2's five evaluation sets, with the optimal agent on the same stream.
#      - From A2's per-episode terms (tiger_regret_sum.episode_terms): the paired return gap and the regret-sum gap
#        to the optimal agent, and the identity check.
#      - From C-z.1's per-step regrets (tiger_decoded_decisions.step_regrets): the share of decisions off argmax Q*,
#        the one-step regret per decision, and the share of episodes with one or more.
#
# 3. Checks (each raises). The identity check runs at every size; the others at the registered size only:
#    - A2's deterministic backup check, once per process;
#    - |mean X - V(b0)| within 5 standard errors for every agent, run and set (A2 section 2);
#    - per-step regrets agree with episode_terms' D_adv: an episode has a step off argmax iff D_adv > 0;
#    - the optimal agent has D_adv = 0, and its return equals A2's file to 1e-12 on every set (the same episodes);
#    - the random-fit linear agent's return, paired gap, regret-sum gap and episode share equal A2's decoded_linear
#      row to 1e-12 on every set (the same fit set, fit path and episodes; one action that differs moves these
#      means by far more);
#    - the random-fit and planner-fit linear probes' decision cells on the random and the planner held-out histories
#      equal C-z.1's to 1e-12 (the same four history sets).
#
# 4. Quantities (`readout`, once, after all 20 runs; it refuses a partial set):
#    - Per sweep and probe kind, the mixed decoded agent minus the optimal agent, by the regret sum (cited) and by
#      the paired gap (beside), printed as C-z.2 prints them:
#      - Student-t over the per-seed means over the five sets: the interval to cite;
#      - Student-t per set, and the crossed analysis over runs and sets (PROTOCOL C-q.9), beside it;
#      - the one-sided 95% upper confidence bound on its loss: Student-t over the per-seed means over the sets
#        (df 9), with the crossed bound beside it.
#    - Mixed minus random, paired per run and set against A2's decoded agents, the same two ways, with the per-seed
#      means over the sets.
#    - On set 12345: the share of decisions off argmax Q*, the one-step regret per decision and the share of episodes
#      with one or more, beside C-z.1's random-fit values and paired per seed. Also the mixed agent's share of
#      decisions off argmax over all five sets.
#    - The probe table: the mixed, random-fit and planner-fit probes on the random and the planner held-out histories.
#    - The identity check's largest |z|, and the cost.
#    - No pass rule. The expectations stated before any run are in the PROTOCOL registration (C-ab).
#
# 5. Use (from the repository root; one thread, the GPU hidden; the C-ab runner runs the plays):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 .venv/bin/python \
#          reports/2026-12-10_review_checks/tiger_mixed_probe.py play --sweep rust_tiger_jepa --seeds 0,1,2
#      CUDA_VISIBLE_DEVICES= .venv/bin/python reports/2026-12-10_review_checks/tiger_mixed_probe.py readout \
#          > reports/2026-12-10_review_checks/tiger_mixed_probe.log
#    - Output: runs/interpretability/review_checks/mixed_probe/<sweep>/seed<k>.json, written atomically. A run whose
#      file exists is skipped.
#    - A rehearsal writes elsewhere, with --out. At the registered size it runs every check; at a smaller size
#      (--episodes) it runs the identity check only.
# ==============================================================================

import argparse
import importlib.util
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ipomdp.agents import PlanningAgent, UniformRandomAgent
from ipomdp.domain import BatchedPOMDPEnv, action_value_functions, build_tiger_pomdp, solve_infinite_horizon
from ipomdp.experiments.interactive_analysis import initial_acting_filter
from ipomdp.experiments.runs import load_trained_run
from ipomdp.interpretability.analysis import DecodedBeliefAgent, ExactBeliefAgent
from ipomdp.interpretability.belief_probe import ProbeDataset, build_probe_dataset, fit_linear_probe, fit_mlp_probe
from ipomdp.interpretability.error_bounds import error_bounds
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training.rollout import play_episodes
from ipomdp.training.seeding import stream_seed

HERE = Path(__file__).resolve().parent


def _module(name: str):
    """A sibling check script as a module (each runs its main() only as __main__, so importing it does nothing else)."""
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A1 = _module("tiger_untrained_control")
A2 = _module("tiger_regret_sum")
CZ1 = _module("tiger_decoded_decisions")
CZ2 = _module("tiger_regret_sum_latest")           # its printing helpers only (_estimator_lines, _loss_bound)
CPU = torch.device("cpu")
SWEEPS = {sweep: A2.SWEEPS[sweep] for sweep in ("rust_tiger_jepa", "rust_tiger_decoder")}   # C-u.1's 20 runs at best.pt
OUT = Path("runs/interpretability/review_checks/mixed_probe")
SEEDS = tuple(range(10))
SETS = list(A2.EVALUATION_SEEDS)                    # 12345 (C-u.1's), then C-q.9's four
SETTINGS = A2.SETTINGS                              # 512 episodes, tolerance 0.01, 3,000 probe steps, seed 12345
LINEAR_PROBE_SEED = A2.LINEAR_PROBE_SEED
DECISION_KEYS = A1.DECISION_KEYS                    # suboptimal-decision rate, regret, value error, belief L1
AGENTS = ("optimal", "mixed_mlp", "mixed_linear", "random_linear")
PROBES = ("mixed/mlp", "mixed/linear", "random/linear", "agent/linear")   # fit set / kind; "agent" is the planner's
HISTORIES = ("random", "agent")                     # the held-out histories: streams 2 and 4
CHECK_TOLERANCE = 1e-12
CHECKS_PASSED = ("A2's optimal agent and random-fit linear agent on every set, and C-z.1's linear decision cells on "
                 "both held-out histories, reproduced")
A2_KEYS = ("return", "paired_gap", "regret_sum_gap", "steps_off_argmax")   # compared with A2's rows to 1e-12


def _agent_row(terms: dict, optimal: dict, regrets: torch.Tensor) -> dict:
    """A2's per-agent fields (tiger_regret_sum.play) plus C-z.1's decision counts, for one agent on one set."""
    gap = terms["G"] - optimal["G"]                                   # the paper's estimator, paired per episode
    main = -(terms["D_adv"] - optimal["D_adv"])                       # minus the loss's main term (a return gap)
    correction = -((terms["D_res"] + terms["truncation"]) - (optimal["D_res"] + optimal["truncation"]))
    regret_sum = main + correction                                    # an unbiased estimate of the same gap
    off = regrets > 0
    return {"return": float(terms["G"].mean()), "identity_z": terms["z"],
            "paired_gap": float(gap.mean()), "paired_gap_se": A2._stderr(gap),
            "regret_sum_gap": float(regret_sum.mean()), "regret_sum_gap_se": A2._stderr(regret_sum),
            "advantage_term": float(main.mean()), "correction_term": float(correction.mean()),
            "paired_gap_sd": float(gap.std()), "regret_sum_gap_sd": float(regret_sum.std()),
            "steps_off_argmax": float((terms["D_adv"] > 0).double().mean()),   # A2's name: the share of EPISODES
            "decisions_off_argmax": float(off.double().mean()),
            "regret_per_decision": float(regrets.mean())}


def _check(sweep: str, seed: int, row: dict) -> None:
    """Section 3's reproduction checks at the registered size; each raises."""
    cz1 = json.loads((CZ1.OUT / sweep / f"seed{seed}.json").read_text())
    for source in ("random", "agent"):
        for history in HISTORIES:
            for key in DECISION_KEYS:
                mine = row["cells"][f"{source}/linear/{history}"][key]
                theirs = cz1["decisions"][f"linear/{source}/{history}"][key]
                if abs(mine - theirs) > CHECK_TOLERANCE:
                    raise RuntimeError(f"{sweep} seed {seed}: the {source}-fit linear probe's {key} on the {history} "
                                       f"held-out histories is {mine!r} here and {theirs!r} in C-z.1 (section 3).")
    for e in SETS:
        a2 = json.loads((A2.OUT / sweep / f"seed{seed}_set{e}.json").read_text())
        if a2["checkpoint_collection"] != row["checkpoint_collection"]:
            raise RuntimeError(f"{sweep} seed {seed} set {e}: A2's file is from collection {a2['checkpoint_collection']}.")
        mine, theirs = row["sets"][str(e)]["optimal"]["return"], a2["agents"]["optimal"]["return"]
        if abs(mine - theirs) > CHECK_TOLERANCE:
            raise RuntimeError(f"{sweep} seed {seed} set {e}: the optimal agent's return is {mine!r} here and {theirs!r} "
                               "in A2; the episodes differ (section 3).")
        for key in A2_KEYS:                    # one action that differs moves these means by far more than 1e-12
            mine, theirs = row["sets"][str(e)]["random_linear"][key], a2["agents"]["decoded_linear"][key]
            if abs(mine - theirs) > CHECK_TOLERANCE:
                raise RuntimeError(f"{sweep} seed {seed} set {e}: the random-fit linear agent's {key} is {mine!r} here "
                                   f"and {theirs!r} in A2 (section 3).")


def play(sweep: str, seeds: list[int], episodes: int, out: Path | None) -> None:
    torch.set_num_threads(1)
    out = OUT if out is None else out
    registered = episodes == SETTINGS.episodes
    if out == OUT and not registered:
        raise ValueError(f"{OUT} holds the registered size ({SETTINGS.episodes} episodes) and nothing else.")
    if episodes % 2:
        raise ValueError("the mixed fit set takes half of each fit set: give an even number of episodes.")
    commit = subprocess.run(["git", "log", "-1", "--format=%H"], check=True, capture_output=True, text=True).stdout.strip()
    todo = [seed for seed in seeds if not (out / sweep / f"seed{seed}.json").exists()]
    if not todo:
        print("every requested seed is done", flush=True)
        return
    tiger = build_tiger_pomdp()
    solution = solve_infinite_horizon(tiger, tolerance=SETTINGS.solver_tolerance, prune_epsilon=1e-6)
    action_values = action_value_functions(tiger, solution.value_function, 1e-6)
    v0 = float(solution.value_function.value(tiger.initial_belief.unsqueeze(0)))
    bellman = A2.bellman_check(tiger, solution.value_function, action_values)    # A2 section 2a, once per process
    if bellman > A2.BELLMAN_TOLERANCE:
        raise RuntimeError(f"the per-action sets differ from the one-step backup of the value set by {bellman:.3g} "
                           f"(tolerance {A2.BELLMAN_TOLERANCE}; A2 section 2a).")
    print(f"backup check (A2 section 2a): largest |Q - backup| {bellman:.3g}", flush=True)
    (out / sweep).mkdir(parents=True, exist_ok=True)
    half = episodes // 2
    for seed in todo:
        start = time.time()
        trained = load_trained_run(SWEEPS[sweep] / f"seed{seed}", CPU)
        run, cfg = trained.run, trained.cfg
        belief_filter = run.acting_filter
        initial_acting_filter(trained, CPU)                    # section 2: the generator state of A1 and C-z.1
        env = lambda stream: BatchedPOMDPEnv(tiger, episodes, cfg.env.max_steps, A1._stream(stream), CPU)  # noqa: E731
        uniform = UniformRandomAgent(tiger.num_actions, episodes, stream_seed(SETTINGS.seed, 6), CPU)
        random_episodes = (play_episodes(env(1), uniform)[0], play_episodes(env(2), uniform)[0])
        model = run.eval_agent.model
        planner = PlanningAgent(
            model, BeliefTreeSearch(model, cfg.mcts.num_simulations, cfg.mcts.c_puct, cfg.mcts.dirichlet_alpha,
                                    dirichlet_epsilon=0.0, seed=stream_seed(SETTINGS.seed, 7)),
            episodes, temperature=0.0, seed=stream_seed(SETTINGS.seed, 8), device=CPU)
        planner_episodes = (play_episodes(env(3), planner)[0], play_episodes(env(4), planner)[0])
        histories_seconds = time.time() - start
        data = {"random": tuple(build_probe_dataset(tiger, belief_filter, batch) for batch in random_episodes),
                "agent": tuple(build_probe_dataset(tiger, belief_filter, batch) for batch in planner_episodes)}
        rows = half * (cfg.env.max_steps + 1)                  # a ProbeDataset holds B (T + 1) rows, episode by episode
        for source in ("random", "agent"):
            if data[source][0].latents.shape[0] != episodes * (cfg.env.max_steps + 1):
                raise RuntimeError(f"the {source} fit set holds {data[source][0].latents.shape[0]} rows, not "
                                   f"{episodes} x {cfg.env.max_steps + 1}; the halves would not be whole episodes.")
        mixed = ProbeDataset(torch.cat([data["random"][0].latents[:rows], data["agent"][0].latents[:rows]]),
                             torch.cat([data["random"][0].posteriors[:rows], data["agent"][0].posteriors[:rows]]))
        fit_start = time.time()
        probes = {}
        for name, fit_set in (("random/linear", data["random"][0]), ("agent/linear", data["agent"][0]),
                              ("mixed/linear", mixed)):
            torch.manual_seed(LINEAR_PROBE_SEED)
            probes[name] = fit_linear_probe(fit_set)
        probes["mixed/mlp"] = fit_mlp_probe(mixed, steps=SETTINGS.mlp_probe_steps)
        fit_seconds = time.time() - fit_start
        row = {"sweep": sweep, "seed": seed, "commit": commit, "episodes": episodes,
               "checkpoint_collection": trained.checkpoint_collection, "v0": v0, "bellman_check_max_abs": bellman,
               "mixed_fit_rows": int(mixed.latents.shape[0]), "cells": {}, "sets": {}}
        for name in PROBES:
            for history in HISTORIES:
                dataset = data[history][1]
                bounds = asdict(error_bounds(solution.value_function, action_values, tiger.discount, dataset.posteriors,
                                             probes[name](dataset.latents)))
                row["cells"][f"{name}/{history}"] = {key: bounds[key] for key in DECISION_KEYS}
        play_start = time.time()
        for e in SETS:
            agents = {"optimal": ExactBeliefAgent(tiger, action_values, episodes, CPU),
                      **{f"{source}_{kind}": DecodedBeliefAgent(belief_filter, probes[f"{source}/{kind}"], action_values,
                                                                tiger.num_actions, tiger.num_observations, episodes)
                         for source, kind in (("mixed", "mlp"), ("mixed", "linear"), ("random", "linear"))}}
            terms, regrets = {}, {}
            for name, agent in agents.items():
                batch = play_episodes(BatchedPOMDPEnv(tiger, episodes, cfg.env.max_steps, stream_seed(e, 5), CPU),
                                      agent)[0]
                terms[name] = A2.episode_terms(tiger, solution.value_function, action_values, batch.actions,
                                               batch.observations, batch.rewards)
                regrets[name] = CZ1.step_regrets(tiger, action_values, batch.actions, batch.observations)
                if not torch.equal(terms[name]["D_adv"] > 0, (regrets[name] > 0).any(1)):
                    raise RuntimeError(f"{sweep} seed {seed} set {e} {name}: the per-step regrets disagree with "
                                       "episode_terms' D_adv (section 3).")
                z = (float(terms[name]["X"].mean()) - v0) / A2._stderr(terms[name]["X"])
                if abs(z) > A2.IDENTITY_TOLERANCE_SE:
                    raise RuntimeError(f"{sweep} seed {seed} set {e} {name}: mean X differs from V(b0) by {z:.1f} "
                                       "standard errors (A2 section 2).")
                terms[name]["z"] = z
            if float(terms["optimal"]["D_adv"].abs().max()) > 1e-9:
                raise RuntimeError("the optimal agent took an action below argmax Q; it must act on the same Q.")
            row["sets"][str(e)] = {name: _agent_row(terms[name], terms["optimal"], regrets[name]) for name in AGENTS}
        if registered:
            _check(sweep, seed, row)
            row["checks"] = CHECKS_PASSED
        row["seconds"] = {"histories": histories_seconds, "fits": fit_seconds, "plays": time.time() - play_start,
                          "run": time.time() - start}
        tmp = out / sweep / f"seed{seed}.json.tmp"
        tmp.write_text(json.dumps(row))
        os.replace(tmp, out / sweep / f"seed{seed}.json")
        print(f"{sweep} seed {seed}: {row['seconds']['run']:.0f} s (histories {histories_seconds:.0f}, fits "
              f"{fit_seconds:.0f}); identity |z| <= "
              f"{max(abs(r['identity_z']) for s in row['sets'].values() for r in s.values()):.1f}; checks "
              f"{'passed' if registered else 'not run (rehearsal size)'} (values are read once, by readout)", flush=True)


def _per_seed_line(table: np.ndarray) -> None:
    """The interval to cite (the repository's convention): Student-t over the per-seed means over the five sets."""
    print(f"      per-seed means over the sets, Student-t (cited): {A2._interval(table.mean(axis=1).tolist(), 3)}")


def _seed_lines(label: str, mixed: list[float], random: list[float], digits: int = 5) -> None:
    """Student-t over the seeds: the mixed value, the random-fit value and their paired difference."""
    print(f"    {label}")
    print(f"      mixed fit                   {A2._interval(mixed, digits)}  per seed {np.round(mixed, digits).tolist()}")
    print(f"      random fit (C-z.1)          {A2._interval(random, digits)}  per seed {np.round(random, digits).tolist()}")
    difference = (np.asarray(mixed) - np.asarray(random)).tolist()
    print(f"      mixed minus random          {A2._interval(difference, digits)}")


def readout() -> None:
    files = {(sweep, seed): OUT / sweep / f"seed{seed}.json" for sweep in SWEEPS for seed in SEEDS}
    a2_files = {(sweep, seed, e): A2.OUT / sweep / f"seed{seed}_set{e}.json" for sweep in SWEEPS for seed in SEEDS
                for e in SETS}
    cz1_files = {(sweep, seed): CZ1.OUT / sweep / f"seed{seed}.json" for sweep in SWEEPS for seed in SEEDS}
    missing = [path for path in [*files.values(), *a2_files.values(), *cz1_files.values()] if not path.exists()]
    if missing:
        raise SystemExit(f"not read: {len(missing)} files are missing, the first {missing[0]}")
    for sweep in SWEEPS:
        rows = {seed: json.loads(files[(sweep, seed)].read_text()) for seed in SEEDS}
        if any(row["episodes"] != SETTINGS.episodes or row.get("checks") != CHECKS_PASSED for row in rows.values()):
            raise SystemExit(f"not read: a {sweep} file is not of the registered size or did not pass its checks")
        a2 = {(seed, e): json.loads(a2_files[(sweep, seed, e)].read_text()) for seed in SEEDS for e in SETS}
        cz1 = {seed: json.loads(cz1_files[(sweep, seed)].read_text()) for seed in SEEDS}
        commits = sorted({row["commit"][:7] for row in rows.values()})
        print(f"\n=== C-ab, {SWEEPS[sweep]}: the decoded-belief agent with a probe fitted on random and planner histories "
              f"(best.pt; 10 runs x 5 episode sets {SETS}, 512 episodes each; the mixed fit set is 256 random and 256 "
              f"planner episodes; commits {commits})")
        print(f"  checks passed in every run: {CHECKS_PASSED}")
        worst = {name: round(max(abs(rows[seed]["sets"][str(e)][name]["identity_z"]) for seed in SEEDS for e in SETS), 2)
                 for name in AGENTS}
        print(f"  identity check (A2 section 2), largest |z| per agent: {worst}")
        for kind in ("mlp", "linear"):
            name = f"mixed_{kind}"
            print(f"\n  decoded {kind} agent, mixed fit set, minus the optimal agent")
            tables = {}
            for key, label in CZ2.ESTIMATORS:
                tables[key] = np.array([[rows[seed]["sets"][str(e)][name][key] for e in SETS] for seed in SEEDS])
                CZ2._estimator_lines(label, tables[key])
                _per_seed_line(tables[key])
            random_table = np.array([[a2[(seed, e)]["agents"][f"decoded_{kind}"]["regret_sum_gap"] for e in SETS]
                                     for seed in SEEDS])
            print("    one-sided 95% upper confidence bound on the loss to the optimal agent (minus the regret-sum gap), "
                  "per episode; no equivalence claim")
            print(f"      mixed fit: {CZ2._loss_bound(tables['regret_sum_gap'])}")
            print(f"      random fit (A2's files): {CZ2._loss_bound(random_table)}")
            print(f"  decoded {kind} agent: mixed minus random fit, paired per run and set (the random fit's values from "
                  "A2's files)")
            for key, label in CZ2.ESTIMATORS:
                random_values = np.array([[a2[(seed, e)]["agents"][f"decoded_{kind}"][key] for e in SETS] for seed in SEEDS])
                difference = tables[key] - random_values
                CZ2._estimator_lines(label, difference)
                _per_seed_line(difference)
                print(f"      per seed, mean over the sets: {np.round(difference.mean(axis=1), 3).tolist()}")
            print(f"  decoded {kind} agent, its own decisions on set 12345 (C-z.1's quantities; the random fit's from "
                  "C-z.1's files), Student-t over the seeds")
            for key, label in (("decisions_off_argmax", "decisions off argmax Q*"),
                               ("regret_per_decision", "one-step regret per decision")):
                _seed_lines(label, [rows[seed]["sets"]["12345"][name][key] for seed in SEEDS],
                            [cz1[seed]["decoded"][kind][key] for seed in SEEDS])
            _seed_lines("episodes with a decision off argmax", [rows[seed]["sets"]["12345"][name]["steps_off_argmax"]
                                                                for seed in SEEDS],
                        [cz1[seed]["decoded"][kind]["episodes_with_off_step"] for seed in SEEDS], digits=4)
            over_sets = [float(np.mean([rows[seed]["sets"][str(e)][name]["decisions_off_argmax"] for e in SETS]))
                         for seed in SEEDS]
            print(f"    decisions off argmax Q*, mixed fit, mean over the five sets: {A2._interval(over_sets, 5)}")
        print("\n  probes on held-out histories (error_bounds on the T + 1 beliefs per episode; the random-fit and "
              "planner-fit cells from C-z.1's files), Student-t over the seeds")
        for kind in ("mlp", "linear"):
            for history, history_label in (("random", "random held-out"), ("agent", "planner held-out")):
                print(f"    {kind} probe, scored on the {history_label} histories")
                for key in DECISION_KEYS:
                    cells = {"mixed fit": [rows[seed]["cells"][f"mixed/{kind}/{history}"][key] for seed in SEEDS],
                             "random fit (C-z.1)": [cz1[seed]["decisions"][f"{kind}/random/{history}"][key] for seed in SEEDS],
                             "planner fit (C-z.1)": [cz1[seed]["decisions"][f"{kind}/agent/{history}"][key] for seed in SEEDS]}
                    print(f"      {key:<26}" + "  ".join(f"{label} {A2._interval(values, 5)}" for label, values in cells.items()))
        seconds = [row["seconds"] for row in rows.values()]
        print(f"\n  cost: {np.mean([s['run'] for s in seconds]) / 60:.1f} min per run on one CPU thread (histories "
              f"{np.mean([s['histories'] for s in seconds]) / 60:.1f}, fits {np.mean([s['fits'] for s in seconds]) / 60:.1f}, "
              f"plays {np.mean([s['plays'] for s in seconds]) / 60:.1f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--sweep", required=True, choices=sorted(SWEEPS))
    p.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    p.add_argument("--episodes", type=int, default=SETTINGS.episodes)
    p.add_argument("--out", type=Path, default=None, help="a rehearsal's folder; the registered runs write to OUT")
    sub.add_parser("readout")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("hide the GPU (CUDA_VISIBLE_DEVICES=): this check runs on the CPU (section 5).")
    if args.command == "play":
        play(args.sweep, args.seeds, args.episodes, args.out)
    else:
        readout()


if __name__ == "__main__":
    main()
