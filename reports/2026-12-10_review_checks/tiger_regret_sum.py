# ABSOLUTE PATH: reports/2026-12-10_review_checks/tiger_regret_sum.py
# ==============================================================================
# A2: A LOW-VARIANCE ESTIMATOR OF THE TIGER AGENTS' LOSS: THE DISCOUNTED SUM OF EXACT ADVANTAGES (CPU, STORED RUNS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why:
#    - The Tiger analysis estimates an agent's loss by the paired return gap to the optimal agent on one shared set
#      of 512 episodes. The gap of two agents that open a door on different steps is +-110 in a single episode, so its
#      episode-set noise is large: the decoded-belief agent's gap has an episode-set sd of 0.52 against a run sd of
#      0.00 (PROTOCOL C-q.9), and the stored networks' gaps moved by more than the seed interval between episode sets
#      (C-u.4, C-u.5). An interval over training seeds on one episode set holds none of that.
#    - On the canonical Tiger the exact belief and the certified action values are available along every played
#      episode, which gives an estimator whose noise comes only from the agent's own deviations from the optimum.
#
# 2. The Identity (exact for any value set and its one-step backup, any history-dependent policy):
#    - Let V(b) = max_k alpha_k . b be the certified value set and Q(b, a) = R(b, a) + gamma sum_o P(o | b, a)
#      V(tau(b, a, o)) its per-action backup (domain/solver.py action_value_functions; pruning at 1e-6). Along an
#      episode with exact beliefs b_t, actions a_t and rewards r_t (t < T):
#        V(b_0) - G_T - gamma^T V(b_T) = sum_{t<T} gamma^t [V(b_t) - r_t - gamma V(b_{t+1})]      (telescoping)
#      and E[r_t + gamma V(b_{t+1}) | h_t, a_t] = Q(b_t, a_t) because b_t is the exact posterior of the history h_t,
#      whatever the policy. Hence, with
#        D_adv = sum_{t<T} gamma^t [max_a Q(b_t, a) - Q(b_t, a_t)]      (>= 0, zero where the action is optimal)
#        D_res = sum_{t<T} gamma^t [V(b_t) - max_a Q(b_t, a)]           (the value set's Bellman residual, <= its tolerance)
#        X     = G_T + D_adv + D_res + gamma^T V(b_T)
#      E[X] = V(b_0) exactly. The script checks this per agent and run: |mean X - V(b_0)| must lie within
#      IDENTITY_TOLERANCE_SE standard errors of X, or it raises (a wrong belief, a wrong backup or an off-by-one in
#      the alignment of beliefs and actions would show here).
#    - The loss of agent pi against the optimal agent on the same stream, E[G_opt] - E[G_pi], is therefore estimated
#      without the door outcomes' noise by
#        L_adv(pi) = mean D_adv(pi) - mean D_adv(opt)                      (the main term; D_adv(opt) = 0: it acts on argmax Q)
#        C(pi)     = [mean D_res(pi) + mean gamma^T V(b_T^pi)] - [the same for opt]   (residual and truncation: small)
#        loss(pi)  = L_adv(pi) + C(pi)
#      Both terms are reported. gamma^T = 0.95^100 = 0.006, so the truncation term moves the loss by about 0.006 x
#      the difference of the two agents' final values; it is computed, not bounded (Tiger continues after a door, so
#      b_T is a generic belief).
#
# 2a. A Deterministic Check of the Backup (added 2026-12-11 at the internal review's request):
#    - The identity check above compares mean X with V(b0) at IDENTITY_TOLERANCE_SE standard errors of X, about 1.3,
#      so it catches gross errors only. The identity rests on Q being the one-step backup of V, which is checked
#      directly once per process: at 1,024 Dirichlet(1) beliefs of a fixed stream, b0 and the corners,
#      Q(b, a) from the pruned per-action sets (action_value_functions) must equal
#      R(b, a) + gamma sum_o P(o | b, a) V(tau(b, a, o)) computed with the domain's own exact filter
#      (domain/belief.py observation_distribution and belief_update) to BELLMAN_TOLERANCE = 1e-5. The prunes remove
#      vectors that raise the maximum by less than 1e-6 per stage, so a larger difference is an error, not pruning.
#      The largest difference is stored in every output row.
#
# 3. Method (per run; nothing is written into the run directory):
#    - The run's best.pt acting networks on the CPU; the certified solution at the analysis tolerance (one solve).
#    - Probes for the decoded-belief agents as analyze_beliefs fits them: the linear and the MLP probe on its random
#      fit set (stream 1 of the base analysis seed, uniform agent on stream 6). They are fitted once per run; the
#      episode sets vary only the evaluation.
#    - For each evaluation seed E in EVALUATION_SEEDS: the four agents of analyze_beliefs (optimal, decoded MLP,
#      decoded linear, learned planner; the planner built as analyze_run builds it, streams 7 and 8 of E) each play
#      the same stream 5 of E (common random numbers, as analyze_beliefs plays its returns). Per agent: the paired
#      return gap to the optimal agent (the paper's estimator) and loss(pi) of section 2, each with its standard
#      error over episodes.
#    - The base analysis seed 12345 is C-u.1's and the other four are C-q.9's, so the crossed table can be set beside
#      C-q.9's (the Python-code networks, the paired-gap estimator). One difference: C-q.9 refitted the probes on each
#      analysis seed's streams. Here they are fitted once per run, so the episode-set factor holds the evaluation
#      episodes only.
#
# 4. Quantities (`readout --sweeps <the scope>`, once, after every run of the scope is done on all five sets; the scope
#    is both sweeps, or rust_tiger_jepa alone if C-w's scope rule applied; it refuses while any file is missing):
#    - per agent and estimator, the interval over training seeds within each episode set (Student-t 95%) and the
#      crossed analysis over runs and episode sets (PROTOCOL C-q.9's: grand mean, Satterthwaite interval, the
#      standard deviations of the run effect, the episode-set effect and the residual);
#    - the identity check's largest |z| per agent;
#    - the per-episode standard deviation of each estimator (the variance reduction), pooled over runs and sets.
#    - No pass rule. The expectation stated before any run: the regret-sum estimator's episode-set sd is a small
#      fraction of the paired gap's for the decoded-belief agents, and its means agree with the paired gap's crossed
#      means within their intervals.
#
# 5. Use (from the repository root; one thread, the GPU hidden; time one run on one set first):
#      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 0-1 uv run python \
#          reports/2026-12-10_review_checks/tiger_regret_sum.py play --sweep rust_tiger_jepa --seeds 0 --sets 12345
#      CUDA_VISIBLE_DEVICES= uv run python reports/2026-12-10_review_checks/tiger_regret_sum.py readout \
#          --sweeps rust_tiger_jepa,rust_tiger_decoder \
#          > reports/2026-12-10_review_checks/tiger_regret_sum.log
#    Output: runs/interpretability/review_checks/regret_sum/<sweep>/seed<k>_set<E>.json, written atomically; a file
#    that exists is skipped. `--episodes` with `--out` gives a rehearsal at a small size.
# ==============================================================================

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from ipomdp.agents import PlanningAgent, UniformRandomAgent
from ipomdp.domain import (BatchedPOMDPEnv, FinitePOMDP, action_value_functions, belief_update, build_tiger_pomdp,
                           initial_beliefs, solve_infinite_horizon)
from ipomdp.domain.belief import observation_distribution
from ipomdp.domain.solver import AlphaVectorSet
from ipomdp.experiments import AnalysisSettings
from ipomdp.experiments.runs import load_trained_run
from ipomdp.interpretability.analysis import DecodedBeliefAgent, ExactBeliefAgent
from ipomdp.interpretability.belief_probe import build_probe_dataset, fit_linear_probe, fit_mlp_probe
from ipomdp.interpretability.error_bounds import q_values
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training.rollout import discounted_returns, play_episodes
from ipomdp.training.seeding import stream_seed

CPU = torch.device("cpu")
SWEEPS = {"rust_tiger_jepa": Path("runs/sweeps/rust_tiger_jepa"), "rust_tiger_decoder": Path("runs/sweeps/rust_tiger_decoder")}
OUT = Path("runs/interpretability/review_checks/regret_sum")
SEEDS = tuple(range(10))
SETTINGS = AnalysisSettings()                                  # 512 episodes, tolerance 0.01, 3,000 probe steps, 12345
EVALUATION_SEEDS = (12345, 20261127, 20261128, 20261129, 20261130)   # C-u.1's, then C-q.9's four (section 3)
AGENTS = ("optimal", "decoded_mlp", "decoded_linear", "learned_planner")
IDENTITY_TOLERANCE_SE = 5.0                                    # the repository's tolerance for statistical checks
LINEAR_PROBE_SEED = 0
# Section 2a: the deterministic check of the per-action backup (beliefs drawn once, from a fixed stream).
BELLMAN_BELIEFS, BELLMAN_SEED, BELLMAN_TOLERANCE = 1024, 20261211, 1e-5


def bellman_check(model: FinitePOMDP, value: AlphaVectorSet, action_values: list[AlphaVectorSet]) -> float:
    """
    Section 2a: the largest |Q(b, a) - [R(b, a) + gamma sum_o P(o | b, a) V(tau(b, a, o))]| over BELLMAN_BELIEFS
    uniform (Dirichlet(1)) beliefs plus b0 and the corners, with Q from the pruned per-action sets and the right side
    from the domain's own exact filter (domain/belief.py) and the value set. Exact up to the prunes' epsilon.
    """
    generator = torch.Generator().manual_seed(BELLMAN_SEED)
    draws = -torch.log(torch.rand(BELLMAN_BELIEFS, model.num_states, generator=generator, dtype=torch.float64))
    beliefs = torch.cat([draws / draws.sum(1, keepdim=True), model.initial_belief.unsqueeze(0),
                         torch.eye(model.num_states, dtype=torch.float64)])
    q = q_values(action_values, beliefs)                                           # (B, A)
    largest = 0.0
    for a in range(model.num_actions):
        action = torch.full((beliefs.shape[0],), a, dtype=torch.int64)
        probabilities = observation_distribution(model, beliefs, action)           # (B, O)
        if bool((probabilities <= 0.0).any()):
            raise RuntimeError("an observation of probability 0 at a sampled belief: the check needs another belief set.")
        backup = beliefs @ model.reward[a]
        for o in range(model.num_observations):
            successor = belief_update(model, beliefs, action, torch.full_like(action, o))
            backup = backup + model.discount * probabilities[:, o] * value.value(successor)
        largest = max(largest, float((q[:, a] - backup).abs().max()))
    return largest


def episode_terms(model: FinitePOMDP, value: AlphaVectorSet, action_values: list[AlphaVectorSet], actions: Tensor,
                  observations: Tensor, rewards: Tensor) -> dict[str, Tensor]:
    """
    Section 2 for a batch of episodes (actions, observations, rewards of shape (B, T)): per episode G_T, D_adv, D_res,
    gamma^T V(b_T) and X, float64 of shape (B,).
    """
    batch, steps = actions.shape
    belief = initial_beliefs(model, batch, actions.device)
    beliefs = [belief]
    for t in range(steps):                                     # b_{t+1} = tau(b_t, a_t, o_{t+1}); observations[:, t] is o_{t+1}
        belief = belief_update(model, belief, actions[:, t], observations[:, t])
        beliefs.append(belief)
    stacked = torch.stack(beliefs, 1).double().cpu()           # (B, T + 1, S)
    flat = stacked.reshape(-1, stacked.shape[-1])
    v = value.value(flat).reshape(batch, steps + 1)
    q = q_values(action_values, flat).reshape(batch, steps + 1, -1)
    taken = q[:, :steps].gather(2, actions.cpu().long().unsqueeze(-1)).squeeze(-1)
    best = q[:, :steps].max(dim=2).values
    weights = model.discount ** torch.arange(steps, dtype=torch.float64)
    terms = {"G": discounted_returns(rewards.cpu(), model.discount),
             "D_adv": ((best - taken) * weights).sum(1),
             "D_res": ((v[:, :steps] - best) * weights).sum(1),
             "truncation": model.discount ** steps * v[:, steps]}
    terms["X"] = terms["G"] + terms["D_adv"] + terms["D_res"] + terms["truncation"]
    return terms


def _stderr(x: Tensor) -> float:
    return float(x.std()) / math.sqrt(len(x))


def play(sweep: str, seeds: list[int], sets: list[int], episodes: int, out: Path | None) -> None:
    torch.set_num_threads(1)
    out = OUT if out is None else out
    if (episodes == SETTINGS.episodes) != (out == OUT):
        raise ValueError(f"{OUT} holds the registered size ({SETTINGS.episodes} episodes) and nothing else.")
    unknown = [s for s in sets if s not in EVALUATION_SEEDS]
    if unknown:
        raise ValueError(f"evaluation seeds {unknown} are not among the registered {EVALUATION_SEEDS}.")
    commit = subprocess.run(["git", "log", "-1", "--format=%H"], check=True, capture_output=True, text=True).stdout.strip()
    tiger = build_tiger_pomdp()
    solution = solve_infinite_horizon(tiger, tolerance=SETTINGS.solver_tolerance, prune_epsilon=1e-6)
    action_values = action_value_functions(tiger, solution.value_function, 1e-6)
    v0 = float(solution.value_function.value(tiger.initial_belief.unsqueeze(0)))
    bellman = bellman_check(tiger, solution.value_function, action_values)       # section 2a, once per process
    if bellman > BELLMAN_TOLERANCE:
        raise RuntimeError(f"the per-action sets differ from the one-step backup of the value set by {bellman:.3g} at a "
                           f"sampled belief (tolerance {BELLMAN_TOLERANCE}; section 2a).")
    print(f"backup check (section 2a): largest |Q - backup| {bellman:.3g} over {BELLMAN_BELIEFS + 1 + tiger.num_states} "
          "beliefs", flush=True)
    (out / sweep).mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        todo = [e for e in sets if not (out / sweep / f"seed{seed}_set{e}.json").exists()]
        if not todo:
            continue
        start = time.time()
        trained = load_trained_run(SWEEPS[sweep] / f"seed{seed}", CPU)
        run, cfg = trained.run, trained.cfg
        model = run.eval_agent.model
        # Probes as analyze_beliefs fits the decoded-belief agents' (random fit set: stream 1, uniform agent on 6).
        fit_env = BatchedPOMDPEnv(tiger, episodes, cfg.env.max_steps, stream_seed(SETTINGS.seed, 1), CPU)
        uniform = UniformRandomAgent(tiger.num_actions, episodes, stream_seed(SETTINGS.seed, 6), CPU)
        fit_set = build_probe_dataset(tiger, run.acting_filter, play_episodes(fit_env, uniform)[0])
        torch.manual_seed(LINEAR_PROBE_SEED)
        probes = {"linear": fit_linear_probe(fit_set), "mlp": fit_mlp_probe(fit_set, steps=SETTINGS.mlp_probe_steps)}
        fitted = time.time() - start
        for evaluation_seed in todo:
            set_start = time.time()
            env = lambda: BatchedPOMDPEnv(tiger, episodes, cfg.env.max_steps, stream_seed(evaluation_seed, 5), CPU)  # noqa: E731
            planner = PlanningAgent(
                model, BeliefTreeSearch(model, cfg.mcts.num_simulations, cfg.mcts.c_puct, cfg.mcts.dirichlet_alpha,
                                        dirichlet_epsilon=0.0, seed=stream_seed(evaluation_seed, 7)),
                episodes, temperature=0.0, seed=stream_seed(evaluation_seed, 8), device=CPU)
            agents = {"optimal": ExactBeliefAgent(tiger, action_values, episodes, CPU),
                      **{f"decoded_{kind}": DecodedBeliefAgent(run.acting_filter, probes[kind], action_values,
                                                               tiger.num_actions, tiger.num_observations, episodes)
                         for kind in ("mlp", "linear")},
                      "learned_planner": planner}
            terms = {}
            for name, agent in agents.items():
                batch = play_episodes(env(), agent)[0]
                terms[name] = episode_terms(tiger, solution.value_function, action_values, batch.actions,
                                            batch.observations, batch.rewards)
                z = (float(terms[name]["X"].mean()) - v0) / _stderr(terms[name]["X"])
                if abs(z) > IDENTITY_TOLERANCE_SE:
                    raise RuntimeError(f"{sweep} seed {seed} set {evaluation_seed} {name}: mean X differs from V(b0) by "
                                       f"{z:.1f} standard errors; beliefs, backup or alignment are wrong (section 2).")
                terms[name]["z"] = z
            if float(terms["optimal"]["D_adv"].abs().max()) > 1e-9:
                raise RuntimeError("the optimal agent took an action below argmax Q; it must act on the same Q (section 2).")
            row = {"sweep": sweep, "seed": seed, "evaluation_seed": evaluation_seed, "commit": commit, "episodes": episodes,
                   "checkpoint_collection": trained.checkpoint_collection, "v0": v0,
                   "bellman_check_max_abs": bellman, "agents": {}}
            opt = terms["optimal"]
            for name in AGENTS:
                t = terms[name]
                gap = t["G"] - opt["G"]                                        # the paper's estimator, paired per episode
                main = -(t["D_adv"] - opt["D_adv"])                            # minus the loss's main term (a return gap)
                correction = -((t["D_res"] + t["truncation"]) - (opt["D_res"] + opt["truncation"]))
                regret_sum = main + correction                                  # an unbiased estimate of the same gap
                row["agents"][name] = {
                    "return": float(t["G"].mean()), "identity_z": t["z"],
                    "paired_gap": float(gap.mean()), "paired_gap_se": _stderr(gap),
                    "regret_sum_gap": float(regret_sum.mean()), "regret_sum_gap_se": _stderr(regret_sum),
                    "advantage_term": float(main.mean()), "correction_term": float(correction.mean()),
                    "paired_gap_sd": float(gap.std()), "regret_sum_gap_sd": float(regret_sum.std()),
                    "steps_off_argmax": float(((t["D_adv"] > 0).double()).mean())}
            row["seconds"] = {"probe_fit": fitted, "set": time.time() - set_start}
            tmp = out / sweep / f"seed{seed}_set{evaluation_seed}.json.tmp"
            tmp.write_text(json.dumps(row))
            os.replace(tmp, out / sweep / f"seed{seed}_set{evaluation_seed}.json")
            print(f"{sweep} seed {seed} set {evaluation_seed}: identity |z| <= "
                  f"{max(abs(row['agents'][a]['identity_z']) for a in AGENTS):.1f}; {time.time() - set_start:.0f} s "
                  "(values are read once, by readout)", flush=True)


def _interval(values: list[float], digits: int) -> str:
    x = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return f"{x.mean():.{digits}f} [{x.mean() - half:.{digits}f}, {x.mean() + half:.{digits}f}]"


def _crossed(table: np.ndarray) -> dict[str, float]:
    """Runs (rows) by episode sets (columns), two crossed random factors without replication (PROTOCOL C-q.9)."""
    runs, sets = table.shape
    grand, row_means, column_means = table.mean(), table.mean(axis=1), table.mean(axis=0)
    ms_run = sets * ((row_means - grand) ** 2).sum() / (runs - 1)
    ms_set = runs * ((column_means - grand) ** 2).sum() / (sets - 1)
    residual = table - row_means[:, None] - column_means[None, :] + grand
    df_res = (runs - 1) * (sets - 1)
    ms_res = (residual ** 2).sum() / df_res
    variance = (ms_run + ms_set - ms_res) / (runs * sets)
    out = {"mean": float(grand), "sd_run": math.sqrt(max((ms_run - ms_res) / sets, 0.0)),
           "sd_set": math.sqrt(max((ms_set - ms_res) / runs, 0.0)), "sd_res": math.sqrt(ms_res),
           "half": float("nan"), "df": float("nan")}
    if variance > 0:
        df = (ms_run + ms_set - ms_res) ** 2 / (ms_run ** 2 / (runs - 1) + ms_set ** 2 / (sets - 1) + ms_res ** 2 / df_res)
        out["half"], out["df"] = float(stats.t.ppf(0.975, df) * math.sqrt(variance)), float(df)
    return out


def readout(sweeps: list[str]) -> None:
    # C-w A2 reads all ten runs of every sweep in its scope on all five evaluation sets at once. The caller names the
    # scope as C-w's scope rule decided it (both sweeps, or rust_tiger_jepa alone), and every file of it must exist
    # before anything is printed (a review of 2026-12-11: a set or a sweep with no file at all was dropped silently).
    unknown = [sweep for sweep in sweeps if sweep not in SWEEPS]
    if unknown or "rust_tiger_jepa" not in sweeps or len(set(sweeps)) != len(sweeps):
        raise SystemExit(f"not read: the scope {sweeps} is not C-w's (rust_tiger_jepa, and rust_tiger_decoder unless the "
                         "scope rule left it out)")
    sets = list(EVALUATION_SEEDS)
    scope = {sweep: {(seed, e): OUT / sweep / f"seed{seed}_set{e}.json" for seed in SEEDS for e in sets} for sweep in sweeps}
    for sweep, files in scope.items():
        missing = [key for key, path in files.items() if not path.exists()]
        if missing:
            raise SystemExit(f"not read: {sweep} lacks {len(missing)} of {len(files)} files, the first (seed, set) "
                             f"{missing[0]}")
    for sweep, files in scope.items():
        rows = {key: json.loads(files[key].read_text()) for key in files}
        print(f"\n=== A2, {SWEEPS[sweep]}: the agents' return gap to the optimal agent by two estimators "
              f"({len(SEEDS)} runs x {len(sets)} episode sets {sets}, {SETTINGS.episodes} episodes each; commits "
              f"{sorted({row['commit'][:7] for row in rows.values()})})")
        worst = {a: max(abs(row["agents"][a]["identity_z"]) for row in rows.values()) for a in AGENTS}
        print(f"  identity check (section 2), largest |z| per agent: {worst}")
        for agent in AGENTS[1:]:
            print(f"\n  {agent} - optimal")
            for estimator in ("paired_gap", "regret_sum_gap", "advantage_term", "correction_term"):
                table = np.array([[rows[(seed, e)]["agents"][agent][estimator] for e in sets] for seed in SEEDS])
                print(f"    {estimator}")
                for column, e in enumerate(sets):
                    print(f"      episode set {e:<9} {_interval(table[:, column].tolist(), 3)}")
                if len(sets) > 1:
                    c = _crossed(table)
                    interval = (f"[{c['mean'] - c['half']:.3f}, {c['mean'] + c['half']:.3f}] (Satterthwaite df {c['df']:.1f})"
                                if not math.isnan(c["half"]) else "[variance of the grand mean estimated at or below 0]")
                    print(f"      crossed: {c['mean']:.3f} {interval}; sd run {c['sd_run']:.3f}, episode set "
                          f"{c['sd_set']:.3f}, residual {c['sd_res']:.3f}")
            for estimator in ("paired_gap_sd", "regret_sum_gap_sd"):
                pooled = math.sqrt(np.mean([rows[k]["agents"][agent][estimator] ** 2 for k in rows]))
                print(f"    per-episode sd, pooled over runs and sets, {estimator[:-3]}: {pooled:.3f}")
            print(f"    share of episodes with a step off argmax Q: "
                  f"{np.mean([rows[k]['agents'][agent]['steps_off_argmax'] for k in rows]):.4f}")
        cost = [row["seconds"]["set"] for row in rows.values()]
        print(f"\n  cost: {np.mean(cost) / 60:.1f} min per run and set on one CPU thread (plus the probe fit once per run)")


def main() -> None:
    parser = argparse.ArgumentParser(description="A2: the regret-sum estimator on the Tiger runs (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--sweep", required=True, choices=sorted(SWEEPS))
    p.add_argument("--seeds", required=True, type=lambda text: [int(k) for k in text.split(",")])
    p.add_argument("--sets", type=lambda text: [int(k) for k in text.split(",")], default=list(EVALUATION_SEEDS))
    p.add_argument("--episodes", type=int, default=SETTINGS.episodes)
    p.add_argument("--out", type=Path, default=None)
    r = sub.add_parser("readout")
    r.add_argument("--sweeps", required=True, type=lambda text: text.split(","),
                   help="C-w A2's scope: rust_tiger_jepa,rust_tiger_decoder, or rust_tiger_jepa under the scope rule")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("hide the GPU (CUDA_VISIBLE_DEVICES=): this analysis runs on the CPU (section 5).")
    if args.command == "play":
        play(args.sweep, args.seeds, args.sets, args.episodes, args.out)
    else:
        readout(args.sweeps)


if __name__ == "__main__":
    main()
