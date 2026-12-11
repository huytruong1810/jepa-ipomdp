# ABSOLUTE PATH: reports/2026-12-10_review_checks/wumpus_value_checks.py
# ==============================================================================
# A4: THE LEARNED VALUE AT THE GOLD AND AFTER THE GAME, THE GRAB REWARD, IDLING AND THE OBSERVATION PRUNE (WUMPUS)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Why (the internal ICANN 2027 review of 2026-12-09, items M7a and M7c; check A4, ordered on 2026-12-09;
#    development data only):
#    - M7a: the agent grabs the gold only because two errors cancel. At the gold, Q(GRAB) = R(z, GRAB) + gamma V(the
#      game-over child), while not grabbing is worth about -1 + gamma V(the glitter latent). The learned value at the
#      glitter latent was read above 999, the most any game pays (exact_model_play.py, note 3a; phantom_reward_diag.py,
#      Python code), and the game-over child's learned value was far from its true 0. The reviewer's test (its comment
#      of 2026-12-11, item 7): print V(glitter latent) beside R(z, GRAB) + gamma V(the latent after GRAB). If they agree,
#      the value at the gold is a consistent backup of one error (the finished game is not worth 0), not two errors
#      that cancel, and M7a is reworded.
#    - M7a also asks for R(z, GRAB) where the gold is known, the two-hot bin spacing near +-1000, and (its point 7) the
#      ERROR correlation of the two value heads of the double estimate: their values correlate at 0.9999 across states
#      (PROTOCOL C-h), which does not say whether their errors do.
#    - The reviewer's other ask: what idling is. GRAB is about 40% and SHOOT 10% of the live actions on development
#      seed 0, and most of them do nothing.
#    - M7c: observation branches below observation_prune (delta = 1e-3) leave the tree. The death penalty enters
#      through the reward head's edge reward, which is never pruned, so a pruned branch moves an action value by about
#      one point at most (the reviewer's correction of 2026-12-11, accepted: the count of pruned death branches is
#      dropped). The delta = 0 replay stays as the control; the expectation is no difference.
#
# 2. States and truth:
#    - The runs: development seeds 0 and 1 of the migrated code (runs/sweeps/rust_wumpus_dev, stage l0), best.pt,
#      the development analysis set (analysis seed 12345, 512 games). The learned planner's games are replayed exactly
#      as experiments/wumpus.py analyze_wumpus_run plays them (simulator stream 1, search stream 2, agent stream 3,
#      Dirichlet off, temperature 0) and must equal analysis/games.npz bit for bit (else it raises): every number here
#      is about the games the report scored. The latents are the planner's own (model.update along each game).
#    - A live step is one whose action was taken before the game ended (the ending step included). The glitter
#      latents are the live latents whose current percept has GLITTER: the agent stands on the gold, GRAB pays 999
#      and ends the game, so V*(glitter latent) = 999 exactly. The post-game latents follow the first GAME_OVER percept
#      (the first, and the later ones of the window); their true value is 0. The imagined children of the tree's
#      game-over branches (GRAB at a glitter latent, FORWARD at any live latent) have true value 0 too.
#    - The two heads' errors are measured where the truth is exact (glitter latents: 999; post-game latents and
#      game-over children: 0); there is no exact value elsewhere in Wumpus World.
#
# 3. Quantities (per seed; no pass rule):
#    - at the glitter latents: V (the double value, (A + B) / 2), V_A, V_B and V - 999; R(z, GRAB) against 999;
#      P(GAME_OVER | z, GRAB); V of the game-over child of GRAB; the one-step Q1(z, a) = R(z, a) + gamma
#      sum_o P(o | z, a) V(child), unpruned and as the tree forms it (branches below delta dropped and the rest
#      renormalised); THE TEST: V - Q1(z, GRAB), and the decomposition
#          V - 999 = [R(z, GRAB) - 999] + gamma sum_o P(o | z, GRAB) V(child) + [V - Q1(z, GRAB)],
#      i.e. the reward head's error, the backed-up value behind the grab, and the Bellman residual of the value head;
#      how often GRAB is the argmax of Q1 and how often the agent grabbed there;
#    - at the post-game latents: V, V_A, V_B, split into the first (by outcome: won, died) and the later ones;
#    - at the game-over children: V of GRAB's (glitter latents) and FORWARD's (live latents where that branch is kept,
#      P >= delta), with its weight gamma P V in Q1(z, FORWARD);
#    - the two heads' error correlation (Pearson) and sign agreement at each class of exact-truth states;
#    - R(z, GRAB) at live latents without GLITTER (exact -1);
#    - the two-hot bins (model.codec, the one codec of the reward and value heads) bracketing 0, 999 and -1001;
#    - the live action mix, and idling: GRAB without GLITTER and SHOOT after the first SHOOT of the game (both pay -1
#      and change nothing), as shares of the live actions, by game outcome;
#    - the delta = 0 replay (BeliefTreeSearch observation_prune 0: every branch kept, nothing renormalised), paired per
#      game with the stock replay: the mean return difference with a 95% interval over games, the games and decisions
#      that changed, and the outcome rates at both.
#
# 4. Memory: every expansion is chunked (CHUNK latents per call; an unchunked expansion crashed the WSL2 VM twice on
#    2026-10-26, go_value_diag.py section 2). The delta = 0 search keeps all 165 branches of every expansion in the
#    host tree (about 80 bytes each, about 0.35 GB at 512 roots and 51 expansions); the GPU state store keeps every
#    child latent at either delta (planning/mcts.py, _StateStore).
#
# 5. Use (one GPU process through the queue; stage runs/week/stages.d/l4_wumpus_value_checks.sh):
#      .venv/bin/python reports/2026-12-10_review_checks/wumpus_value_checks.py --seeds 0,1 \
#          > reports/2026-12-10_review_checks/wumpus_value_checks.log
#    Output: runs/wumpus/review_checks/value_checks/seed<k>.json (written atomically; a seed whose file exists is
#    skipped) and the printed tables. Development data: read freely.
# ==============================================================================

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from ipomdp.agents import PlanningAgent
from ipomdp.domain import WumpusSimulator, WumpusWorld
from ipomdp.domain.wumpus import GAME_OVER, Percept, WumpusAction, game_outcome_flags
from ipomdp.experiments.runs import load_trained_run
from ipomdp.experiments.wumpus import WumpusAnalysisSettings, _game_rows
from ipomdp.models.heads import ValuePair
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training import play_episodes, stream_seed

SWEEP = Path("runs/sweeps/rust_wumpus_dev")
OUT = Path("runs/wumpus/review_checks/value_checks")
SETTINGS = WumpusAnalysisSettings()               # development set: analysis seed 12345, 512 games, best.pt
CHUNK = 512                                       # latents per expansion (section 4)
WIN = 999.0                                       # V* at a glitter latent: GRAB pays 1000 - 1 and ends the game
FORWARD, GRAB, SHOOT = int(WumpusAction.FORWARD), int(WumpusAction.GRAB), int(WumpusAction.SHOOT)
NAMES = [action.name for action in WumpusAction]


def play(model, cfg, world: WumpusWorld, prune: float, device: torch.device):
    """Section 2: the learned planner's games of analyze_wumpus_run, with the given observation prune."""
    n = SETTINGS.episodes
    planner = PlanningAgent(
        model, BeliefTreeSearch(model, cfg.mcts.num_simulations, cfg.mcts.c_puct, cfg.mcts.dirichlet_alpha,
                                dirichlet_epsilon=0.0, seed=stream_seed(SETTINGS.seed, 2), observation_prune=prune),
        n, temperature=0.0, seed=stream_seed(SETTINGS.seed, 3), device=device)
    episodes, _ = play_episodes(WumpusSimulator(world, n, cfg.env.max_steps, stream_seed(SETTINGS.seed, 1), device),
                                planner)
    del planner                                    # BeliefTreeSearch keeps its last trees
    torch.cuda.empty_cache()
    return episodes


@torch.no_grad()
def expanded(model, latents: torch.Tensor) -> dict[str, torch.Tensor]:
    """Section 4: the planner's one-step expansion of (N, D) latents, CHUNK at a time, on the CPU in float64, with
    both heads' values at the game-over children of GRAB and FORWARD."""
    if latents.shape[0] == 0:
        raise ValueError("no latents of this class in these games: the check has nothing to read.")
    parts: dict[str, list[torch.Tensor]] = {}
    for start in range(0, latents.shape[0], CHUNK):
        e = model.expand(latents[start:start + CHUNK])
        values = {"rewards": e.rewards, "probs": e.observation_probs, "child_values": e.next_values}
        for action, name in ((GRAB, "grab"), (FORWARD, "forward")):
            a_values, b_values = model.value_head.head_values(e.next_states[:, action, GAME_OVER], model.codec)
            values[f"{name}_over_a"], values[f"{name}_over_b"] = a_values, b_values
        for key, value in values.items():
            parts.setdefault(key, []).append(value.double().cpu())
        del e
    return {key: torch.cat(value) for key, value in parts.items()}


@torch.no_grad()
def head_values(model, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """V_A and V_B of (N, D) latents, CHUNK at a time, on the CPU in float64."""
    if latents.shape[0] == 0:
        raise ValueError("no latents of this class in these games: the check has nothing to read.")
    a_parts, b_parts = [], []
    for start in range(0, latents.shape[0], CHUNK):
        a_values, b_values = model.value_head.head_values(latents[start:start + CHUNK], model.codec)
        a_parts.append(a_values.double().cpu())
        b_parts.append(b_values.double().cpu())
    return torch.cat(a_parts), torch.cat(b_parts)


def one_step_q(e: dict[str, torch.Tensor], gamma: float, prune: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Section 3: Q1(z, a) unpruned, and as the tree forms it (branches below prune dropped, the rest renormalised)."""
    p, child = e["probs"], e["child_values"]
    unpruned = e["rewards"] + gamma * (p * child).sum(-1)
    kept = p * (p >= prune)
    pruned = e["rewards"] + gamma * (kept * child).sum(-1) / kept.sum(-1)
    return unpruned, pruned


def errors(a_values: torch.Tensor, b_values: torch.Tensor, truth: float) -> dict:
    """Section 3: the two heads' errors against an exact value: means, Pearson correlation, sign agreement."""
    ea, eb = (a_values - truth).numpy(), (b_values - truth).numpy()
    corr = float(np.corrcoef(ea, eb)[0, 1]) if len(ea) > 2 and ea.std() > 0 and eb.std() > 0 else float("nan")
    return {"n": int(len(ea)), "mean_a": float(ea.mean()) if len(ea) else float("nan"),
            "mean_b": float(eb.mean()) if len(eb) else float("nan"), "pearson": corr,
            "same_sign": float((np.sign(ea) == np.sign(eb)).mean()) if len(ea) else float("nan")}


def summary(x: torch.Tensor) -> dict:
    x = x.double()
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(x.median()), "min": float(x.min()),
            "max": float(x.max())}


def checks(seed: int, device: torch.device) -> dict:
    run_dir = SWEEP / f"seed{seed}"
    trained = load_trained_run(run_dir, device)
    world, run, cfg = trained.setup.domain, trained.run, trained.cfg
    model = run.eval_agent.model
    if not isinstance(world, WumpusWorld) or model.horizon is not None:
        raise TypeError(f"{run_dir}: A4 reads a plain-latent Wumpus World run.")
    if not isinstance(model.value_head, ValuePair):
        raise TypeError(f"{run_dir}: A4 reads the two heads of the double value (model.value_estimator=double).")
    gamma, prune = world.discount, cfg.mcts.observation_prune
    row: dict = {"run": str(run_dir), "checkpoint_collection": trained.checkpoint_collection,
                 "analysis_seed": SETTINGS.seed, "games": SETTINGS.episodes, "observation_prune": prune}

    # The stock replay, checked against the report's games (section 2).
    started = time.time()
    episodes = play(model, cfg, world, prune, device)
    row["seconds_stock"] = time.time() - started
    played = _game_rows("learned_planner", episodes, gamma)          # the analysis's own rows (section 2)
    with np.load(run_dir / SETTINGS.output / "games.npz") as stored:
        different = [key for key in played if not np.array_equal(played[key], stored[key])]
    if different:
        raise RuntimeError(f"{run_dir}: the replay does not reproduce {SETTINGS.output}/games.npz bit for bit "
                           f"({', '.join(different)} differ).")
    returns = played["learned_planner.return"].astype(np.float64)
    print(f"\n== {run_dir} best.pt (collection {trained.checkpoint_collection}), set {SETTINGS.seed}, {SETTINGS.episodes} "
          f"games: the replay equals {SETTINGS.output}/games.npz bit for bit ({row['seconds_stock']:.0f} s)", flush=True)

    # The planner's latents along each game, the percepts and the live steps.
    if episodes.initial_observations is None:
        raise ValueError("Wumpus World games carry an initial percept.")
    actions, observations, rewards = episodes.actions, episodes.observations, episodes.rewards
    n, steps = actions.shape
    with torch.no_grad():
        latents = [model.initial_states(n, episodes.initial_observations)]
        for t in range(steps):
            latents.append(model.update(latents[-1], actions[:, t], observations[:, t]))
    z = torch.stack(latents, 1)                                                  # (n, T + 1, D): z_t before a_t
    percept = torch.cat([episodes.initial_observations[:, None], observations], 1)  # (n, T + 1): o_t
    over = rewards.abs() >= 998                                                  # the step that ends the game
    live = (over.long().cumsum(1) - over.long()) == 0                            # (n, T): a_t taken in a live state
    won, died = game_outcome_flags(rewards)
    glitter = live & ((percept[:, :steps] & int(Percept.GLITTER)) != 0) & (percept[:, :steps] != GAME_OVER)

    # Glitter latents: the test of section 3.
    zg = z[:, :steps][glitter]
    va, vb = head_values(model, zg)
    v = 0.5 * (va + vb)
    e = expanded(model, zg)
    q1, q1_tree = one_step_q(e, gamma, prune)
    behind = gamma * (e["probs"][:, GRAB] * e["child_values"][:, GRAB]).sum(-1)    # gamma sum_o P V(child) of GRAB
    others = torch.cat([q1_tree[:, :GRAB], q1_tree[:, GRAB + 1:]], 1)
    grabbed = (actions[glitter] == GRAB).cpu()
    g = {"latents": int(len(zg)), "games": int(glitter.any(1).sum()),
         "V": summary(v), "V_A": summary(va), "V_B": summary(vb), "V_minus_999": summary(v - WIN),
         "share_V_above_999": float((v > WIN).double().mean()) if len(v) else float("nan"),
         "R_grab": summary(e["rewards"][:, GRAB]), "P_game_over_grab": summary(e["probs"][:, GRAB, GAME_OVER]),
         "V_grab_child": summary(e["child_values"][:, GRAB, GAME_OVER]),
         "Q1_grab": summary(q1[:, GRAB]), "Q1_grab_tree": summary(q1_tree[:, GRAB]),
         "best_other_Q1_tree": summary(others.max(1).values),
         "test_V_minus_Q1_grab": summary(v - q1[:, GRAB]), "test_abs_V_minus_Q1_grab": summary((v - q1[:, GRAB]).abs()),
         "decomposition": {"reward_error": summary(e["rewards"][:, GRAB] - WIN), "backed_up_child": summary(behind),
                           "bellman_residual": summary(v - q1[:, GRAB])},
         "share_grab_argmax_Q1_tree": float((q1_tree.argmax(1) == GRAB).double().mean()) if len(v) else float("nan"),
         "share_grabbed": float(grabbed.double().mean()) if len(v) else float("nan"),
         "head_errors": errors(va, vb, WIN),
         "grab_child_head_errors": errors(e["grab_over_a"], e["grab_over_b"], 0.0)}
    row["glitter"] = g

    # Post-game latents (section 2): the first after the game ended, and the later ones of the window.
    ended = over.any(1)
    first = torch.where(ended, over.long().argmax(1), torch.full_like(ended, -1, dtype=torch.long))
    post = torch.zeros(n, steps + 1, dtype=torch.bool, device=z.device)
    for b in torch.nonzero(ended).flatten().tolist():
        post[b, int(first[b]) + 1:] = True
    if bool((percept[post] != GAME_OVER).any()):
        raise RuntimeError("a latent after the game's end has a percept other than GAME_OVER.")
    first_mask = torch.zeros_like(post)
    ended_rows = torch.nonzero(ended).flatten()
    first_mask[ended_rows, first[ended_rows] + 1] = True
    later_mask = post & ~first_mask
    pa, pb = head_values(model, z[first_mask])
    la, lb = head_values(model, z[later_mask])
    first_won = won[first_mask.any(1)].cpu()                                       # rows in the same (game) order
    row["post_game"] = {
        "first": {"V": summary(0.5 * (pa + pb)), "V_won": summary(0.5 * (pa + pb)[first_won]),
                  "V_died": summary(0.5 * (pa + pb)[~first_won]), "head_errors": errors(pa, pb, 0.0)},
        "later": {"V": summary(0.5 * (la + lb)), "abs_V": summary((0.5 * (la + lb)).abs()),
                  "head_errors": errors(la, lb, 0.0)}}

    # Every live latent: the GRAB reward without GLITTER and FORWARD's game-over child (section 3).
    zl = z[:, :steps][live]
    el = expanded(model, zl)
    no_glitter = ~glitter[live].cpu()
    kept_death = el["probs"][:, FORWARD, GAME_OVER] >= prune
    death_value = 0.5 * (el["forward_over_a"] + el["forward_over_b"])
    row["live"] = {"latents": int(len(zl)), "R_grab_no_glitter": summary(el["rewards"][no_glitter, GRAB]),
                   "forward_over_kept_share": float(kept_death.double().mean()),
                   "V_forward_child_kept": summary(death_value[kept_death]),
                   "weight_in_Q1_forward_kept": summary(gamma * el["probs"][kept_death, FORWARD, GAME_OVER]
                                                        * death_value[kept_death]),
                   "forward_child_head_errors": errors(el["forward_over_a"][kept_death],
                                                       el["forward_over_b"][kept_death], 0.0)}
    del el

    # The two-hot bins near 0, 999 and -1001 (section 3).
    bins = model.codec.bins.double().cpu()
    brackets = {}
    for target in (0.0, WIN, -1001.0):
        above = int(torch.searchsorted(bins, torch.tensor([target], dtype=torch.float64), right=True))
        lower, upper = float(bins[max(above - 1, 0)]), float(bins[min(above, len(bins) - 1)])
        brackets[f"{target:g}"] = {"lower": lower, "upper": upper, "spacing": upper - lower}
    row["codec"] = {"num_bins": int(model.codec.num_bins), "max_abs_value": float(model.codec.max_abs_value),
                    "brackets": brackets}

    # The live action mix and idling (section 3), by outcome.
    acts = actions
    glitter_now = ((percept[:, :steps] & int(Percept.GLITTER)) != 0) & (percept[:, :steps] != GAME_OVER)
    shot_before = ((acts == SHOOT).long().cumsum(1) - (acts == SHOOT).long()) > 0
    idle_grab = live & (acts == GRAB) & ~glitter_now
    idle_shoot = live & (acts == SHOOT) & shot_before
    unfinished = ~(won | died)
    mix = {}
    for label, games in (("all", torch.ones_like(won)), ("won", won), ("died", died), ("unfinished", unfinished)):
        mask = live & games[:, None]
        count = int(mask.sum())
        mix[label] = {"games": int(games.sum()), "live_actions": count,
                      **{name: float(((acts == a) & mask).sum()) / max(count, 1) for a, name in enumerate(NAMES)},
                      "idle_grab": float((idle_grab & mask).sum()) / max(count, 1),
                      "idle_shoot": float((idle_shoot & mask).sum()) / max(count, 1)}
    row["action_mix"] = mix

    # The delta = 0 replay, paired per game with the stock one (section 3).
    started = time.time()
    zero = play(model, cfg, world, 0.0, device)
    row["seconds_delta0"] = time.time() - started
    zero_returns = _game_rows("learned_planner", zero, gamma)["learned_planner.return"].astype(np.float64)
    d = zero_returns - returns
    half = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))) if d.std() > 0 else 0.0
    changed = (zero.actions != actions).any(1)
    first_change = [int(torch.nonzero(zero.actions[b] != actions[b])[0]) for b in torch.nonzero(changed).flatten().tolist()]
    zero_won, zero_died = game_outcome_flags(zero.rewards)
    row["delta0"] = {"mean_difference": float(d.mean()), "lo": float(d.mean()) - half, "hi": float(d.mean()) + half,
                     "games_changed": int(changed.sum()), "first_changed_decision": summary(torch.tensor(first_change)),
                     "stock": {"return": float(returns.mean()), "won": float(won.double().mean()),
                               "died": float(died.double().mean())},
                     "delta0": {"return": float(zero_returns.mean()), "won": float(zero_won.double().mean()),
                                "died": float(zero_died.double().mean())}}
    return row


def show(row: dict) -> None:
    g, p, live, mix = row["glitter"], row["post_game"], row["live"], row["action_mix"]
    f = lambda s, key="mean": f"{s[key]:+.2f}" if s.get("n") else "n/a"  # noqa: E731
    print(f"  glitter latents: {g['latents']} in {g['games']} games (V* = 999)")
    print(f"    V (double) {f(g['V'])} (median {f(g['V'], 'median')}; V_A {f(g['V_A'])}, V_B {f(g['V_B'])}); "
          f"V - 999 {f(g['V_minus_999'])}; share above 999 {g['share_V_above_999']:.3f}")
    print(f"    R(z, GRAB) {f(g['R_grab'])} (exact 999); P(GAME_OVER | z, GRAB) {g['P_game_over_grab'].get('mean', float('nan')):.4f}; "
          f"V(the game-over child of GRAB) {f(g['V_grab_child'])} (exact 0)")
    print(f"    THE TEST: V {f(g['V'])} beside Q1(z, GRAB) = R + gamma sum_o P V(child) {f(g['Q1_grab'])} "
          f"(as the tree forms it {f(g['Q1_grab_tree'])}); V - Q1 {f(g['test_V_minus_Q1_grab'])}, |V - Q1| "
          f"{f(g['test_abs_V_minus_Q1_grab'])}")
    dec = g["decomposition"]
    print(f"    V - 999 = reward error {f(dec['reward_error'])} + backed-up child {f(dec['backed_up_child'])} "
          f"+ Bellman residual {f(dec['bellman_residual'])}")
    print(f"    best other action's Q1 {f(g['best_other_Q1_tree'])}; GRAB is the argmax of Q1 at "
          f"{g['share_grab_argmax_Q1_tree']:.3f}; the agent grabbed at {g['share_grabbed']:.3f}")
    for label, err in (("heads at glitter latents", g["head_errors"]), ("heads at GRAB's game-over child", g["grab_child_head_errors"])):
        print(f"    {label}: errors A {err['mean_a']:+.2f}, B {err['mean_b']:+.2f}; Pearson {err['pearson']:.3f}; "
              f"same sign {err['same_sign']:.3f} (n {err['n']})")
    print(f"  post-game latents (V* = 0): first {f(p['first']['V'])} (won {f(p['first']['V_won'])}, died "
          f"{f(p['first']['V_died'])}; n {p['first']['V'].get('n', 0)}); later {f(p['later']['V'])}, |V| max "
          f"{p['later']['abs_V'].get('max', float('nan')):.2f} (n {p['later']['V'].get('n', 0)})")
    for label, err in (("first", p["first"]["head_errors"]), ("later", p["later"]["head_errors"])):
        print(f"    heads, {label}: errors A {err['mean_a']:+.3f}, B {err['mean_b']:+.3f}; Pearson {err['pearson']:.3f}; "
              f"same sign {err['same_sign']:.3f}")
    print(f"  live latents {live['latents']}: R(z, GRAB) without GLITTER {f(live['R_grab_no_glitter'])} (exact -1); "
          f"FORWARD's game-over branch kept (P >= delta) at {live['forward_over_kept_share']:.3f}, its child's V "
          f"{f(live['V_forward_child_kept'])} (exact 0), weight gamma P V in Q1(FORWARD) {f(live['weight_in_Q1_forward_kept'])}")
    err = live["forward_child_head_errors"]
    print(f"    heads at FORWARD's game-over child: errors A {err['mean_a']:+.2f}, B {err['mean_b']:+.2f}; Pearson "
          f"{err['pearson']:.3f}; same sign {err['same_sign']:.3f} (n {err['n']})")
    codec = row["codec"]
    print(f"  two-hot bins: {codec['num_bins']} over +-{codec['max_abs_value']:g}; " + "; ".join(
        f"{target}: [{b['lower']:.1f}, {b['upper']:.1f}] spacing {b['spacing']:.2f}" for target, b in codec["brackets"].items()))
    for label, m in mix.items():
        print(f"  live actions, {label} ({m['games']} games, {m['live_actions']} actions): "
              + ", ".join(f"{name} {m[name]:.3f}" for name in NAMES)
              + f"; idle GRAB (no GLITTER) {m['idle_grab']:.3f}, idle SHOOT (arrow spent) {m['idle_shoot']:.3f}")
    z = row["delta0"]
    print(f"  delta = 0 against delta = {row['observation_prune']:g}, paired over {row['games']} games: "
          f"{z['mean_difference']:+.2f} [{z['lo']:+.2f}, {z['hi']:+.2f}]; games changed {z['games_changed']} "
          f"(first changed decision {z['first_changed_decision']}); return {z['stock']['return']:.1f} -> "
          f"{z['delta0']['return']:.1f}, won {z['stock']['won']:.3f} -> {z['delta0']['won']:.3f}, died "
          f"{z['stock']['died']:.3f} -> {z['delta0']['died']:.3f} ({row['seconds_delta0']:.0f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="A4: Wumpus value, grab-reward, idling and prune checks (module header).")
    parser.add_argument("--seeds", type=lambda text: [int(k) for k in text.split(",")], default=[0, 1])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The replay must equal the GPU analysis's games (section 2): run with the GPU visible.")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = OUT / f"seed{seed}.json"
        if path.exists():
            print(f"seed {seed}: {path} exists, shown from the file", flush=True)
            row = json.loads(path.read_text())
        else:
            row = checks(seed, device)
            partial = path.with_name(path.stem + ".partial.json")
            partial.write_text(json.dumps(row, indent=2))
            os.replace(partial, path)
        show(row)


if __name__ == "__main__":
    main()
