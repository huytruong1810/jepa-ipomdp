# ABSOLUTE PATH: reports/2026-10-02_wumpus_diagnostics/exact_model_play.py
# ==============================================================================
# DOES THE EXACT ONE-STEP MODEL, WITH THE LEARNED VALUE AND FILTER, STOP THE IDLING IN PLAY? (PRIVILEGED BOUND)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question (2026-10-18):
#    - q_localise_diag.py (C9) showed OFFLINE that swapping the exact observation probabilities and rewards
#      into a depth-2 expectimax flips the declined turn-then-step decision at 48-81% of states (learned:
#      8-14%). Offline rankings have failed in play before (C3: teacher values, Q/A heads). Before building a
#      decision-aware model objective (Step C), this bounds what a perfect one-step model would be worth IN PLAY
#      with the agent's own value and filter, inside the unchanged 50-simulation belief-tree search.
#    - PASS -> the model is worth fixing (Step C). FAIL -> the offline ranking does not survive play; stop and
#      report before any method.
#
# 2. Method (usage: uv run python <this> <run dir> <arm> [<games>]; arms learned | EP | EPR | EPRt | smoke[:<arm>]):
#    - Networks: best.pt of a runs/sweeps/wumpus_retrain seed (load_trained_run). The 512 analysis games
#      (stream_seed(settings.seed, 1)), planner streams 2 and 3, Dirichlet off, temperature 0, as report.json.
#    - HybridSearchModel (the SearchModel protocol of planning/search_model.py) wraps the run's
#      LearnedSearchModel. A search state is [z (D), node id] in float32 (ids < 2^24 are exact). The id indexes a
#      tensor registry of exact beliefs: the hunter's own state (cell, heading, arrow, wumpus alive, done; the
#      same for every consistent layout, domain/wumpus.py section 5) for every node, and the consistent-layout
#      mask (L = 16,380 bools) only for nodes that were expanded (a "bank" row). A child is stored lazily as
#      (parent id, a, o) and its mask is materialised when it is expanded: mask_parent & (obs(parent, a) == o).
#      Roots are ids 0..B-1, tracked by WumpusBeliefTracker on the real observations; every update() clears
#      the registry back to the roots (BeliefTreeSearch builds a fresh tree at every act, mcts.py search()).
#    - expand() for N nodes (the learned part on the whole leaf batch, as in the stock planner, so the same
#      kernels give the same numbers; the exact part in chunks of 32): the learned expand gives the child latents z' = filter(z, a, o) for
#      every o (the planner's own children), learned rewards, probabilities and child values. For every action,
#      step_rules over the (N, L) layout hypotheses gives the exact quantities:
#        exact R(b, a) = mean reward over the consistent layouts;  exact P(o | b, a) = share of consistent
#        layouts emitting o;  the exact child's own state (done = an exact game over).
#    - Arms: learned = the stock planner (BeliefTreeSearch over the LearnedSearchModel; must reproduce
#      report.json); EP = exact P, learned rewards; EPR = exact P and R. The value is always the learned one at
#      the filter's latents, terminal children included (see 3a). EPRt = EPR with V = 0 at exact game-over
#      children (q_localise_diag.py's convention), kept only as the record of 3a. Pruning (observation_prune) applies to the exact
#      probabilities as to the learned ones; exact zeros are therefore never branched on.
#    - smoke: 32 games; asserts that the hybrid with no exact parts plays the stock planner's actions bit for bit,
#      checks the exact P and R of the hybrid against a per-node reference (q_localise_diag.py's exact_outcomes)
#      at the first expansion of every decision, then plays EPR and prints its action mix and time per decision.
#    - Per arm: return, win / death / unfinished, live action mix, cells visited per game; per-game discounted
#      returns saved to <run>/analysis/exact_play_<arm>.npz; the paired gain over learned when that file exists.
#
# 3. Pre-registered readout (written 2026-10-18 before any run; 5 seeds):
#    - PASS: EPR >= +100 paired (per game, 512 games) on >= 3 of 5 seeds, with the unfinished rate down and the
#      death rate up by at most 2 points on those seeds.
#    - EP vs EPR splits the observation head from the reward head (descriptive).
#    - FAIL: the offline ranking does not survive play (C3); stop and report before any method.
#    - Privileged diagnostic: the exact belief is a bound on what a perfect one-step model could do, never an agent.
# 3a. Protocol change after the smoke (2026-10-18, before any 512-game run; seed 0, 32 games):
#    - As first written, the exact arms set V = 0 at exact game-over children. That arm (now EPRt) won 0 of 32
#      games (learned: 10 of 32), with 0 deaths: at the gold cell the hunter bumped into a wall forever instead of
#      grabbing (log runs/wumpus/exact_play_smoke_seed0.log; trajectories from a scratch debug script). Mechanism:
#      Q(GRAB) = exact 999 + gamma * 0, while Q(bump) = -1 + gamma * V^(glitter latent) and V^ there exceeds
#      ~1,010; the learned planner grabs because its value at the post-GRAB latent is not 0. The learned value is
#      co-adapted with its own terminal latents, so zeroing them is not "the exact model with the learned value"
#      but a value/model mismatch (the head_swap_screen.py caveat).
#    - Changed: the learned value at every child, terminal children included (EPR, EP). Smoke of this arm
#      (logged as smoke:EPRv, runs/wumpus/exact_play_smoke_EPRv_seed0.log): 424.4 vs 232.1, paired +192 +- 123,
#      wins 31 -> 50%, deaths 0. The pass criterion of 3 is unchanged and applies to EPR as now defined.
#    - q_localise_diag.py's EP/EPR used V = 0 at exact terminal children; at its states (safe targets) that only
#      touches GRAB children, so its reading is unaffected in kind but not re-checked.
#
# 4. Result 2026-10-18 (runs/sweeps/wumpus_retrain seeds 0-4, best.pt, 512 paired games; every learned replay =
#    report.json; logs runs/wumpus/exact_play_{learned,EPR,EP}_seed{0..4}.log, chain runs/wumpus/exact_play_chain.sh,
#    system log exact_play_sysmon.log; EPR ~22-38 min per seed). **Readout: PASS on 5 of 5 seeds.**
#    | Seed | learned | EPR   | paired gain    | win          | death       | unfinished    |
#    | 0    | 236.7   | 460.4 | +223.7 +- 34.5 | 32.0 -> 55.3% | 0.8 -> 0.0% | 67.2 -> 44.7% |
#    | 1    | 156.8   | 321.7 | +164.9 +- 37.0 | 27.5 -> 43.4% | 4.7 -> 0.0% | 67.8 -> 56.6% |
#    | 2    | 233.1   | 400.3 | +167.2 +- 37.7 | 33.6 -> 47.9% | 4.1 -> 0.0% | 62.3 -> 52.1% |
#    | 3    | 174.7   | 433.7 | +259.0 +- 38.2 | 25.6 -> 51.6% | 2.9 -> 0.0% | 71.5 -> 48.4% |
#    | 4    | 199.7   | 423.8 | +224.1 +- 38.9 | 29.7 -> 50.8% | 3.1 -> 0.0% | 67.2 -> 49.2% |
#    | Mean | 200.2   | 408.0 | +207.8 +- 48 (t, 5 seeds) |   |             | 67.2 -> 50.2% |
#    - With the exact one-step model (P, R) and the agent's OWN value and filter inside the unchanged search, the
#      agent doubles its score (heuristic: 573) and never dies. C9 survives play (unlike the teacher-value and
#      Q/A-head arms of C3): the learned one-step model, not the value or the search, is what limits the agent,
#      worth ~+200 per game. The value learned with the agent's own model is good enough to plan with once the
#      model is exact, provided its own terminal values are kept (3a).
#    - Half of the games still end unfinished with the exact model, so the value (or the 50-simulation search)
#      bounds the remaining gap to the heuristic (~165).
#    - EP (exact P, learned R) splits the observation head from the reward head: see 4b.
# 4b. EP (exact P, learned rewards), same games: 408.4 / 252.5 / 355.2 / 388.6 / 381.5 (mean 357.2), paired
#    +171.7 +- 30.9 / +95.7 +- 32.5 / +122.0 +- 31.5 / +213.9 +- 36.6 / +181.8 +- 35.3 (mean +157); deaths 0 on
#    every seed; unfinished 50-65%. The observation head carries ~75% of the model's cost in play (EP / EPR =
#    157 / 208), the reward head (phantom death risk after imagined turns, q_localise_diag.py) the rest, as the
#    offline depth-2 split said (56-85%).
#
# 5. Controlled coupling experiment (added 2026-10-31; pre-registered before any MIX play): is the gain from the
#    double value conditional on the one-step model's accuracy (C6)? So far C6 rests on 3 development seeds and on
#    two different latents (oracle vs own); here the model's accuracy is the only thing that varies.
#    - Arms MIX<alpha> (0 < alpha < 1): the planner's one-step model is alpha * exact + (1 - alpha) * learned, for
#      both P(o | b, a) and R(b, a), with the learned value and filter (EPR is alpha = 1, the stock planner alpha =
#      0). Pruning applies to the mixed probabilities, so the search may branch on an observation the exact model
#      rules out; the node below has an impossible history, the exact model is undefined there, and the mixture is
#      the learned model at such nodes (documented semantics of the mixture, counted by nothing else).
#    - --heldout plays the held-out analysis games (analysis seed 20261019) and writes into <run>/analysis_heldout/.
#    - Networks (best.pt, as C-a): double = runs/sweeps/wumpus_retrain_heldout/seed<k> (the recipe); max =
#      runs/sweeps/abl_max/seed<k> (PROTOCOL.md C-e arm 1, the recipe with the plain max backup); k = 5..9.
#      alpha = 0 is each run's own analysis_heldout/games.npz (learned_planner.return); alpha = 0.5 and 1 are played
#      here (MIX0.5, EPR), 512 games each. A learned replay on seed 5 of each sweep must reproduce report.json.
#    - Quantity: g(alpha) = mean over games of (double - max) per seed; paired per game (same layouts).
#    - PASS (C6 holds as a controlled effect): g(1) - g(0) > 0 on >= 4 of 5 seeds AND the 5-seed mean of g(1) - g(0)
#      has a Student-t 95% interval above 0. FAIL: the double value's benefit does not depend on model accuracy
#      (C6 is withdrawn from the paper as a claim; the oracle-latent evidence is reported as an observation).
#      g(0.5) is descriptive (shape of the dependence). Deaths and unfinished rates per arm reported beside it.
#
# 6. Result of section 5 (read 2026-11-01 22:30; logs runs/week/mix/, readout runs/week/readout_mix.log; both seed-5
#    learned replays reproduce report.json). Return per game, held-out games, 512 per seed; g = double - max, paired:
#    | seed | alpha = 0: double / max, g | alpha = 0.5: double / max, g | alpha = 1 (EPR): double / max, g |
#    | 5    | 246.5 / 120.9, +125.6      | 366.7 / 237.7, +129.0        | 430.6 / 284.0, +146.6            |
#    | 6    | 229.8 / 137.6,  +92.1      | 361.0 / 242.4, +118.5        | 433.0 /  64.5, +368.4            |
#    | 7    | 204.6 / 203.6,   +1.0      | 251.3 / 327.8,  -76.5        | 340.8 / 372.5,  -31.7            |
#    | 8    | 132.7 / 123.1,   +9.6      | 239.3 / 176.1,  +63.3        | 271.0 / 332.9,  -61.9            |
#    | 9    | 164.6 / 225.3,  -60.7      | 203.2 / 311.0, -107.8        | 340.8 / 374.9,  -34.1            |
#    - FAIL: g(1) - g(0) = +21.0 / +276.3 / -32.7 / -71.5 / +26.6, positive on 3 of 5; mean +43.9, Student-t 95%
#      [-124.9, +212.8]. The 5-seed means: g(0) +33.5, g(0.5) +25.3, g(1) +77.5, all intervals containing 0; the mean
#      rise is carried by seed 6, where the max-trained value idles under the exact model (unfinished 86.7%).
#      C6 ("the double value helps only with an accurate model") is WITHDRAWN as a claim; the oracle-latent
#      observation stays an observation.
#    - Descriptive, held-out (not registered beforehand; exploratory, labelled so): the exact one-step model with the
#      recipe's own value and filter beats the recipe's learned model on 5 of 5 held-out seeds: EPR - learned
#      +184 / +203 / +136 / +138 / +176, mean +167.6, t95 [+131.1, +204.1], hierarchical bootstrap [+139.3, +195.4];
#      deaths 0 on every seed, unfinished 69% -> 55%. Half-exact (MIX0.5) gives +88.7 [+52.4, +124.2]. This replicates
#      the development localisation (Step B, +208 +- 48) on held-out training seeds and games. With the max-trained
#      networks: EPR +123.7 [+21.8, +192.4] (seed 6 -73), MIX0.5 +96.9 [+69.6, +121.7].
#
# 7. Search budget (PROTOCOL.md C-g, added 2026-11-04): --sims=<N> plays with N simulations per decision instead of the
#    run's cfg.mcts.num_simulations (default unchanged); outputs get the suffix _sims<N> and the learned replay check
#    (report.json) applies only at the run's own count. Smoke 2026-11-04 (development seed 0, learned arm, 100
#    simulations): 32 games 972 MiB peak, 128 games 2682 MiB (~18 MiB per game, so ~9.5 GB at 512 games; run only
#    behind the week gate holding GPU_BUSY); EPR at 100 simulations ~29 MiB per game (~15 GB at 512: not run).
#
# 8. Any analysis set (PROTOCOL.md C-v, added 2026-12-11): --analysis-seed=<S> --output=<D> plays the 512 games of
#    analysis seed S and reads and writes <run>/<D>/, the pair that --heldout fixes to 20261019 / analysis_heldout
#    (kept as that alias; giving both forms is refused). C-v crosses ten training seeds with five analysis sets
#    (ruling of 2026-12-09) and plays EPR, and the learned planner at 1 and 10 simulations, on all five (the EPR
#    ruling and the internal review's item, both 2026-12-11). On sets 2-5 the run's analysis is the returns-only play of
#    reports/2026-12-02_rust_migration/wumpus_returns_play.py, whose report.json carries the same
#    returns.learned_planner block, so the learned replay check reads it as it reads a full analysis.
#    - Checks added after a review of the C-v stages (2026-12-11): a full-size play refuses unless <run>/<D>/report.json
#      is best.pt's analysis of seed S (its checkpoint and settings.seed); its npz stores analysis_seed and
#      simulations, which wumpus_rerun_readout.py checks for every file it reads; a failed learned replay names its
#      two returns on the development set only (a stage's failure excerpt must carry no held-out value).
# ==============================================================================

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ipomdp.agents import PlanningAgent
from ipomdp.domain import WumpusSimulator, game_outcomes
from ipomdp.domain.wumpus import GAME_OVER, WumpusAction, WumpusBeliefTracker, WumpusState
from ipomdp.experiments.runs import load_trained_run
from ipomdp.experiments.wumpus import WumpusAnalysisSettings
from ipomdp.planning import BeliefTreeSearch
from ipomdp.planning.search_model import Expansion
from ipomdp.training import discounted_returns, play_episodes, stream_seed

# --sims=<N> (section 7): search simulations per decision instead of the run's cfg.mcts.num_simulations; output files
# get the suffix _sims<N>, and the learned replay check applies only at the run's own count.
SIMS_FLAG = [a for a in sys.argv[1:] if a.startswith("--sims=")]
# --analysis-seed=<S> --output=<D> (section 8): any analysis set; --heldout is the alias of 20261019 / analysis_heldout.
SEED_FLAG = [a for a in sys.argv[1:] if a.startswith("--analysis-seed=")]
OUTPUT_FLAG = [a for a in sys.argv[1:] if a.startswith("--output=")]
args = [a for a in sys.argv[1:]
        if a != "--heldout" and not a.startswith(("--sims=", "--analysis-seed=", "--output="))]
run_dir, arm = Path(args[0]), args[1]
ARMS = {"EP": (True, False, False), "EPR": (True, True, False), "EPRt": (True, True, True)}  # exact P, R, terminal
MIX = arm.startswith("MIX")                       # section 5: MIX<alpha> = alpha * exact + (1 - alpha) * learned P, R
ALPHA = float(arm[3:]) if MIX else 1.0
if MIX:
    if not 0.0 < ALPHA < 1.0:
        raise ValueError("MIX<alpha> needs 0 < alpha < 1 (alpha 0 is the learned planner, alpha 1 is EPR).")
    ARMS[arm] = (True, True, False)
if arm not in ("learned", "smoke", *ARMS) and not (arm.startswith("smoke:") and arm[6:] in ARMS):
    raise ValueError(f"unknown arm {arm}")
dev = torch.device("cuda")
# --heldout: the held-out analysis games of PROTOCOL.md (analysis seed 20261019, <run>/analysis_heldout/);
# --analysis-seed=<S> --output=<D>: any analysis set (section 8). Without either, the development set (12345, analysis/).
if bool(SEED_FLAG) != bool(OUTPUT_FLAG) or len(SEED_FLAG) > 1 or len(OUTPUT_FLAG) > 1:
    raise ValueError("--analysis-seed=<S> and --output=<D> go together, once each (section 8).")
if SEED_FLAG and "--heldout" in sys.argv[1:]:
    raise ValueError("--heldout is the alias of --analysis-seed=20261019 --output=analysis_heldout: give one form.")
if SEED_FLAG:
    settings = WumpusAnalysisSettings(seed=int(SEED_FLAG[0].split("=", 1)[1]), output=OUTPUT_FLAG[0].split("=", 1)[1])
elif "--heldout" in sys.argv[1:]:
    settings = WumpusAnalysisSettings(seed=20261019, output="analysis_heldout")
else:
    settings = WumpusAnalysisSettings()
n = int(args[2]) if len(args) > 2 else (32 if arm.startswith("smoke") else settings.episodes)
trained = load_trained_run(run_dir, dev)
world, run, cfg = trained.setup.domain, trained.run, trained.cfg
model = run.eval_agent.model
SIMS = int(SIMS_FLAG[0].split("=", 1)[1]) if SIMS_FLAG else cfg.mcts.num_simulations
SUFFIX = "" if SIMS == cfg.mcts.num_simulations else f"_sims{SIMS}"
if model.horizon is not None:
    raise ValueError("Time-aware runs carry steps-left in the state; this script reads plain latents only.")
# Section 8 (added 2026-12-11 after a review of the C-v stages): a full-size play is written beside the set's
# report.json and paired with its rows, so that report must be best.pt's analysis of this very analysis seed.
if not arm.startswith("smoke") and n == settings.episodes:
    set_report = json.loads((run_dir / settings.output / "report.json").read_text())
    if set_report["settings"]["seed"] != settings.seed or set_report["checkpoint"] != "best.pt":
        raise ValueError(f"{run_dir / settings.output}/report.json is the analysis of seed {set_report['settings']['seed']} "
                         f"at {set_report['checkpoint']}, not of seed {settings.seed} at best.pt (section 8).")
if cfg.mcts.observation_prune <= 0.0:
    raise ValueError("Exact zero-probability observations must be pruned (observation_prune > 0).")
NUM_A, NUM_O, NUM_L, D = world.num_actions, world.num_observations, world.num_layouts, cfg.model.latent_dim
NAMES = [a.name for a in WumpusAction]
CHUNK = 32


class HybridSearchModel:
    """The learned search model with the exact one-step model (P, optionally R, terminal flags) swapped in (section 2)."""

    def __init__(self, learned, exact_p: bool, exact_r: bool, exact_terminal: bool, batch_size: int,
                 check: bool = False, alpha: float = 1.0):
        self.learned, self.exact_p, self.exact_r, self.check = learned, exact_p, exact_r, check
        self.alpha = alpha                         # section 5: weight of the exact one-step model in the mixture
        self.exact_terminal = exact_terminal
        self.num_actions, self.num_observations, self.discount = NUM_A, NUM_O, learned.discount
        self.tracker, self.batch = WumpusBeliefTracker(world), batch_size
        self.layouts = torch.arange(NUM_L, device=dev)
        bank_cap = batch_size * (SIMS + 2)
        cap = bank_cap * NUM_A * NUM_O + batch_size
        if cap >= 2 ** 24:
            raise ValueError("node ids would not be exact in float32.")
        self.bank = torch.zeros(bank_cap, NUM_L, dtype=torch.bool, device=dev)      # masks of expanded nodes
        self.bank_row = torch.full((cap,), -1, dtype=torch.int64, device=dev)
        self.parent = torch.full((cap,), -1, dtype=torch.int64, device=dev)
        self.action = torch.zeros(cap, dtype=torch.int64, device=dev)
        self.obs = torch.zeros(cap, dtype=torch.int64, device=dev)
        self.own = {k: torch.zeros(cap, dtype=torch.int64, device=dev) for k in ("cell", "heading", "arrow", "alive", "done")}
        self.root_consistent = self.root_own = None
        self.next_id = self.next_row = 0
        self.checked_this_decision = False

    # --- the registry ---
    def _reset_registry(self) -> Tensor:
        b = self.batch
        self.bank[:b] = self.root_consistent
        self.bank_row[:b] = torch.arange(b, device=dev)
        self.bank_row[b:max(self.next_id, b)] = -1
        own = self.root_own
        for k, v in (("cell", own.cell), ("heading", own.heading), ("arrow", own.arrow), ("alive", own.wumpus_alive),
                     ("done", own.done)):
            self.own[k][:b] = v.long()
        self.next_id, self.next_row = b, b
        self.checked_this_decision = False
        return torch.arange(b, device=dev, dtype=torch.float32)

    def _hypotheses(self, ids: Tensor) -> WumpusState:
        g = ids.shape[0]
        e = lambda k, dtype=torch.int64: self.own[k][ids].unsqueeze(1).expand(g, NUM_L).to(dtype)  # noqa: E731
        return WumpusState(self.layouts.expand(g, -1), e("cell"), e("heading"), e("arrow", torch.bool),
                           e("alive", torch.bool), e("done", torch.bool))

    def _materialise(self, ids: Tensor) -> Tensor:
        """Bank rows of `ids` (expanding nodes), creating the masks of lazy children from their parents."""
        lazy = ids[self.bank_row[ids] < 0]
        if lazy.numel():
            parents = self.parent[lazy]
            if bool((self.bank_row[parents] < 0).any()):
                raise RuntimeError("a lazy node's parent has no materialised mask.")
            _, obs, _ = world.step_rules(self._hypotheses(parents), self.action[lazy].unsqueeze(1))
            masks = self.bank[self.bank_row[parents]] & (obs == self.obs[lazy].unsqueeze(1))
            if self.alpha == 1.0 and not bool(masks.any(1).all()):
                raise RuntimeError("an expanded node has no consistent layout (an exact-zero branch was expanded).")
            rows = torch.arange(self.next_row, self.next_row + lazy.numel(), device=dev)
            if int(rows[-1]) >= self.bank.shape[0]:
                raise RuntimeError("mask bank full.")
            self.bank[rows] = masks
            self.bank_row[lazy] = rows
            self.next_row += lazy.numel()
        return self.bank_row[ids]

    # --- the SearchModel protocol ---
    def initial_states(self, batch_size: int, initial_observations: Tensor | None) -> Tensor:
        z = self.learned.initial_states(batch_size, initial_observations)
        self.root_consistent, self.root_own = self.tracker.start(initial_observations)
        return torch.cat([z, self._reset_registry().unsqueeze(1)], 1)

    def update(self, states: Tensor, actions: Tensor, observations: Tensor) -> Tensor:
        z = self.learned.update(states[:, :D], actions, observations)
        self.root_consistent, self.root_own = self.tracker.update(self.root_consistent, self.root_own, actions,
                                                                  observations)
        return torch.cat([z, self._reset_registry().unsqueeze(1)], 1)

    @torch.no_grad()
    def expand(self, states: Tensor) -> Expansion:
        # The learned expand sees the whole leaf batch, as in the stock planner (same kernels, same numbers);
        # only the exact part is chunked.
        e = self.learned.expand(states[:, :D])
        num = states.shape[0]
        ids = states[:, D].long()
        child_ids = torch.arange(self.next_id, self.next_id + num * NUM_A * NUM_O, device=dev).view(num, NUM_A, NUM_O)
        self.next_id += num * NUM_A * NUM_O
        if self.next_id > self.parent.shape[0]:
            raise RuntimeError("node registry full.")
        next_states = torch.cat([e.next_states, child_ids.unsqueeze(-1).float()], -1)
        if not (self.exact_p or self.exact_r):
            return Expansion(e.rewards, e.observation_probs, next_states, e.next_values)
        parts = [self._exact(ids[i:i + CHUNK], child_ids[i:i + CHUNK]) for i in range(0, num, CHUNK)]
        rewards, probs, child_done = (torch.cat([p[k] for p in parts]) for k in range(3))
        values = torch.where(child_done & self.exact_terminal, 0.0, e.next_values.double())
        if self.alpha < 1.0:
            # Section 5: the mixture alpha * exact + (1 - alpha) * learned. A node reached through an observation the
            # exact model gives probability 0 has no consistent layout (impossible history): the exact model is
            # undefined there, so the mixture is the learned model at such nodes (rows with valid = False).
            valid = torch.cat([p[3] for p in parts])
            a = torch.where(valid, self.alpha, 0.0).double()
            rewards = a[:, None] * rewards + (1 - a[:, None]) * e.rewards.double()
            probs = a[:, None, None] * probs + (1 - a[:, None, None]) * e.observation_probs.double()
        return Expansion(rewards if self.exact_r else e.rewards, probs if self.exact_p else e.observation_probs,
                         next_states, values)

    def _exact(self, ids: Tensor, child_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Exact R(b, a) (g, A), P(o | b, a) (g, A, O) and child game-over flags; registers the children's own states."""
        g = ids.shape[0]
        masks = self.bank[self._materialise(ids)]                                      # (g, L)
        hyp = self._hypotheses(ids)
        count = masks.sum(1).double()
        valid = count > 0                          # False only on impossible histories of a MIX arm (section 5)
        count = count.clamp(min=1.0)
        rewards = torch.zeros(g, NUM_A, dtype=torch.float64, device=dev)
        probs = torch.zeros(g, NUM_A, NUM_O, dtype=torch.float64, device=dev)
        child_done = torch.zeros(g, NUM_A, NUM_O, dtype=torch.bool, device=dev)
        for a in range(NUM_A):
            nxt, obs, reward = world.step_rules(hyp, torch.full((g, 1), a, dtype=torch.int64, device=dev))
            rewards[:, a] = (reward.double() * masks).sum(1) / count
            key = masks.unsqueeze(1) & (obs.unsqueeze(1) == torch.arange(NUM_O, device=dev)[None, :, None])  # (g,O,L)
            probs[:, a] = key.sum(-1).double() / count[:, None]
            first = key.float().argmax(-1)                                              # a consistent layout per o
            pick = lambda t: t.gather(1, first).long()  # noqa: E731
            cid = child_ids[:, a]
            self.parent[cid] = ids.unsqueeze(1).expand(g, NUM_O)
            self.action[cid] = a
            self.obs[cid] = torch.arange(NUM_O, device=dev).expand(g, NUM_O)
            for k, field in (("cell", nxt.cell), ("heading", nxt.heading), ("arrow", nxt.arrow),
                             ("alive", nxt.wumpus_alive), ("done", nxt.done)):
                self.own[k][cid] = pick(field)
            child_done[:, a] = pick(nxt.done).bool()
        if self.check and not self.checked_this_decision:
            self._check(ids[0], rewards[0], probs[0])
            self.checked_this_decision = True
        return rewards, probs, child_done, valid

    def _check(self, node: Tensor, rewards: Tensor, probs: Tensor) -> None:
        """Per-node reference (q_localise_diag.py's exact_outcomes) for the first expansion of a decision."""
        layouts = torch.nonzero(self.bank[self.bank_row[node]]).squeeze(1)
        k = layouts.shape[0]
        full = lambda key, dtype: torch.full((k,), int(self.own[key][node]), dtype=torch.int64, device=dev).to(dtype)  # noqa: E731
        state = WumpusState(layouts, full("cell", torch.int64), full("heading", torch.int64), full("arrow", torch.bool),
                            full("alive", torch.bool), full("done", torch.bool))
        for a in range(NUM_A):
            _, obs, reward = world.step_rules(state, torch.full((k,), a, dtype=torch.int64, device=dev))
            ref = torch.bincount(obs, minlength=NUM_O).double() / k
            if (ref - probs[a]).abs().max() > 1e-12 or abs(float(reward.double().mean()) - float(rewards[a])) > 1e-9:
                raise RuntimeError(f"hybrid exact model differs from the per-node reference at action {a}.")


class Progress:
    """Pass-through agent: records every action and prints a decision counter (a stall shows within minutes)."""

    def __init__(self, actor):
        self.actor, self.batch_size, self.decisions, self.started = actor, actor.batch_size, 0, time.time()
        self.actions: list[Tensor] = []

    def reset(self, initial_observation):
        self.actor.reset(initial_observation)

    def update(self, action, observation):
        self.actor.update(action, observation)

    def act(self):
        self.decisions += 1
        if self.decisions % 10 == 0:
            print(f"    [{time.strftime('%H:%M:%S')}] decision {self.decisions}; {time.time() - self.started:.0f} s",
                  flush=True)
        action = self.actor.act()
        self.actions.append(action.clone())
        return action


def play(search_model):
    planner = PlanningAgent(
        search_model, BeliefTreeSearch(search_model, SIMS, cfg.mcts.c_puct,
                                       cfg.mcts.dirichlet_alpha, dirichlet_epsilon=0.0,
                                       seed=stream_seed(settings.seed, 2), observation_prune=cfg.mcts.observation_prune),
        n, temperature=0.0, seed=stream_seed(settings.seed, 3), device=dev)
    actor = Progress(planner)
    episodes, _ = play_episodes(WumpusSimulator(world, n, cfg.env.max_steps, stream_seed(settings.seed, 1), dev), actor)
    del planner                                    # BeliefTreeSearch keeps its last trees
    torch.cuda.empty_cache()
    return episodes, torch.stack(actor.actions, 1), time.time() - actor.started


def report(name: str, episodes, seconds: float) -> np.ndarray:
    returns = discounted_returns(episodes.rewards, world.discount).double().cpu().numpy()
    out = {k: round(float(v), 4) for k, v in game_outcomes(episodes.rewards).items()}
    over = (episodes.rewards.abs() >= 998)
    live = (over.long().cumsum(1) - over.long()) == 0
    acts = episodes.actions[live]
    mix = ", ".join(f"{NAMES[a]} {(acts == a).float().mean():.3f}" for a in range(NUM_A))
    print(f"  {name:8s}: return {returns.mean():7.1f} +- {returns.std() / np.sqrt(n):5.1f}  {out}  "
          f"({seconds / 60:.1f} min, {seconds / cfg.env.max_steps:.1f} s per decision)\n      live action mix {mix}",
          flush=True)
    return returns


print(f"== {run_dir.name} best.pt (collection {trained.checkpoint_collection}), arm {arm}, {n} games, {SIMS} simulations",
      flush=True)
if arm.startswith("smoke"):
    exact_arm = arm[6:] or "EPR"
    stock, stock_actions, secs = play(model)
    base = report("learned", stock, secs)
    same, same_actions, secs = play(HybridSearchModel(model, False, False, False, n))
    if not torch.equal(stock_actions, same_actions):
        raise RuntimeError("The hybrid with no exact parts does not reproduce the stock planner's actions.")
    print("  hybrid (no exact parts) = stock planner, bit for bit", flush=True)
    epr, _, secs = play(HybridSearchModel(model, *ARMS[exact_arm], n, check=True))
    print("  exact P and R = per-node reference at every decision's first expansion", flush=True)
    gain = report(exact_arm, epr, secs) - base
    print(f"  {exact_arm} paired gain {gain.mean():+.1f} +- {1.96 * gain.std() / np.sqrt(n):.1f} (smoke, {n} games)", flush=True)
else:
    search_model = model if arm == "learned" else HybridSearchModel(model, *ARMS[arm], n, alpha=ALPHA)
    episodes, _, secs = play(search_model)
    returns = report(arm, episodes, secs)
    if n == settings.episodes:
        if arm == "learned" and not SUFFIX:
            reported = json.loads((run_dir / settings.output / "report.json").read_text())["returns"]["learned_planner"]
            if abs(reported["discounted_return"] - returns.mean()) > 1e-6:
                # Held-out values stay out of the message: a stage's failure excerpt must carry no result (C-v).
                numbers = (f": {returns.mean()} vs {reported['discounted_return']}"
                           if settings.seed == WumpusAnalysisSettings().seed else " (values withheld off the development set)")
                raise RuntimeError(f"Replay is not faithful{numbers}.")
            print("  replay reproduces report.json", flush=True)
        out = game_outcomes(episodes.rewards)
        np.savez(run_dir / settings.output / f"exact_play_{arm}{SUFFIX}.npz", returns=returns,
                 rewards=episodes.rewards.cpu().numpy(), actions=episodes.actions.cpu().numpy(),
                 analysis_seed=settings.seed, simulations=SIMS,          # section 8: the readout checks both
                 **{k: float(v) for k, v in out.items()})
        base_file = run_dir / settings.output / f"exact_play_learned{SUFFIX}.npz"
        if arm != "learned" and base_file.exists():
            base = np.load(base_file)
            d = returns - base["returns"]
            print(f"  paired gain over learned {d.mean():+.1f} +- {1.96 * d.std() / np.sqrt(n):.1f}; unfinished "
                  f"{float(base['unfinished_rate']):.3f} -> {float(out['unfinished_rate']):.3f}, deaths "
                  f"{float(base['death_rate']):.3f} -> {float(out['death_rate']):.3f}", flush=True)
print("DONE", flush=True)
