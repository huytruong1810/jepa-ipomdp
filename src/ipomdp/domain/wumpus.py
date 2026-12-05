# ABSOLUTE PATH: src/ipomdp/domain/wumpus.py
# ==============================================================================
# WUMPUS WORLD (4x4, SINGLE HUNTER): RULES, BATCHED SIMULATOR, EXACT ENUMERATION FILTER
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. The World (Russell & Norvig's Wumpus World, the variant chosen, 2026-10-01):
#    - A 4x4 grid. Cell index c = x + 4 y with x, y in 0..3; R&N's square [1,1] is c = 0,
#      [2,1] is c = 1, [1,2] is c = 4. The hunter starts at c = 0 facing North (design decision,
#      2026-10-02; R&N's own agent starts facing East).
#    - Exactly 2 pits, 1 wumpus and 1 gold, on pairwise distinct cells, none at the start.
#      Every such layout is equally likely: 105 pit pairs x 13 wumpus cells x 12 gold cells =
#      16,380 layouts. Unwinnable layouts (gold walled off by pits) are kept, as in R&N.
#    - Actions (no Climb; grabbing the gold wins): FORWARD, TURN_LEFT, TURN_RIGHT, GRAB, SHOOT.
#    - Rewards (R&N): -1 per action, -10 for shooting the arrow (instead of -1), +1000 for
#      grabbing the gold, -1000 for entering a pit or the live wumpus's cell. The step that ends
#      the game also pays its action cost: winning pays 999, dying -1001.
#    - The arrow flies straight ahead from the hunter's cell to the wall; it kills the wumpus
#      if the wumpus is anywhere on that line. A shot without the arrow costs -1 and does
#      nothing. The dead wumpus's cell is safe to enter.
#    - Discount gamma = 0.99 (design decision; DISCOUNT). R&N's performance measure is undiscounted;
#      the discount keeps values finite. The window is 50 steps (design decision, 2026-10-02;
#      conf/env/wumpus.yaml), shorter than the effective horizon 1/(1 - gamma) = 100 but ample
#      for a 4x4 game: with the layout known, every winnable layout is won within 50 steps.
#    - gamma is the one rule that configuration may change (env.discount, conf/env/wumpus.yaml;
#      design decision 2026-10-09). The learned value overestimates idle states by ~650, and a
#      wasted step costs only about 1 + (1 - gamma) V under the Bellman backup,
#      so a lower gamma is the experiment. It also changes value_bound and with it the
#      two-hot support. Returns at different gammas are not comparable; win, death and
#      unfinished rates are.
#
# 2. Percepts (the 5 R&N bits, design decision; position and heading are NOT observed):
#      STENCH   the wumpus (alive or dead) is in the hunter's cell or a 4-neighbour
#      BREEZE   a pit is in a 4-neighbour
#      GLITTER  the gold is in the hunter's cell
#      BUMP     this action walked into a wall (the hunter did not move)
#      SCREAM   this action's arrow killed the wumpus
#    - Observation index = STENCH + 2 BREEZE + 4 GLITTER + 8 BUMP + 16 SCREAM (0..31), plus
#      GAME_OVER = 32. The hunter must dead-reckon its position from its own actions and the
#      bumps, as in R&N; position and heading are a deterministic function of the history.
#    - Initial observation (design decision): the hunter perceives its start cell before acting,
#      as in R&N. reset() therefore returns o_0 (the percepts at c = 0; never BUMP or SCREAM),
#      unlike canonical Tiger, whose reset() emits nothing (env.py, section 2).
#
# 3. End of the Game Is an Absorbing State (design decision):
#    - After a win or a death the row stays in an absorbing state: observation GAME_OVER and
#      reward 0 on every remaining step of the fixed 50-step window. The window holds exactly
#      one game, the training objective is the standard episodic discounted return, and the
#      replay buffer still stores fixed-length episodes (no masks). The learned model has to
#      learn that GAME_OVER is absorbing with value 0; its Bellman targets reach that fixed
#      point by themselves.
#    - The window may end before the game does (truncation, not termination; env.py
#      section 3): the learned value then bootstraps through it.
#
# 4. One Rules Function, Two Users (single source of truth, as FinitePOMDP is for Tiger):
#    - step_rules() advances a WumpusState of ANY batch shape. The exact filter applies it to (B, L)
#      states, one hypothetical copy per layout, and keeps the layouts whose predicted observation
#      equals the real one.
#    - Since the Rust migration (2026-12) the simulator plays the games in Rust
#      (rust/ipomdp-core/src/wumpus.rs, which also holds the exact planner's copy of the rules).
#      tests/test_wumpus.py checks the Rust rules against step_rules on random (layout, state, action)
#      triples, and reports/2026-12-02_rust_migration/compare_wumpus.py on all 22.3 M of them, so the
#      filter still cannot disagree with the simulator.
#    - Layout draws: row i's layout at its r-th reset comes from the keyed stream (seed, r, i)
#      (rust/ipomdp-core/src/rng.rs). Games then depend on the seed alone; the torch simulator
#      before the migration drew them from its device's generator, so one seed gave different games
#      on the CPU and on the GPU.
#    - The tensors T[a, s, s'] of a FinitePOMDP would need ~6M states; they are not built.
#      There is no exact solver for this domain (design decision): learned agents are evaluated
#      by return, win and death rates, and their latents against the exact filter below.
#
# 5. Exact Belief by Enumeration (ground truth for probes and latent figures):
#    - Every percept is a deterministic function of (layout, hunter state), and the hunter's
#      own state (cell, heading, arrow) depends only on its actions and the observed bumps.
#      The exact posterior over layouts is therefore the uniform prior restricted to the
#      layouts consistent with every observation so far; it is tracked as a (B, L) mask.
#    - Wumpus life is shared by all consistent layouts (a kill is heard as SCREAM), so the
#      tracked hunter state is exact. Marginals P(pit at c), P(wumpus at c), P(gold at c) are
#      the probe targets (interpretability/wumpus_latents.py).
#    - The filter runs in Rust since migration phase 5 (rust/ipomdp-core/src/wumpus.rs, section 7): a game's
#      consistent layouts are a 16,380-bit set, the marginals are layout counts divided once into float64 (exact
#      ratios; the torch filter of tag python-final summed float64 weights 1/n, a few ulps away;
#      reports/2026-12-02_rust_migration/compare_wumpus_belief.py), and the games run on rayon threads.
#      start/update/marginals keep (B, L) bool masks on the world's device for the callers that hold them;
#      filter_episodes and supervision_targets filter whole episodes in one call. An observation that no
#      consistent layout emits raises ValueError (simulator and filter disagree).
#
# 6. Exact Supervision Targets (WumpusBeliefTracker.supervision_targets; diagnostic, 2026-10-11):
#    - Per step of whole episodes: the hunter's cell and heading (class indices), and 49 soft binary
#      targets: P(pit / wumpus / gold at c) for the 16 cells each, then the danger ahead,
#      P(pit ahead) + P(live wumpus ahead) (0 facing a wall), what FORWARD risks. These are the targets of
#      reports/2026-10-02_wumpus_diagnostics/supervised_filter.py, where the agent's filter learned them
#      to 99.9-100%. Steps after the end of the game are masked out (not live).
#    - They are a function of the observed history only (the exact Bayes filter), never of the hidden
#      layout, but they use the known model, so a learner trained on them is privileged
#      (training/privileged.py).
#
# 7. Dead-Reckoning Targets (ego_map_targets; model.ego_map_weight, 2026-11-13; PROTOCOL.md C-m):
#    - The hunter's own cell, heading and the set of cells it has visited are a deterministic function of its own
#      actions and of the BUMP bit: it starts at START_CELL facing START_HEADING, a turn changes the heading, and
#      FORWARD moves one cell ahead unless the next percept reports BUMP. This is declared knowledge about the agent's
#      own actions (like the kinematic rules, training/trainer.py 2k), not access to the layout or to the exact belief:
#      nothing about pits, the wumpus or the gold enters.
#    - Why (C-k, C-l): the agent dies by stepping into cells it had proven deadly, where its current percept already
#      warned (a breeze or a stench) and the certainty rests on which neighbours it has visited. The latent tracks
#      visited cells poorly (Step D, reports/2026-10-02_wumpus_diagnostics/feature_localise.py), so an auxiliary
#      readout of the dead-reckoned map is the representation lever.
#    - They equal the exact tracker's own cell and heading at every live step (tested). Steps whose input
#      observation is GAME_OVER are not live (the position after a fatal step is irrelevant).
# ==============================================================================

from dataclasses import dataclass
from enum import IntEnum
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _core
from .env import StepOutput

GRID = 4
NUM_CELLS = GRID * GRID
START_CELL = 0
NUM_PITS = 2
GOLD_REWARD = 1000.0
DEATH_REWARD = -1000.0
STEP_COST = -1.0
SHOOT_COST = -10.0
DISCOUNT = 0.99


class WumpusAction(IntEnum):
    FORWARD = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2
    GRAB = 3
    SHOOT = 4


class Heading(IntEnum):
    EAST = 0
    NORTH = 1
    WEST = 2
    SOUTH = 3

START_HEADING = Heading.NORTH


class Percept(IntEnum):
    """Bit values of the observation index (section 2)."""

    STENCH = 1
    BREEZE = 2
    GLITTER = 4
    BUMP = 8
    SCREAM = 16


GAME_OVER = 32
NUM_OBSERVATIONS = GAME_OVER + 1


def _observation_name(index: int) -> str:
    if index == GAME_OVER:
        return "GAME_OVER"
    bits = [p.name for p in Percept if index & p.value]
    return "+".join(bits) if bits else "NONE"


@dataclass(frozen=True)
class WumpusState:
    """
    Hunter and world state; every field has the same batch shape.

    Attributes:
        layout: Index into WumpusWorld's layout table, int64.
        cell: Hunter cell x + 4 y, int64.
        heading: Heading (0 E, 1 N, 2 W, 3 S), int64.
        arrow: The hunter still has its arrow, bool.
        wumpus_alive: The wumpus is alive, bool.
        done: The game is over (absorbing, section 3), bool.
    """

    layout: Tensor
    cell: Tensor
    heading: Tensor
    arrow: Tensor
    wumpus_alive: Tensor
    done: Tensor

    def as_tensor(self) -> Tensor:
        """Fields stacked into int64 of shape (..., 6), for diagnostics and checkpoints."""
        return torch.stack([self.layout, self.cell, self.heading, self.arrow.long(), self.wumpus_alive.long(),
                            self.done.long()], dim=-1)

    @staticmethod
    def from_tensor(packed: Tensor) -> "WumpusState":
        """Inverse of as_tensor()."""
        return WumpusState(packed[..., 0], packed[..., 1], packed[..., 2], packed[..., 3].bool(),
                           packed[..., 4].bool(), packed[..., 5].bool())


def _enumerate_layouts() -> tuple[Tensor, Tensor, Tensor]:
    """Every (pit pair, wumpus, gold) layout on distinct non-start cells (section 1)."""
    free = range(1, NUM_CELLS)
    pits, wumpus, gold = [], [], []
    for pit_pair in combinations(free, NUM_PITS):
        for w in free:
            if w in pit_pair:
                continue
            for g in free:
                if g in pit_pair or g == w:
                    continue
                pits.append(pit_pair)
                wumpus.append(w)
                gold.append(g)
    pit_mask = torch.zeros(len(pits), NUM_CELLS, dtype=torch.bool)
    pit_mask[torch.arange(len(pits)).unsqueeze(1), torch.tensor(pits)] = True
    return pit_mask, torch.tensor(wumpus), torch.tensor(gold)


def _adjacency() -> Tensor:
    """(16, 16) bool: 4-neighbourhood of the grid."""
    adjacent = torch.zeros(NUM_CELLS, NUM_CELLS, dtype=torch.bool)
    for c in range(NUM_CELLS):
        x, y = c % GRID, c // GRID
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < GRID and 0 <= ny < GRID:
                adjacent[c, nx + GRID * ny] = True
    return adjacent


class WumpusWorld:
    """The domain specification: names, discount, value bound and the layout tables (section 1)."""

    name = "wumpus"
    action_names = tuple(a.name for a in WumpusAction)
    observation_names = tuple(_observation_name(o) for o in range(NUM_OBSERVATIONS))
    has_initial_observation = True

    def __init__(self, device: torch.device, discount: float = DISCOUNT):
        """
        Args:
            device: Device of the layout tables (the simulator's and the filter's device).
            discount: gamma in (0, 1) (section 1; the domain's own value is DISCOUNT).
        """
        if not 0.0 < discount < 1.0:
            raise ValueError(f"discount must lie in (0, 1), got {discount}.")
        self.discount = discount
        self.device = device
        pit, wumpus, gold = _enumerate_layouts()
        adjacent = _adjacency()
        self.pit = pit.to(device)                                                      # (L, 16)
        self.wumpus = wumpus.to(device)                                                # (L,)
        self.gold = gold.to(device)                                                    # (L,)
        self.breeze = (pit.float() @ adjacent.float() > 0).to(device)                  # (L, 16)
        self.stench = (adjacent | torch.eye(NUM_CELLS, dtype=torch.bool))[wumpus].to(device)   # (L, 16)
        self.num_layouts = len(wumpus)
        delta = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]])                        # E, N, W, S
        self._delta = delta.to(device)

    @property
    def num_actions(self) -> int:
        return len(self.action_names)

    @property
    def num_observations(self) -> int:
        return len(self.observation_names)

    @property
    def value_bound(self) -> float:
        """max|r| / (1 - gamma), with max|r| = 1001 (dying pays the step cost too)."""
        return (abs(DEATH_REWARD) + abs(STEP_COST)) / (1.0 - self.discount)

    @property
    def absorbing_return_bound(self) -> float:
        """
        Bound on |discounted return| of the absorbing game under every policy, over an infinite horizon:
        max(GOLD, |DEATH| + |SHOOT| + |STEP| / (1 - gamma)) = 1110 at gamma = 0.99. Gold and death each pay at
        most once (the game then absorbs at reward 0), the arrow is shot at most once, and every live step costs
        |STEP|. The window (env.max_steps) does not cap it: the latent carries no clock, so the value head
        bootstraps past the window and estimates the infinite-horizon return. Sizes the two-hot bins under
        model.codec_bound=absorbing (training/run.py, section 22); value_bound (1001 / (1 - gamma) = 100100)
        leaves 100 of 255 bins unreachable.
        """
        return max(GOLD_REWARD, abs(DEATH_REWARD) + abs(SHOOT_COST) + abs(STEP_COST) / (1.0 - self.discount))

    def initial_state(self, layout: Tensor) -> WumpusState:
        """The hunter at the start cell facing North with its arrow, the wumpus alive."""
        zeros = torch.zeros_like(layout)
        return WumpusState(layout, zeros + START_CELL, zeros + START_HEADING, torch.ones_like(layout, dtype=torch.bool),
                           torch.ones_like(layout, dtype=torch.bool), torch.zeros_like(layout, dtype=torch.bool))

    def percepts(self, state: WumpusState, bump: Tensor, scream: Tensor) -> Tensor:
        """Observation index of a state (section 2); GAME_OVER once the game is over."""
        index = (self.stench[state.layout, state.cell].long() * Percept.STENCH
                 + self.breeze[state.layout, state.cell].long() * Percept.BREEZE
                 + (self.gold[state.layout] == state.cell).long() * Percept.GLITTER
                 + bump.long() * Percept.BUMP + scream.long() * Percept.SCREAM)
        return torch.where(state.done, GAME_OVER, index)

    def initial_observation(self, state: WumpusState) -> Tensor:
        """o_0: the percepts of the start cell (no bump, no scream)."""
        no = torch.zeros_like(state.done)
        return self.percepts(state, no, no)

    def step_rules(self, state: WumpusState, action: Tensor) -> tuple[WumpusState, Tensor, Tensor]:
        """
        The rules of section 1 for states of any batch shape (section 4).

        Args:
            state: Current states.
            action: Actions broadcastable to the state's shape, int64.

        Returns:
            (next state, observation o_{t+1}, reward r_t as float32).
        """
        active = ~state.done
        x, y = state.cell % GRID, state.cell // GRID
        dx, dy = self._delta[state.heading, 0], self._delta[state.heading, 1]

        forward = active & (action == WumpusAction.FORWARD)
        nx, ny = x + dx, y + dy
        inside = (nx >= 0) & (nx < GRID) & (ny >= 0) & (ny < GRID)
        bump = forward & ~inside
        cell = torch.where(forward & inside, nx + GRID * ny, state.cell)

        heading = torch.where(active & (action == WumpusAction.TURN_LEFT), (state.heading + 1) % 4, state.heading)
        heading = torch.where(active & (action == WumpusAction.TURN_RIGHT), (state.heading + 3) % 4, heading)

        shoot = active & (action == WumpusAction.SHOOT) & state.arrow
        wumpus = self.wumpus[state.layout]
        wx, wy = wumpus % GRID, wumpus // GRID
        # The wumpus is strictly ahead on the hunter's row (E/W) or column (N/S).
        ahead = ((dx != 0) & (wy == y) & ((wx - x) * dx > 0)) | ((dy != 0) & (wx == x) & ((wy - y) * dy > 0))
        scream = shoot & state.wumpus_alive & ahead
        wumpus_alive = state.wumpus_alive & ~scream

        death = forward & (self.pit[state.layout, cell] | (wumpus_alive & (wumpus == cell)))
        win = active & (action == WumpusAction.GRAB) & (self.gold[state.layout] == state.cell)

        cost = torch.where(shoot, SHOOT_COST, STEP_COST)
        reward = torch.where(active, cost + GOLD_REWARD * win + DEATH_REWARD * death, 0.0).float()
        next_state = WumpusState(state.layout, cell, heading, state.arrow & ~shoot, wumpus_alive,
                                 state.done | death | win)
        return next_state, self.percepts(next_state, bump, scream), reward


class WumpusSimulator:
    """
    B independent games in lock-step; same interface as BatchedPOMDPEnv (training/rollout.py). The games run in Rust
    (rust/ipomdp-core/src/wumpus.rs, sections 1 and 6; its rules equal step_rules, tests/test_wumpus.py): row i's
    layout at the r-th reset comes from the keyed stream (seed, r, i), so the games depend on the seed only, never
    on the device (section 3).
    """

    def __init__(self, world: WumpusWorld, batch_size: int, max_steps: int, seed: int, device: torch.device):
        """
        Args:
            world: The domain (its tables must live on `device`).
            batch_size: Number of parallel games B.
            max_steps: Steps per window (truncation, section 3).
            seed: Seed of the layout streams (>= 0).
            device: Device of every tensor the simulator returns.
        """
        if batch_size < 1 or max_steps < 1:
            raise ValueError(f"batch_size and max_steps must be >= 1, got {batch_size}, {max_steps}.")
        if world.device != device:
            raise ValueError(f"world tables live on {world.device}, simulator on {device}.")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}.")
        self.world = world
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.device = device
        self._games = _core.WumpusSimulator(batch_size, max_steps, seed)

    @property
    def state(self) -> Tensor:
        """Packed hidden state (WumpusState.as_tensor), int64 shape (B, 6). Diagnostics only."""
        return torch.from_numpy(self._games.state()).to(self.device)

    def state_dict(self) -> dict:
        seed, resets = self._games.rng_state()
        return {"seed": seed, "resets": resets, "state": self.state.cpu(), "elapsed": self._games.elapsed}

    def load_state_dict(self, state: dict) -> None:
        self._games.restore(state["seed"], state["resets"], state["state"].to("cpu", torch.int64).contiguous().numpy(),
                            state["elapsed"])

    def reset(self) -> Tensor:
        """New uniformly random layouts in every row; returns o_0, int64 shape (B,) (section 2)."""
        return torch.from_numpy(self._games.reset()).to(self.device)

    def step(self, action: Tensor) -> StepOutput:
        """Advances every row by one step; finished games stay absorbed (section 3)."""
        if action.shape != (self.batch_size,) or action.dtype != torch.int64:
            raise ValueError(f"action must be int64 of shape ({self.batch_size},), got {action.dtype} {tuple(action.shape)}.")
        if self._games.elapsed >= self.max_steps:
            raise RuntimeError("step() called after max_steps; call reset() first.")
        observation, reward, truncated = self._games.step(action.cpu().numpy())
        return StepOutput(observation=torch.from_numpy(observation).to(self.device),
                          reward=torch.from_numpy(reward).to(self.device),
                          truncated=torch.full((self.batch_size,), truncated, dtype=torch.bool, device=self.device))


def game_outcome_flags(rewards: Tensor) -> tuple[Tensor, Tensor]:
    """
    Per-game (won, died) bool flags of played windows, read from their rewards (section 1).

    Args:
        rewards: r_0..r_{T-1} of shape (B, T); a win pays +999, a death -1001, nothing else exceeds |10|.

    Returns:
        won, died of shape (B,); a game with neither flag was still running when the window ended.
        game_outcomes and the per-game analysis rows (experiments/wumpus.py) both read these, so the
        rates and the rows can never disagree.
    """
    return (rewards > 0.0).any(dim=1), (rewards < DEATH_REWARD / 2).any(dim=1)


def game_outcomes(rewards: Tensor) -> dict[str, float]:
    """
    Win, death and unfinished rates of played windows, read from their rewards (section 1).

    Args:
        rewards: r_0..r_{T-1} of shape (B, T); a win pays +999, a death -1001, nothing else exceeds |10|.

    Returns:
        win_rate, death_rate, unfinished_rate (game still running when the window ended) and
        mean_win_step (steps until the winning grab, over won games; NaN if none was won).
    """
    win = rewards > 0.0
    won, died = game_outcome_flags(rewards)
    win_step = win.float().argmax(dim=1) + 1
    return {"win_rate": float(won.double().mean()), "death_rate": float(died.double().mean()),
            "unfinished_rate": float((~won & ~died).double().mean()),
            "mean_win_step": float(win_step[won].double().mean()) if bool(won.any()) else float("nan")}


def ego_map_targets(initial_observations: Tensor, actions: Tensor,
                    observations: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Dead-reckoned own state for whole episodes (section 7): from the agent's actions and BUMP bits only.

    Args:
        initial_observations: o_0 (B,) int64 (only its device and batch size are used; o_0 never reports BUMP).
        actions: a_0..a_{T-1} (B, T) int64.
        observations: o_1..o_T (B, T) int64.

    Returns:
        (cell (B, T + 1) int64, heading (B, T + 1) int64, visited (B, T + 1, 16) float32 in {0, 1},
         live (B, T + 1) bool: the step's input observation is not GAME_OVER).
    """
    batch, steps = actions.shape
    device = actions.device
    delta = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]], device=device)                    # E, N, W, S
    cell = torch.full((batch,), START_CELL, dtype=torch.int64, device=device)
    heading = torch.full((batch,), int(START_HEADING), dtype=torch.int64, device=device)
    visited = F.one_hot(cell, NUM_CELLS).bool()
    live = torch.ones(batch, dtype=torch.bool, device=device)
    cells, headings, visits, lives = [cell], [heading], [visited], [live]
    for t in range(steps):
        a, o = actions[:, t], observations[:, t]
        live = live & (o != GAME_OVER)
        moved = live & (a == WumpusAction.FORWARD) & ((o & Percept.BUMP) == 0)
        x, y = cell % GRID + delta[heading, 0], cell // GRID + delta[heading, 1]
        if bool((moved & ~((x >= 0) & (x < GRID) & (y >= 0) & (y < GRID))).any()):
            raise RuntimeError("FORWARD without BUMP would leave the grid: the episodes contradict the declared rules.")
        cell = torch.where(moved, x + GRID * y, cell)
        heading = torch.where(live & (a == WumpusAction.TURN_LEFT), (heading + 1) % 4, heading)
        heading = torch.where(live & (a == WumpusAction.TURN_RIGHT), (heading + 3) % 4, heading)
        visited = visited | F.one_hot(cell, NUM_CELLS).bool()
        cells.append(cell)
        headings.append(heading)
        visits.append(visited)
        lives.append(live)
    if initial_observations.shape != (batch,):
        raise ValueError(f"initial_observations must have shape ({batch},).")
    return torch.stack(cells, 1), torch.stack(headings, 1), torch.stack(visits, 1).float(), torch.stack(lives, 1)


@dataclass(frozen=True)
class WumpusMarginals:
    """Exact posterior marginals, each (B, 16) float64, and the hunter's exact own state (B,)."""

    pit: Tensor
    wumpus: Tensor
    gold: Tensor
    cell: Tensor
    heading: Tensor
    arrow: Tensor
    wumpus_alive: Tensor
    done: Tensor
    consistent_layouts: Tensor


def _codes(values: Tensor) -> np.ndarray:
    """A contiguous int64 host copy of actions, observations or hunter rows (the Rust core range-checks them)."""
    return values.detach().to("cpu", torch.int64).contiguous().numpy()


def _ratios(counts: np.ndarray, layouts: Tensor, device: torch.device) -> Tensor:
    """Marginals as layout counts over consistent layouts, one float64 division each, on the CPU (section 5)."""
    return (torch.from_numpy(counts).double() / layouts.double().unsqueeze(-1)).to(device)


class WumpusBeliefTracker:
    """Exact Bayes filter by layout enumeration (section 5), in Rust (rust/ipomdp-core/src/wumpus.rs, section 7)."""

    def __init__(self, world: WumpusWorld):
        self.world = world

    def start(self, initial_observation: Tensor) -> tuple[Tensor, WumpusState]:
        """
        Conditions the uniform prior on o_0.

        Returns:
            (consistent-layout mask of shape (B, L) on the world's device, the hunter state as a (B,) WumpusState
             whose layout field is meaningless (-1)).
        """
        masks = torch.from_numpy(_core.wumpus_initial_masks(_codes(initial_observation))).to(self.world.device)
        unknown = torch.full((masks.shape[0],), -1, dtype=torch.int64, device=self.world.device)
        return masks, self.world.initial_state(unknown)

    def update(self, consistent: Tensor, own: WumpusState, action: Tensor,
               observation: Tensor) -> tuple[Tensor, WumpusState]:
        """One exact filter step with (a_t, o_{t+1}), int64 tensors of shape (B,)."""
        hunters = torch.stack([own.cell, own.heading, own.arrow.long(), own.wumpus_alive.long(), own.done.long()], 1)
        masks, nxt = _core.wumpus_filter_masks(consistent.detach().cpu().contiguous().numpy(), _codes(hunters),
                                               _codes(action), _codes(observation))
        nxt = torch.from_numpy(nxt).to(consistent.device)
        return (torch.from_numpy(masks).to(consistent.device),
                WumpusState(own.layout, nxt[:, 0], nxt[:, 1], nxt[:, 2].bool(), nxt[:, 3].bool(), nxt[:, 4].bool()))

    def marginals(self, consistent: Tensor, own: WumpusState) -> WumpusMarginals:
        """Posterior marginals of the hazards and the gold, plus the exact hunter state."""
        layouts, pit, wumpus, gold = _core.wumpus_mask_counts(consistent.detach().cpu().contiguous().numpy())
        n, device = torch.from_numpy(layouts), consistent.device
        return WumpusMarginals(_ratios(pit, n, device), _ratios(wumpus, n, device), _ratios(gold, n, device),
                               own.cell, own.heading, own.arrow, own.wumpus_alive, own.done, n.to(device))

    def filter_episodes(self, initial_observations: Tensor, actions: Tensor, observations: Tensor) -> list[WumpusMarginals]:
        """Exact marginals after o_0, o_1, ..., o_T for whole episodes ((B,), (B, T), (B, T)); length T + 1."""
        out = _core.wumpus_filter_episodes(_codes(initial_observations), _codes(actions), _codes(observations))
        n, device = torch.from_numpy(out["layouts"]), self.world.device
        pit, wumpus, gold = (_ratios(out[key], n, device) for key in ("pit", "wumpus", "gold"))
        hunters, n = torch.from_numpy(out["hunters"]).to(device), n.to(device)
        return [WumpusMarginals(pit[:, t].contiguous(), wumpus[:, t].contiguous(), gold[:, t].contiguous(),
                                hunters[:, t, 0].contiguous(), hunters[:, t, 1].contiguous(), hunters[:, t, 2].bool(),
                                hunters[:, t, 3].bool(), hunters[:, t, 4].bool(), n[:, t].contiguous())
                for t in range(n.shape[1])]

    def supervision_targets(self, initial_observations: Tensor, actions: Tensor,
                            observations: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Section 6's targets for whole episodes ((B,), (B, T), (B, T)).

        Returns:
            (cell (B, T + 1) int64, heading (B, T + 1) int64, soft (B, T + 1, 49) float32 in [0, 1],
             live (B, T + 1) bool: the game is still running).
        """
        steps = self.filter_episodes(initial_observations, actions, observations)
        stack = lambda field: torch.stack([getattr(m, field) for m in steps], 1)  # noqa: E731
        pit, wumpus, gold = stack("pit"), stack("wumpus"), stack("gold")
        cell, heading = stack("cell"), stack("heading")
        x = cell % GRID + self.world._delta[heading, 0]
        y = cell // GRID + self.world._delta[heading, 1]
        inside = (x >= 0) & (x < GRID) & (y >= 0) & (y < GRID)
        ahead = (x + GRID * y).clamp(0, NUM_CELLS - 1).unsqueeze(-1)
        danger = torch.where(inside, pit.gather(2, ahead).squeeze(-1)
                             + stack("wumpus_alive").double() * wumpus.gather(2, ahead).squeeze(-1), 0.0)
        soft = torch.cat([pit, wumpus, gold, danger.unsqueeze(-1)], -1).float()
        return cell, heading, soft, ~stack("done")


__all__ = ["GAME_OVER", "NUM_CELLS", "Heading", "Percept", "WumpusAction", "WumpusBeliefTracker", "WumpusMarginals",
           "WumpusSimulator", "WumpusState", "WumpusWorld", "ego_map_targets", "game_outcome_flags", "game_outcomes"]
