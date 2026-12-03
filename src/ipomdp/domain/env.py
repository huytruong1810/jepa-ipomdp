# ABSOLUTE PATH: src/ipomdp/domain/env.py
# ==============================================================================
# BATCHED, SEEDED SIMULATOR FOR A FinitePOMDP
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. The Simulator Samples From the Specification, Nothing Else:
#    - s_0 ~ b0,  s_{t+1} ~ T(. | s_t, a_t),  o_{t+1} ~ O(. | s_{t+1}, a_t),  r_t = R(s_t, a_t).
#      No dynamics are re-implemented here, so the simulator cannot disagree with the
#      exact Bayes filter or the exact solver (see pomdp.py, section 1).
#
# 2. Interaction Protocol (canonical POMDP timing):
#    - reset() samples s_0 and returns NOTHING observable: the agent's first decision is
#      made from b0 alone. step(a_t) returns (o_{t+1}, r_t, truncated_{t+1}).
#    - The learned agent represents the empty history by the belief filter's learned initial
#      latent z_0 (models/world_model.py, section 1); no placeholder observation exists on
#      either side.
#
# 3. Continuing Task, Artificial Truncation:
#    - A FinitePOMDP has no terminal states. `max_steps` only cuts the infinite interaction
#      into episodes for training-data segmentation and evaluation. Truncation is NOT
#      termination: value targets must bootstrap through it, never zero it.
#    - Rows are not auto-reset. The caller reads the final observation of a truncated row
#      and then calls reset_rows(mask); this keeps the true o_T available without the
#      "terminal_obs" side-channel that auto-resetting wrappers need.
#
# 4. Batched and Reproducible:
#    - Since the Rust migration (2026-12) the episodes run in rust/ipomdp-core/src/env.rs over the model's native
#      tables. Row i draws from its own stream keyed (seed, i) in a fixed order, so a row's episode depends on the
#      seed, its index and its own actions only: not on the batch size, the other rows or the device. (The torch
#      simulator drew every row from one generator on its device, so a CPU and a GPU run of one seed differed.)
#      The rows' generator states are the whole random state (state_dict).
#
# 5. Privileged Diagnostics:
#    - `state` exposes the hidden state for diagnostics only (training/rollout.py returns it
#      next to the episodes). It must never be fed to the agent or its losses; the probes of
#      ipomdp.interpretability target the exact posterior, not the hidden state.
# ==============================================================================

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .. import _core
from .pomdp import FinitePOMDP


@dataclass(frozen=True)
class StepOutput:
    """
    Result of one batched environment step.

    Attributes:
        observation: o_{t+1}, int64 tensor of shape (B,).
        reward: r_t = R(s_t, a_t), float32 tensor of shape (B,).
        truncated: True where the episode reached max_steps, bool tensor of shape (B,).
    """

    observation: Tensor
    reward: Tensor
    truncated: Tensor


class BatchedPOMDPEnv:
    """Simulates B independent episodes of a FinitePOMDP in lock-step (in Rust, section 4)."""

    def __init__(self, model: FinitePOMDP, batch_size: int, max_steps: int, seed: int, device: torch.device):
        """
        Args:
            model: Exact POMDP specification to sample from.
            batch_size: Number of parallel episodes B.
            max_steps: Truncation length of an episode (>= 1).
            seed: Seed of the rows' random streams (>= 0).
            device: Device of every tensor the simulator returns.
        """
        if batch_size < 1 or max_steps < 1:
            raise ValueError(f"batch_size and max_steps must be >= 1, got {batch_size}, {max_steps}.")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}.")
        self.model = model
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.device = device
        self._episodes = _core.BatchedEnv(model.native, batch_size, max_steps, seed)

    @property
    def state(self) -> Tensor:
        """Hidden state s_t of every episode, int64 shape (B,). Diagnostics only."""
        return torch.from_numpy(self._episodes.state()).to(self.device)

    @property
    def elapsed_steps(self) -> Tensor:
        """Number of steps taken in the current episode of every row, int64 shape (B,)."""
        return torch.from_numpy(self._episodes.elapsed()).to(self.device)

    def state_dict(self) -> dict:
        """Everything needed to continue the simulation bit-for-bit (checkpointing)."""
        return {"rngs": torch.from_numpy(self._episodes.rng_states().view(np.int64)),
                "state": torch.from_numpy(self._episodes.state()), "elapsed": torch.from_numpy(self._episodes.elapsed())}

    def load_state_dict(self, state: dict) -> None:
        """Restores a state produced by state_dict()."""
        self._episodes.restore(state["rngs"].cpu().contiguous().numpy().view(np.uint64),
                               state["state"].to("cpu", torch.int64).contiguous().numpy(),
                               state["elapsed"].to("cpu", torch.int64).contiguous().numpy())

    def reset(self) -> None:
        """Starts a new episode in every row: s_0 ~ b0. Emits no observation."""
        self._episodes.reset_rows(np.ones(self.batch_size, dtype=bool))

    def reset_rows(self, mask: Tensor) -> None:
        """
        Starts a new episode in the rows where `mask` is True.

        Args:
            mask: bool tensor of shape (B,).
        """
        self._episodes.reset_rows(np.ascontiguousarray(mask.detach().to("cpu", torch.bool).numpy()))

    def step(self, action: Tensor) -> StepOutput:
        """
        Advances every row by one step.

        Args:
            action: a_t, int64 tensor of shape (B,) with values in [0, |A|).

        Returns:
            StepOutput with o_{t+1}, r_t and the truncation flag.
        """
        if action.shape != (self.batch_size,) or action.dtype != torch.int64:
            raise ValueError(f"action must be int64 of shape ({self.batch_size},), got {action.dtype} {tuple(action.shape)}.")
        if bool((self._episodes.elapsed() >= self.max_steps).any()):
            raise RuntimeError("step() called on a truncated row; call reset_rows() first.")
        observation, reward, truncated = self._episodes.step(np.ascontiguousarray(action.cpu().numpy()))
        return StepOutput(observation=torch.from_numpy(observation).to(self.device),
                          reward=torch.from_numpy(reward).to(self.device),
                          truncated=torch.from_numpy(truncated).to(self.device))
