# ABSOLUTE PATH: tests/test_wumpus.py
"""
Small-scale checks for the Wumpus World domain (src/ipomdp/domain/wumpus.py).

What is verified, and why it matters downstream:
    1. The layout table is the uniform distribution over the placement rule.
    2. Hand-built scenarios reproduce every R&N rule: percepts, bumps, death, the arrow, the
       scream, winning and the absorbing end of the game (rewards to the unit).
    3. The simulator is seeded, checkpointable, and returns the start-cell percept from reset().
    4. The exact enumeration filter never loses the true layout, tracks the hunter's own state
       exactly, and its marginals are calibrated (5-standard-error test on random play).
    5. The exact-belief reference agent never dies when it does not gamble, walks to visible
       gold and shoots a possible wumpus to clear a cell (it is the lower bound on V*).
    6. The exact-belief planner (Rust, rust/ipomdp-core/src/wumpus.rs): its rules and filter equal
       domain/wumpus.py's, its R, P and leaf values equal per-node brute force, and its search is
       deterministic and grabs visible gold.
The filter is the ground truth the learned latent is probed against, so an error here would
silently invalidate every latent figure.
"""

import pytest
import torch

from ipomdp.domain.wumpus import (GAME_OVER, Heading, Percept, WumpusAction, WumpusBeliefTracker, WumpusSimulator,
                                  DISCOUNT, WumpusState, WumpusWorld, game_outcomes)

CPU = torch.device("cpu")
A = WumpusAction


@pytest.fixture(scope="module")
def world() -> WumpusWorld:
    return WumpusWorld(CPU)


def _layout(world: WumpusWorld, pits: tuple[int, int], wumpus: int, gold: int) -> int:
    match = (world.pit[:, pits[0]] & world.pit[:, pits[1]] & (world.wumpus == wumpus) & (world.gold == gold))
    (index,) = match.nonzero().flatten().tolist()
    return index


def _play(world: WumpusWorld, layout: int, actions: list[WumpusAction]) -> list[tuple[int, float, WumpusState]]:
    state = world.initial_state(torch.tensor([layout]))
    out = []
    for action in actions:
        state, observation, reward = world.step_rules(state, torch.tensor([int(action)]))
        out.append((int(observation), float(reward), state))
    return out


class TestLayouts:

    def test_uniform_placement_rule(self, world):
        assert world.num_layouts == 105 * 13 * 12
        assert bool((world.pit.sum(1) == 2).all())
        assert not bool(world.pit[:, 0].any()) and bool((world.wumpus != 0).all()) and bool((world.gold != 0).all())
        assert not bool(world.pit.gather(1, world.wumpus.unsqueeze(1)).any())
        assert not bool(world.pit.gather(1, world.gold.unsqueeze(1)).any())
        assert bool((world.wumpus != world.gold).all())
        # Uniform prior marginals: 2/15 pit, 1/15 wumpus and gold on every non-start cell.
        assert torch.allclose(world.pit[:, 1:].double().mean(0), torch.full((15,), 2 / 15, dtype=torch.float64))
        assert torch.allclose(torch.bincount(world.wumpus, minlength=16)[1:].double() / world.num_layouts,
                              torch.full((15,), 1 / 15, dtype=torch.float64))

    def test_names_and_bound(self, world):
        assert world.action_names == ("FORWARD", "TURN_LEFT", "TURN_RIGHT", "GRAB", "SHOOT")
        assert world.num_observations == 33 and world.observation_names[GAME_OVER] == "GAME_OVER"
        assert world.observation_names[Percept.STENCH | Percept.BREEZE] == "STENCH+BREEZE"
        assert world.value_bound == pytest.approx(1001 / 0.01)


class TestRules:
    # Cells: c = x + 4 y. Start c = 0 facing North; c = 1 is East of it, c = 4 North of it.

    def test_initial_percepts(self, world):
        breezy = _layout(world, (1, 10), wumpus=15, gold=14)      # pit East of the start
        smelly = _layout(world, (10, 11), wumpus=4, gold=14)      # wumpus North of the start
        state = world.initial_state(torch.tensor([breezy, smelly]))
        assert world.initial_observation(state).tolist() == [Percept.BREEZE, Percept.STENCH]

    def test_bump_turns_and_death_in_pit(self, world):
        layout = _layout(world, (5, 10), wumpus=15, gold=14)      # pit at (1,1), diagonal to the start
        steps = _play(world, layout, [A.TURN_LEFT, A.FORWARD, A.TURN_RIGHT, A.TURN_RIGHT, A.FORWARD, A.TURN_LEFT,
                                      A.FORWARD])
        assert steps[0][2].heading.item() == Heading.WEST and steps[0][1] == -1.0
        assert steps[1][0] == Percept.BUMP and steps[1][2].cell.item() == 0            # wall to the West
        assert steps[3][2].heading.item() == Heading.EAST
        assert steps[4][2].cell.item() == 1 and steps[4][0] == Percept.BREEZE           # (1,0) is next to the pit
        observation, reward, state = steps[6]                                            # North into (1,1): the pit
        assert observation == GAME_OVER and reward == -1001.0 and bool(state.done)

    def test_game_over_is_absorbing(self, world):
        layout = _layout(world, (4, 10), wumpus=15, gold=14)      # pit North of the start
        steps = _play(world, layout, [A.FORWARD, A.FORWARD, A.SHOOT, A.TURN_LEFT])
        assert steps[0][:2] == (GAME_OVER, -1001.0)
        assert [s[:2] for s in steps[1:]] == [(GAME_OVER, 0.0)] * 3
        assert bool(steps[-1][2].arrow)                                                  # nothing changes once over

    def test_arrow_scream_and_safe_dead_wumpus(self, world):
        layout = _layout(world, (10, 11), wumpus=8, gold=12)      # wumpus two cells North, gold behind it
        steps = _play(world, layout, [A.SHOOT, A.SHOOT, A.FORWARD, A.FORWARD, A.FORWARD, A.GRAB])
        assert steps[0][:2] == (Percept.SCREAM, -10.0)            # killed from two cells away
        assert not bool(steps[0][2].arrow) and not bool(steps[0][2].wumpus_alive)
        assert steps[1][:2] == (0, -1.0)                           # no arrow left: a plain -1 action
        assert steps[2][0] == Percept.STENCH                       # (0,1): next to the dead wumpus
        assert steps[3][0] == Percept.STENCH and not bool(steps[3][2].done)   # its own cell still smells, safe
        assert steps[4][0] == Percept.STENCH | Percept.GLITTER     # (0,3): the gold, next to the dead wumpus
        assert steps[5][:2] == (GAME_OVER, 999.0)

    def test_missed_shot_and_live_wumpus_kills(self, world):
        layout = _layout(world, (10, 11), wumpus=1, gold=3)       # wumpus East of the start
        steps = _play(world, layout, [A.SHOOT, A.TURN_RIGHT, A.FORWARD])
        assert steps[0][:2] == (Percept.STENCH, -10.0) and bool(steps[0][2].wumpus_alive)   # shot North: missed
        assert steps[2][:2] == (GAME_OVER, -1001.0)

    def test_arrow_flies_ahead_only_along_the_row(self, world):
        # The arrow kills only a wumpus strictly AHEAD on the hunter's line. From the start, nothing can be behind
        # the hunter, so the two tests above never exercise the sign of "ahead" or a shot along a row. Here the
        # wumpus sits at (0,1) and the hunter walks to (1,1), on the same row: a shot East flies away from it and
        # misses; a shot West kills it.
        layout = _layout(world, (10, 11), wumpus=4, gold=15)
        walk = [A.TURN_RIGHT, A.FORWARD, A.TURN_LEFT, A.FORWARD]                # East to (1,0), North to (1,1)
        away = _play(world, layout, walk + [A.TURN_RIGHT, A.SHOOT])             # facing East, the wumpus behind
        assert away[3][2].cell.item() == 5 and away[4][2].heading.item() == Heading.EAST
        assert away[5][:2] == (Percept.STENCH, -10.0)                           # no scream: the arrow is spent
        assert bool(away[5][2].wumpus_alive) and not bool(away[5][2].arrow)
        toward = _play(world, layout, walk + [A.TURN_LEFT, A.SHOOT])            # facing West, the wumpus ahead
        assert toward[4][2].heading.item() == Heading.WEST
        assert toward[5][:2] == (Percept.STENCH | Percept.SCREAM, -10.0)
        assert not bool(toward[5][2].wumpus_alive)

    def test_grab_off_the_gold_does_nothing(self, world):
        layout = _layout(world, (10, 11), wumpus=15, gold=3)
        steps = _play(world, layout, [A.GRAB])
        assert steps[0][:2] == (0, -1.0) and not bool(steps[0][2].done)


class TestSimulator:

    def test_reset_returns_start_percepts_and_is_seeded(self, world):
        def run(seed):
            sim = WumpusSimulator(world, 64, 20, seed, CPU)
            first = sim.reset()
            start = WumpusState.from_tensor(sim.state)
            generator = torch.Generator().manual_seed(0)
            outs = [sim.step(torch.randint(0, 5, (64,), generator=generator)) for _ in range(20)]
            return first, start, torch.stack([o.observation for o in outs]), outs[-1].truncated
        first, start, observations, truncated = run(3)
        assert torch.equal(first, world.initial_observation(start)) and bool(truncated.all())
        assert start.cell.eq(0).all() and start.heading.eq(Heading.NORTH).all()
        again = run(3)
        assert torch.equal(first, again[0]) and torch.equal(observations, again[2])
        assert not torch.equal(start.layout, run(4)[1].layout)

    def test_state_dict_roundtrip(self, world):
        sim = WumpusSimulator(world, 8, 10, 0, CPU)
        sim.reset()
        sim.step(torch.zeros(8, dtype=torch.int64))
        saved = sim.state_dict()
        expected = [sim.step(torch.full((8,), a, dtype=torch.int64)).observation for a in (1, 0, 4)]
        restored = WumpusSimulator(world, 8, 10, 99, CPU)
        restored.load_state_dict(saved)
        assert all(torch.equal(restored.step(torch.full((8,), a, dtype=torch.int64)).observation, e)
                   for a, e in zip((1, 0, 4), expected))
        assert torch.equal(restored.reset(), sim.reset()) and torch.equal(restored.state, sim.state)

    def test_a_rows_games_depend_on_the_seed_only(self, world):
        # Row i's layout at reset r comes from the stream (seed, r, i): not from the batch size or the device.
        small, large = WumpusSimulator(world, 4, 5, 7, CPU), WumpusSimulator(world, 16, 5, 7, CPU)
        for _ in range(3):
            small.reset(), large.reset()
            assert torch.equal(small.state[:, 0], large.state[:4, 0])

    def test_layout_draws_are_uniform(self, world):
        sim = WumpusSimulator(world, 4096, 1, 11, CPU)
        layouts = torch.cat([(sim.reset(), sim.state[:, 0])[1] for _ in range(8)])
        # Wumpus cell frequencies: 15 equally likely cells (by symmetry of the table), 5-standard-error test.
        counts = torch.bincount(world.wumpus[layouts], minlength=16)[1:].double()
        p = 1.0 / 15
        assert counts.sum() == layouts.numel()
        assert ((counts / layouts.numel() - p).abs() <= 5 * (p * (1 - p) / layouts.numel()) ** 0.5).all()

    def test_step_after_window_raises(self, world):
        sim = WumpusSimulator(world, 2, 1, 0, CPU)
        sim.reset()
        sim.step(torch.zeros(2, dtype=torch.int64))
        with pytest.raises(RuntimeError):
            sim.step(torch.zeros(2, dtype=torch.int64))


def _random_play(world: WumpusWorld, batch: int, steps: int, seed: int):
    sim = WumpusSimulator(world, batch, steps, seed, CPU)
    generator = torch.Generator().manual_seed(seed)
    first = sim.reset()
    actions, observations, states = [], [], [WumpusState.from_tensor(sim.state)]
    for _ in range(steps):
        action = torch.randint(0, 5, (batch,), generator=generator)
        observations.append(sim.step(action).observation)
        actions.append(action)
        states.append(WumpusState.from_tensor(sim.state))
    return first, torch.stack(actions, 1), torch.stack(observations, 1), states


class TestExactFilter:

    def test_true_layout_stays_consistent_and_own_state_is_exact(self, world):
        first, actions, observations, states = _random_play(world, 32, 40, seed=1)
        tracker = WumpusBeliefTracker(world)
        consistent, own = tracker.start(first)
        rows = torch.arange(32)
        for t in range(actions.shape[1] + 1):
            if t > 0:
                consistent, own = tracker.update(consistent, own, actions[:, t - 1], observations[:, t - 1])
            truth = states[t]
            assert bool(consistent[rows, truth.layout].all())
            for field in ("cell", "heading", "arrow", "wumpus_alive", "done"):
                assert torch.equal(getattr(own, field), getattr(truth, field)), (t, field)
            marginals = tracker.marginals(consistent, own)
            assert torch.allclose(marginals.pit.sum(1), torch.full((32,), 2.0, dtype=torch.float64))
            assert torch.allclose(marginals.gold.sum(1), torch.ones(32, dtype=torch.float64))

    def test_masks_equal_the_rules_applied_to_every_layout(self, world):
        # The Rust filter (domain/wumpus.py, section 5) against the module's own rules: every layout is played through
        # step_rules with the game's actions, and it is consistent iff it reproduced every observation so far. The
        # marginals are the consistent layouts' shares, within float64 rounding.
        first, actions, observations, _ = _random_play(world, 8, 25, seed=4)
        tracker = WumpusBeliefTracker(world)
        consistent, own = tracker.start(first)
        hypotheses = world.initial_state(torch.arange(world.num_layouts).expand(8, -1))
        brute = world.initial_observation(hypotheses) == first.unsqueeze(1)
        for t in range(actions.shape[1] + 1):
            assert torch.equal(consistent, brute), t
            m = tracker.marginals(consistent, own)
            weights = brute.double() / brute.sum(1, keepdim=True)
            assert torch.equal(m.consistent_layouts, brute.sum(1))
            for mine, theirs in ((m.pit, weights @ world.pit.double()),
                                 (m.wumpus, weights @ torch.nn.functional.one_hot(world.wumpus, 16).double()),
                                 (m.gold, weights @ torch.nn.functional.one_hot(world.gold, 16).double())):
                assert torch.allclose(mine, theirs, rtol=0.0, atol=1e-12)
            if t < actions.shape[1]:
                hypotheses, predicted, _ = world.step_rules(hypotheses, actions[:, t].unsqueeze(1))
                brute = brute & (predicted == observations[:, t].unsqueeze(1))
                consistent, own = tracker.update(consistent, own, actions[:, t], observations[:, t])

    def test_episode_filter_equals_the_step_by_step_filter(self, world):
        first, actions, observations, _ = _random_play(world, 16, 30, seed=6)
        tracker = WumpusBeliefTracker(world)
        episodes = tracker.filter_episodes(first, actions, observations)
        consistent, own = tracker.start(first)
        for t, m in enumerate(episodes):
            if t > 0:
                consistent, own = tracker.update(consistent, own, actions[:, t - 1], observations[:, t - 1])
            step = tracker.marginals(consistent, own)
            for field in ("pit", "wumpus", "gold", "cell", "heading", "arrow", "wumpus_alive", "done",
                          "consistent_layouts"):
                assert torch.equal(getattr(m, field), getattr(step, field)), (t, field)

    def test_an_inconsistent_observation_raises(self, world):
        first, actions, observations, _ = _random_play(world, 4, 3, seed=8)
        bad = observations.clone()
        bad[2, 1] = Percept.BUMP | Percept.SCREAM                 # a bump and a scream cannot come from one action
        with pytest.raises(ValueError, match="episode 2, step 1"):
            WumpusBeliefTracker(world).filter_episodes(first, actions, bad)

    def test_marginals_are_calibrated(self, world):
        # E[1(hazard at c) - P(hazard at c | h_t)] = 0 for every cell and time (Bayes calibration).
        first, actions, observations, states = _random_play(world, 400, 12, seed=2)
        marginals = WumpusBeliefTracker(world).filter_episodes(first, actions, observations)[-1]
        layout = states[-1].layout
        for truth, belief in ((world.pit[layout].double(), marginals.pit),
                              (torch.nn.functional.one_hot(world.wumpus[layout], 16).double(), marginals.wumpus),
                              (torch.nn.functional.one_hot(world.gold[layout], 16).double(), marginals.gold)):
            error = truth - belief
            stderr = error.std(0) / error.shape[0] ** 0.5
            assert bool((error.mean(0).abs() <= 5 * stderr + 1e-12).all())
        assert bool((marginals.consistent_layouts < world.num_layouts).any())    # the percepts were informative


class TestLearningStack:
    """The shared training stack on Wumpus World: o_0, pruned search, exact resume, probes."""

    @staticmethod
    def _config(**overrides):
        from ipomdp.models import ValueEstimator
        from ipomdp.training import CodecBound, DoublePartition, FilterKind, ObservationHeadKind, Representation, RunConfig, TrainerConfig
        values = dict(
            seed=3, episode_length=12, env_batch_size=4, warmup_episodes=4, buffer_capacity=32, batch_size=4,
            updates_per_collection=2, eval_episodes=4, latent_dim=16, hidden_dim=32, num_blocks=1,
            representation=Representation.JEPA, observation_horizon=0, ema_momentum=0.99, acting_ema_momentum=0.9, num_bins=255,
            trainer=TrainerConfig(learning_rate=3e-4, weight_decay=1e-4, grad_clip_norm=1.0, value_target_momentum=0.99, separate_value_clip=False),
            num_simulations=4, observation_prune=1e-3, c_puct=1.25, dirichlet_alpha=0.3, dirichlet_epsilon=0.25,
            temperature=1.0, temperature_min=0.1, temperature_decay=0.5, epsilon=0.0, epsilon_min=0.0, store_eval_episodes=False,
            time_aware_value=False, value_nstep=0, value_nstep_mix=0.5,
            detached_planning_head=False, privileged_belief_loss=False, value_estimator=ValueEstimator.MAX,
            retrain_every=0, retrain_updates=0, retrain_weight_decay=None, value_equivalent_weight=0.0, risk_margin=1.0, trial_prob=0.0, self_predictive_weight=0.0, absorbing_value=False,
            decision_aware_weight=0.0, observation_reward=False, q_equivalent_weight=0.0,
            codec_bound=CodecBound.DISCOUNTED, target_prune=False,
            double_partition=DoublePartition.BATCH, observation_head=ObservationHeadKind.JOINT,
            kinematic_weight=0.0, filter=FilterKind.GRU, ego_map_weight=0.0)
        values.update(overrides)
        return RunConfig(**values)

    def test_training_stores_o0_and_resumes_bit_for_bit(self, tmp_path):
        from ipomdp.experiments import wumpus_setup
        from ipomdp.training import TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        reference = TrainingRun(setup, self._config(), CPU)
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        assert reference.buffer.sample(2).initial_observations.shape == (2,)
        assert {"eval_win_rate", "eval_death_rate", "collect_win_rate"} <= (expected[-1].keys() | expected[0].keys())
        first = TrainingRun(setup, self._config(), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, self._config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])      # repr: NaN (no game won yet) equals NaN

    def test_risk_margin_and_trials_train_and_resume(self, tmp_path):
        # training/run.py, sections 16 and 17: the planners plan with the margin, the collection agent trials
        # (eval never does), and resume stays bit-exact.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.planning import RiskMarginModel
        from ipomdp.training import TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        config = lambda **kw: self._config(risk_margin=2.0, trial_prob=0.5, **kw)  # noqa: E731
        reference = TrainingRun(setup, config(), CPU)
        assert isinstance(reference.train_agent.model, RiskMarginModel) and reference.eval_agent.model is reference.train_agent.model
        assert reference.trainer.target_model is not reference.train_agent.model.inner       # value targets unwrapped
        assert reference.eval_agent.trial_prob == 0.0
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        assert expected[0]["collect_trials_per_game"] == 0.0                                   # warm-up: no planner
        assert expected[2]["collect_trials_per_game"] > 0.0
        first = TrainingRun(setup, config(), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])

    def test_absorbing_codec_bound_sizes_bins_projects_targets_and_resumes(self, tmp_path):
        # training/run.py, section 22; trainer.py, section 3g: bins over +-1110 (every bin reachable), value targets
        # projected onto the range, Tiger raises, and resume stays bit-exact.
        from ipomdp.experiments import tiger_setup, wumpus_setup
        from ipomdp.models import ValueEstimator
        from ipomdp.training import CodecBound, Representation, TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        assert setup.domain.absorbing_return_bound == pytest.approx(1110.0)
        config = lambda **kw: self._config(codec_bound=CodecBound.ABSORBING, representation=Representation.DECODER,  # noqa: E731
                                           value_estimator=ValueEstimator.DOUBLE, **kw)
        reference = TrainingRun(setup, config(), CPU)
        bins = reference.codec.bins
        assert float(bins.abs().max()) == pytest.approx(1110.0) and reference.trainer.target_bound == pytest.approx(1110.0)
        assert TrainingRun(setup, self._config(), CPU).trainer.target_bound is None
        with pytest.raises(ValueError, match="section 22"):
            TrainingRun(tiger_setup(CPU), self._config(codec_bound=CodecBound.ABSORBING), CPU)
        for p in reference.reward_head.parameters():                     # rewards near the bound: targets can exceed it
            p.data.add_(0.5 * torch.randn_like(p, generator=torch.Generator().manual_seed(1)))
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        first = TrainingRun(setup, config(), CPU)
        for p in first.reward_head.parameters():
            p.data.add_(0.5 * torch.randn_like(p, generator=torch.Generator().manual_seed(1)))
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])

    def test_slot_partition_assigns_each_stored_episode_to_one_head(self, tmp_path):
        # trainer.py, section 3e; run.py, section 13: head A trains on even buffer slots, B on odd ones; a batch
        # without slots, or slot without a value pair, raises; resume stays bit-exact.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.models import ValueEstimator
        from ipomdp.training import DoublePartition, Representation, TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        config = lambda **kw: self._config(representation=Representation.DECODER, value_estimator=ValueEstimator.DOUBLE,  # noqa: E731
                                           double_partition=DoublePartition.SLOT, **kw)
        with pytest.raises(ValueError, match="section 3e"):
            TrainingRun(setup, self._config(double_partition=DoublePartition.SLOT), CPU)
        reference = TrainingRun(setup, config(), CPU)
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        batch = reference.buffer.sample(8)
        rows = reference.trainer._head_a_rows(batch, 8)
        assert torch.equal(rows, batch.index % 2 == 0)
        batch_rows = TrainingRun(setup, self._config(representation=Representation.DECODER,
                                                     value_estimator=ValueEstimator.DOUBLE), CPU).trainer._head_a_rows(batch, 8)
        assert torch.equal(batch_rows, torch.arange(8) % 2 == 0)
        from dataclasses import replace
        with pytest.raises(ValueError, match="section 3e"):
            reference.trainer.train_step(replace(batch, index=None))
        first = TrainingRun(setup, config(), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])

    def test_separate_value_clip_splits_the_clip_groups(self, monkeypatch):
        # trainer.py, section 7: two clip calls, value heads alone and everything else, together exactly the joint
        # group; the default makes one call over the joint group.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.models import ValueEstimator
        from ipomdp.training import Representation, TrainerConfig, TrainingRun
        setup = wumpus_setup(CPU, DISCOUNT)
        calls = []
        original = torch.nn.utils.clip_grad_norm_
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, norm: (calls.append(list(params)), original(calls[-1], norm))[1])
        for separate in (False, True):
            trainer_config = TrainerConfig(learning_rate=3e-4, weight_decay=1e-4, grad_clip_norm=1.0, value_target_momentum=0.99,
                                           separate_value_clip=separate)
            run = TrainingRun(setup, self._config(representation=Representation.DECODER, value_estimator=ValueEstimator.DOUBLE,
                                                  trainer=trainer_config), CPU)
            run.collect_and_train()                                    # warm-up collection: stores games, trains
            calls.clear()
            run.trainer.train_step(run.buffer.sample(4))
            ids = lambda ps: {id(p) for p in ps}                         # noqa: E731
            if not separate:
                assert len(calls) == 1 and ids(calls[0]) == ids(run.trainer.parameters)
            else:
                assert len(calls) == 2 and ids(calls[1]) == ids(run.value_head.parameters())
                assert ids(calls[0]) | ids(calls[1]) == ids(run.trainer.parameters) and not ids(calls[0]) & ids(calls[1])

    def test_chain_observation_head_trains_plans_and_resumes(self, tmp_path):
        # training/run.py, section 24: the chain head (and its acting copy) serve the planner and the losses; Tiger
        # raises; resume stays bit-exact.
        from ipomdp.experiments import tiger_setup, wumpus_setup
        from ipomdp.models import ChainObservationHead
        from ipomdp.training import ObservationHeadKind, Representation, TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        config = lambda **kw: self._config(observation_head=ObservationHeadKind.CHAIN,  # noqa: E731
                                           representation=Representation.DECODER, **kw)
        with pytest.raises(ValueError, match="section 24"):
            TrainingRun(tiger_setup(CPU), self._config(observation_head=ObservationHeadKind.CHAIN), CPU)
        reference = TrainingRun(setup, config(), CPU)
        assert isinstance(reference.observation_head, ChainObservationHead)
        assert isinstance(reference.acting_observation_head, ChainObservationHead)
        e = reference.eval_agent.model.expand(torch.randn(4, 16))
        assert torch.allclose(e.observation_probs.sum(-1), torch.ones(4, setup.domain.num_actions), atol=1e-5)
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        first = TrainingRun(setup, config(), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])

    def test_kinematic_term_applies_the_three_rules(self):
        # trainer.py, section 2k; run.py, section 25: on a hand-made history each rule fires once and the term equals
        # the hand computation; Tiger raises; train_step reports it.
        import torch.nn.functional as F
        from ipomdp.experiments import tiger_setup, wumpus_setup
        from ipomdp.training import EpisodeBatch, Representation, TrainingRun
        setup = wumpus_setup(CPU, DISCOUNT)
        with pytest.raises(ValueError, match="section 25"):
            TrainingRun(tiger_setup(CPU), self._config(kinematic_weight=0.1), CPU)
        run = TrainingRun(setup, self._config(kinematic_weight=1.0, representation=Representation.DECODER), CPU)
        torch.manual_seed(0)
        for p in run.observation_head.parameters():
            p.data.add_(0.3 * torch.randn_like(p))
        # FORWARD (bump), LEFT, RIGHT, FORWARD (moved), LEFT, LEFT
        actions = torch.tensor([[0, 1, 2, 0, 1, 1]])
        observations = torch.tensor([[8, 0, 0, 0, 0, 0]])
        batch = EpisodeBatch(actions, observations, torch.full((1, 6), -1.0), torch.tensor([0]))
        trainer = run.trainer
        z = run.belief_filter.unroll(F.one_hot(actions, 5).float(), F.one_hot(observations, 33).float(),
                                     F.one_hot(torch.tensor([0]), 33).float())[0]
        head = run.observation_head
        fwd = F.one_hot(torch.tensor([0]), 5).float()
        logp = lambda zz, act: F.log_softmax(head(zz[None], F.one_hot(torch.tensor([act]), 5).float()), -1)[0]  # noqa: E731
        bump = setup.kinematics.bump
        rule1 = -torch.logsumexp(logp(z[1], 0)[bump], -1)
        rule2 = sum((logp(z[1], a).exp() * (logp(z[1], a) - logp(z[3], a))).sum() for a in range(5)) / 5
        rule3 = -torch.logsumexp(logp(z[6], 0)[~bump], -1)
        assert torch.allclose(trainer._kinematic_loss(z[None], batch), rule1 + rule2 + rule3, atol=1e-5)
        del fwd
        metrics = trainer.train_step(batch)
        assert "loss_kinematic" in metrics and metrics["loss_kinematic"] > 0.0

    @pytest.mark.parametrize("estimator", ["max", "double"])
    def test_transformer_filter_trains_plans_and_resumes(self, tmp_path, estimator):
        # training/run.py, section 26; trainer.py, 2l: the history filter serves the planners (token states) and the
        # targets (token states of every stored prefix, equal to the latents' own expansion); JEPA raises; resume
        # stays bit-exact.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.models import ValueEstimator
        from ipomdp.planning import TokenSearchModel
        from ipomdp.training import FilterKind, Representation, TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        with pytest.raises(ValueError, match="section 26"):
            TrainingRun(setup, self._config(filter=FilterKind.TRANSFORMER), CPU)              # JEPA
        config = lambda **kw: self._config(filter=FilterKind.TRANSFORMER, representation=Representation.DECODER,  # noqa: E731
                                           value_estimator=ValueEstimator(estimator), **kw)
        reference = TrainingRun(setup, config(), CPU)
        assert isinstance(reference.eval_agent.model, TokenSearchModel)
        assert isinstance(reference.trainer.target_model, TokenSearchModel)
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        batch = reference.buffer.sample(2)
        states = reference.trainer._history_states(batch)
        import torch.nn.functional as F
        with torch.no_grad():
            z = reference.belief_filter.unroll(F.one_hot(batch.actions, 5).float(), F.one_hot(batch.observations, 33).float(),
                                               F.one_hot(batch.initial_observations, 33).float())
            assert torch.allclose(reference.trainer.target_model.latents(states), z.reshape(-1, z.shape[-1]), atol=1e-5)
        first = TrainingRun(setup, config(), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])

    def test_target_prune_matches_the_planners_pruning(self):
        # training/run.py, section 23; trainer.py, 3h; search_model.py, 9: the value targets keep exactly the
        # branches the tree keeps, renormalised the same way, so the root Q values agree; delta = 0 raises.
        from ipomdp.experiments import wumpus_setup
        import numpy as np
        from ipomdp.planning import BeliefTreeSearch, PrunedModel
        from ipomdp.training import TrainingRun
        setup = wumpus_setup(CPU, DISCOUNT)
        run = TrainingRun(setup, self._config(target_prune=True), CPU)
        assert isinstance(run.trainer.target_search, PrunedModel) and run.trainer.target_search.threshold == 1e-3
        assert not isinstance(TrainingRun(setup, self._config(), CPU).trainer.target_search, PrunedModel)
        with pytest.raises(ValueError, match="section 23"):
            TrainingRun(setup, self._config(target_prune=True, observation_prune=0.0), CPU)
        torch.manual_seed(0)
        for net in (run.observation_head, run.value_head):          # spread the predictions so pruning bites
            for p in net.parameters():
                p.data.add_(0.3 * torch.randn_like(p))
        run.trainer.target_value_head.load_state_dict(run.value_head.state_dict())
        z = torch.randn(5, 16)
        e = run.trainer.target_search.expand(z)
        raw = run.trainer.target_model.expand(z)
        assert bool((raw.observation_probs < 1e-3).any())             # some branch is pruned
        tree = BeliefTreeSearch(run.trainer.target_model, num_simulations=1, c_puct=1.25, dirichlet_alpha=0.3,
                                dirichlet_epsilon=0.0, seed=0, observation_prune=1e-3)
        tree.search(z, temperature=0.0)
        q = e.rewards + DISCOUNT * (e.observation_probs * e.next_values).sum(-1)
        for i in range(5):
            for a, edge in enumerate(tree.export_root(i, 1)["edges"]):
                assert np.allclose(e.observation_probs[i, a, edge["observations"]].double().numpy(), edge["probabilities"],
                                   atol=1e-6)
                assert float(e.observation_probs[i, a].sum()) == pytest.approx(1.0, abs=1e-5)
                if tree.statistics.visit_counts[i, a] == 0:     # the one simulation deepened one edge per root
                    assert edge["q"] == pytest.approx(float(q[i, a]), rel=1e-6)   # q is float32 (values ~2e4)
        assert torch.allclose(run.trainer.value_targets(z), q.max(-1).values, atol=1e-4)

    @pytest.mark.parametrize("estimator", ["max", "double"])
    def test_absorbing_value_anchors_targets_and_planner(self, estimator):
        # training/run.py, section 19; trainer.py, section 3f: the planners and the Bellman targets value every
        # successor through GAME_OVER at exactly 0; without the option the targets differ.
        from ipomdp.domain.wumpus import GAME_OVER
        from ipomdp.experiments import wumpus_setup
        from ipomdp.models import ValueEstimator
        from ipomdp.planning import AbsorbingValueModel
        from ipomdp.training import Representation, TrainingRun
        setup = wumpus_setup(CPU, DISCOUNT)
        options = dict(representation=Representation.DECODER, value_estimator=ValueEstimator(estimator))
        on, off = (TrainingRun(setup, self._config(absorbing_value=flag, **options), CPU) for flag in (True, False))
        assert isinstance(on.eval_agent.model, AbsorbingValueModel) and on.eval_agent.model is on.train_agent.model
        assert not isinstance(off.eval_agent.model, AbsorbingValueModel)
        torch.manual_seed(0)
        for p in on.value_head.parameters():                            # zero-initialised projections: move them
            p.data.add_(0.1 * torch.randn_like(p))
        on.trainer.target_value_head.load_state_dict(on.value_head.state_dict())
        for name, net in off.networks.items():                          # identical networks, only the option differs
            net.load_state_dict(on.networks[name].state_dict())
        off.trainer.target_value_head.load_state_dict(on.trainer.target_value_head.state_dict())
        z = torch.randn(6, 16)
        assert torch.equal(on.eval_agent.model.expand(z).next_values[:, :, GAME_OVER], torch.zeros(6, setup.domain.num_actions))
        targets = (lambda run: run.trainer.pair_value_targets(z)[0]) if estimator == "double" else (lambda run: run.trainer.value_targets(z))
        e = on.trainer.target_model.expand(z)
        backup = e.rewards + DISCOUNT * (e.observation_probs * e.next_values.index_fill(2, torch.tensor([GAME_OVER]), 0.0)).sum(-1)
        if estimator == "max":
            assert torch.allclose(targets(on), backup.max(-1).values)
        assert not torch.allclose(targets(on), targets(off))

    def test_observation_reward_and_q_equivalent_term_train_and_resume(self, tmp_path):
        # training/run.py, section 21: r(z, a, o') heads (online and acting), the Q-equivalent term in the losses,
        # the combinations that raise, and a bit-exact resume.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.models import ObservationRewardHead, ValueEstimator
        from ipomdp.training import Representation, TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        config = lambda **kw: self._config(representation=Representation.DECODER, value_estimator=ValueEstimator.DOUBLE,  # noqa: E731
                                           observation_reward=True, q_equivalent_weight=10.0, **kw)
        reference = TrainingRun(setup, config(), CPU)
        assert isinstance(reference.reward_head, ObservationRewardHead)
        assert isinstance(reference.acting_reward_head, ObservationRewardHead)
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        assert expected[2]["loss_q_equivalent"] >= 0.0
        first = TrainingRun(setup, config(), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])
        for bad in (dict(risk_margin=2.0), dict(q_equivalent_weight=1.0, observation_reward=False)):
            with pytest.raises(ValueError):
                TrainingRun(setup, self._config(representation=Representation.DECODER, **{"observation_reward": True, **bad}), CPU)

    def test_time_aware_value_trains_and_resumes(self, tmp_path):
        # training/run.py, section 9: the agent's state carries the steps left; resume stays bit-exact.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.models import HorizonValueHead
        from ipomdp.training import TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        reference = TrainingRun(setup, self._config(time_aware_value=True), CPU)
        assert isinstance(reference.value_head, HorizonValueHead)
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        assert reference.eval_agent.state.shape == (4, 16 + 1)
        assert bool((reference.eval_agent.state[:, -1] == 0).all())     # the window was played to its end
        first = TrainingRun(setup, self._config(time_aware_value=True), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, self._config(seed=99, time_aware_value=True), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])

    def test_nstep_greedy_value_trains_and_resumes(self, tmp_path):
        # training/run.py, section 10: greedy games feed the n-step target; resume stays bit-exact.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.training import TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        config = lambda **kw: self._config(value_nstep=3, store_eval_episodes=True, **kw)  # noqa: E731
        with pytest.raises(ValueError):
            TrainingRun(setup, self._config(value_nstep=3), CPU)
        reference = TrainingRun(setup, config(), CPU)
        expected = [reference.collect_and_train(), reference.evaluate(), reference.collect_and_train(),
                    reference.collect_and_train(), reference.evaluate()]
        assert {"value_nstep_rows", "value_nstep_minus_bellman"} <= expected[2].keys() & expected[3].keys()
        assert bool(reference.buffer._greedy.any()) and not bool(reference.buffer._greedy.all())
        first = TrainingRun(setup, config(), CPU)
        first.collect_and_train()
        first.evaluate()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train(), resumed.collect_and_train(), resumed.evaluate()]
        assert repr(continued) == repr(expected[2:])

    def test_supervision_targets_match_the_tracker(self):
        # domain/wumpus.py, section 6: start at cell 0 facing North; targets equal the marginals; live until the end.
        from ipomdp.agents import UniformRandomAgent
        from ipomdp.domain.wumpus import START_HEADING
        from ipomdp.training import play_episodes
        world = WumpusWorld(CPU, DISCOUNT)
        episodes, _ = play_episodes(WumpusSimulator(world, 64, 20, 5, CPU), UniformRandomAgent(world.num_actions, 64, 6, CPU))
        tracker = WumpusBeliefTracker(world)
        cell, heading, soft, live = tracker.supervision_targets(episodes.initial_observations, episodes.actions,
                                                                episodes.observations)
        marginals = tracker.filter_episodes(episodes.initial_observations, episodes.actions, episodes.observations)
        assert cell.shape == heading.shape == live.shape == (64, 21) and soft.shape == (64, 21, 49)
        assert bool((cell[:, 0] == 0).all()) and bool((heading[:, 0] == START_HEADING).all()) and bool(live[:, 0].all())
        for t, m in enumerate(marginals):
            assert torch.equal(cell[:, t], m.cell) and torch.equal(live[:, t], ~m.done)
            assert torch.allclose(soft[:, t, :48], torch.cat([m.pit, m.wumpus, m.gold], -1).float())
        assert torch.allclose(soft[:, 0, 48], soft[:, 0, 4] + soft[:, 0, 16 + 4])   # cell 4 is ahead; the wumpus lives
        assert bool((~live).any()) and bool(((soft >= 0) & (soft <= 1)).all())

    def test_ego_map_targets_equal_the_exact_own_state(self):
        # domain/wumpus.py, section 7: dead reckoning from actions and BUMP bits equals the exact tracker's own cell and
        # heading at every live step; visited is the union of the cells occupied so far; live as the tracker's.
        from ipomdp.agents import UniformRandomAgent
        from ipomdp.domain.wumpus import ego_map_targets
        from ipomdp.training import play_episodes
        world = WumpusWorld(CPU, DISCOUNT)
        episodes, _ = play_episodes(WumpusSimulator(world, 128, 40, 7, CPU), UniformRandomAgent(world.num_actions, 128, 8, CPU))
        cell, heading, visited, live = ego_map_targets(episodes.initial_observations, episodes.actions, episodes.observations)
        marginals = WumpusBeliefTracker(world).filter_episodes(episodes.initial_observations, episodes.actions,
                                                               episodes.observations)
        assert cell.shape == heading.shape == live.shape == (128, 41) and visited.shape == (128, 41, 16)
        seen = torch.zeros(128, 16, dtype=torch.bool)
        for t, m in enumerate(marginals):
            assert torch.equal(live[:, t], ~m.done)
            assert torch.equal(cell[:, t][live[:, t]], m.cell[live[:, t]])
            assert torch.equal(heading[:, t][live[:, t]], m.heading[live[:, t]])
            seen |= torch.nn.functional.one_hot(m.cell, 16).bool() & live[:, t:t + 1]
            assert torch.equal(visited[:, t][live[:, t]].bool(), seen[live[:, t]])
        assert bool((~live).any()) and int(visited[:, -1].sum(-1).max()) > 3     # deaths and multi-cell walks occur

    def test_ego_map_term_trains_and_reaches_the_filter(self):
        # training/run.py, section 27; trainer.py, section 2m: Tiger raises; the readout is a network and trains with the
        # filter; the reported loss is lambda times the readout's loss; the filter receives its gradient.
        from ipomdp.experiments import tiger_setup, wumpus_setup
        from ipomdp.training import EpisodeBatch, Representation, TrainingRun
        with pytest.raises(ValueError, match="section 27"):
            TrainingRun(tiger_setup(CPU), self._config(ego_map_weight=0.5), CPU)
        setup = wumpus_setup(CPU, DISCOUNT)
        assert "ego_map_readout" not in TrainingRun(setup, self._config(), CPU).networks
        run = TrainingRun(setup, self._config(ego_map_weight=0.5, representation=Representation.DECODER), CPU)
        assert "ego_map_readout" in run.networks
        assert {id(p) for p in run.ego_map.parameters()} <= {id(p) for p in run.trainer.parameters}
        metrics = run.collect_and_train()
        assert metrics["loss_ego_map"] > 0
        batch = run.buffer.sample(4)
        z = run.belief_filter.unroll(torch.nn.functional.one_hot(batch.actions, 5).float(),
                                     torch.nn.functional.one_hot(batch.observations, 33).float(),
                                     torch.nn.functional.one_hot(batch.initial_observations, 33).float())
        loss = run.ego_map(z, batch)
        run.belief_filter.zero_grad()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in run.belief_filter.parameters())
        with pytest.raises(ValueError, match="slot indices"):
            run.ego_map(z.detach(), EpisodeBatch(batch.actions, batch.observations, batch.rewards, batch.initial_observations))

    def test_privileged_term_trains_and_resumes(self, tmp_path):
        # training/run.py, section 12; trainer.py, section 2e.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.training import TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        config = lambda **kw: self._config(privileged_belief_loss=True, **kw)  # noqa: E731
        reference = TrainingRun(setup, config(), CPU)
        assert "privileged_readout" in reference.networks
        assert {id(p) for p in reference.privileged.parameters()} <= {id(p) for p in reference.trainer.parameters}
        expected = [reference.collect_and_train() for _ in range(3)] + [reference.evaluate()]
        assert expected[0]["loss_privileged_belief"] > 0
        first = TrainingRun(setup, config(), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        continued = [resumed.collect_and_train() for _ in range(2)] + [resumed.evaluate()]
        assert repr(continued) == repr(expected[1:])

    def test_privileged_cache_matches_fresh_targets_after_overwrites(self):
        # privileged.py, section 2c: 10 collections of 4 episodes wrap the 32-slot buffer, so slots cached
        # early are rewritten; every cached target must still equal the exact filter on the stored episode.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.training import TrainingRun
        from ipomdp.training.episode_buffer import EpisodeBatch
        setup = wumpus_setup(CPU, DISCOUNT)
        run = TrainingRun(setup, self._config(privileged_belief_loss=True, updates_per_collection=8), CPU)
        for _ in range(10):
            run.collect_and_train()
        assert int(run.privileged._cached.sum()) > 0
        b = run.buffer
        stored = EpisodeBatch(b._actions, b._observations, b._rewards, b._initial_observations, b._greedy,
                              torch.arange(b.capacity))
        cached, fresh = run.privileged.targets(stored), setup.privileged.targets(stored)
        for got, want in zip(cached.classes, fresh.classes):
            assert torch.equal(got, want)
        assert torch.equal(cached.soft, fresh.soft) and torch.equal(cached.live, fresh.live)
        with pytest.raises(ValueError):
            run.privileged.targets(EpisodeBatch(b._actions, b._observations, b._rewards, b._initial_observations))

    def test_multistep_observation_term_trains_and_resumes(self, tmp_path):
        from ipomdp.experiments import wumpus_setup
        from ipomdp.training import TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        reference = TrainingRun(setup, self._config(observation_horizon=3), CPU)
        expected = [reference.collect_and_train() for _ in range(2)]
        assert "loss_multistep_observation" in expected[0] and "multistep_observation" in reference.networks
        first = TrainingRun(setup, self._config(observation_horizon=3), CPU)
        first.collect_and_train()
        save_checkpoint(tmp_path / "latest.pt", first.state_dict())
        resumed = TrainingRun(setup, self._config(observation_horizon=3, seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        assert repr([resumed.collect_and_train()]) == repr(expected[1:])

    def test_the_retrain_recipe_trains_and_resumes_bit_for_bit(self, tmp_path):
        # The combination the Wumpus results are trained with (decoder representation, a 5-step observation term, the
        # double value, stored evaluation games, epsilon exploration, the whole-buffer retrain). Each option has its own
        # test; the combination had none. The checkpoint is written after a retrain and an evaluation, the kind of
        # point an interrupted sweep seed continues from: the continuation must equal the uninterrupted run in every
        # metric, every parameter and the buffer's greedy flags, across a second retrain.
        from ipomdp.experiments import wumpus_setup
        from ipomdp.models import ValueEstimator, ValuePair
        from ipomdp.training import Representation, TrainingRun, load_checkpoint, save_checkpoint
        setup = wumpus_setup(CPU, DISCOUNT)
        config = lambda **kw: self._config(representation=Representation.DECODER, observation_horizon=5,  # noqa: E731
                                           value_estimator=ValueEstimator.DOUBLE, store_eval_episodes=True, epsilon=0.25,
                                           epsilon_min=0.1, retrain_every=2, retrain_updates=3, **kw)
        play = lambda run: [run.collect_and_train(), run.collect_and_train(), run.evaluate()]  # noqa: E731
        reference = TrainingRun(setup, config(), CPU)
        start = play(reference)
        assert [metrics["retrained"] for metrics in start[:2]] == [0.0, 1.0]
        assert isinstance(reference.value_head, ValuePair) and "multistep_observation" in reference.networks
        assert {int(state["step"]) for state in reference.trainer.optimizer.state.values()} == {3}   # Adam restarted
        assert int(reference.buffer._greedy.sum()) == 4                                              # the stored evaluation
        save_checkpoint(tmp_path / "latest.pt", reference.state_dict())
        expected = play(reference)
        assert expected[1]["retrained"] == 1.0
        resumed = TrainingRun(setup, config(seed=99), CPU)
        resumed.load_state_dict(load_checkpoint(tmp_path / "latest.pt"))
        assert repr(play(resumed)) == repr(expected)
        parameters = lambda run: [p for net in run.networks.values() for p in net.state_dict().values()]  # noqa: E731
        assert all(torch.equal(a, b) for a, b in zip(parameters(resumed), parameters(reference), strict=True))
        assert torch.equal(resumed.buffer._greedy, reference.buffer._greedy) and resumed.buffer.size == 24

    def test_multistep_predictor_aligns_targets_and_reaches_the_filter(self):
        from ipomdp.models import BeliefFilter, MultiStepObservationPredictor
        torch.manual_seed(0)
        belief_filter, predictor = BeliefFilter(5, 33, 8, 16, 1), MultiStepObservationPredictor(8, 5, 33, 16, 1, 4)
        actions = torch.nn.functional.one_hot(torch.randint(0, 5, (2, 6)), 5).float()
        observations = torch.nn.functional.one_hot(torch.randint(0, 33, (2, 6)), 33).float()
        latents = belief_filter.unroll(actions, observations, observations[:, 0])
        horizons = predictor(latents[:, :-1], actions)
        assert [h.shape for h in horizons] == [torch.Size([2, 6 - j, 33]) for j in range(4)]
        sum(h.sum() for h in horizons).backward()
        # The GRU cell and the learned z_0 receive gradient (inner residual weights get none at
        # initialisation: the block's output projection is zero-initialised, models/layers.py).
        reached = [p for n, p in belief_filter.named_parameters() if n.startswith("cell.") or n == "initial_latent"]
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in reached)

    def test_agent_starts_from_the_o0_conditioned_latent(self):
        from ipomdp.experiments import wumpus_setup
        from ipomdp.training import TrainingRun
        run = TrainingRun(wumpus_setup(CPU, DISCOUNT), self._config(), CPU)
        model = run.eval_agent.model
        breezy, quiet = torch.tensor([Percept.BREEZE]), torch.tensor([0])
        assert not torch.equal(model.initial_states(1, breezy), model.initial_states(1, quiet))
        expected = run.acting_filter.step(run.acting_filter.initial(1), torch.zeros(1, 5),
                                          torch.nn.functional.one_hot(breezy, 33).float())
        assert torch.allclose(model.initial_states(1, breezy), expected)

    def test_pruned_search_keeps_likely_branches_renormalised(self):
        from ipomdp.experiments import wumpus_setup
        from ipomdp.planning import BeliefTreeSearch
        from ipomdp.training import TrainingRun
        run = TrainingRun(wumpus_setup(CPU, DISCOUNT), self._config(), CPU)
        model = run.eval_agent.model
        search = BeliefTreeSearch(model, 8, 1.25, 0.3, 0.0, seed=0, observation_prune=0.02)
        search.search(model.initial_states(2, torch.tensor([0, 3])), temperature=0.0)
        for root in (search.export_root(i, 1) for i in range(2)):
            for edge in root["edges"]:
                assert len(edge["children"]) == len(edge["observations"]) < 33
                assert sum(edge["probabilities"]) == pytest.approx(1.0)
        assert 0.0 < search.statistics.max_pruned_mass <= 33 * 0.02
        with pytest.raises(ValueError):
            BeliefTreeSearch(model, 8, 1.25, 0.3, 0.0, seed=0, observation_prune=1 / 33)

    def test_probe_dataset_and_figures(self):
        import matplotlib.pyplot as plt
        from ipomdp.agents import UniformRandomAgent
        from ipomdp.interpretability import (build_wumpus_dataset, evaluate_wumpus_probe, fit_linear_wumpus_probe,
                                             plot_belief_maps, plot_latent_pca)
        from ipomdp.models import BeliefFilter
        from ipomdp.training import play_episodes
        world = WumpusWorld(CPU)
        episodes, states = play_episodes(WumpusSimulator(world, 16, 10, 0, CPU), UniformRandomAgent(5, 16, 0, CPU))
        data = build_wumpus_dataset(world, BeliefFilter(5, 33, 8, 16, 1), episodes, chunk=5)
        running = ~WumpusState.from_tensor(states).done
        assert data.latents.shape == (int(running.sum()), 8) and data.hazards.shape[1] == 48
        assert torch.allclose(data.hazards[:, :16].sum(1), torch.full((len(data.cell),), 2.0, dtype=torch.float64))
        report = evaluate_wumpus_probe(fit_linear_wumpus_probe(data), data, data)
        assert set(report.hazard_error) == {"pit", "wumpus", "gold"} and 0.0 <= report.cell_accuracy <= 1.0
        # wumpus_latents.py section 3: scored on its own fit set, the per-cell median minimises mean absolute error, so
        # the median constant is never worse than the mean constant.
        for name in ("pit", "wumpus", "gold"):
            assert report.median_constant_error[name] <= report.constant_error[name] + 1e-12
        probe = fit_linear_wumpus_probe(data)
        plt.close(plot_belief_maps(data, probe, episode=int(data.episode[0]), num_steps=3))
        plt.close(plot_latent_pca(data))


    def test_mlp_probe_decodes_a_latent_that_holds_its_targets(self):
        """
        wumpus_latents.py, section 2: when the latent holds the hunter's cell, heading, arrow and the wumpus's life
        (one-hot, with noise dimensions beside them) and the hazard marginals are a function of the cell, the MLP probe
        reads all of them on held-out rows and beats both constant predictors on the hazards.
        """
        from ipomdp.interpretability import WumpusLatentDataset, evaluate_wumpus_probe, fit_mlp_wumpus_probe
        table = torch.rand(16, 48, dtype=torch.float64, generator=torch.Generator().manual_seed(1))

        def dataset(n: int, seed: int) -> WumpusLatentDataset:
            g = torch.Generator().manual_seed(seed)
            cell, heading = torch.randint(16, (n,), generator=g), torch.randint(4, (n,), generator=g)
            arrow, alive = torch.rand(n, generator=g) < 0.5, torch.rand(n, generator=g) < 0.5
            latents = torch.cat([torch.nn.functional.one_hot(cell, 16).float(),
                                 torch.nn.functional.one_hot(heading, 4).float(), arrow.float()[:, None],
                                 alive.float()[:, None], torch.randn(n, 4, generator=g)], dim=1)
            return WumpusLatentDataset(latents, table[cell], cell, heading, arrow, alive,
                                       torch.zeros(n, dtype=torch.float64), torch.arange(n), torch.zeros(n, dtype=torch.int64))

        fit, held = dataset(2000, 2), dataset(1000, 3)
        report = evaluate_wumpus_probe(fit_mlp_wumpus_probe(fit, steps=400, hidden=64), fit, held)
        assert report.rows == 1000
        assert min(report.cell_accuracy, report.heading_accuracy, report.arrow_accuracy, report.alive_accuracy) > 0.99
        for name in ("pit", "wumpus", "gold"):
            assert report.hazard_error[name] < 0.05 < report.median_constant_error[name] <= report.constant_error[name] + 1e-12

    def test_a_tiny_wumpus_run_is_analysed_end_to_end(self, tmp_path):
        """
        experiments/wumpus.py through a run directory: a tiny env=wumpus run is trained one collection, saved like
        main.py and analysed. The report holds every agent and probe, games.npz holds one row per game and agent, and
        the two agree; the reference agent that never gambles never dies.
        """
        import json
        from pathlib import Path as _Path
        import numpy as np
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from ipomdp.experiments import WumpusAnalysisSettings, analyze_wumpus_run, build_training_run
        from ipomdp.training import save_checkpoint
        overrides = ["env=wumpus", "env.max_steps=8", "training.env_batch_size=4", "training.warmup_episodes=4",
                     "training.batch_size=4", "training.updates_per_collection=2", "training.eval_episodes=4",
                     "model.latent_dim=8", "model.hidden_dim=16", "mcts.num_simulations=4"]
        with initialize_config_dir(config_dir=str(_Path(__file__).resolve().parents[1] / "conf"), version_base=None):
            cfg = compose(config_name="config", overrides=overrides)
        _, run = build_training_run(cfg, CPU)
        run.collect_and_train()
        (tmp_path / ".hydra").mkdir()
        OmegaConf.save(cfg, tmp_path / ".hydra" / "config.yaml")
        save_checkpoint(tmp_path / "checkpoints" / "best.pt", {
            "collection": 1, "eval_return": 0.0, "networks": {name: net.state_dict() for name, net in run.networks.items()}})
        settings = WumpusAnalysisSettings(episodes=8, mlp_probe_steps=10, seed=1)
        report = analyze_wumpus_run(tmp_path, settings, CPU)
        stored = json.loads((tmp_path / "analysis" / "report.json").read_text())
        agents = {"learned_planner", "random", "reference_risk0", "reference_risk0.4", "reference_risk1"}
        assert set(report["returns"]) == set(stored["returns"]) == agents
        assert set(report["probes"]) == {"linear_random", "mlp_random", "linear_agent", "mlp_agent"}
        assert stored["settings"]["episodes"] == 8 and stored["checkpoint"] == "best.pt" and stored["checkpoint_collection"] == 1
        with np.load(tmp_path / "analysis" / "games.npz") as games:
            for agent in agents:
                assert games[f"{agent}.return"].shape == (8,)
                assert float(games[f"{agent}.return"].mean()) == pytest.approx(report["returns"][agent]["discounted_return"])
                assert float(games[f"{agent}.died"].mean()) == pytest.approx(report["returns"][agent]["death_rate"])
            assert not games["reference_risk0.died"].any()
        assert (tmp_path / "analysis" / "belief_maps.png").exists() and (tmp_path / "analysis" / "latent_pca.png").exists()


class TestReferenceAgent:
    """The exact-belief reference agent (agents/wumpus_reference.py): safe by construction, and it uses the arrow."""

    @staticmethod
    def _play_layout(world, layout: int, agent, steps: int) -> list[tuple[int, int, float]]:
        state = world.initial_state(torch.tensor([layout]))
        agent.reset(world.initial_observation(state))
        out = []
        for _ in range(steps):
            action = agent.act()
            state, observation, reward = world.step_rules(state, action)
            agent.update(action, observation)
            out.append((int(action), int(observation), float(reward)))
        return out

    def test_never_dies_without_gambling(self, world):
        from ipomdp.agents import WumpusReferenceAgent
        from ipomdp.training import play_episodes
        episodes, _ = play_episodes(WumpusSimulator(world, 128, 30, 5, CPU), WumpusReferenceAgent(world, 128, 0.0))
        outcomes = game_outcomes(episodes.rewards)
        assert outcomes["death_rate"] == 0.0 and outcomes["win_rate"] > 0.3

    def test_walks_to_visible_gold(self, world):
        from ipomdp.agents import WumpusReferenceAgent
        layout = _layout(world, (10, 11), wumpus=15, gold=4)      # quiet start, gold straight ahead (North)
        steps = self._play_layout(world, layout, WumpusReferenceAgent(world, 1, 0.0), 2)
        assert [s[0] for s in steps] == [A.FORWARD, A.GRAB] and steps[1][2] == 999.0

    def test_shoots_a_possible_wumpus_ahead(self, world):
        from ipomdp.agents import WumpusReferenceAgent
        layout = _layout(world, (10, 11), wumpus=4, gold=14)      # stench, no breeze: the wumpus is at c = 1 or 4
        steps = self._play_layout(world, layout, WumpusReferenceAgent(world, 1, 0.0), 2)
        assert steps[0] == (A.SHOOT, Percept.STENCH | Percept.SCREAM, -10.0)
        assert steps[1][0] == A.FORWARD and steps[1][2] == -1.0     # (0,1) is safe now: the wumpus is dead


class TestConfigurableDiscount:
    """env.discount (domain/wumpus.py, section 1; experiments/runs.py, section 2)."""

    @staticmethod
    def _cfg(discount):
        from omegaconf import OmegaConf
        cfg = OmegaConf.load("conf/config.yaml")
        cfg.merge_with(OmegaConf.load("conf/env/wumpus.yaml"))
        cfg.model.num_blocks, cfg.model.latent_dim, cfg.model.hidden_dim = 1, 8, 16
        if discount is None:
            del cfg.env["discount"]
        else:
            cfg.env.discount = discount
        return cfg

    def test_default_is_the_domain_value(self):
        assert self._cfg(DISCOUNT).env.discount == DISCOUNT == 0.99
        assert WumpusWorld(CPU).discount == DISCOUNT

    def test_discount_reaches_domain_codec_and_trainer(self):
        from ipomdp.experiments import build_training_run
        setup, run = build_training_run(self._cfg(0.95), CPU)
        assert setup.domain.discount == run.trainer.discount == 0.95
        assert setup.domain.value_bound == pytest.approx(1001.0 / 0.05)
        assert run.codec.max_abs_value == pytest.approx(1001.0 / 0.05)

    def test_missing_or_invalid_discount_fails_loudly(self):
        from omegaconf.errors import ConfigAttributeError
        from ipomdp.experiments import build_training_run
        with pytest.raises(ConfigAttributeError):
            build_training_run(self._cfg(None), CPU)
        with pytest.raises(ValueError):
            WumpusWorld(CPU, 1.0)


class TestExactPlanner:
    """
    planning/wumpus_exact_model.py over rust/ipomdp-core/src/wumpus.rs: the Rust rules and filter against
    domain/wumpus.py, exact R and P per node, the window, rollout and full-information leaves, a sane search.
    """

    FIELDS = (("cell", torch.int64), ("heading", torch.int64), ("arrow", torch.bool), ("alive", torch.bool),
              ("done", torch.bool))

    @staticmethod
    def _planner(world, games, sims, max_steps, leaf="full_info", rollouts=0, seed=0):
        from ipomdp.planning.wumpus_exact_model import ExactWumpusPlanner
        return ExactWumpusPlanner(world, games, sims, max_steps, leaf, rollouts, 1.25, 1e-3, seed=seed)

    @classmethod
    def _hypotheses(cls, mask, hunter) -> WumpusState:
        """The (layout, shared hunter state) hypotheses of a node with layouts `mask` (bool numpy array)."""
        layouts = torch.from_numpy(mask).nonzero().squeeze(1)
        return WumpusState(layouts, *(torch.full_like(layouts, int(v)).to(dtype)
                                      for v, (_, dtype) in zip(hunter, cls.FIELDS)))

    @classmethod
    def _reference(cls, world, mask, hunter, action: int) -> tuple[float, torch.Tensor]:
        """Per-node brute force: E[r] and P(o) over the consistent layouts of one node."""
        state = cls._hypotheses(mask, hunter)
        _, obs, reward = world.step_rules(state, torch.full_like(state.layout, action))
        return float(reward.double().mean()), torch.bincount(obs, minlength=world.num_observations).double() / len(obs)

    @classmethod
    def _child(cls, world, mask, hunter, action: int, observation: int):
        """Brute-force child belief: the layouts of `mask` that emit `observation` after `action`, its hunter state."""
        state = cls._hypotheses(mask, hunter)
        nxt, obs, _ = world.step_rules(state, torch.full_like(state.layout, action))
        keep = obs == observation
        child = torch.zeros(world.num_layouts, dtype=torch.bool)
        child[state.layout[keep]] = True
        first = int(keep.nonzero()[0])
        return child.numpy(), [int(getattr(nxt, f)[first]) for f in ("cell", "heading", "arrow", "wumpus_alive", "done")]

    def test_rules_match_the_domain(self, world):
        from ipomdp import _core
        generator = torch.Generator().manual_seed(0)
        n = 200_000
        layouts = torch.randint(0, world.num_layouts, (n,), generator=generator)
        hunters = torch.stack([torch.randint(0, 16, (n,), generator=generator),
                               torch.randint(0, 4, (n,), generator=generator)]
                              + [torch.randint(0, 2, (n,), generator=generator) for _ in range(2)]
                              + [(torch.rand(n, generator=generator) < 0.05).long()], 1)
        actions = torch.randint(0, 5, (n,), generator=generator)
        state = WumpusState(layouts, hunters[:, 0], hunters[:, 1], hunters[:, 2].bool(), hunters[:, 3].bool(),
                            hunters[:, 4].bool())
        nxt, obs, reward = world.step_rules(state, actions)
        r_next, r_obs, r_reward = _core.wumpus_step(layouts.numpy(), hunters.contiguous().numpy(), actions.numpy())
        expected = torch.stack([nxt.cell, nxt.heading, nxt.arrow.long(), nxt.wumpus_alive.long(), nxt.done.long()], 1)
        assert torch.equal(torch.from_numpy(r_next), expected)
        assert torch.equal(torch.from_numpy(r_obs), obs)
        assert torch.equal(torch.from_numpy(r_reward), reward.double())

    def test_filter_matches_the_tracker(self, world):
        first, actions, observations, _ = _random_play(world, 16, 30, seed=2)
        tracker = WumpusBeliefTracker(world)
        consistent, own = tracker.start(first)
        planner = self._planner(world, 16, 4, max_steps=50, leaf="zero")
        planner.reset(first)
        for t in range(31):
            if t > 0:
                consistent, own = tracker.update(consistent, own, actions[:, t - 1], observations[:, t - 1])
                planner.update(actions[:, t - 1], observations[:, t - 1])
            for g in range(16):
                mask, hunter = planner.planner.game(g)
                assert torch.equal(torch.from_numpy(mask), consistent[g])
                assert hunter == [int(own.cell[g]), int(own.heading[g]), int(own.arrow[g]), int(own.wumpus_alive[g]),
                                  int(own.done[g])]
        assert planner.planner.steps_left == 20

    def test_exact_rewards_and_probabilities_match_a_per_node_reference(self, world):
        first, actions, observations, _ = _random_play(world, 6, 5, seed=3)
        planner = self._planner(world, 6, 4, max_steps=50, leaf="zero")
        planner.reset(first)
        for t in range(5):
            planner.update(actions[:, t], observations[:, t])
        for g in range(6):
            mask, hunter = planner.planner.game(g)
            root = planner.planner.expand(mask, hunter, 45, 0)
            # One level deeper: the most likely observation after FORWARD (a lazy child in the search).
            o = int(root["probabilities"][A.FORWARD].argmax())
            child_mask, child_hunter = self._child(world, mask, hunter, A.FORWARD, o)
            assert root["hunters"][A.FORWARD, o].tolist() == child_hunter
            child = planner.planner.expand(child_mask, child_hunter, 44, 0)
            for m, h, e in ((mask, hunter, root), (child_mask, child_hunter, child)):
                for a in range(world.num_actions):
                    reward, probs = self._reference(world, m, h, a)
                    assert float(e["rewards"][a]) == pytest.approx(reward, abs=1e-12)
                    assert torch.allclose(torch.from_numpy(e["probabilities"][a]), probs, atol=1e-12)

    def test_the_window_ends_the_search(self, world):
        first, _, _, _ = _random_play(world, 4, 1, seed=4)
        planner = self._planner(world, 4, 4, max_steps=1, leaf="rollout", rollouts=8)
        planner.reset(first)
        for g in range(4):
            mask, hunter = planner.planner.game(g)
            root = planner.planner.expand(mask, hunter, 1, 0)
            assert (root["values"] == 0.0).all()                        # children have 0 steps left
            leaf = planner.planner.expand(mask, hunter, 0, 0)          # a node with no step left pays nothing
            assert (leaf["rewards"] == 0.0).all() and (leaf["values"] == 0.0).all()
        with pytest.raises(ValueError, match="more than the window"):
            planner.planner.expand(mask, hunter, 2, 0)

    def test_one_step_rollouts_estimate_the_default_policy_reward(self, world):
        # With max_steps = 2, children have 1 step left, so a rollout is one default-policy action:
        # its exact value is the mean over consistent layouts of the mean reward over allowed actions.
        first, _, _, _ = _random_play(world, 2, 1, seed=5)
        planner = self._planner(world, 2, 4, max_steps=2, leaf="rollout", rollouts=4000, seed=1)
        planner.reset(first)
        for g in range(2):
            mask, hunter = planner.planner.game(g)
            root = planner.planner.expand(mask, hunter, 2, g)
            o = int(root["probabilities"][A.FORWARD].argmax())
            if root["hunters"][A.FORWARD, o, 4] == 1:
                continue
            child_mask, child_hunter = self._child(world, mask, hunter, A.FORWARD, o)
            nxt = self._hypotheses(child_mask, child_hunter)
            per_action = torch.stack([world.step_rules(nxt, torch.full_like(nxt.layout, a))[2].double()
                                      for a in range(world.num_actions)], 1)
            allowed = torch.ones_like(per_action, dtype=torch.bool)
            allowed[:, A.GRAB] = world.gold[nxt.layout] == nxt.cell
            allowed[:, A.SHOOT] = nxt.arrow
            exact = float(((per_action * allowed).sum(1) / allowed.sum(1)).mean())
            spread = float(per_action[allowed].std())
            assert float(root["values"][A.FORWARD, o]) == pytest.approx(exact, abs=5 * spread / 4000 ** 0.5 + 1e-9)

    def test_grabs_visible_gold(self, world):
        layout = _layout(world, (10, 11), wumpus=15, gold=4)          # gold straight ahead of the start (North)
        state = world.initial_state(torch.tensor([layout]))
        planner = self._planner(world, 1, 10, max_steps=4)
        planner.reset(world.initial_observation(state))
        state, observation, _ = world.step_rules(state, torch.tensor([int(A.FORWARD)]))
        planner.update(torch.tensor([int(A.FORWARD)]), observation)
        assert int(observation) & Percept.GLITTER
        assert int(planner.act()) == A.GRAB

    def test_full_information_values(self, world):
        from ipomdp.planning.wumpus_exact_model import full_information_values, hunter_index
        values = full_information_values(world, 3)
        layout = _layout(world, (10, 11), wumpus=15, gold=4)          # gold straight ahead of the start (North)
        start = world.initial_state(torch.tensor([layout]))
        on_gold, _, _ = world.step_rules(start, torch.tensor([int(A.FORWARD)]))
        assert float(values[0, layout, hunter_index(start)]) == 0.0
        assert float(values[1, layout, hunter_index(on_gold)]) == pytest.approx(999.0)
        assert float(values[2, layout, hunter_index(start)]) == pytest.approx(-1.0 + DISCOUNT * 999.0, rel=1e-6)
        assert bool((values[:, :, -1] == 0.0).all())                  # game over is worth 0

    def test_full_information_leaves_are_posterior_means(self, world):
        from ipomdp.planning.wumpus_exact_model import full_information_values, hunter_index
        first, actions, observations, _ = _random_play(world, 3, 2, seed=6)
        planner = self._planner(world, 3, 4, max_steps=5)
        planner.reset(first)
        for t in range(2):
            planner.update(actions[:, t], observations[:, t])
        table = full_information_values(world, 5)
        for g in range(3):
            mask, hunter = planner.planner.game(g)
            root = planner.planner.expand(mask, hunter, 3, 0)
            state = self._hypotheses(mask, hunter)
            for a in range(world.num_actions):
                nxt, obs, _ = world.step_rules(state, torch.full_like(state.layout, a))
                for o in obs.unique().tolist():
                    keep = obs == o
                    expected = 0.0 if bool(nxt.done[keep][0]) else float(
                        table[2, state.layout[keep], hunter_index(nxt)[keep]].double().mean())
                    assert float(root["values"][a, o]) == pytest.approx(expected, rel=1e-9, abs=1e-9)

    def test_search_is_deterministic_and_skips_finished_games(self, world):
        layout = _layout(world, (4, 11), wumpus=15, gold=6)          # a pit straight ahead of the start
        state = world.initial_state(torch.tensor([layout, layout]))
        first = world.initial_observation(state)
        runs = []
        for _ in range(2):
            planner = self._planner(world, 2, 20, max_steps=10, seed=3)
            planner.reset(first)
            nxt, observation, _ = world.step_rules(state, torch.tensor([int(A.FORWARD), int(A.TURN_LEFT)]))
            planner.update(torch.tensor([int(A.FORWARD), int(A.TURN_LEFT)]), observation)
            planner.act()
            runs.append(planner.statistics)
        assert bool(nxt.done[0]) and not bool(nxt.done[1])
        assert runs[0]["searched"].tolist() == [False, True]
        assert (runs[0]["q_values"][0] == 0.0).all() and runs[0]["visit_counts"][1].sum() == 20
        for key in ("policy", "visit_counts", "q_values"):
            assert (runs[0][key] == runs[1][key]).all()
