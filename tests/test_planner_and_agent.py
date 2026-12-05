# ABSOLUTE PATH: tests/test_planner_and_agent.py
"""
Phase-4 checks for the belief-tree search and the planning agent.

The search is validated on the EXACT model (ExactSearchModel over the canonical Tiger), with the
exact solver's value functions as leaf estimates, so every expected number is exact and no
learned component is involved. The learned model is then checked only for interface
consistency (its planning quality is measured by the slow acceptance tests).
"""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ipomdp.agents import PlanningAgent
from ipomdp.domain import (BatchedPOMDPEnv, TigerAction, belief_update, build_tiger_pomdp, observation_distribution,
                           solve_finite_horizon, solve_infinite_horizon, sup_norm_distance)
from ipomdp.models import BeliefFilter, HorizonValueHead, ObservationHead, ObservationRewardHead, RewardHead, TwoHotSymlog, ValueHead
from ipomdp.planning import (AbsorbingValueModel, BeliefTreeSearch, ExactSearchModel, Expansion, LearnedSearchModel, RiskMarginModel,
                             RiskSpec, SearchStatistics)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiger():
    return build_tiger_pomdp()


@pytest.fixture(scope="module")
def value_functions(tiger):
    return solve_finite_horizon(tiger, 11)


def _beliefs(*p_left: float) -> torch.Tensor:
    p = torch.tensor(p_left, dtype=torch.float64)
    return torch.stack([p, 1 - p], dim=-1)


def _exact_q(tiger, leaf, beliefs):
    """Q(b, a) = b . R[a] + gamma sum_o P(o | b, a) V_leaf(tau(b, a, o)), shape (N, A)."""
    rows = []
    for a in range(tiger.num_actions):
        action = torch.full((len(beliefs),), a)
        probs = observation_distribution(tiger, beliefs, action)
        q = beliefs @ tiger.reward[a]
        for o in range(tiger.num_observations):
            posterior = belief_update(tiger, beliefs, action, torch.full((len(beliefs),), o))
            q = q + tiger.discount * probs[:, o] * leaf.value(posterior)
        rows.append(q)
    return torch.stack(rows, dim=-1)


def _roots(planner):
    """Every root of the planner's last search as the nested dicts of BeliefTreeSearch.export_root, whole trees."""
    return [planner.export_root(i, 1_000_000) for i in range(planner.statistics.q_values.shape[0])]


def _recomputed_q(edge, discount):
    """Q of an edge recomputed from scratch over the final tree, in the tree's own (left-to-right) order of operations."""
    acc = 0.0
    for p, child in zip(edge["probabilities"], edge["children"]):
        acc += p * _recomputed_value(child, discount)
    return edge["reward"] + discount * acc


def _recomputed_value(node, discount):
    """V^ of a node recomputed from scratch: its leaf estimate, or max_a of the recomputed edge Q values."""
    if node["edges"] is None:
        return node["value"]
    return max(_recomputed_q(edge, discount) for edge in node["edges"])


def _expanded_nodes(node):
    """Every expanded node of the tree below (and including) `node`."""
    if node["edges"] is None:
        return []
    found = [node]
    for edge in node["edges"]:
        for child in edge["children"]:
            found += _expanded_nodes(child)
    return found


def _frontier_depth(node):
    """Shallowest depth of a frontier (unexpanded) node below `node` through positive-probability branches."""
    if node["edges"] is None:
        return 0
    return min(1 + _frontier_depth(child) for edge in node["edges"]
               for p, child in zip(edge["probabilities"], edge["children"]) if p > 0)


def _edge_depth(edge):
    """d_a of the convergence bound: 1 + the shallowest positive-probability frontier depth below the edge."""
    return min(1 + _frontier_depth(child) for p, child in zip(edge["probabilities"], edge["children"]) if p > 0)


class _Stepwise:
    """An ExactSearchModel seen through a pass-through wrapper: not an ExactSearchModel, so the planner drives it step
    by step from Python (planning/mcts.py, section 4) with the same Rust expansions."""

    def __init__(self, inner):
        self.inner = inner
        self.num_actions, self.num_observations, self.discount = inner.num_actions, inner.num_observations, inner.discount

    def initial_states(self, batch_size, initial_observations):
        return self.inner.initial_states(batch_size, initial_observations)

    def update(self, states, actions, observations):
        return self.inner.update(states, actions, observations)

    def expand(self, states):
        return self.inner.expand(states)


class TestExactSearchModel:

    def test_expansion_matches_exact_filter(self, tiger, value_functions):
        model = ExactSearchModel(tiger, value_functions[4], CPU)
        beliefs = _beliefs(0.5, 0.85, 0.03)
        expansion = model.expand(beliefs)
        for a in range(tiger.num_actions):
            action = torch.full((3,), a)
            assert torch.allclose(expansion.rewards[:, a], beliefs @ tiger.reward[a])
            assert torch.allclose(expansion.observation_probs[:, a], observation_distribution(tiger, beliefs, action))
            for o in range(tiger.num_observations):
                posterior = belief_update(tiger, beliefs, action, torch.full((3,), o))
                assert torch.allclose(expansion.next_states[:, a, o], posterior)
                assert torch.allclose(expansion.next_values[:, a, o], value_functions[4].value(posterior))

    def test_zero_probability_observations_yield_valid_beliefs(self, tiger):
        # Tiger's emissions are never deterministic, so build a model whose LISTEN observation is
        # exact: from a certain belief the "wrong" growl then has probability 0.
        certain = _beliefs(1.0)
        deterministic = type(tiger)(
            transition=tiger.transition, observation=torch.stack([torch.eye(2, dtype=torch.float64)] * 3),
            reward=tiger.reward, initial_belief=tiger.initial_belief, discount=tiger.discount,
            state_names=tiger.state_names, action_names=tiger.action_names,
            observation_names=tiger.observation_names)
        expansion = ExactSearchModel(deterministic, None, CPU).expand(certain)
        assert expansion.observation_probs[0, TigerAction.LISTEN, 1] == 0.0
        assert torch.allclose(expansion.next_states.sum(-1), torch.ones(1, 3, 2, dtype=torch.float64))
        assert torch.equal(expansion.next_values, torch.zeros(1, 3, 2, dtype=torch.float64))

    def test_children_are_the_filter_posteriors_bit_for_bit(self, tiger, value_functions):
        # search_model.py, section 11: the expansion uses the exact filter's arithmetic and AlphaVectorSet's evaluation.
        model = ExactSearchModel(tiger, value_functions[4], CPU)
        beliefs = _beliefs(0.5, 0.85, 0.03, 0.6)
        expansion = model.expand(beliefs)
        for a in range(tiger.num_actions):
            action = torch.full((4,), a)
            assert torch.equal(expansion.observation_probs[:, a], observation_distribution(tiger, beliefs, action))
            for o in range(tiger.num_observations):
                posterior = belief_update(tiger, beliefs, action, torch.full((4,), o))
                assert torch.equal(expansion.next_states[:, a, o], posterior)
                assert torch.equal(expansion.next_values[:, a, o], value_functions[4].value(posterior))

    def test_beliefs_that_are_not_float64_distributions_raise(self, tiger):
        model = ExactSearchModel(tiger, None, CPU)
        with pytest.raises(ValueError, match="float64"):
            model.expand(_beliefs(0.5).float())
        with pytest.raises(ValueError, match="sum to 1"):
            model.expand(torch.tensor([[0.5, 0.6]], dtype=torch.float64))


class TestBeliefTreeSearch:

    def test_root_q_equals_exact_one_step_lookahead_before_search(self, tiger, value_functions):
        # Expanding the root alone gives R + gamma * E[V_h(tau)] exactly, i.e. Q_{h+1}.
        leaf = value_functions[4]
        beliefs = _beliefs(0.5, 0.85, 0.97, 0.03)
        planner = BeliefTreeSearch(ExactSearchModel(tiger, leaf, CPU), num_simulations=1, c_puct=1.25,
                                   dirichlet_alpha=0.3, dirichlet_epsilon=0.0, seed=0)
        planner.search(beliefs, temperature=0.0)
        expected = _exact_q(tiger, leaf, beliefs).numpy()
        for i, root in enumerate(_roots(planner)):
            for a, edge in enumerate(root["edges"]):
                if all(child["edges"] is None for child in edge["children"]):
                    assert edge["q"] == pytest.approx(float(expected[i, a]), abs=1e-9)

    def test_expanded_child_takes_exact_expectimax_value(self, tiger, value_functions):
        # A child expanded with V_h leaves must hold max_a Q = V_{h+1} at its belief exactly
        # (expectimax backup); the earlier mean backup violated this.
        leaf, next_horizon = value_functions[4], value_functions[5]
        planner = BeliefTreeSearch(ExactSearchModel(tiger, leaf, CPU), num_simulations=1, c_puct=1.25,
                                   dirichlet_alpha=0.3, dirichlet_epsilon=0.0, seed=0)
        beliefs = _beliefs(0.5, 0.97)
        planner.search(beliefs, temperature=0.0)
        expanded = [(child, belief_update(tiger, beliefs[i:i + 1], torch.tensor([a]), torch.tensor([o])))
                    for i, root in enumerate(_roots(planner)) for a, edge in enumerate(root["edges"])
                    for o, child in zip(edge["observations"], edge["children"]) if child["edges"] is not None]
        assert len(expanded) == 2  # one simulation per root
        for child, belief in expanded:
            assert child["value"] == pytest.approx(float(next_horizon.value(belief)), abs=1e-9)

    @pytest.mark.parametrize("p_left, optimal", [
        (0.5, TigerAction.LISTEN), (0.85, TigerAction.LISTEN), (0.15, TigerAction.LISTEN),
        (0.97, TigerAction.OPEN_RIGHT), (0.03, TigerAction.OPEN_LEFT)])
    def test_greedy_action_is_optimal(self, tiger, value_functions, p_left, optimal):
        # With V_9 at the leaves, the search must choose the optimal first action of the
        # 10-step problem (checked against the solver's own greedy action).
        beliefs = _beliefs(p_left)
        assert int(value_functions[9].greedy_action(beliefs)) == optimal
        planner = BeliefTreeSearch(ExactSearchModel(tiger, value_functions[8], CPU), num_simulations=100,
                                   c_puct=1.25, dirichlet_alpha=0.3, dirichlet_epsilon=0.0, seed=0)
        policy = planner.search(beliefs, temperature=0.0)
        assert int(policy.argmax()) == optimal

    def test_visit_counts_and_depth(self, tiger, value_functions):
        planner = BeliefTreeSearch(ExactSearchModel(tiger, value_functions[4], CPU), num_simulations=40,
                                   c_puct=1.25, dirichlet_alpha=0.3, dirichlet_epsilon=0.0, seed=0)
        policy = planner.search(_beliefs(0.5, 0.9), temperature=1.0)
        assert torch.allclose(policy.sum(-1), torch.ones(2))
        assert (planner.statistics.visit_counts.sum(axis=1) == 40).all()
        assert planner.statistics.max_depth >= 2

    def test_search_is_reproducible(self, tiger, value_functions):
        def run(seed):
            planner = BeliefTreeSearch(ExactSearchModel(tiger, value_functions[4], CPU), num_simulations=30,
                                       c_puct=1.25, dirichlet_alpha=0.3, dirichlet_epsilon=0.25, seed=seed)
            planner.search(_beliefs(0.5, 0.7), temperature=1.0)
            return planner.statistics.visit_counts
        assert np.array_equal(run(3), run(3))

    @pytest.mark.parametrize("sims, noise, prune, temperature", [
        (1, 0.0, 0.0, 0.0), (50, 0.25, 0.0, 1.0), (300, 0.25, 0.2, 1.0), (64, 0.0, 0.2, 0.0)])
    def test_the_native_search_equals_the_python_driven_search(self, tiger, value_functions, sims, noise, prune,
                                                               temperature):
        # planning/mcts.py, section 4: an ExactSearchModel is searched inside Rust. Driven step by step from Python
        # through the same expansions (_Stepwise), the search must build the same trees, bit for bit, search after search.
        beliefs = _beliefs(0.5, 0.85, 0.97, 0.03, 0.6)
        for leaf in (None, value_functions[3]):
            native = BeliefTreeSearch(ExactSearchModel(tiger, leaf, CPU), sims, 1.25, 0.3, noise, seed=5,
                                      observation_prune=prune)
            stepwise = BeliefTreeSearch(_Stepwise(ExactSearchModel(tiger, leaf, CPU)), sims, 1.25, 0.3, noise, seed=5,
                                        observation_prune=prune)
            for _ in range(2):
                assert torch.equal(native.search(beliefs, temperature), stepwise.search(beliefs, temperature))
                a, b = native.statistics, stepwise.statistics
                assert np.array_equal(a.visit_counts, b.visit_counts) and np.array_equal(a.q_values, b.q_values)
                assert (a.mean_depth, a.max_depth, a.max_pruned_mass) == (b.mean_depth, b.max_depth, b.max_pruned_mass)
                assert _roots(native) == _roots(stepwise)
                native._tree.check_invariants()
            assert native.state_dict() == stepwise.state_dict() == {"seed": 5, "searches": 2}

    def test_rejects_zero_simulations(self, tiger):
        with pytest.raises(ValueError):
            BeliefTreeSearch(ExactSearchModel(tiger, None, CPU), 0, 1.25, 0.3, 0.0, 0)

    @pytest.mark.parametrize("prune", [0.0, 0.2])
    def test_cached_values_equal_the_expectimax_of_the_final_tree(self, tiger, value_functions, prune):
        # rust/ipomdp-core/src/tree.rs, sections 1 and 3: Q and V^ are cached and refreshed only along the simulated path,
        # and children are created lazily. After a deep search every expanded node's cached V^, and every root edge's
        # cached Q, must equal a from-scratch expectimax over the final tree, exactly (same left-to-right order).
        # prune = 0.2 drops Tiger's improbable growl at confident beliefs (P = 0.171 at b = 0.97) and renormalises.
        planner = BeliefTreeSearch(ExactSearchModel(tiger, value_functions[3], CPU), num_simulations=300, c_puct=1.25,
                                   dirichlet_alpha=0.3, dirichlet_epsilon=0.25, seed=0, observation_prune=prune)
        planner.search(_beliefs(0.5, 0.85, 0.97, 0.03), temperature=1.0)
        if prune > 0.0:                                  # |O| = 2: at most one branch per edge is dropped
            assert 0.0 < planner.statistics.max_pruned_mass < prune
        planner._tree.check_invariants()
        for root in _roots(planner):
            nodes = _expanded_nodes(root)
            assert len(nodes) > 10
            for node in nodes:
                assert node["value"] == _recomputed_value(node, tiger.discount)
            for edge in root["edges"]:
                assert edge["q"] == _recomputed_q(edge, tiger.discount)

    def test_the_tree_only_grows_with_the_simulation_budget(self, tiger, value_functions):
        # With a fixed seed the search after N simulations is the prefix of the search after N' > N (each root's keyed
        # stream is consumed in the same order), so root visit counts and every edge's frontier depth d_a are non-decreasing in N.
        # d_a is the depth of the convergence bound (test_root_error_is_bounded_by_the_frontier_depth, slow).
        beliefs = _beliefs(0.5, 0.85, 0.97)
        previous_counts, previous_depths = None, None
        for sims in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            planner = BeliefTreeSearch(ExactSearchModel(tiger, value_functions[3], CPU), num_simulations=sims,
                                       c_puct=1.25, dirichlet_alpha=0.3, dirichlet_epsilon=0.25, seed=0)
            planner.search(beliefs, temperature=1.0)
            counts = planner.statistics.visit_counts
            depths = np.array([[_edge_depth(edge) for edge in root["edges"]] for root in _roots(planner)])
            if previous_counts is not None:
                assert (counts >= previous_counts).all() and (depths >= previous_depths).all()
            previous_counts, previous_depths = counts, depths
        assert previous_depths.max() >= 3


def model_without_branches(belief_filter, codec, num_a, num_o, dim, hidden):
    """A LearnedSearchModel with the plain R(z, a) head (search_model.py, section 8: no branch rewards)."""
    return LearnedSearchModel(belief_filter, RewardHead(dim, num_a, hidden, 1, 255), ObservationHead(dim, num_a, num_o, hidden, 1),
                              ValueHead(dim, hidden, 1, 255), codec, num_a, num_o, discount=0.95)


class TestLearnedSearchModel:

    def test_expansion_is_consistent_with_filter_and_heads(self):
        torch.manual_seed(0)
        num_a, num_o, dim, hidden = 3, 2, 16, 32
        belief_filter = BeliefFilter(num_a, num_o, dim, hidden, 1)
        codec = TwoHotSymlog(255, 2000.0)
        model = LearnedSearchModel(belief_filter, RewardHead(dim, num_a, hidden, 1, 255),
                                   ObservationHead(dim, num_a, num_o, hidden, 1), ValueHead(dim, hidden, 1, 255),
                                   codec, num_a, num_o, discount=0.95)
        states = torch.randn(4, dim)
        expansion = model.expand(states)
        assert expansion.rewards.shape == (4, num_a)
        assert torch.allclose(expansion.observation_probs.sum(-1), torch.ones(4, num_a))
        for a in range(num_a):
            for o in range(num_o):
                expected = belief_filter.step(states, F.one_hot(torch.full((4,), a), num_a).float(),
                                              F.one_hot(torch.full((4,), o), num_o).float())
                assert torch.allclose(expansion.next_states[:, a, o], expected, atol=1e-6)
        stepped = model.update(states, torch.tensor([0, 1, 2, 0]), torch.tensor([1, 0, 1, 0]))
        assert stepped.shape == (4, dim)

    def test_observation_conditioned_reward_is_backed_up_in_expectation(self):
        # search_model.py, section 8: branch_rewards r(z, a, o') and rewards = sum_o P(o) r(z, a, o).
        torch.manual_seed(0)
        num_a, num_o, dim, hidden = 3, 2, 16, 32
        belief_filter = BeliefFilter(num_a, num_o, dim, hidden, 1)
        reward_head = ObservationRewardHead(dim, num_a, num_o, hidden, 1, 255)
        torch.nn.init.normal_(reward_head.net[-1].weight)            # leave the zero initialisation
        codec = TwoHotSymlog(255, 2000.0)
        model = LearnedSearchModel(belief_filter, reward_head, ObservationHead(dim, num_a, num_o, hidden, 1),
                                   ValueHead(dim, hidden, 1, 255), codec, num_a, num_o, discount=0.95)
        states = torch.randn(4, dim)
        expansion = model.expand(states)
        assert expansion.branch_rewards.shape == (4, num_a, num_o) and expansion.rewards.shape == (4, num_a)
        for a in range(num_a):
            for o in range(num_o):
                expected = codec.mean(reward_head(states, F.one_hot(torch.full((4,), a), num_a).float(),
                                                  F.one_hot(torch.full((4,), o), num_o).float()))
                assert torch.allclose(expansion.branch_rewards[:, a, o], expected, atol=1e-5)
        assert torch.allclose(expansion.rewards, (expansion.observation_probs * expansion.branch_rewards).sum(-1))
        assert (expansion.branch_rewards[..., 0] != expansion.branch_rewards[..., 1]).any()
        assert model_without_branches(belief_filter, codec, num_a, num_o, dim, hidden).expand(states).branch_rewards is None
        with pytest.raises(ValueError):
            LearnedSearchModel(belief_filter, reward_head, ObservationHead(dim, num_a, num_o, hidden, 1),
                               HorizonValueHead(dim, hidden, 1, 255, 3), codec, num_a, num_o, discount=0.95, horizon=3)

    def test_finite_horizon_counts_down_to_a_terminal_zero(self):
        # search_model.py, section 5: state [z, k]; k counts down; reward and value are exactly 0 past the window.
        torch.manual_seed(0)
        num_a, num_o, dim, hidden, horizon = 3, 2, 16, 32, 3
        belief_filter = BeliefFilter(num_a, num_o, dim, hidden, 1)
        reward_head, value_head = RewardHead(dim, num_a, hidden, 1, 255), HorizonValueHead(dim, hidden, 1, 255, horizon)
        for head in (reward_head, value_head):                       # leave the zero initialisation
            torch.nn.init.normal_(head.net[-1].weight)
        codec = TwoHotSymlog(255, 2000.0)
        model = LearnedSearchModel(belief_filter, reward_head, ObservationHead(dim, num_a, num_o, hidden, 1), value_head,
                                   codec, num_a, num_o, discount=0.95, horizon=horizon)
        states = model.initial_states(4, None)
        assert states.shape == (4, dim + 1) and torch.equal(states[:, -1], torch.full((4,), 3.0))
        actions, observations = torch.tensor([0, 1, 2, 0]), torch.tensor([1, 0, 1, 0])
        stepped = model.update(states, actions, observations)
        assert torch.equal(stepped[:, -1], torch.full((4,), 2.0))
        assert torch.allclose(stepped[:, :-1], belief_filter.step(states[:, :-1], F.one_hot(actions, num_a).float(),
                                                                  F.one_hot(observations, num_o).float()))
        expansion = model.expand(stepped)                            # k = 2: children at k = 1 are valued by the head
        child = expansion.next_states[:, 1, 0]
        assert torch.equal(child[:, -1], torch.ones(4))
        assert torch.allclose(expansion.next_values[:, 1, 0], codec.mean(value_head(child[:, :-1], child[:, -1])))
        assert (expansion.rewards != 0).any()
        last = stepped.clone()
        last[:, -1] = 1.0                                            # last step: children are terminal
        assert torch.equal(model.expand(last).next_values, torch.zeros(4, num_a, num_o))
        ended = stepped.clone()
        ended[:, -1] = 0.0                                           # past the window: no reward either
        assert torch.equal(model.expand(ended).rewards, torch.zeros(4, num_a))
        with pytest.raises(RuntimeError):
            model.update(ended, actions, observations)
        with pytest.raises(ValueError):
            LearnedSearchModel(belief_filter, reward_head, ObservationHead(dim, num_a, num_o, hidden, 1),
                               ValueHead(dim, hidden, 1, 255), codec, num_a, num_o, discount=0.95, horizon=horizon)


class TestUniformRandomAgent:

    def test_actions_are_uniform_and_seeded(self):
        from ipomdp.agents import UniformRandomAgent
        first = UniformRandomAgent(3, 30000, seed=1, device=CPU).act()
        again = UniformRandomAgent(3, 30000, seed=1, device=CPU).act()
        assert torch.equal(first, again)
        counts = torch.bincount(first, minlength=3).double() / 30000
        assert torch.allclose(counts, torch.full((3,), 1 / 3, dtype=torch.float64), atol=0.02)


class TestPlanningAgent:

    def test_tracks_exact_beliefs_with_canonical_timing(self, tiger, value_functions):
        model = ExactSearchModel(tiger, value_functions[4], CPU)
        planner = BeliefTreeSearch(model, 10, 1.25, 0.3, 0.0, seed=0)
        agent = PlanningAgent(model, planner, batch_size=3, temperature=0.0, seed=0, device=CPU)
        with pytest.raises(RuntimeError):
            agent.act()                     # no belief before the first reset()
        agent.reset(None)
        assert torch.equal(agent.state, model.initial_states(3, None))
        with pytest.raises(ValueError):
            model.initial_states(3, torch.zeros(3, dtype=torch.int64))   # a FinitePOMDP has no o_0
        action = agent.act()
        assert action.tolist() == [TigerAction.LISTEN] * 3
        observation = torch.tensor([0, 1, 0])
        agent.update(action, observation)
        assert torch.allclose(agent.state, belief_update(tiger, model.initial_states(3, None), action, observation))
        agent.reset(None)
        assert torch.equal(agent.state, model.initial_states(3, None))

    def test_epsilon_uniform_exploration(self, tiger, value_functions):
        """epsilon = 1 acts uniformly; epsilon = 0 draws no extra random numbers (bit-identical runs)."""
        model = ExactSearchModel(tiger, value_functions[4], CPU)
        batch = 6000
        greedy = PlanningAgent(model, BeliefTreeSearch(model, 4, 1.25, 0.3, 0.0, seed=0), batch, 0.0, seed=0, device=CPU)
        greedy.reset(None)
        assert greedy.act().eq(TigerAction.LISTEN).all()
        before = greedy._generator.get_state()
        reference = torch.Generator().manual_seed(0)
        torch.multinomial(torch.ones(batch, 3), 1, generator=reference)
        assert torch.equal(before, reference.get_state())   # only the visit-count draw consumed the stream
        explorer = PlanningAgent(model, BeliefTreeSearch(model, 4, 1.25, 0.3, 0.0, seed=0), batch, 0.0, seed=0,
                                 device=CPU, epsilon=1.0)
        explorer.reset(None)
        counts = torch.bincount(explorer.act(), minlength=3).double() / batch
        assert torch.allclose(counts, torch.full((3,), 1 / 3, dtype=torch.float64), atol=5 * math.sqrt(2 / 9 / batch))
        with pytest.raises(ValueError):
            PlanningAgent(model, BeliefTreeSearch(model, 4, 1.25, 0.3, 0.0, seed=0), 1, 0.0, seed=0, device=CPU,
                          epsilon=1.5)


# A 5-action, 3-observation stand-in for Wumpus: step action 0, turns 1 and 2, fatal observation 2.
_RISK = RiskSpec(step_action=0, turn_actions=(1, 2), fatal_observation=2, fatal_reward=-1000.0, step_cost=-1.0)


class _FixedModel:
    """A SearchModel stub whose every expansion is the given one."""

    num_actions, num_observations, discount = 5, 3, 0.9

    def __init__(self, expansion):
        self.expansion = expansion

    def initial_states(self, batch_size, initial_observations):
        return torch.zeros(batch_size, 1)

    def update(self, states, actions, observations):
        return states

    def expand(self, states):
        return self.expansion


class TestRiskMarginModel:
    """planning/search_model.py, section 6 (reproduces pessimism_play.py's PessimisticModel)."""

    @staticmethod
    def _expansion():
        probs = torch.softmax(torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(0)), dim=-1)
        probs[0, 0] = torch.tensor([0.6, 0.3, 0.1])
        probs[1, 0] = torch.tensor([0.0, 0.0, 1.0])                       # a certain death
        rewards = torch.tensor([[-1.0 - 1000.0 * 0.1, -1.0, -1.0, -1.0, -10.0], [-1001.0, -1.0, -1.0, 999.0, -10.0]])
        return Expansion(rewards, probs, torch.randn(2, 5, 3, 4), torch.randn(2, 5, 3))

    def test_inflates_only_the_step_actions_fatal_outcome(self):
        e = self._expansion()
        out = RiskMarginModel(_FixedModel(e), _RISK, 2.0).expand(torch.zeros(2, 1))
        p = e.observation_probs[0, 0, 2]
        assert out.observation_probs[0, 0, 2] == pytest.approx(float(2 * p))
        assert torch.allclose(out.observation_probs[0, 0, :2], e.observation_probs[0, 0, :2] * (1 - 2 * p) / (1 - p))
        assert torch.allclose(out.observation_probs.sum(-1), torch.ones(2, 5))
        assert torch.equal(out.observation_probs[1, 0], torch.tensor([0.0, 0.0, 1.0]))   # clamped at 1
        assert out.rewards[0, 0] == pytest.approx(-1.0 - 1000.0 * 0.2)
        assert out.rewards[1, 0] == pytest.approx(-1001.0)
        assert torch.equal(out.rewards[:, 1:], e.rewards[:, 1:])
        assert torch.equal(out.observation_probs[:, 1:], e.observation_probs[:, 1:])
        assert out.next_states is e.next_states and out.next_values is e.next_values

    @pytest.mark.parametrize("margin", [1.0, 0.5])
    def test_rejects_a_margin_that_is_not_above_one(self, margin):
        with pytest.raises(ValueError):
            RiskMarginModel(_FixedModel(self._expansion()), _RISK, margin)


class TestAbsorbingValueModel:
    """planning/search_model.py, section 7."""

    def test_zeroes_only_the_absorbing_successors_values(self):
        e = TestRiskMarginModel._expansion()
        out = AbsorbingValueModel(_FixedModel(e), 2).expand(torch.zeros(2, 1))
        assert torch.equal(out.next_values[:, :, 2], torch.zeros(2, 5))
        assert torch.equal(out.next_values[:, :, :2], e.next_values[:, :, :2])
        assert out.rewards is e.rewards and out.observation_probs is e.observation_probs and out.next_states is e.next_states
        assert not torch.equal(e.next_values[:, :, 2], torch.zeros(2, 5))     # the inner expansion is not modified

    @pytest.mark.parametrize("observation", [-1, 3])
    def test_rejects_an_observation_outside_the_model(self, observation):
        with pytest.raises(ValueError):
            AbsorbingValueModel(_FixedModel(TestRiskMarginModel._expansion()), observation)


class _FixedPlanner:
    """A planner stub: a fixed one-hot policy and fixed root Q values."""

    def __init__(self, actions, q):
        self.actions, self.statistics = actions, SearchStatistics(q_values=np.asarray(q, dtype=float))

    def search(self, states, temperature):
        return F.one_hot(self.actions, 5).float()

    def state_dict(self):
        return {}


class TestOwnTrials:
    """agents/planning_agent.py, section 4."""

    def test_turn_with_higher_q_then_the_step_action(self):
        q = [[0.0, 1.0, 2.0, 0.0, 0.0], [0.0, 3.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]
        planner = _FixedPlanner(torch.tensor([3, 4, 0]), q)
        agent = PlanningAgent(_FixedModel(None), planner, 3, temperature=0.0, seed=0, device=CPU,
                              trial=_RISK, trial_prob=1.0)
        agent.reset(None)
        assert agent.act().tolist() == [2, 1, 0]           # better turn (ties: the first); a step row is not trialled
        assert agent.act().tolist() == [0, 0, 0]           # the pending steps override the planner's GRAB / SHOOT
        assert agent.act().tolist() == [2, 1, 0]           # a new trial after the step
        assert agent.reset_trial_count() == 4 and agent.trials == 0
        agent.act()
        agent.reset(None)                                  # reset clears the pending steps
        assert agent.act().tolist() == [2, 1, 0]

    def test_epsilon_rows_are_not_trialled(self):
        planner = _FixedPlanner(torch.full((64,), 3), np.zeros((64, 5)))
        agent = PlanningAgent(_FixedModel(None), planner, 64, temperature=0.0, seed=0, device=CPU, epsilon=1.0,
                              trial=_RISK, trial_prob=1.0)
        agent.reset(None)
        agent.act()
        assert agent.trials == 0

    def test_off_draws_nothing(self):
        planner = _FixedPlanner(torch.tensor([3, 4]), np.zeros((2, 5)))
        off = PlanningAgent(_FixedModel(None), planner, 2, temperature=0.0, seed=0, device=CPU, trial=_RISK)
        plain = PlanningAgent(_FixedModel(None), planner, 2, temperature=0.0, seed=0, device=CPU)
        for agent in (off, plain):
            agent.reset(None)
            agent.act()
        assert torch.equal(off.state_dict()["generator"], plain.state_dict()["generator"])

    def test_trials_need_a_risk_spec(self):
        with pytest.raises(ValueError):
            PlanningAgent(_FixedModel(None), _FixedPlanner(torch.tensor([3]), np.zeros((1, 5))), 1, temperature=0.0,
                          seed=0, device=CPU, trial_prob=0.2)


def _discounted_returns(tiger, agent, steps, seed):
    env = BatchedPOMDPEnv(tiger, agent.batch_size, steps, seed, CPU)
    agent.reset(None)
    returns = torch.zeros(agent.batch_size, dtype=torch.float64)
    for t in range(steps):
        action = agent.act()
        out = env.step(action)
        agent.update(action, out.observation)
        returns += tiger.discount ** t * out.reward.double()
    return returns


@pytest.fixture(scope="module")
def certified(tiger):
    """The certified infinite-horizon solution of canonical Tiger (under a second with the Rust solver; slow tests only)."""
    return solve_infinite_horizon(tiger, tolerance=1e-3, prune_epsilon=1e-6)


@pytest.mark.slow
def test_root_error_is_bounded_by_the_frontier_depth(tiger, value_functions, certified):
    """
    Consistency of the search on an exact model, with inexact leaves. If every leaf estimate is within eps of V*
    (eps = ||leaf - V*||_inf), the expectimax tree satisfies, at every root edge,
        |Q_tree(b, a) - Q*(b, a)| <= gamma^{d_a} eps,
    where d_a = 1 + the shallowest positive-probability frontier depth below the edge (induction: a leaf is off by at
    most eps, a chance edge averages its children's errors and a decision node's max moves by at most the largest one).
    The tree only grows with the budget (test_the_tree_only_grows_with_the_simulation_budget), so the bound is
    non-increasing in the number of simulations. The solver's certified error delta enters as delta in eps and gamma
    delta in Q*. The decision argmax_a Q_tree is NOT monotone in the budget when the leaves are poor (the horizon
    effect; reports/2026-11-16_code_audit/planner_budget.py), which is why the bound, not the decision, is tested.
    """
    vstar, delta = certified.value_function, certified.error_bound
    corners = vstar.value(torch.eye(2, dtype=torch.float64))
    assert float(vstar.value(_beliefs(0.5))) > 0.0                    # V* > 0 on the simplex: ||V*|| is a corner value
    leaves = {"zero": (None, float(corners.max()) + delta)}
    for h in (1, 3, 8):
        leaves[f"V{h}"] = (value_functions[h - 1], sup_norm_distance(value_functions[h - 1], vstar) + delta)
    beliefs = _beliefs(0.5, 0.85, 0.95, 0.97, 0.99)
    exact_q = _exact_q(tiger, vstar, beliefs).numpy()
    for leaf, eps in leaves.values():
        for sims in (1, 4, 16, 64, 256, 1024):
            planner = BeliefTreeSearch(ExactSearchModel(tiger, leaf, CPU), sims, 1.25, 0.3, 0.0, seed=0)
            planner.search(beliefs, temperature=0.0)
            depths = np.array([[_edge_depth(edge) for edge in root["edges"]] for root in _roots(planner)])
            bound = tiger.discount ** depths * eps + tiger.discount * delta
            assert (np.abs(planner.statistics.q_values - exact_q) <= bound + 1e-9).all()


@pytest.mark.slow
def test_exact_model_planner_matches_optimal_policy_return(tiger, certified):
    """
    End-to-end on the exact model. (1) With V* leaves, root Q equals Q* at any search depth.
    (2) The planning agent (exact beliefs, V* leaves, 50 simulations, greedy) earns the same
    discounted return as the exact optimal policy on identical simulator seeds, and that return
    matches V*(b0) = 19.37 (100 steps; 0.95^100 = 0.006).
    """
    solution = certified
    batch, steps = 256, 100

    class OptimalAgent:
        batch_size = batch

        def reset(self, initial_observation):
            self.state = tiger.initial_belief.expand(batch, -1).clone()

        def act(self):
            return solution.value_function.greedy_action(self.state)

        def update(self, action, observation):
            self.state = belief_update(tiger, self.state, action, observation)

    # V* is a fixed point of the expectimax backup, so with V* leaves the root Q must equal the
    # exact Q*(b, a) no matter how deep the search goes (up to the solver's certified error).
    model = ExactSearchModel(tiger, solution.value_function, CPU)
    beliefs = _beliefs(0.5, 0.85, 0.97)
    exact_q = _exact_q(tiger, solution.value_function, beliefs).numpy()
    for sims in (1, 200):
        planner = BeliefTreeSearch(model, sims, 1.25, 0.3, 0.0, seed=0)
        planner.search(beliefs, temperature=0.0)
        assert np.allclose(planner.statistics.q_values, exact_q, atol=2 * solution.error_bound + 1e-6)

    planner_agent = PlanningAgent(model, BeliefTreeSearch(model, 50, 1.25, 0.3, 0.0, seed=0), batch,
                                  temperature=0.0, seed=0, device=CPU)
    optimal = _discounted_returns(tiger, OptimalAgent(), steps, seed=11)
    planned = _discounted_returns(tiger, planner_agent, steps, seed=11)
    stderr = float(optimal.std()) / math.sqrt(batch)
    assert float(optimal.mean()) == pytest.approx(19.37, abs=5 * stderr + 0.1)
    assert abs(float(planned.mean()) - float(optimal.mean())) < 3 * stderr
