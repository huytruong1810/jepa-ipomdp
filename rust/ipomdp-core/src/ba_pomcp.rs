// ABSOLUTE PATH: rust/ipomdp-core/src/ba_pomcp.rs
// ==============================================================================
// BAYES-ADAPTIVE POMCP (KATT, OLIEHOEK & AMATO 2017), RUST CORE
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Role: the model-learning planning baseline of the C-r comparison. src/ipomdp/baselines/ba_pomcp.py is a thin
//    wrapper over this file and keeps the design notes of the method in its header (sections 1-6 there: the
//    BA-POMDP with factored Dirichlet counts, particles over (s, chi) updated by rejection sampling, the
//    expected-model search step, UCB1 with c = H (max R - min R), one node per simulation, the UNIFORM and
//    EXPECTED_MDP rollouts, the planning horizon capped by the steps left, the greedy root action). The algorithm
//    is the numpy implementation's of tag python-final, statement for statement; what differs is listed here.
// 2. Random numbers: one keyed xoshiro256++ stream per agent (rng.rs), Rng::from_key(&[seed]), replaced by `reseed`.
//    python-final drew from a numpy Generator, so the two implementations play different trajectories from the same
//    seed. They are compared in distribution (reports/2026-12-02_rust_migration/compare_ba_pomcp.py): root values and
//    actions over independent searches, belief updates, and whole episodes, within 5 standard errors.
// 3. Counts: float64, dense, one A x S x S transition block and one A x S x Z observation block per particle, as the
//    numpy arrays. A simulation does NOT copy its particle's counts (2,496 numbers on the level-1 Interactive Tiger
//    fold, the cost of the whole step otherwise). It records the entries it increments (two per step, at most 2 H)
//    and reads a count row as the particle's row with those increments added in the order they were made, which are
//    exactly the floating-point sums of python-final's in-place increments on its copy.
// 4. Draws by inversion (`draw`, python-final's `_draw`): the total and the running sum are accumulated in the same
//    order, so the running sum reaches the total exactly at the last positive entry; when u * total rounds up to the
//    total itself, the last positive index is returned. A structural zero is never drawn. A row with a zero sum
//    cannot occur (the prior is validated with a positive sum in every row and counts only grow); `draw` still
//    returns an error for one.
// 5. Belief update: one rejection attempt at a time (python-final drew attempts in batches of 4 K and kept the first
//    matches in order, which is the same law). The attempt cap is rejection_cap x K attempts; python-final checked it
//    before each batch, i.e. at multiples of 4 K. The cap is a fail-loud guard (an observation that the particles'
//    counts make near impossible), never a reinvigoration, and no campaign reached it.
// 6. The EXPECTED_MDP rollout policy: the particle mean of the expected dynamics, then value iteration until the
//    sup-norm change is below MDP_TOLERANCE; the first maximising action per state. The sums run in index order
//    (numpy's BLAS and pairwise sums round differently, so a policy can differ from python-final's only at an exact
//    tie). It needs gamma < 1 to converge; a gamma of 1 is refused, and a non-converging iteration (impossible for
//    gamma < 1) raises after MDP_MAX_ITERATIONS instead of looping for ever.
// 7. Batches: B independent agents (one per row of a batched simulator) act and update on parallel threads (rayon).
//    Each agent owns its stream, so the results do not depend on the thread count.
// ==============================================================================

use crate::rng::Rng;
use rayon::prelude::*;

/// Value iteration of the EXPECTED_MDP rollout policy stops when the sup-norm change is below this (section 6).
pub const MDP_TOLERANCE: f64 = 1e-10;
/// A guard only: value iteration with gamma < 1 converges in far fewer iterations (section 6).
pub const MDP_MAX_ITERATIONS: usize = 1_000_000;
const NO_CHILD: u32 = u32::MAX;

/// The rollout policy below the search tree (python module, section 4b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rollout {
    Uniform,
    ExpectedMdp,
}

impl Rollout {
    pub fn parse(name: &str) -> Result<Rollout, String> {
        match name {
            "uniform" => Ok(Rollout::Uniform),
            "expected_mdp" => Ok(Rollout::ExpectedMdp),
            _ => Err(format!("unknown rollout {name:?} (uniform or expected_mdp)")),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Rollout::Uniform => "uniform",
            Rollout::ExpectedMdp => "expected_mdp",
        }
    }
}

/// Dirichlet counts of the dynamics (python module, section 2): chi_T[a, s, s'] and chi_O[a, s', z].
#[derive(Clone, Debug, PartialEq)]
pub struct DirichletPrior {
    pub num_actions: usize,
    pub num_states: usize,
    pub num_observations: usize,
    /// A x S x S, row-major.
    pub transition: Vec<f64>,
    /// A x S x Z, row-major.
    pub observation: Vec<f64>,
}

fn check_rows(name: &str, counts: &[f64], width: usize) -> Result<(), String> {
    if counts.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err(format!("{name} counts must be finite and non-negative"));
    }
    if counts.chunks(width).any(|row| !(row.iter().sum::<f64>() > 0.0)) {
        return Err(format!("every row of the {name} counts needs a positive sum"));
    }
    Ok(())
}

impl DirichletPrior {
    pub fn new(num_actions: usize, num_states: usize, num_observations: usize, transition: Vec<f64>,
               observation: Vec<f64>) -> Result<Self, String> {
        if num_actions == 0 || num_states == 0 || num_observations == 0 {
            return Err(format!("need A, S, Z >= 1, got {num_actions}, {num_states}, {num_observations}"));
        }
        if transition.len() != num_actions * num_states * num_states
            || observation.len() != num_actions * num_states * num_observations {
            return Err(format!("counts of {} and {} entries do not match A {num_actions}, S {num_states}, \
                                Z {num_observations}", transition.len(), observation.len()));
        }
        check_rows("transition", &transition, num_states)?;
        check_rows("observation", &observation, num_observations)?;
        Ok(DirichletPrior { num_actions, num_states, num_observations, transition, observation })
    }
}

/// Index i of a count row with probability row[i] / sum(row), by inversion at u in [0, 1) (section 4).
#[inline]
pub fn draw(row: &[f64], u: f64) -> Result<usize, String> {
    let mut total = 0.0;
    let mut last_positive = usize::MAX;
    for (i, &v) in row.iter().enumerate() {
        total += v;
        if v > 0.0 {
            last_positive = i;
        }
    }
    if last_positive == usize::MAX {
        return Err("a count row with a zero sum was sampled (every row has a positive sum by construction)".into());
    }
    let target = u * total;
    let mut acc = 0.0;
    for (i, &v) in row.iter().enumerate() {
        acc += v;
        if target < acc {
            return Ok(i);
        }
    }
    Ok(last_positive) // u * total rounded up to the total itself: the top of the last positive interval
}

/// A history node of the search tree: visit counts, action values, children indexed by a * Z + z.
struct Node {
    visits: u64,
    action_visits: Vec<u64>,
    values: Vec<f64>,
    children: Vec<u32>,
}

impl Node {
    fn new(num_actions: usize, num_observations: usize) -> Node {
        Node { visits: 0, action_visits: vec![0; num_actions], values: vec![0.0; num_actions],
               children: vec![NO_CHILD; num_actions * num_observations] }
    }
}

/// The counts one simulation reads: its particle's blocks plus the increments it made, in order (section 3).
struct SimCounts<'a> {
    transition: &'a [f64],
    observation: &'a [f64],
    transition_increments: Vec<usize>,
    observation_increments: Vec<usize>,
    row: Vec<f64>,
}

impl<'a> SimCounts<'a> {
    #[inline]
    fn row(base: &[f64], increments: &[usize], start: usize, width: usize, row: &mut Vec<f64>) {
        row.clear();
        row.extend_from_slice(&base[start..start + width]);
        for &index in increments {
            if index >= start && index < start + width {
                row[index - start] += 1.0;
            }
        }
    }
}

/// Everything a search reads besides the random stream and the particle's counts.
struct SearchSpec<'a> {
    num_actions: usize,
    num_states: usize,
    num_observations: usize,
    reward: &'a [f64],
    discount: f64,
    exploration: f64,
    policy: Option<&'a [usize]>,
}

impl SearchSpec<'_> {
    /// One BA-POMDP step on the simulation's counts, which it increments (python module, section 2).
    #[inline]
    fn step(&self, rng: &mut Rng, counts: &mut SimCounts, state: usize, action: usize)
            -> Result<(usize, usize), String> {
        let (s, z) = (self.num_states, self.num_observations);
        let t_start = (action * s + state) * s;
        SimCounts::row(counts.transition, &counts.transition_increments, t_start, s, &mut counts.row);
        let successor = draw(&counts.row, rng.uniform())?;
        let o_start = (action * s + successor) * z;
        SimCounts::row(counts.observation, &counts.observation_increments, o_start, z, &mut counts.row);
        let emitted = draw(&counts.row, rng.uniform())?;
        counts.transition_increments.push(t_start + successor);
        counts.observation_increments.push(o_start + emitted);
        Ok((successor, emitted))
    }

    /// UCB1, untried actions first in index order (python module, section 4).
    fn select(&self, node: &Node) -> usize {
        if let Some(a) = node.action_visits.iter().position(|&n| n == 0) {
            return a;
        }
        let log_visits = ((node.visits + 1) as f64).ln();
        let mut best = (0usize, f64::NEG_INFINITY);
        for a in 0..self.num_actions {
            let score = node.values[a] + self.exploration * (log_visits / node.action_visits[a] as f64).sqrt();
            if score > best.1 {
                best = (a, score);
            }
        }
        best.0
    }

    fn rollout(&self, rng: &mut Rng, counts: &mut SimCounts, mut state: usize, depth: usize, depth_limit: usize)
               -> Result<f64, String> {
        let (mut total, mut weight) = (0.0, 1.0);
        for _ in depth..depth_limit {
            let action = match self.policy {
                None => rng.below(self.num_actions as u64) as usize,
                Some(policy) => policy[state],
            };
            total += weight * self.reward[action * self.num_states + state];
            state = self.step(rng, counts, state, action)?.0;
            weight *= self.discount;
        }
        Ok(total)
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate(&self, rng: &mut Rng, counts: &mut SimCounts, nodes: &mut Vec<Node>, node: usize, state: usize,
                depth: usize, depth_limit: usize) -> Result<f64, String> {
        if depth >= depth_limit {
            return Ok(0.0);
        }
        let action = self.select(&nodes[node]);
        let reward = self.reward[action * self.num_states + state];
        let (successor, emitted) = self.step(rng, counts, state, action)?;
        let slot = action * self.num_observations + emitted;
        let child = nodes[node].children[slot];
        let future = if child == NO_CHILD {
            nodes[node].children[slot] = nodes.len() as u32;
            nodes.push(Node::new(self.num_actions, self.num_observations));
            self.rollout(rng, counts, successor, depth + 1, depth_limit)?
        } else {
            self.simulate(rng, counts, nodes, child as usize, successor, depth + 1, depth_limit)?
        };
        let total = reward + self.discount * future;
        let n = &mut nodes[node];
        n.visits += 1;
        n.action_visits[action] += 1;
        n.values[action] += (total - n.values[action]) / n.action_visits[action] as f64;
        Ok(total)
    }
}

/// One BA-POMCP learner (python module, BAPOMCPAgent).
#[derive(Clone, Debug)]
pub struct BaPomcpAgent {
    pub num_actions: usize,
    pub num_states: usize,
    pub num_observations: usize,
    /// R[a, s], A x S (known; python module, section 2).
    pub reward: Vec<f64>,
    pub initial_belief: Vec<f64>,
    pub discount: f64,
    pub num_particles: usize,
    pub num_simulations: usize,
    pub horizon: usize,
    pub rollout: Rollout,
    pub rejection_cap: usize,
    pub exploration: f64,
    rng: Rng,
    /// The particles' hidden states, K.
    pub states: Vec<usize>,
    /// K x A x S x S.
    pub transition: Vec<f64>,
    /// K x A x S x Z.
    pub observation: Vec<f64>,
    /// Q(root, a) of the last search; empty before the first.
    pub root_values: Vec<f64>,
}

/// Everything an agent holds, for checkpoints (the python wrapper pickles it).
#[derive(Clone, Debug)]
pub struct BaPomcpState {
    pub prior_shape: (usize, usize, usize),
    pub reward: Vec<f64>,
    pub initial_belief: Vec<f64>,
    pub discount: f64,
    pub num_particles: usize,
    pub num_simulations: usize,
    pub horizon: usize,
    pub rollout: Rollout,
    pub rejection_cap: usize,
    pub rng: [u64; 4],
    pub states: Vec<usize>,
    pub transition: Vec<f64>,
    pub observation: Vec<f64>,
    pub root_values: Vec<f64>,
}

fn check_belief(belief: &[f64], num_states: usize) -> Result<(), String> {
    if belief.len() != num_states || belief.iter().any(|p| !p.is_finite() || *p < 0.0) {
        return Err(format!("a belief needs {num_states} finite non-negative entries, got {belief:?}"));
    }
    if (belief.iter().sum::<f64>() - 1.0).abs() > 1e-9 {
        return Err(format!("a belief must sum to 1, got {}", belief.iter().sum::<f64>()));
    }
    Ok(())
}

impl BaPomcpAgent {
    #[allow(clippy::too_many_arguments)]
    pub fn new(reward: Vec<f64>, initial_belief: Vec<f64>, discount: f64, prior: &DirichletPrior, num_particles: usize,
               num_simulations: usize, horizon: usize, rollout: Rollout, seed: u64, rejection_cap: usize)
               -> Result<Self, String> {
        let (a, s, z) = (prior.num_actions, prior.num_states, prior.num_observations);
        if reward.len() != a * s || reward.iter().any(|r| !r.is_finite()) {
            return Err(format!("the reward needs A x S = {} finite entries, got {}", a * s, reward.len()));
        }
        check_belief(&initial_belief, s)?;
        if !(discount > 0.0 && discount <= 1.0) {
            return Err(format!("the discount must lie in (0, 1], got {discount}"));
        }
        if rollout == Rollout::ExpectedMdp && discount >= 1.0 {
            return Err("the EXPECTED_MDP rollout's value iteration needs a discount below 1 (section 6)".into());
        }
        if num_particles == 0 || num_simulations == 0 || horizon == 0 || rejection_cap == 0 {
            return Err("particles, simulations, horizon and rejection cap must be >= 1".into());
        }
        let max = reward.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min = reward.iter().cloned().fold(f64::INFINITY, f64::min);
        let mut transition = Vec::with_capacity(num_particles * prior.transition.len());
        let mut observation = Vec::with_capacity(num_particles * prior.observation.len());
        for _ in 0..num_particles {
            transition.extend_from_slice(&prior.transition);
            observation.extend_from_slice(&prior.observation);
        }
        let mut agent = BaPomcpAgent {
            num_actions: a, num_states: s, num_observations: z, reward, initial_belief, discount, num_particles,
            num_simulations, horizon, rollout, rejection_cap, exploration: horizon as f64 * (max - min),
            rng: Rng::from_key(&[seed]), states: Vec::new(), transition, observation, root_values: Vec::new(),
        };
        let b0 = agent.initial_belief.clone();
        agent.redraw_states(&b0)?;
        Ok(agent)
    }

    /// A fresh stream (the evaluation copies of one learned agent each get their own; python module, section 6).
    pub fn reseed(&mut self, seed: u64) {
        self.rng = Rng::from_key(&[seed]);
    }

    /// Redraws every particle's hidden state from `belief`, keeping its counts (b0 at an episode start).
    pub fn redraw_states(&mut self, belief: &[f64]) -> Result<(), String> {
        check_belief(belief, self.num_states)?;
        let mut states = Vec::with_capacity(self.num_particles);
        for _ in 0..self.num_particles {
            states.push(draw(belief, self.rng.uniform())?);
        }
        self.states = states;
        Ok(())
    }

    /// A new game: counts carry over, hidden states restart from b0 (python module, section 3).
    pub fn begin_episode(&mut self) -> Result<(), String> {
        let b0 = self.initial_belief.clone();
        self.redraw_states(&b0)
    }

    fn block_sizes(&self) -> (usize, usize) {
        (self.num_actions * self.num_states * self.num_states,
         self.num_actions * self.num_states * self.num_observations)
    }

    /// Rejection-sampling update after the real step (action, observation) (python module, section 3; here 5).
    pub fn update(&mut self, action: usize, observation: usize) -> Result<(), String> {
        let (s, z) = (self.num_states, self.num_observations);
        if action >= self.num_actions || observation >= z {
            return Err(format!("action {action} or observation {observation} out of range"));
        }
        let (tb, ob) = self.block_sizes();
        let k = self.num_particles;
        let mut states = Vec::with_capacity(k);
        let mut transition = Vec::with_capacity(k * tb);
        let mut observation_counts = Vec::with_capacity(k * ob);
        let limit = self.rejection_cap * k;
        let mut attempts = 0usize;
        while states.len() < k {
            if attempts >= limit {
                return Err(format!("rejection sampling kept {} of {k} particles in {attempts} attempts: the \
                                    particles' counts make observation {observation} near impossible", states.len()));
            }
            attempts += 1;
            let parent = self.rng.below(k as u64) as usize;
            let source = self.states[parent];
            let t = &self.transition[parent * tb..(parent + 1) * tb];
            let o = &self.observation[parent * ob..(parent + 1) * ob];
            let t_index = (action * s + source) * s;
            let successor = draw(&t[t_index..t_index + s], self.rng.uniform())?;
            let o_index = (action * s + successor) * z;
            let emitted = draw(&o[o_index..o_index + z], self.rng.uniform())?;
            if emitted != observation {
                continue;
            }
            let base = transition.len();
            transition.extend_from_slice(t);
            transition[base + t_index + successor] += 1.0;
            let base = observation_counts.len();
            observation_counts.extend_from_slice(o);
            observation_counts[base + o_index + observation] += 1.0;
            states.push(successor);
        }
        self.states = states;
        self.transition = transition;
        self.observation = observation_counts;
        Ok(())
    }

    /// The particle average of the expected dynamics (paper, Eq. 1): T (A x S x S) and O (A x S x Z).
    pub fn expected_dynamics(&self) -> (Vec<f64>, Vec<f64>) {
        (self.mean_ratio(&self.transition, self.num_states), self.mean_ratio(&self.observation, self.num_observations))
    }

    fn mean_ratio(&self, counts: &[f64], width: usize) -> Vec<f64> {
        let block = counts.len() / self.num_particles;
        let mut mean = vec![0.0; block];
        for particle in counts.chunks_exact(block) {
            for (row, out) in particle.chunks_exact(width).zip(mean.chunks_exact_mut(width)) {
                let total: f64 = row.iter().sum();
                for (m, &c) in out.iter_mut().zip(row) {
                    *m += c / total;
                }
            }
        }
        let k = self.num_particles as f64;
        mean.iter_mut().for_each(|m| *m /= k);
        mean
    }

    /// The optimal policy of the posterior-mean MDP with the known reward (section 6), first maximiser per state.
    pub fn expected_mdp_policy(&self) -> Result<Vec<usize>, String> {
        let (a, s) = (self.num_actions, self.num_states);
        let (transition, _) = self.expected_dynamics();
        let mut value = vec![0.0; s];
        let mut q = vec![0.0; a * s];
        for _ in 0..MDP_MAX_ITERATIONS {
            for action in 0..a {
                for state in 0..s {
                    let row = &transition[(action * s + state) * s..(action * s + state + 1) * s];
                    let future: f64 = row.iter().zip(&value).map(|(p, v)| p * v).sum();
                    q[action * s + state] = self.reward[action * s + state] + self.discount * future;
                }
            }
            let mut change = 0.0f64;
            let mut next = vec![f64::NEG_INFINITY; s];
            for state in 0..s {
                for action in 0..a {
                    next[state] = next[state].max(q[action * s + state]);
                }
                change = change.max((next[state] - value[state]).abs());
            }
            if change < MDP_TOLERANCE {
                return Ok((0..s).map(|state| {
                    let mut best = 0;
                    for action in 1..a {
                        if q[action * s + state] > q[best * s + state] {
                            best = action;
                        }
                    }
                    best
                }).collect());
            }
            value = next;
        }
        Err(format!("value iteration did not converge in {MDP_MAX_ITERATIONS} iterations"))
    }

    /// Plans from the current particles and returns argmax_a Q(root, a), the first maximum (python module, 4).
    pub fn act(&mut self, steps_left: usize) -> Result<usize, String> {
        if steps_left < 1 {
            return Err(format!("act() needs at least one step left, got {steps_left}"));
        }
        let depth_limit = self.horizon.min(steps_left);
        let policy = match self.rollout {
            Rollout::ExpectedMdp => Some(self.expected_mdp_policy()?),
            Rollout::Uniform => None,
        };
        let spec = SearchSpec {
            num_actions: self.num_actions, num_states: self.num_states, num_observations: self.num_observations,
            reward: &self.reward, discount: self.discount, exploration: self.exploration, policy: policy.as_deref(),
        };
        let (tb, ob) = self.block_sizes();
        let mut nodes = vec![Node::new(self.num_actions, self.num_observations)];
        let mut row = Vec::with_capacity(self.num_states.max(self.num_observations));
        for _ in 0..self.num_simulations {
            let i = self.rng.below(self.num_particles as u64) as usize;
            let mut counts = SimCounts {
                transition: &self.transition[i * tb..(i + 1) * tb],
                observation: &self.observation[i * ob..(i + 1) * ob],
                transition_increments: Vec::with_capacity(2 * depth_limit),
                observation_increments: Vec::with_capacity(2 * depth_limit),
                row: std::mem::take(&mut row),
            };
            spec.simulate(&mut self.rng, &mut counts, &mut nodes, 0, self.states[i], 0, depth_limit)?;
            row = counts.row;
        }
        let root = &nodes[0];
        self.root_values = root.values.clone();
        let mut best = (0usize, f64::NEG_INFINITY);
        for a in 0..self.num_actions {
            if root.action_visits[a] > 0 && root.values[a] > best.1 {
                best = (a, root.values[a]);
            }
        }
        Ok(best.0)
    }

    pub fn state(&self) -> BaPomcpState {
        BaPomcpState {
            prior_shape: (self.num_actions, self.num_states, self.num_observations), reward: self.reward.clone(),
            initial_belief: self.initial_belief.clone(), discount: self.discount, num_particles: self.num_particles,
            num_simulations: self.num_simulations, horizon: self.horizon, rollout: self.rollout,
            rejection_cap: self.rejection_cap, rng: self.rng.state(), states: self.states.clone(),
            transition: self.transition.clone(), observation: self.observation.clone(),
            root_values: self.root_values.clone(),
        }
    }

    /// An agent continuing from a state(); every invariant of `new` is checked again.
    pub fn from_state(state: BaPomcpState) -> Result<Self, String> {
        let (a, s, z) = state.prior_shape;
        let k = state.num_particles;
        if state.transition.len() != k * a * s * s || state.observation.len() != k * a * s * z
            || state.states.len() != k || state.states.iter().any(|&x| x >= s) {
            return Err("an agent state with inconsistent shapes".into());
        }
        // Every particle's counts must be a valid prior: checked as one prior per particle.
        let tb = a * s * s;
        let ob = a * s * z;
        for p in 0..k {
            check_rows("transition", &state.transition[p * tb..(p + 1) * tb], s)?;
            check_rows("observation", &state.observation[p * ob..(p + 1) * ob], z)?;
        }
        let prior = DirichletPrior::new(a, s, z, state.transition[..tb].to_vec(), state.observation[..ob].to_vec())?;
        let mut agent = BaPomcpAgent::new(state.reward, state.initial_belief, state.discount, &prior, 1,
                                          state.num_simulations, state.horizon, state.rollout, 0,
                                          state.rejection_cap)?;
        agent.num_particles = k;
        agent.rng = Rng::from_state(state.rng)?;
        agent.states = state.states;
        agent.transition = state.transition;
        agent.observation = state.observation;
        if !(state.root_values.is_empty() || state.root_values.len() == a) {
            return Err("root values must be empty or one per action".into());
        }
        agent.root_values = state.root_values;
        Ok(agent)
    }
}

/// Every agent's action with `steps_left` steps left, agents on parallel threads (section 7).
pub fn act_all(agents: &mut [&mut BaPomcpAgent], steps_left: usize) -> Result<Vec<usize>, String> {
    agents.par_iter_mut().map(|agent| agent.act(steps_left)).collect()
}

/// Every agent's belief update after its own (action, observation), agents on parallel threads (section 7).
pub fn update_all(agents: &mut [&mut BaPomcpAgent], actions: &[usize], observations: &[usize]) -> Result<(), String> {
    if actions.len() != agents.len() || observations.len() != agents.len() {
        return Err(format!("{} agents, {} actions, {} observations", agents.len(), actions.len(), observations.len()));
    }
    agents.par_iter_mut().zip(actions.par_iter().zip(observations.par_iter()))
        .map(|(agent, (&a, &o))| agent.update(a, o)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiger::build_tiger;

    const LISTEN: usize = 0;

    fn tiger_agent(observation_listen: [f64; 4], particles: usize, sims: usize, rollout: Rollout, seed: u64)
                   -> BaPomcpAgent {
        let tiger = build_tiger();
        let (a, s, z) = (tiger.num_actions, tiger.num_states, tiger.num_observations);
        let mut transition = vec![0.0; a * s * s];
        let mut observation = vec![0.0; a * s * z];
        for action in 0..a {
            for state in 0..s {
                for next in 0..s {
                    transition[(action * s + state) * s + next] = 1e6 * tiger.t(action, state)[next];
                }
                for o in 0..z {
                    observation[(action * s + state) * z + o] = 1e6 * tiger.o(action, state)[o];
                }
            }
        }
        observation[..4].copy_from_slice(&observation_listen);
        let prior = DirichletPrior::new(a, s, z, transition, observation).unwrap();
        let reward = (0..a * s).map(|i| tiger.r(i / s, i % s)).collect();
        BaPomcpAgent::new(reward, tiger.initial_belief.clone(), tiger.discount, &prior, particles, sims, 20, rollout,
                          seed, 1000).unwrap()
    }

    #[test]
    fn draw_never_returns_a_structural_zero() {
        let row = [0.0, 2.0, 0.0, 2.0, 0.0];
        let top = 1.0 - f64::EPSILON / 2.0; // the largest u in [0, 1) on the 2^-53 grid
        let got: Vec<usize> = [0.0, 0.49, 0.5, top].iter().map(|&u| draw(&row, u).unwrap()).collect();
        assert_eq!(got, vec![1, 1, 3, 3]);
        assert_eq!(draw(&[1.0, 0.0, 0.0], top).unwrap(), 0);
        assert!(draw(&[0.0, 0.0], 0.3).is_err());
    }

    #[test]
    fn update_adds_exactly_the_counts_each_particle_used() {
        let mut agent = tiger_agent([5.0, 3.0, 3.0, 5.0], 500, 10, Rollout::Uniform, 3);
        let prior_t = agent.transition[..12].to_vec();
        let prior_o = agent.observation[..12].to_vec();
        agent.update(LISTEN, 0).unwrap();
        for p in 0..agent.num_particles {
            let dt: Vec<f64> = agent.transition[p * 12..(p + 1) * 12].iter().zip(&prior_t).map(|(x, y)| x - y).collect();
            let doo: Vec<f64> = agent.observation[p * 12..(p + 1) * 12].iter().zip(&prior_o).map(|(x, y)| x - y)
                .collect();
            let s = agent.states[p];
            let changed: Vec<usize> = (0..12).filter(|&i| dt[i] != 0.0).collect();
            assert_eq!(changed, vec![(LISTEN * 2 + s) * 2 + s]); // LISTEN never moves the tiger
            assert_eq!(dt.iter().sum::<f64>(), 1.0);
            let changed: Vec<usize> = (0..12).filter(|&i| doo[i] != 0.0).collect();
            assert_eq!(changed, vec![(LISTEN * 2 + s) * 2]);
            assert_eq!(doo.iter().sum::<f64>(), 1.0);
        }
    }

    #[test]
    fn an_impossible_observation_raises() {
        let mut agent = tiger_agent([1.0, 0.0, 1.0, 0.0], 50, 10, Rollout::Uniform, 0);
        let mut capped = agent.clone();
        capped.rejection_cap = 3;
        assert!(capped.update(LISTEN, 1).is_err());
        agent.update(LISTEN, 0).unwrap();
    }

    #[test]
    fn runs_are_reproducible_and_states_round_trip() {
        let run = |agent: &mut BaPomcpAgent| -> (Vec<usize>, Vec<usize>, Vec<f64>) {
            let mut actions = Vec::new();
            for o in [0usize, 0, 1] {
                let a = agent.act(10).unwrap();
                actions.push(a);
                agent.update(a, o).unwrap();
            }
            (actions, agent.states.clone(), agent.root_values.clone())
        };
        let mut first = tiger_agent([5.0, 3.0, 3.0, 5.0], 200, 50, Rollout::ExpectedMdp, 7);
        let mut copy = BaPomcpAgent::from_state(first.state()).unwrap();
        let a = run(&mut first);
        let b = run(&mut copy);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let mut again = tiger_agent([5.0, 3.0, 3.0, 5.0], 200, 50, Rollout::ExpectedMdp, 7);
        assert_eq!(run(&mut again).0, a.0);
    }

    #[test]
    fn batches_do_not_depend_on_the_thread_count() {
        let make = || (0..6).map(|i| tiger_agent([5.0, 3.0, 3.0, 5.0], 100, 30, Rollout::ExpectedMdp, i))
            .collect::<Vec<_>>();
        let play = |threads: usize| {
            let mut agents = make();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let mut refs: Vec<&mut BaPomcpAgent> = agents.iter_mut().collect();
                let mut out = Vec::new();
                for _ in 0..3 {
                    let actions = act_all(&mut refs, 20).unwrap();
                    update_all(&mut refs, &actions, &vec![0; actions.len()]).unwrap();
                    out.push(actions);
                }
                out
            })
        };
        assert_eq!(play(1), play(4));
    }

    #[test]
    fn point_mass_prior_opens_the_right_door_when_the_tiger_is_almost_surely_left() {
        let mut opens = 0;
        for seed in 0..3 {
            let mut agent = tiger_agent([0.85e9, 0.15e9, 0.15e9, 0.85e9], 1000, 1000, Rollout::ExpectedMdp, seed);
            agent.redraw_states(&[0.97, 0.03]).unwrap();
            if agent.act(100).unwrap() == 2 {
                opens += 1;
            }
        }
        assert_eq!(opens, 3);
    }
}
