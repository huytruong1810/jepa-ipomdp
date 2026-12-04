// ABSOLUTE PATH: rust/ipomdp-core/src/policy_graph.rs
// ==============================================================================
// POLICY GRAPHS: FINITE-STATE CONTROLLERS EXTRACTED FROM EXACT SOLUTIONS, RUST CORE
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Role: the controllers that the interactive folds carry (src/ipomdp/domain/policy_graph.py wraps this file and
//    keeps the design notes in its header: why controllers, the four-index successor law, the two extractions,
//    witnesses and envelopes, initial laws from priors over beliefs). The algorithms are those of tag python-final.
//    - eta[n, a, o, n'] = P(next node n' | node n, action a, observation o); actions a node never takes hold
//      self-loops, so every row is stochastic.
//    - evaluate: V[n, s] = sum_a psi[n, a] (R[a, s] + gamma sum_{s', o} T O sum_n' eta V[n', s']), one dense solve
//      over (n, s) (linalg.rs).
//    - envelope: the vectors whose witness margin against all others is positive. The margin is the LP's LOWER
//      bound (lp.rs, section 3): a vector is kept only when the LP found a belief at which it strictly wins.
//    - plan_graph: the exact plan tree behind [Gamma_1, ..., Gamma_H]; at each vector's witness belief the
//      continuation after each observation is chosen among the maximisers of Gamma_{k-1} at tau(b, a, o), the first
//      combination (itertools.product order: the last observation varies fastest) that reproduces the vector to
//      1e-9 relative; none raises, and so do more than 4096 tied combinations.
//    - stationary_graph: one node per vector of the pruned envelope; successors are the maximisers at
//      tau(witness, a, o), ties split uniformly; initial law: the maximisers at b0.
//    - Maximisers are the vectors within 1e-9 max(1, |best|) of the best score, as before.
// 2. Node laws from priors over beliefs (node_law_on_beliefs, node_law_on_segment, segment_breakpoints): exact upper
//    envelopes along a segment from the pairwise crossing points, as before.
// ==============================================================================

use crate::pomdp::FinitePOMDP;
use crate::solver::{dot, prune, witness, AlphaSet, SeedBeliefs};

const STOCHASTIC_ATOL: f64 = 1e-9;
const RECONSTRUCTION_ATOL: f64 = 1e-9;
const MAX_TIE_COMBINATIONS: usize = 4096;

/// A finite-state controller (section 1).
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyGraph {
    pub num_nodes: usize,
    pub num_actions: usize,
    pub num_observations: usize,
    /// psi[n, a], N x A.
    pub action_law: Vec<f64>,
    /// eta[n, a, o, n'], N x A x O x N.
    pub successor_law: Vec<f64>,
    /// P(first node), N.
    pub initial_law: Vec<f64>,
}

fn stochastic(name: &str, data: &[f64], width: usize) -> Result<(), String> {
    if data.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(format!("{name} must be finite and non-negative"));
    }
    for (i, row) in data.chunks(width).enumerate() {
        let sum: f64 = row.iter().sum();
        if (sum - 1.0).abs() > STOCHASTIC_ATOL {
            return Err(format!("{name} rows must sum to 1; row {i} sums to {sum}"));
        }
    }
    Ok(())
}

impl PolicyGraph {
    pub fn new(num_nodes: usize, num_actions: usize, num_observations: usize, action_law: Vec<f64>,
               successor_law: Vec<f64>, initial_law: Vec<f64>) -> Result<Self, String> {
        let (n, a, o) = (num_nodes, num_actions, num_observations);
        if n == 0 || a == 0 || o == 0 || action_law.len() != n * a || successor_law.len() != n * a * o * n
            || initial_law.len() != n {
            return Err(format!("a policy graph needs psi (N, A), eta (N, A, O, N) and an initial law (N,) with N, A, \
                                O >= 1; got N = {n}, A = {a}, O = {o} and {}, {}, {} entries", action_law.len(),
                               successor_law.len(), initial_law.len()));
        }
        stochastic("action_law", &action_law, a)?;
        stochastic("successor_law", &successor_law, n)?;
        stochastic("initial_law", &initial_law, n)?;
        Ok(PolicyGraph { num_nodes, num_actions, num_observations, action_law, successor_law, initial_law })
    }

    #[inline]
    fn eta(&self, n: usize, a: usize, o: usize) -> &[f64] {
        let k = self.num_nodes;
        let start = ((n * self.num_actions + a) * self.num_observations + o) * k;
        &self.successor_law[start..start + k]
    }

    /// Self-loop successor laws for every (node, action, observation): the starting point of every extraction.
    fn self_loops(n: usize, a: usize, o: usize) -> Vec<f64> {
        let mut eta = vec![0.0; n * a * o * n];
        for node in 0..n {
            for x in 0..a * o {
                eta[(node * a * o + x) * n + node] = 1.0;
            }
        }
        eta
    }
}

/// Exact value V (N x S) of a controller acting in `model` (section 1).
pub fn evaluate(model: &FinitePOMDP, graph: &PolicyGraph) -> Result<Vec<f64>, String> {
    if (graph.num_actions, graph.num_observations) != (model.num_actions, model.num_observations) {
        return Err("the controller's action and observation sets must be the model's".into());
    }
    let (n_n, s_n, a_n, o_n) = (graph.num_nodes, model.num_states, model.num_actions, model.num_observations);
    let size = n_n * s_n;
    let mut step = vec![0.0; size * size];
    let mut reward = vec![0.0; size];
    for n in 0..n_n {
        for a in 0..a_n {
            let psi = graph.action_law[n * a_n + a];
            if psi == 0.0 {
                continue;
            }
            for s in 0..s_n {
                reward[n * s_n + s] += psi * model.r(a, s);
                for t in 0..s_n {
                    let tr = model.t(a, s)[t];
                    if tr == 0.0 {
                        continue;
                    }
                    for o in 0..o_n {
                        let w = psi * tr * model.o(a, t)[o];
                        if w == 0.0 {
                            continue;
                        }
                        for (m, &e) in graph.eta(n, a, o).iter().enumerate() {
                            if e != 0.0 {
                                step[(n * s_n + s) * size + m * s_n + t] += w * e;
                            }
                        }
                    }
                }
            }
        }
    }
    crate::linalg::policy_value(&step, &reward, model.discount, size)
}

/// The vectors within 1e-9 max(1, |best|) of the best score at `belief` (section 1).
pub fn maximisers(vectors: &[f64], num_states: usize, belief: &[f64]) -> Vec<usize> {
    let scores: Vec<f64> = vectors.chunks(num_states).map(|v| dot(v, belief)).collect();
    let best = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let floor = best - RECONSTRUCTION_ATOL * best.abs().max(1.0);
    scores.iter().enumerate().filter(|(_, &x)| x >= floor).map(|(k, _)| k).collect()
}

fn uniform(indices: &[usize], size: usize) -> Vec<f64> {
    let mut law = vec![0.0; size];
    for &i in indices {
        law[i] = 1.0 / indices.len() as f64;
    }
    law
}

fn without(vectors: &[f64], num_states: usize, k: usize) -> Vec<f64> {
    vectors.chunks(num_states).enumerate().filter(|(i, _)| *i != k).flat_map(|(_, v)| v.iter().cloned()).collect()
}

/// The vectors that own a region of the envelope, in their original order; two equal vectors raise (section 1).
pub fn envelope(set: &AlphaSet) -> Result<AlphaSet, String> {
    let s = set.num_states;
    if set.len() <= 1 {
        return Ok(set.clone());
    }
    let mut rows: Vec<&[f64]> = set.vectors.chunks(s).collect();
    rows.sort_by(|a, b| a.partial_cmp(b).expect("finite vectors"));
    let repeats = rows.windows(2).filter(|w| w[0] == w[1]).count();
    if repeats > 0 {
        return Err(format!("{repeats} of the {} vectors repeat another one: each copy has margin 0 against the other \
                            and both would be dropped; prune the set first", set.len()));
    }
    let mut keep = Vec::new();
    for k in 0..set.len() {
        if witness(set.row(k), &without(&set.vectors, s, k), s)?.lower > 0.0 {
            keep.push(k);
        }
    }
    let mut vectors = Vec::with_capacity(keep.len() * s);
    for &k in &keep {
        vectors.extend_from_slice(set.row(k));
    }
    AlphaSet::new(s, vectors, keep.iter().map(|&k| set.actions[k]).collect())
}

/// An interior belief of each vector's region of the envelope (K x S); a vector without a region raises.
pub fn witnesses(vectors: &[f64], num_states: usize) -> Result<Vec<Vec<f64>>, String> {
    let k_n = vectors.len() / num_states;
    if k_n == 1 {
        return Ok(vec![vec![1.0 / num_states as f64; num_states]]);
    }
    (0..k_n).map(|k| {
        let lp = witness(&vectors[k * num_states..(k + 1) * num_states], &without(vectors, num_states, k), num_states)?;
        if lp.lower > 0.0 {
            Ok(lp.belief)
        } else {
            Err(format!("vector {k} owns no region of the envelope (margin {}); pass an envelope", lp.lower))
        }
    }).collect()
}

/// tau(b, a, o) for every o with P(o | b, a) > 0; a zero-probability observation raises with `context`.
fn posteriors(model: &FinitePOMDP, belief: &[f64], a: usize, context: &str) -> Result<Vec<Vec<f64>>, String> {
    let s_n = model.num_states;
    let mut predicted = vec![0.0; s_n];
    model.predict(belief, a, &mut predicted);
    let mut probs = vec![0.0; model.num_observations];
    model.observation_distribution(&predicted, a, &mut probs);
    (0..model.num_observations).map(|o| {
        if !(probs[o] > 0.0) {
            return Err(format!("observation {o} has zero probability at the witness of {context}"));
        }
        let mut next = vec![0.0; s_n];
        model.update(&predicted, a, o, &mut next)?;
        Ok(next)
    }).collect()
}

/// The exact plan tree behind [Gamma_1, ..., Gamma_H] (section 1) and its node names; each set must be an envelope.
pub fn plan_graph(model: &FinitePOMDP, value_functions: &[AlphaSet]) -> Result<(PolicyGraph, Vec<String>), String> {
    let horizon = value_functions.len();
    if horizon == 0 {
        return Err("plan_graph needs at least Gamma_1".into());
    }
    let (s_n, a_n, o_n) = (model.num_states, model.num_actions, model.num_observations);
    let mut offsets = vec![0usize; horizon + 1];
    let mut names = Vec::new();
    for k in (1..=horizon).rev() {
        offsets[k] = names.len();
        names.extend((0..value_functions[k - 1].len()).map(|i| format!("h{k}.{i}")));
    }
    let sink = names.len();
    names.push("sink".into());
    let n_n = names.len();
    let mut action_law = vec![0.0; n_n * a_n];
    let mut eta = PolicyGraph::self_loops(n_n, a_n, o_n);
    action_law[sink * a_n] = 1.0;
    let at = |n: usize, a: usize, o: usize| ((n * a_n + a) * o_n + o) * n_n;
    for k in (1..=horizon).rev() {
        let gamma_k = &value_functions[k - 1];
        let beliefs = witnesses(&gamma_k.vectors, s_n)?;
        for i in 0..gamma_k.len() {
            let (alpha, a) = (gamma_k.row(i), gamma_k.actions[i]);
            let node = offsets[k] + i;
            action_law[node * a_n + a] = 1.0;
            for o in 0..o_n {
                eta[at(node, a, o)..at(node, a, o) + n_n].fill(0.0);
            }
            if k == 1 {
                if (0..s_n).any(|s| (alpha[s] - model.r(a, s)).abs() > RECONSTRUCTION_ATOL) {
                    return Err(format!("Gamma_1 vector {i} is not R(., {a})"));
                }
                for o in 0..o_n {
                    eta[at(node, a, o) + sink] = 1.0;
                }
                continue;
            }
            let below = &value_functions[k - 2];
            let choices: Vec<Vec<usize>> = posteriors(model, &beliefs[i], a, &format!("h{k}.{i}"))?.iter()
                .map(|p| maximisers(&below.vectors, s_n, p)).collect();
            let total = choices.iter().try_fold(1usize, |acc, c| acc.checked_mul(c.len()).filter(|&x| x <= MAX_TIE_COMBINATIONS));
            let Some(total) = total else {
                return Err(format!("too many tied continuations at h{k}.{i}"));
            };
            let tolerance = RECONSTRUCTION_ATOL * alpha.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
            let mut found = None;
            for index in 0..total {
                // Mixed radix with the last observation fastest: itertools.product's order.
                let mut combo = vec![0usize; o_n];
                let mut rest = index;
                for o in (0..o_n).rev() {
                    combo[o] = choices[o][rest % choices[o].len()];
                    rest /= choices[o].len();
                }
                let ok = (0..s_n).all(|s| {
                    let future: f64 = (0..o_n).map(|o| {
                        let beta = below.row(combo[o]);
                        (0..s_n).map(|t| model.t(a, s)[t] * model.o(a, t)[o] * beta[t]).sum::<f64>()
                    }).sum();
                    (model.r(a, s) + model.discount * future - alpha[s]).abs() <= tolerance
                });
                if ok {
                    found = Some(combo);
                    break;
                }
            }
            let Some(combo) = found else {
                return Err(format!("no continuation of maximisers reproduces plan h{k}.{i}"));
            };
            for (o, &c) in combo.iter().enumerate() {
                eta[at(node, a, o) + offsets[k - 1] + c] = 1.0;
            }
        }
    }
    let top = value_functions[horizon - 1].len();
    let mut initial = vec![0.0; n_n];
    initial[..top].fill(1.0 / top as f64);
    Ok((PolicyGraph::new(n_n, a_n, o_n, action_law, eta, initial)?, names))
}

/// One node per vector of the epsilon-pruned envelope of a value function (section 1).
pub fn stationary_graph(model: &FinitePOMDP, value_function: &AlphaSet, prune_epsilon: f64, seeds: &SeedBeliefs)
                        -> Result<PolicyGraph, String> {
    let exact = envelope(&prune(value_function, prune_epsilon, seeds)?)?;
    let (s_n, a_n, o_n) = (model.num_states, model.num_actions, model.num_observations);
    let beliefs = witnesses(&exact.vectors, s_n)?;
    let n_n = exact.len();
    let mut action_law = vec![0.0; n_n * a_n];
    let mut eta = PolicyGraph::self_loops(n_n, a_n, o_n);
    for (node, &a) in exact.actions.iter().enumerate() {
        action_law[node * a_n + a] = 1.0;
        for (o, posterior) in posteriors(model, &beliefs[node], a, &format!("node {node}"))?.iter().enumerate() {
            let start = ((node * a_n + a) * o_n + o) * n_n;
            eta[start..start + n_n].copy_from_slice(&uniform(&maximisers(&exact.vectors, s_n, posterior), n_n));
        }
    }
    let initial = uniform(&maximisers(&exact.vectors, s_n, &model.initial_belief), n_n);
    PolicyGraph::new(n_n, a_n, o_n, action_law, eta, initial)
}

/// P(first node) for a finite prior over beliefs: each belief starts at its maximisers, ties split (section 2).
pub fn node_law_on_beliefs(vectors: &[f64], num_states: usize, beliefs: &[f64], weights: &[f64], offset: usize,
                           size: usize) -> Result<Vec<f64>, String> {
    let k_n = vectors.len() / num_states;
    if offset + k_n > size || beliefs.len() != weights.len() * num_states {
        return Err("node_law_on_beliefs: the vectors do not fit the law, or beliefs and weights differ in number".into());
    }
    let mut law = vec![0.0; size];
    for (belief, &w) in beliefs.chunks(num_states).zip(weights) {
        for (k, p) in uniform(&maximisers(vectors, num_states, belief), k_n).into_iter().enumerate() {
            law[offset + k] += w * p;
        }
    }
    Ok(law)
}

/// The values at both ends of the segment b(p) = (1 - p) start + p end and the sorted crossing points in (0, 1).
fn segment_cuts(vectors: &[f64], num_states: usize, start: &[f64], end: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let direction: Vec<f64> = end.iter().zip(start).map(|(e, s)| e - s).collect();
    let lo: Vec<f64> = vectors.chunks(num_states).map(|v| dot(v, start)).collect();
    let slope: Vec<f64> = vectors.chunks(num_states).map(|v| dot(v, &direction)).collect();
    let mut cuts = vec![0.0, 1.0];
    for i in 0..lo.len() {
        for j in i + 1..lo.len() {
            if slope[i] != slope[j] {
                let p = (lo[j] - lo[i]) / (slope[i] - slope[j]);
                if 0.0 < p && p < 1.0 {
                    cuts.push(p);
                }
            }
        }
    }
    cuts.sort_by(|a, b| a.partial_cmp(b).expect("finite crossing points"));
    cuts.dedup();
    (lo, slope, cuts)
}

/// P(first node) for a uniform density on a segment of beliefs: the length on which each vector is a maximiser,
/// ties split (section 2).
pub fn node_law_on_segment(vectors: &[f64], num_states: usize, start: &[f64], end: &[f64], offset: usize, size: usize)
                           -> Result<Vec<f64>, String> {
    let (lo, slope, cuts) = segment_cuts(vectors, num_states, start, end);
    if offset + lo.len() > size {
        return Err("node_law_on_segment: the vectors do not fit the law".into());
    }
    let mut law = vec![0.0; size];
    for w in cuts.windows(2) {
        let middle = 0.5 * (w[0] + w[1]);
        let scores: Vec<f64> = lo.iter().zip(&slope).map(|(l, s)| l + middle * s).collect();
        let best = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let floor = best - RECONSTRUCTION_ATOL * best.abs().max(1.0);
        let tied: Vec<usize> = (0..scores.len()).filter(|&k| scores[k] >= floor).collect();
        for &k in &tied {
            law[offset + k] += (w[1] - w[0]) / tied.len() as f64;
        }
    }
    Ok(law)
}

/// The upper envelope along the segment: (right end of each interval, maximiser), neighbours with the same maximiser
/// merged (section 2).
pub fn segment_breakpoints(vectors: &[f64], num_states: usize, start: &[f64], end: &[f64]) -> Vec<(f64, usize)> {
    let (lo, slope, cuts) = segment_cuts(vectors, num_states, start, end);
    let mut pieces: Vec<(f64, usize)> = Vec::new();
    for w in cuts.windows(2) {
        let middle = 0.5 * (w[0] + w[1]);
        let mut best = (f64::NEG_INFINITY, 0usize);
        for k in 0..lo.len() {
            let x = lo[k] + middle * slope[k];
            if x > best.0 {
                best = (x, k);
            }
        }
        match pieces.last_mut() {
            Some(last) if last.1 == best.1 => last.0 = w[1],
            _ => pieces.push((w[1], best.1)),
        }
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{solve_finite_horizon, test_seed_beliefs, EXACT_PRUNE_EPSILON};
    use crate::tiger::build_tiger;

    #[test]
    fn plan_graph_reproduces_every_plan_value() {
        // Node (k, i) executes the k-step plan of Gamma_k's vector i and then enters the sink, which listens forever
        // (reward -1 in every state, so V_sink = -1 / (1 - gamma) whatever the state distribution). Its exact value is
        // therefore alpha_i(s) - gamma^k / (1 - gamma) in every state, at every level.
        let tiger = build_tiger();
        let horizon = 4;
        let gammas: Vec<AlphaSet> = solve_finite_horizon(&tiger, horizon, &test_seed_beliefs(2)).unwrap().iter()
            .map(|g| envelope(g).unwrap())
            .collect();
        let (graph, names) = plan_graph(&tiger, &gammas).unwrap();
        assert_eq!(graph.num_nodes, names.len());
        assert_eq!(names.last().unwrap(), "sink");
        let values = evaluate(&tiger, &graph).unwrap();
        let tail = |k: usize| tiger.discount.powi(k as i32) / (1.0 - tiger.discount);
        let mut offset = 0;
        for k in (1..=horizon).rev() {
            for (i, alpha) in gammas[k - 1].vectors.chunks(2).enumerate() {
                assert_eq!(names[offset + i], format!("h{k}.{i}"));
                for s in 0..2 {
                    let value = values[(offset + i) * 2 + s];
                    assert!((value - (alpha[s] - tail(k))).abs() < 1e-9, "h{k}.{i}, state {s}: {value} vs {}", alpha[s]);
                }
            }
            offset += gammas[k - 1].len();
        }
        let sink = graph.num_nodes - 1;
        assert!((values[sink * 2] + tail(0)).abs() < 1e-9 && (values[sink * 2 + 1] + tail(0)).abs() < 1e-9);
    }

    #[test]
    fn envelope_drops_a_vector_without_a_region_and_refuses_duplicates() {
        let set = AlphaSet::new(2, vec![1.0, 0.0, 0.0, 1.0, 0.4, 0.4], vec![0, 1, 2]).unwrap();
        assert_eq!(envelope(&set).unwrap().actions, vec![0, 1]);
        let twice = AlphaSet::new(2, vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0], vec![0, 1, 2]).unwrap();
        assert!(envelope(&twice).is_err());
    }

    #[test]
    fn the_stationary_tiger_controller_is_worth_v_star() {
        let tiger = build_tiger();
        let seeds = test_seed_beliefs(2);
        let solution = crate::solver::solve_infinite_horizon(&tiger, 1e-4, 1e-6, 10_000, &seeds).unwrap();
        let graph = stationary_graph(&tiger, &solution.value_function, EXACT_PRUNE_EPSILON, &seeds).unwrap();
        let values = evaluate(&tiger, &graph).unwrap();
        let v0: f64 = (0..graph.num_nodes).map(|n| graph.initial_law[n] * (0.5 * values[n * 2] + 0.5 * values[n * 2 + 1]))
            .sum();
        assert!((v0 - 19.3713).abs() < 1e-3, "{v0}");
    }

    #[test]
    fn segment_law_of_a_uniform_prior() {
        // V = max(p, 1 - p) on b(p) = (1 - p) e1 + p e0: each vector owns half the segment.
        let vectors = [1.0, 0.0, 0.0, 1.0];
        let law = node_law_on_segment(&vectors, 2, &[0.0, 1.0], &[1.0, 0.0], 0, 2).unwrap();
        assert!((law[0] - 0.5).abs() < 1e-15 && (law[1] - 0.5).abs() < 1e-15);
        assert_eq!(segment_breakpoints(&vectors, 2, &[0.0, 1.0], &[1.0, 0.0]), vec![(0.5, 1), (1.0, 0)]);
    }
}
