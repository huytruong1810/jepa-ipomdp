// ABSOLUTE PATH: rust/ipomdp-core/src/hsvi.rs
// ==============================================================================
// CERTIFIED BRACKETS OF V*: HEURISTIC SEARCH VALUE ITERATION (HSVI2) WITH AN EXECUTABLE LOWER BOUND, RUST CORE
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Role: the bracket [L(b0), U(b0)] of V*(b0) for problems the exact solver cannot reach (the interactive folds);
//    src/ipomdp/domain/bounds.py wraps this file and keeps the method's design notes in its header (sections 1-7).
//    The algorithm is the torch-era numpy implementation's of tag python-final, step for step (Smith & Simmons 2004,
//    2005): the same initial bounds, the same trial rule, the same update thresholds (1e-12), the same tie rule (the
//    first maximiser everywhere). Trials draw no random numbers.
// 2. Lower bound = a controller: the blind vectors alpha_a = (I - gamma T_a)^{-1} R_a (linalg.rs) with self-loop
//    successors, then one point-based backup per visited belief, alpha = R_a + gamma sum_o M_{a,o} beta_o, recording
//    the index of beta_o as the successor after o. Vectors are never pruned (a pruned vector could be a successor).
// 3. Upper bound = a sawtooth over corner values: the fast informed bound (Hauskrecht 2000), iterated to a change
//    below 1e-12, then points (b, u) stored when they improve the bound by more than 1e-12:
//       U(b) = min( c . b, c . b + min_k (u_k - c . b_k) min_{s in supp b_k} b(s) / b_k(s) ).
//    Seeded searches start from given corners and points and may back the corners up after every trial (bounds.py,
//    section 6); the stored values u_k are kept so that the excesses can be recomputed when the corners fall.
// 4. Exploration (HSVI2): a trial descends from b0 while the gap exceeds epsilon gamma^(-t) and the depth is at most
//    ceil(ln(epsilon / span) / ln gamma) + 1; the action is the upper bound's greedy one, the observation the largest
//    probability-weighted excess gap; on the way back every visited belief is updated, deepest first. The numpy
//    implementation recursed; this one keeps the visited path in a vector, which performs the same operations in
//    the same order.
// 5. Speed (why the port pays): a late trial of the level-1 benchmark evaluates L and U at about 70 beliefs per
//    visited belief against about 50,000 vectors and points of 26 states, about 165 levels deep. The batched
//    kernels below evaluate all beliefs of one step in a single pass over the vectors (or points), the passes split
//    over threads in fixed chunks. Every reduction is a max or a min with a first-index tie rule, and each dot
//    product is computed in one fixed order, so the result is identical for any thread count.
// 6. Not bit-identical to the numpy code: numpy's matrix products (BLAS) sum in another order, and an argmax over
//    nearly tied vectors can then pick another, equally valid vector; from there the trajectory differs. Both
//    implementations certify their brackets; the migration report compares the brackets they reach.
// 7. Checkpoints: state() returns every mutable array and restore() puts them back bit for bit, so a resumed search
//    is the uninterrupted one (bounds.py, section 7, writes and reads the file).
// ==============================================================================

use rayon::prelude::*;

use crate::linalg::policy_value;
use crate::pomdp::FinitePOMDP;
use crate::solver::dot;

/// Improvement thresholds of the numpy implementation (section 1).
const UPDATE_TOLERANCE: f64 = 1e-12;
/// Rows per thread chunk in the batched kernels; below 4 chunks the pass runs on the calling thread.
const CHUNK: usize = 1024;

/// max_k rows[k] . q with its first maximiser, for every query q (section 5).
fn max_dots(rows: &[f64], s: usize, queries: &[&[f64]]) -> Vec<(f64, usize)> {
    let scan = |start: usize, block: &[f64]| -> Vec<(f64, usize)> {
        let mut best = vec![(f64::NEG_INFINITY, 0usize); queries.len()];
        for (i, row) in block.chunks(s).enumerate() {
            for (q, b) in queries.iter().zip(best.iter_mut()) {
                let x = dot(row, q);
                if x > b.0 {
                    *b = (x, start + i);
                }
            }
        }
        best
    };
    if rows.len() <= 4 * CHUNK * s {
        return scan(0, rows);
    }
    let parts: Vec<Vec<(f64, usize)>> = rows.par_chunks(CHUNK * s).enumerate()
        .map(|(c, block)| scan(c * CHUNK, block)).collect();
    let mut best = parts[0].clone();
    for part in &parts[1..] {
        for (b, x) in best.iter_mut().zip(part) {
            if x.0 > b.0 {
                *b = *x;
            }
        }
    }
    best
}

/// min_k excess_k min_{s: inverse_k[s] > 0} q[s] inverse_k[s], for every query q (the sawtooth's correction).
fn min_corrections(inverse: &[f64], excess: &[f64], s: usize, queries: &[&[f64]]) -> Vec<f64> {
    let scan = |inv_block: &[f64], exc_block: &[f64]| -> Vec<f64> {
        let mut best = vec![f64::INFINITY; queries.len()];
        for (inv, &exc) in inv_block.chunks(s).zip(exc_block) {
            for (q, m) in queries.iter().zip(best.iter_mut()) {
                let mut ratio = f64::INFINITY;
                for (&bs, &is) in q.iter().zip(inv) {
                    if is > 0.0 {
                        let r = bs * is;
                        if r < ratio {
                            ratio = r;
                        }
                    }
                }
                let v = exc * ratio;
                if v < *m {
                    *m = v;
                }
            }
        }
        best
    };
    if inverse.len() <= 4 * CHUNK * s {
        return scan(inverse, excess);
    }
    let parts: Vec<Vec<f64>> = inverse.par_chunks(CHUNK * s).zip(excess.par_chunks(CHUNK))
        .map(|(i, e)| scan(i, e)).collect();
    let mut best = parts[0].clone();
    for part in &parts[1..] {
        for (b, &x) in best.iter_mut().zip(part) {
            if x < *b {
                *b = x;
            }
        }
    }
    best
}

fn argmax_first(values: &[f64]) -> usize {
    let mut best = (f64::NEG_INFINITY, 0usize);
    for (i, &v) in values.iter().enumerate() {
        if v > best.0 {
            best = (v, i);
        }
    }
    best.1
}

/// M[a, o, s, t] = T(t | s, a) O(o | t, a), row-major.
fn projections(model: &FinitePOMDP) -> Vec<f64> {
    let (a_n, s_n, z_n) = (model.num_actions, model.num_states, model.num_observations);
    let mut m = vec![0.0; a_n * z_n * s_n * s_n];
    for a in 0..a_n {
        for o in 0..z_n {
            for s in 0..s_n {
                for t in 0..s_n {
                    m[((a * z_n + o) * s_n + s) * s_n + t] = model.t(a, s)[t] * model.o(a, t)[o];
                }
            }
        }
    }
    m
}

/// The fast informed bound (Hauskrecht 2000): the fixed point of
/// c_a(s) = R_a(s) + gamma sum_o max_a' sum_s' T(s' | s, a) O(o | s', a) c_a'(s'), iterated from max R / (1 - gamma)
/// until the largest change is below 1e-12; the corner values are max_a c_a (section 3).
fn fast_informed_corners(model: &FinitePOMDP, m: &[f64]) -> Result<Vec<f64>, String> {
    let (a_n, s_n, z_n, gamma) = (model.num_actions, model.num_states, model.num_observations, model.discount);
    let r_max = model.reward.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut c = vec![r_max / (1.0 - gamma); a_n * s_n];
    let mut next = vec![0.0; a_n * s_n];
    for _ in 0..100_000 {
        for a in 0..a_n {
            for s in 0..s_n {
                let mut total = 0.0;
                for o in 0..z_n {
                    let row = &m[((a * z_n + o) * s_n + s) * s_n..((a * z_n + o) * s_n + s + 1) * s_n];
                    total += (0..a_n).map(|b| dot(row, &c[b * s_n..(b + 1) * s_n])).fold(f64::NEG_INFINITY, f64::max);
                }
                next[a * s_n + s] = model.r(a, s) + gamma * total;
            }
        }
        let change = next.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        if change < 1e-12 {
            return Ok((0..s_n).map(|s| (0..a_n).map(|a| next[a * s_n + s]).fold(f64::NEG_INFINITY, f64::max))
                .collect());
        }
        std::mem::swap(&mut c, &mut next);
    }
    Err("the fast informed bound did not converge".into())
}

/// The fast informed bound's corner values of a model (section 3).
pub fn fast_informed_bound(model: &FinitePOMDP) -> Result<Vec<f64>, String> {
    fast_informed_corners(model, &projections(model))
}

/// The whole mutable state of a search (section 7).
#[derive(Clone, Debug, PartialEq)]
pub struct HsviState {
    pub vectors: Vec<f64>,
    pub actions: Vec<usize>,
    pub successors: Vec<usize>,
    pub points: Vec<f64>,
    pub inverse: Vec<f64>,
    pub excess: Vec<f64>,
    pub values: Vec<f64>,
    pub corner: Vec<f64>,
}

/// One HSVI search (sections 2-4).
pub struct Hsvi {
    pub num_actions: usize,
    pub num_states: usize,
    pub num_observations: usize,
    discount: f64,
    reward: Vec<f64>,
    /// M[a, o, s, t] = T(t | s, a) O(o | t, a), row-major.
    m: Vec<f64>,
    initial_belief: Vec<f64>,
    max_depth: i64,
    state: HsviState,
}

impl Hsvi {
    /// A fresh search toward width `epsilon` (which sets the depth limit), optionally seeded (section 3).
    pub fn new(model: &FinitePOMDP, epsilon: f64, corners: Option<&[f64]>, points: Option<(&[f64], &[f64])>)
               -> Result<Self, String> {
        if !(epsilon > 0.0 && epsilon.is_finite()) {
            return Err(format!("epsilon must be positive and finite, got {epsilon}"));
        }
        let (a_n, s_n, z_n, gamma) = (model.num_actions, model.num_states, model.num_observations, model.discount);
        let m = projections(model);
        // Section 2: blind vectors with self-loop successors.
        let mut vectors = Vec::with_capacity(a_n * s_n);
        let mut successors = Vec::with_capacity(a_n * z_n);
        for a in 0..a_n {
            let t_a = &model.transition[a * s_n * s_n..(a + 1) * s_n * s_n];
            vectors.extend(policy_value(t_a, &model.reward[a * s_n..(a + 1) * s_n], gamma, s_n)?);
            successors.extend(std::iter::repeat(a).take(z_n));
        }
        // Section 3: the fast informed bound.
        let r_max = model.reward.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let r_min = model.reward.iter().cloned().fold(f64::INFINITY, f64::min);
        let mut corner = fast_informed_corners(model, &m)?;
        if let Some(given) = corners {
            if given.len() != s_n {
                return Err(format!("corners must hold {s_n} values, got {}", given.len()));
            }
            corner.iter_mut().zip(given).for_each(|(c, &g)| *c = c.min(g));
        }
        let span = (r_max - r_min) / (1.0 - gamma);
        let max_depth = ((epsilon / span).ln() / gamma.ln()).ceil() as i64 + 1;
        let mut search = Hsvi {
            num_actions: a_n, num_states: s_n, num_observations: z_n, discount: gamma, reward: model.reward.clone(),
            m, initial_belief: model.initial_belief.clone(), max_depth,
            state: HsviState { vectors, actions: (0..a_n).collect(), successors, points: Vec::new(),
                               inverse: Vec::new(), excess: Vec::new(), values: Vec::new(), corner },
        };
        if let Some((beliefs, values)) = points {
            if beliefs.len() != values.len() * s_n {
                return Err(format!("seed points: {} belief entries for {} values", beliefs.len(), values.len()));
            }
            for (belief, &value) in beliefs.chunks(s_n).zip(values) {
                if value < search.upper(&[belief])[0] - UPDATE_TOLERANCE {
                    search.store(belief, value);
                }
            }
        }
        Ok(search)
    }

    pub fn max_depth(&self) -> i64 {
        self.max_depth
    }

    pub fn state(&self) -> &HsviState {
        &self.state
    }

    /// Replaces the mutable state by a checkpoint's (section 7); shapes are checked against the model.
    pub fn restore(&mut self, state: HsviState) -> Result<(), String> {
        let (s, z) = (self.num_states, self.num_observations);
        let k = state.actions.len();
        let p = state.values.len();
        if state.vectors.len() != k * s || state.successors.len() != k * z || state.points.len() != p * s
            || state.inverse.len() != p * s || state.excess.len() != p || state.corner.len() != s {
            return Err("the checkpoint's arrays do not fit this model".into());
        }
        if state.actions.iter().any(|&a| a >= self.num_actions) || state.successors.iter().any(|&n| n >= k) {
            return Err("the checkpoint holds an action or a successor out of range".into());
        }
        self.state = state;
        Ok(())
    }

    fn store(&mut self, belief: &[f64], value: f64) {
        let st = &mut self.state;
        st.points.extend_from_slice(belief);
        st.inverse.extend(belief.iter().map(|&b| if b > 0.0 { 1.0 / b } else { 0.0 }));
        st.values.push(value);
        st.excess.push(value - dot(belief, &st.corner));
    }

    /// L at every query belief.
    pub fn lower(&self, queries: &[&[f64]]) -> Vec<f64> {
        max_dots(&self.state.vectors, self.num_states, queries).into_iter().map(|x| x.0).collect()
    }

    /// U at every query belief (section 3).
    pub fn upper(&self, queries: &[&[f64]]) -> Vec<f64> {
        let st = &self.state;
        let base: Vec<f64> = queries.iter().map(|b| dot(b, &st.corner)).collect();
        if st.values.is_empty() {
            return base;
        }
        let corrections = min_corrections(&st.inverse, &st.excess, self.num_states, queries);
        base.iter().zip(corrections).map(|(&b, c)| b.min(b + c)).collect()
    }

    /// P(o | b, a) (A x O) and the unnormalised posteriors (A x O x S).
    fn joint(&self, belief: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (a_n, s_n, z_n) = (self.num_actions, self.num_states, self.num_observations);
        let mut joint = vec![0.0; a_n * z_n * s_n];
        for ao in 0..a_n * z_n {
            let out = &mut joint[ao * s_n..(ao + 1) * s_n];
            for (s, &b) in belief.iter().enumerate() {
                if b != 0.0 {
                    let row = &self.m[(ao * s_n + s) * s_n..(ao * s_n + s + 1) * s_n];
                    out.iter_mut().zip(row).for_each(|(x, &v)| *x += b * v);
                }
            }
        }
        let probs: Vec<f64> = joint.chunks(s_n).map(|r| r.iter().sum()).collect();
        (probs, joint)
    }

    /// The normalised posteriors (zero rows where P(o | b, a) = 0).
    fn posteriors(&self, probs: &[f64], joint: &[f64]) -> Vec<f64> {
        let s_n = self.num_states;
        joint.chunks(s_n).zip(probs).flat_map(|(row, &p)| {
            let d = if p > 0.0 { p } else { 1.0 };
            row.iter().map(move |&x| x / d)
        }).collect()
    }

    /// Q_U(b, a) for every action.
    fn upper_q(&self, belief: &[f64], probs: &[f64], posteriors: &[f64]) -> Vec<f64> {
        let (a_n, s_n, z_n) = (self.num_actions, self.num_states, self.num_observations);
        let live: Vec<usize> = (0..a_n * z_n).filter(|&i| probs[i] > 0.0).collect();
        let queries: Vec<&[f64]> = live.iter().map(|&i| &posteriors[i * s_n..(i + 1) * s_n]).collect();
        let values = self.upper(&queries);
        let mut future = vec![0.0; a_n * z_n];
        for (&i, v) in live.iter().zip(values) {
            future[i] = v;
        }
        (0..a_n).map(|a| {
            let expected: f64 = (0..z_n).map(|o| probs[a * z_n + o] * future[a * z_n + o]).sum();
            dot(&self.reward[a * s_n..(a + 1) * s_n], belief) + self.discount * expected
        }).collect()
    }

    /// The point-based update of both bounds at one belief (sections 2 and 3).
    fn update(&mut self, belief: &[f64]) {
        let (a_n, s_n, z_n) = (self.num_actions, self.num_states, self.num_observations);
        let (probs, joint) = self.joint(belief);
        let queries: Vec<&[f64]> = joint.chunks(s_n).collect();
        let choice: Vec<usize> = max_dots(&self.state.vectors, s_n, &queries).into_iter().map(|x| x.1).collect();
        let mut alphas = vec![0.0; a_n * s_n];
        for a in 0..a_n {
            for s in 0..s_n {
                let mut total = 0.0;
                for o in 0..z_n {
                    let beta = &self.state.vectors[choice[a * z_n + o] * s_n..(choice[a * z_n + o] + 1) * s_n];
                    let row = &self.m[((a * z_n + o) * s_n + s) * s_n..((a * z_n + o) * s_n + s + 1) * s_n];
                    total += dot(row, beta);
                }
                alphas[a * s_n + s] = self.reward[a * s_n + s] + self.discount * total;
            }
        }
        let scores: Vec<f64> = alphas.chunks(s_n).map(|alpha| dot(alpha, belief)).collect();
        let a = argmax_first(&scores);
        if scores[a] > self.lower(&[belief])[0] + UPDATE_TOLERANCE {
            self.state.vectors.extend_from_slice(&alphas[a * s_n..(a + 1) * s_n]);
            self.state.actions.push(a);
            self.state.successors.extend_from_slice(&choice[a * z_n..(a + 1) * z_n]);
        }
        let posteriors = self.posteriors(&probs, &joint);
        let value = self.upper_q(belief, &probs, &posteriors).into_iter().fold(f64::NEG_INFINITY, f64::max);
        if value < self.upper(&[belief])[0] - UPDATE_TOLERANCE {
            self.store(belief, value);
        }
    }

    /// One trial from b0 (section 4).
    pub fn trial(&mut self, epsilon: f64) {
        let (s_n, z_n) = (self.num_states, self.num_observations);
        let mut path: Vec<Vec<f64>> = Vec::new();
        let mut belief = self.initial_belief.clone();
        let (mut threshold, mut depth) = (epsilon, 0i64);
        loop {
            let gap = self.upper(&[belief.as_slice()])[0] - self.lower(&[belief.as_slice()])[0];
            if gap <= threshold || depth > self.max_depth {
                break;
            }
            let (probs, joint) = self.joint(&belief);
            let posteriors = self.posteriors(&probs, &joint);
            let a = argmax_first(&self.upper_q(&belief, &probs, &posteriors));
            let live: Vec<usize> = (0..z_n).filter(|&o| probs[a * z_n + o] > 0.0).collect();
            let queries: Vec<&[f64]> = live.iter()
                .map(|&o| &posteriors[(a * z_n + o) * s_n..(a * z_n + o + 1) * s_n]).collect();
            let (upper, lower) = (self.upper(&queries), self.lower(&queries));
            let mut excess = vec![f64::NEG_INFINITY; z_n];
            for (i, &o) in live.iter().enumerate() {
                excess[o] = probs[a * z_n + o] * ((upper[i] - lower[i]) - threshold / self.discount);
            }
            let o = argmax_first(&excess);
            let child = posteriors[(a * z_n + o) * s_n..(a * z_n + o + 1) * s_n].to_vec();
            path.push(belief);
            if excess[o] > 0.0 {
                belief = child;
                threshold /= self.discount;
                depth += 1;
            } else {
                break;
            }
        }
        for visited in path.iter().rev() {
            self.update(visited);
        }
    }

    /// Backs every corner up at once and recomputes the excesses (bounds.py, section 6).
    pub fn back_up_corners(&mut self) {
        let s_n = self.num_states;
        let backed_up: Vec<f64> = (0..s_n).map(|s| {
            let mut corner = vec![0.0; s_n];
            corner[s] = 1.0;
            let (probs, joint) = self.joint(&corner);
            let posteriors = self.posteriors(&probs, &joint);
            self.upper_q(&corner, &probs, &posteriors).into_iter().fold(f64::NEG_INFINITY, f64::max)
        }).collect();
        let st = &mut self.state;
        if backed_up.iter().zip(&st.corner).any(|(&b, &c)| b < c - UPDATE_TOLERANCE) {
            st.corner.iter_mut().zip(&backed_up).for_each(|(c, &b)| *c = c.min(b));
            let corner = st.corner.clone();
            st.excess = st.points.chunks(s_n).zip(&st.values).map(|(p, &v)| v - dot(p, &corner)).collect();
        }
    }

    /// (L(b0), U(b0)).
    pub fn bounds_at_initial_belief(&self) -> (f64, f64) {
        let b0: &[f64] = &self.initial_belief;
        (self.lower(&[b0])[0], self.upper(&[b0])[0])
    }

    /// The best lower-bound vector at b0: where the pointer controller starts.
    pub fn initial_node(&self) -> usize {
        max_dots(&self.state.vectors, self.num_states, &[self.initial_belief.as_slice()])[0].1
    }
}

/// A bracket of width at most epsilon at b0 by unseeded trials (bounds.py's hsvi()); raises past max_trials.
pub fn hsvi(model: &FinitePOMDP, epsilon: f64, max_trials: usize) -> Result<(Hsvi, usize), String> {
    let mut search = Hsvi::new(model, epsilon, None, None)?;
    for trial in 1..=max_trials {
        search.trial(epsilon);
        let (lower, upper) = search.bounds_at_initial_belief();
        if upper - lower <= epsilon {
            return Ok((search, trial));
        }
    }
    Err(format!("HSVI did not reach a bracket of {epsilon} within {max_trials} trials"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiger::build_tiger;

    #[test]
    fn the_tiger_bracket_contains_the_certified_optimum() {
        let tiger = build_tiger();
        let (search, trials) = hsvi(&tiger, 0.5, 100_000).unwrap();
        let (lower, upper) = search.bounds_at_initial_belief();
        assert!(upper - lower <= 0.5 && trials >= 1);
        assert!(lower <= 19.3713 + 1e-4 && 19.3713 - 1e-4 <= upper, "[{lower}, {upper}]");
    }

    #[test]
    fn every_vector_is_the_backup_of_its_successors() {
        let tiger = build_tiger();
        let mut search = Hsvi::new(&tiger, 0.01, None, None).unwrap();
        for _ in 0..8 {
            search.trial(0.01);
        }
        let (s_n, z_n) = (search.num_states, search.num_observations);
        let st = search.state().clone();
        for k in tiger.num_actions..st.actions.len() {
            let a = st.actions[k];
            for s in 0..s_n {
                let mut total = 0.0;
                for o in 0..z_n {
                    let beta = &st.vectors[st.successors[k * z_n + o] * s_n..(st.successors[k * z_n + o] + 1) * s_n];
                    total += (0..s_n).map(|t| tiger.t(a, s)[t] * tiger.o(a, t)[o] * beta[t]).sum::<f64>();
                }
                let rebuilt = tiger.r(a, s) + tiger.discount * total;
                assert!((rebuilt - st.vectors[k * s_n + s]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn a_restored_search_continues_identically() {
        let tiger = build_tiger();
        let mut straight = Hsvi::new(&tiger, 0.01, None, None).unwrap();
        for _ in 0..6 {
            straight.trial(0.01);
        }
        let mut first = Hsvi::new(&tiger, 0.01, None, None).unwrap();
        for _ in 0..3 {
            first.trial(0.01);
        }
        let mut resumed = Hsvi::new(&tiger, 0.01, None, None).unwrap();
        resumed.restore(first.state().clone()).unwrap();
        for _ in 0..3 {
            resumed.trial(0.01);
        }
        assert_eq!(straight.state(), resumed.state());
    }

    #[test]
    fn kernels_do_not_depend_on_the_thread_count() {
        // Section 5: the chunked passes reduce in chunk order with a first-index rule, so 1 and 4 threads agree bit
        // for bit, and both equal a plain sequential scan.
        let s = 4;
        let k = 6 * CHUNK + 5;
        let rows: Vec<f64> = (0..k * s).map(|i| ((i * 7919) % 1013) as f64 / 101.0 - 5.0).collect();
        let inverse: Vec<f64> = (0..k * s).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 + ((i * 31) % 17) as f64 }).collect();
        let excess: Vec<f64> = (0..k).map(|i| -(((i * 13) % 29) as f64) / 7.0).collect();
        let queries = [vec![0.1, 0.2, 0.3, 0.4], vec![0.0, 0.5, 0.5, 0.0], vec![1.0, 0.0, 0.0, 0.0]];
        let q: Vec<&[f64]> = queries.iter().map(|v| v.as_slice()).collect();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
                .install(|| (max_dots(&rows, s, &q), min_corrections(&inverse, &excess, s, &q)))
        };
        let one = run(1);
        assert_eq!(one, run(4));
        for (j, query) in q.iter().enumerate() {
            let mut best = f64::INFINITY;
            for (inv, &exc) in inverse.chunks(s).zip(&excess) {
                let ratio = query.iter().zip(inv).filter(|(_, &i)| i > 0.0).map(|(&b, &i)| b * i)
                    .fold(f64::INFINITY, |m, r| if r < m { r } else { m });
                if exc * ratio < best {
                    best = exc * ratio;
                }
            }
            assert_eq!(best.to_bits(), one.1[j].to_bits());
        }
    }

    #[test]
    fn batched_kernels_equal_single_queries_for_any_size() {
        // More rows than 4 chunks: the threaded path must give the sequential path's answers.
        let s = 3;
        let rows: Vec<f64> = (0..(5 * CHUNK + 17) * s).map(|i| ((i * 7919) % 1013) as f64 / 101.0).collect();
        let q1 = [0.2, 0.3, 0.5];
        let q2 = [1.0, 0.0, 0.0];
        let batched = max_dots(&rows, s, &[&q1, &q2]);
        for (q, b) in [&q1, &q2].iter().zip(&batched) {
            let mut best = (f64::NEG_INFINITY, 0);
            for (k, r) in rows.chunks(s).enumerate() {
                let x = dot(r, *q);
                if x > best.0 {
                    best = (x, k);
                }
            }
            assert_eq!(best, *b);
        }
    }
}
