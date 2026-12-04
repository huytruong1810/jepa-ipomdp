// ABSOLUTE PATH: rust/ipomdp-core/src/solver.rs
// ==============================================================================
// EXACT POMDP VALUE ITERATION (ALPHA VECTORS + INCREMENTAL PRUNING), RUST CORE
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Role: the exact benchmark of the canonical Tiger (V_h for every horizon, V* certified), and the exact solver of
//    the small level-0 problems of the interactive hierarchy. src/ipomdp/domain/solver.py is a thin wrapper over this
//    file and keeps the design notes of the method in its header; the algorithm is the torch solver's of tag
//    python-final, step for step:
//    - V_h(b) = max_{alpha in Gamma_h} alpha . b (Sondik 1971); every vector carries the first action of its plan;
//      Gamma_1 = {R(., a)}, pruned.
//    - Backup by incremental pruning (Cassandra, Littman & Zhang 1997):
//         Gamma_{a,o} = { R(., a) / |O| + gamma M_{a,o} alpha },   M_{a,o}[s, s'] = T(s' | s, a) O(o | s', a),
//         Gamma_a = prune( ... prune(Gamma_{a,o1} (+) Gamma_{a,o2}) ... (+) Gamma_{a,o|O|} ),
//         Gamma_{h+1} = prune( union_a Gamma_a ).
//      The actions are independent until the union, so they are backed up on parallel threads; the result does not
//      depend on the thread count (each action's chain is sequential).
// 2. epsilon-pruning with a proven error (Lark's filter; White 1991, Cassandra 1998): prune(Gamma, eps) keeps
//    W subset of Gamma with V_Gamma - eps <= V_W <= V_Gamma everywhere:
//    a) exact duplicates keep their first occurrence; pointwise-dominated vectors go (index tie-break, so two equal
//       vectors never remove each other);
//    b) W is seeded with the maximiser at every seed belief (each maximiser is on the envelope). The seed beliefs are
//       an input (SeedBeliefs): src/ipomdp/domain/solver.py passes the torch solver's, the simplex vertices and 256
//       Dirichlet(1) draws of numpy's default_rng(0). They change only which LPs are solved, never the guarantee;
//       but an eps-pruned set is not unique, and the set an extraction keeps defines a problem downstream: the
//       level-0 controller of the interactive hierarchy is the pruned envelope of an HSVI lower bound
//       (policy_graph.rs, stationary_graph), and a keyed stream of this crate kept 16 of the 17 vectors the torch
//       solver kept there, which changed the level-1 fold from 26 to 24 states. With numpy's draws the Rust prune
//       keeps the torch solver's 17, and the folds are the torch solver's bit for bit (migration report);
//    c) each remaining candidate is tested against W only by the witness LP (lp.rs). It is discarded when the LP's
//       UPPER bound is at most eps, so its true margin is at most eps whatever the LP's round-off (lp.rs, section 3);
//       otherwise the best remaining candidate at the witness belief joins W and the candidate is re-examined later.
//       Testing against W, which only grows, and not against the survivors keeps the errors from chaining.
//    One backup makes |O| projection prunes, |O| - 1 cross-sum prunes and one union prune per action, so
//    ||B~V - BV||_inf <= 2 |O| eps.
// 3. Certified infinite horizon: with V~_n = B~ V~_{n-1} and e = 2 |O| eps,
//       || V* - V~_n ||_inf <= (gamma || V~_n - V~_{n-1} ||_inf + e) / (1 - gamma),
//    and the sup-norm distance is computed exactly by one LP per vector and direction, reported as the LP's upper
//    bound, so the stopping bound is a proof up to the round-off of dot products (lp.rs, section 3). The torch
//    solver's statement was weaker: its HiGHS LPs were accurate to a feasibility tolerance of 1e-7.
// 4. Evaluation of a set at many beliefs (best_vectors): one pass over the K vectors per belief, beliefs on parallel
//    threads. Nothing of size B x K is ever allocated, so the torch solver's row blocks (a 51,200 x 49,909 product is
//    20 GB) are no longer needed. Ties go to the first maximiser.
//    - Tiles (2026-12-04, migration phase 5): the beliefs are taken BELIEF_TILE at a time, transposed into a small
//      block, and every vector is read once per tile and dotted with the tile's beliefs side by side (independent
//      accumulators, which also hide the latency of the additions). Each dot product still accumulates its S
//      products in index order from -0.0, exactly as `dot` (the Sum of f64) does, so values and maximisers equal the
//      one-belief loop of best_vector bit for bit (tested). Measured on the level-1 Interactive Tiger benchmark
//      (50,898 vectors x 51,200 beliefs x 26 states, 4 threads): 11.4 s per pass before the tiles.
//    - Several sets at once (best_in_sets): the per-action sets of Q* (or of a lower bound) and the value set are
//      evaluated in ONE pass over all their vectors per tile, giving the value and the first maximiser of every set
//      at every belief. q_values, the greedy actions of the analysis agents and the span bounds
//      (src/ipomdp/interpretability/error_bounds.py) read it; error_bounds made about ten separate passes before.
// ==============================================================================

use std::cmp::Ordering;

use rayon::prelude::*;

use crate::lp::{game_value, GameValue};
use crate::pomdp::FinitePOMDP;

/// Pruning epsilon of the "exact" solves: Tiger values are O(10^2), so 1e-9 is about 1e-11 relative, above the
/// round-off of a backup and far below anything that changes a decision; over any horizon it adds at most
/// 2 |O| 1e-9 / (1 - gamma) = 8e-8 on the canonical Tiger.
pub const EXACT_PRUNE_EPSILON: f64 = 1e-9;
/// Rows of a seed belief may miss 1 by this much (numpy normalises a Dirichlet draw by one multiplication).
const SEED_BELIEF_ATOL: f64 = 1e-9;

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A piecewise-linear convex value function V(b) = max_k vectors[k] . b; every vector is tagged with the first
/// action of its conditional plan.
#[derive(Clone, Debug, PartialEq)]
pub struct AlphaSet {
    pub num_states: usize,
    /// K x S, row-major.
    pub vectors: Vec<f64>,
    pub actions: Vec<usize>,
}

impl AlphaSet {
    pub fn new(num_states: usize, vectors: Vec<f64>, actions: Vec<usize>) -> Result<Self, String> {
        if num_states == 0 || vectors.len() != actions.len() * num_states {
            return Err(format!("an alpha-vector set needs K x S vectors for its K actions; got {} entries, {} \
                                actions, S = {num_states}", vectors.len(), actions.len()));
        }
        if vectors.iter().any(|v| !v.is_finite()) {
            return Err("alpha vectors contain non-finite entries".into());
        }
        Ok(AlphaSet { num_states, vectors, actions })
    }

    pub fn len(&self) -> usize {
        self.actions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    #[inline]
    pub fn row(&self, k: usize) -> &[f64] {
        &self.vectors[k * self.num_states..(k + 1) * self.num_states]
    }

    /// (V(b), index of the first maximiser).
    pub fn best(&self, belief: &[f64]) -> (f64, usize) {
        best_vector(&self.vectors, self.num_states, belief)
    }

    fn subset(&self, keep: &[usize]) -> AlphaSet {
        let mut vectors = Vec::with_capacity(keep.len() * self.num_states);
        for &k in keep {
            vectors.extend_from_slice(self.row(k));
        }
        AlphaSet { num_states: self.num_states, vectors, actions: keep.iter().map(|&k| self.actions[k]).collect() }
    }
}

/// (max_k vectors[k] . b, first maximiser) for one belief.
pub fn best_vector(vectors: &[f64], num_states: usize, belief: &[f64]) -> (f64, usize) {
    let mut best = (f64::NEG_INFINITY, 0usize);
    for (k, v) in vectors.chunks(num_states).enumerate() {
        let x = dot(v, belief);
        if x > best.0 {
            best = (x, k);
        }
    }
    best
}

/// Values and first maximisers at B beliefs (B x S, row-major), beliefs on parallel threads (section 4).
pub fn best_vectors(vectors: &[f64], num_states: usize, beliefs: &[f64]) -> Result<(Vec<f64>, Vec<usize>), String> {
    best_in_sets(&[vectors], num_states, beliefs)
}

/// Beliefs evaluated side by side in one pass over the vectors (section 4).
const BELIEF_TILE: usize = 8;

/// The value and the first maximiser (an index into its own set) of every set at every belief, in one pass over all
/// the sets' vectors per tile of beliefs (section 4). `sets[g]` is K_g x S, row-major, K_g >= 1; beliefs are B x S.
/// Returns B x G values and B x G maximisers, row-major. Equal bit for bit to best_vector on each set.
pub fn best_in_sets(sets: &[&[f64]], num_states: usize, beliefs: &[f64])
                    -> Result<(Vec<f64>, Vec<usize>), String> {
    if num_states == 0 || sets.is_empty() || beliefs.len() % num_states != 0 {
        return Err(format!("best_in_sets: {} sets and {} belief entries for S = {num_states}", sets.len(),
                           beliefs.len()));
    }
    for (g, set) in sets.iter().enumerate() {
        if set.is_empty() || set.len() % num_states != 0 {
            return Err(format!("best_in_sets: set {g} has {} entries, not K x S with K >= 1 and S = {num_states}",
                               set.len()));
        }
    }
    let groups = sets.len();
    let per_tile: Vec<(Vec<f64>, Vec<usize>)> = beliefs.par_chunks(BELIEF_TILE * num_states)
        .map(|tile| best_in_sets_tile(sets, num_states, tile))
        .collect();
    let mut values = Vec::with_capacity(beliefs.len() / num_states * groups);
    let mut maximisers = Vec::with_capacity(values.capacity());
    for (v, k) in per_tile {
        values.extend(v);
        maximisers.extend(k);
    }
    Ok((values, maximisers))
}

/// best_in_sets for one tile of n <= BELIEF_TILE beliefs: n x G values and maximisers.
fn best_in_sets_tile(sets: &[&[f64]], num_states: usize, tile: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let n = tile.len() / num_states;
    // transposed[s * BELIEF_TILE + j] = belief j's entry s; the rows past n stay 0 and are never read out.
    let mut transposed = vec![0.0f64; num_states * BELIEF_TILE];
    for (j, belief) in tile.chunks_exact(num_states).enumerate() {
        for (s, &x) in belief.iter().enumerate() {
            transposed[s * BELIEF_TILE + j] = x;
        }
    }
    let groups = sets.len();
    let mut values = vec![0.0f64; n * groups];
    let mut maximisers = vec![0usize; n * groups];
    for (g, set) in sets.iter().enumerate() {
        let mut best = [f64::NEG_INFINITY; BELIEF_TILE];
        let mut best_k = [0usize; BELIEF_TILE];
        for (k, vector) in set.chunks_exact(num_states).enumerate() {
            // -0.0 and index order over s: the Sum of f64 that `dot` uses, so every dot product is dot's bit for bit.
            let mut acc = [-0.0f64; BELIEF_TILE];
            for (s, &a) in vector.iter().enumerate() {
                let column = &transposed[s * BELIEF_TILE..(s + 1) * BELIEF_TILE];
                for j in 0..BELIEF_TILE {
                    acc[j] += a * column[j];
                }
            }
            for j in 0..BELIEF_TILE {
                if acc[j] > best[j] {
                    best[j] = acc[j];
                    best_k[j] = k;
                }
            }
        }
        for j in 0..n {
            values[j * groups + g] = best[j];
            maximisers[j * groups + g] = best_k[j];
        }
    }
    (values, maximisers)
}

/// Lexicographic order of two rows; -0.0 equals 0.0 (as numpy's unique compares them), and no entry is NaN.
fn compare_rows(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        match x.partial_cmp(y).expect("finite alpha vectors") {
            Ordering::Equal => continue,
            other => return other,
        }
    }
    Ordering::Equal
}

/// The beliefs whose maximisers seed W in every prune (section 2b), validated once.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedBeliefs {
    pub num_states: usize,
    /// n x S, row-major.
    pub beliefs: Vec<f64>,
}

impl SeedBeliefs {
    pub fn new(num_states: usize, beliefs: Vec<f64>) -> Result<Self, String> {
        if num_states == 0 || beliefs.is_empty() || beliefs.len() % num_states != 0 {
            return Err(format!("seed beliefs need n >= 1 rows of S = {num_states} entries, got {} entries",
                               beliefs.len()));
        }
        for (i, row) in beliefs.chunks(num_states).enumerate() {
            let sum: f64 = row.iter().sum();
            if row.iter().any(|v| !v.is_finite() || *v < 0.0) || (sum - 1.0).abs() > SEED_BELIEF_ATOL {
                return Err(format!("seed belief {i} is not a belief: {row:?}"));
            }
        }
        Ok(SeedBeliefs { num_states, beliefs })
    }
}

/// Test seeds: the simplex vertices and 256 Dirichlet(1) draws of a keyed stream (the Python layer passes numpy's).
#[cfg(test)]
pub(crate) fn test_seed_beliefs(num_states: usize) -> SeedBeliefs {
    let mut beliefs = Vec::new();
    for s in 0..num_states {
        beliefs.extend((0..num_states).map(|t| if s == t { 1.0 } else { 0.0 }));
    }
    let mut rng = crate::rng::Rng::from_key(&[0x0053_4545_4442_454c, num_states as u64]);
    for _ in 0..256 {
        beliefs.extend(rng.dirichlet(1.0, num_states).expect("Dirichlet(1) cannot underflow"));
    }
    SeedBeliefs::new(num_states, beliefs).expect("valid test seeds")
}

/// The witness LP of `candidate` against the rows of `envelope` (K x S): max_b min_k (candidate - w_k) . b.
pub fn witness(candidate: &[f64], envelope: &[f64], num_states: usize) -> Result<GameValue, String> {
    let mut rows = Vec::with_capacity(envelope.len());
    for w in envelope.chunks(num_states) {
        rows.extend(candidate.iter().zip(w).map(|(c, x)| c - x));
    }
    game_value(&rows, num_states)
}

/// epsilon-prunes a set (section 2): the kept subset W in original order, V_set - eps <= V_W <= V_set.
pub fn prune(set: &AlphaSet, epsilon: f64, seeds: &SeedBeliefs) -> Result<AlphaSet, String> {
    if !(epsilon >= 0.0 && epsilon.is_finite()) {
        return Err(format!("the pruning epsilon must be finite and >= 0, got {epsilon}"));
    }
    if set.is_empty() {
        return Err("cannot prune an empty alpha-vector set".into());
    }
    if seeds.num_states != set.num_states {
        return Err(format!("seed beliefs over {} states for a set over {}", seeds.num_states, set.num_states));
    }
    let s = set.num_states;
    // a) Exact duplicates keep their first occurrence: sort by (row, index), keep the head of each run of equals.
    let mut order: Vec<usize> = (0..set.len()).collect();
    order.sort_by(|&i, &j| compare_rows(set.row(i), set.row(j)).then(i.cmp(&j)));
    let mut firsts: Vec<usize> = order.iter().enumerate()
        .filter(|&(pos, &i)| pos == 0 || compare_rows(set.row(order[pos - 1]), set.row(i)) != Ordering::Equal)
        .map(|(_, &i)| i).collect();
    firsts.sort_unstable();
    // a) Pointwise domination with an index tie-break: j removes i iff v_j >= v_i everywhere and (v_j > v_i
    //    somewhere or j < i).
    let keep: Vec<bool> = (0..firsts.len()).into_par_iter().map(|i| {
        let vi = set.row(firsts[i]);
        !(0..firsts.len()).any(|j| {
            if j == i {
                return false;
            }
            let vj = set.row(firsts[j]);
            vj.iter().zip(vi).all(|(a, b)| a >= b) && (j < i || vj.iter().zip(vi).any(|(a, b)| a > b))
        })
    }).collect();
    let kept: Vec<usize> = firsts.iter().zip(&keep).filter(|(_, &k)| k).map(|(&i, _)| i).collect();
    let pool = set.subset(&kept);
    // b) Seed W with the maximiser at every seed belief.
    let mut in_envelope = vec![false; pool.len()];
    for belief in seeds.beliefs.chunks(s) {
        in_envelope[pool.best(belief).1] = true;
    }
    // c) Lark's filter over the remaining candidates.
    let mut candidates: Vec<usize> = (0..pool.len()).filter(|&i| !in_envelope[i]).collect();
    let mut envelope_rows = Vec::new();
    while let Some(idx) = candidates.pop() {
        envelope_rows.clear();
        for k in (0..pool.len()).filter(|&k| in_envelope[k]) {
            envelope_rows.extend_from_slice(pool.row(k));
        }
        let lp = witness(pool.row(idx), &envelope_rows, s)?;
        if lp.upper <= epsilon {
            continue;
        }
        // The best of the remaining candidates (idx last) at the witness belief joins W; first maximiser on ties.
        let mut best = (f64::NEG_INFINITY, idx);
        for &k in candidates.iter().chain(std::iter::once(&idx)) {
            let x = dot(pool.row(k), &lp.belief);
            if x > best.0 {
                best = (x, k);
            }
        }
        in_envelope[best.1] = true;
        if best.1 != idx {
            let at = candidates.iter().position(|&k| k == best.1).expect("the best candidate is a candidate");
            candidates.remove(at);
            candidates.push(idx);
        }
    }
    let members: Vec<usize> = (0..pool.len()).filter(|&k| in_envelope[k]).collect();
    Ok(pool.subset(&members))
}

/// Gamma_1 = { R(., a) }, pruned.
pub fn initial_value_function(model: &FinitePOMDP, epsilon: f64, seeds: &SeedBeliefs) -> Result<AlphaSet, String> {
    let set = AlphaSet::new(model.num_states, model.reward.clone(), (0..model.num_actions).collect())?;
    prune(&set, epsilon, seeds)
}

/// Gamma_a for one action by incremental pruning (section 1).
fn action_backup(model: &FinitePOMDP, value_function: &AlphaSet, a: usize, epsilon: f64, seeds: &SeedBeliefs)
                 -> Result<AlphaSet, String> {
    let (s_n, o_n, gamma) = (model.num_states, model.num_observations, model.discount);
    let mut cross: Option<AlphaSet> = None;
    for o in 0..o_n {
        // projected_k[s] = R(s, a) / |O| + gamma sum_s' T(s' | s, a) O(o | s', a) alpha_k(s').
        let mut projected = Vec::with_capacity(value_function.len() * s_n);
        for alpha in value_function.vectors.chunks(s_n) {
            for s in 0..s_n {
                let t = model.t(a, s);
                let m: f64 = (0..s_n).map(|s2| alpha[s2] * (t[s2] * model.o(a, s2)[o])).sum();
                projected.push(model.r(a, s) / o_n as f64 + gamma * m);
            }
        }
        let count = projected.len() / s_n;
        let projected = prune(&AlphaSet::new(s_n, projected, vec![a; count])?, epsilon, seeds)?;
        cross = Some(match cross {
            None => projected,
            Some(left) => {
                let mut combined = Vec::with_capacity(left.len() * projected.len() * s_n);
                for u in left.vectors.chunks(s_n) {
                    for v in projected.vectors.chunks(s_n) {
                        combined.extend(u.iter().zip(v).map(|(x, y)| x + y));
                    }
                }
                let count = combined.len() / s_n;
                prune(&AlphaSet::new(s_n, combined, vec![a; count])?, epsilon, seeds)?
            }
        });
    }
    Ok(cross.expect("a POMDP has at least one observation"))
}

/// The per-action sets [Gamma_0, ..., Gamma_{|A|-1}] of Q(b, a) = b . R_a + gamma sum_o P(o | b, a) V(tau(b, a, o)),
/// each within (2 |O| - 1) eps of the exact backup; actions on parallel threads (section 1).
pub fn action_value_functions(model: &FinitePOMDP, value_function: &AlphaSet, epsilon: f64, seeds: &SeedBeliefs)
                              -> Result<Vec<AlphaSet>, String> {
    if value_function.num_states != model.num_states {
        return Err(format!("the value function has {} states, the model {}", value_function.num_states,
                           model.num_states));
    }
    (0..model.num_actions).into_par_iter().map(|a| action_backup(model, value_function, a, epsilon, seeds)).collect()
}

/// One backup Gamma_h -> Gamma_{h+1} = prune(union_a Gamma_a), within 2 |O| eps of the exact one.
pub fn backup(model: &FinitePOMDP, value_function: &AlphaSet, epsilon: f64, seeds: &SeedBeliefs)
              -> Result<AlphaSet, String> {
    let per_action = action_value_functions(model, value_function, epsilon, seeds)?;
    let mut vectors = Vec::new();
    let mut actions = Vec::new();
    for q in per_action {
        vectors.extend(q.vectors);
        actions.extend(q.actions);
    }
    prune(&AlphaSet::new(model.num_states, vectors, actions)?, epsilon, seeds)
}

/// The model with its discount replaced for a finite-horizon sum: (0, 1], so that the undiscounted finite-horizon
/// examples of Gmytrasiewicz & Doshi (2005) can be solved. Every infinite-horizon routine reads the model's own
/// discount, which FinitePOMDP::new keeps in (0, 1).
pub fn finite_horizon_model(model: &FinitePOMDP, discount: f64) -> Result<FinitePOMDP, String> {
    if !(discount > 0.0 && discount <= 1.0) {
        return Err(format!("a finite-horizon discount must lie in (0, 1], got {discount}"));
    }
    let mut m = model.clone();
    m.discount = discount;
    Ok(m)
}

/// [Gamma_1, ..., Gamma_horizon] at EXACT_PRUNE_EPSILON.
pub fn solve_finite_horizon(model: &FinitePOMDP, horizon: usize, seeds: &SeedBeliefs) -> Result<Vec<AlphaSet>, String> {
    if horizon < 1 {
        return Err(format!("horizon must be >= 1, got {horizon}"));
    }
    let mut value_functions = vec![initial_value_function(model, EXACT_PRUNE_EPSILON, seeds)?];
    while value_functions.len() < horizon {
        let next = backup(model, value_functions.last().expect("non-empty"), EXACT_PRUNE_EPSILON, seeds)?;
        value_functions.push(next);
    }
    Ok(value_functions)
}

/// Exact max_b (V_upper(b) - V_lower(b)): the largest LP upper bound over the vectors of `upper` (section 3).
pub fn max_difference(upper: &AlphaSet, lower: &AlphaSet) -> Result<f64, String> {
    if upper.num_states != lower.num_states || upper.is_empty() || lower.is_empty() {
        return Err("max_difference needs two non-empty sets over the same states".into());
    }
    let values: Result<Vec<f64>, String> = upper.vectors.par_chunks(upper.num_states)
        .map(|alpha| witness(alpha, &lower.vectors, upper.num_states).map(|g| g.upper)).collect();
    Ok(values?.into_iter().fold(f64::NEG_INFINITY, f64::max))
}

/// Exact || V_first - V_second ||_inf over the simplex (reported as the LPs' upper bounds).
pub fn sup_norm_distance(first: &AlphaSet, second: &AlphaSet) -> Result<f64, String> {
    Ok(max_difference(first, second)?.max(max_difference(second, first)?))
}

/// Value iteration stopped by a proven bound (section 3).
#[derive(Clone, Debug)]
pub struct InfiniteHorizonSolution {
    pub value_function: AlphaSet,
    pub iterations: usize,
    pub error_bound: f64,
}

/// Value iteration until the certified bound || V* - V~_n ||_inf <= tolerance (section 3).
pub fn solve_infinite_horizon(model: &FinitePOMDP, tolerance: f64, prune_epsilon: f64, max_iterations: usize,
                              seeds: &SeedBeliefs) -> Result<InfiniteHorizonSolution, String> {
    let gamma = model.discount;
    let backup_error = 2.0 * model.num_observations as f64 * prune_epsilon;
    if backup_error / (1.0 - gamma) >= tolerance {
        return Err(format!("prune_epsilon={prune_epsilon} alone contributes {:.3e} to the bound, which cannot meet \
                            tolerance={tolerance}", backup_error / (1.0 - gamma)));
    }
    let mut previous = initial_value_function(model, prune_epsilon, seeds)?;
    for iteration in 2..=max_iterations {
        let current = backup(model, &previous, prune_epsilon, seeds)?;
        let bound = (gamma * sup_norm_distance(&current, &previous)? + backup_error) / (1.0 - gamma);
        if bound <= tolerance {
            return Ok(InfiniteHorizonSolution { value_function: current, iterations: iteration, error_bound: bound });
        }
        previous = current;
    }
    Err(format!("value iteration did not reach tolerance {tolerance} within {max_iterations} iterations"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiger::build_tiger;

    /// V_h(b) by exhaustive belief-tree expectimax, independent of the alpha-vector code.
    fn expectimax(model: &FinitePOMDP, belief: &[f64], horizon: usize) -> f64 {
        if horizon == 0 {
            return 0.0;
        }
        let s = model.num_states;
        (0..model.num_actions).map(|a| {
            let mut q: f64 = (0..s).map(|i| belief[i] * model.r(a, i)).sum();
            let mut predicted = vec![0.0; s];
            model.predict(belief, a, &mut predicted);
            let mut probs = vec![0.0; model.num_observations];
            model.observation_distribution(&predicted, a, &mut probs);
            for (o, &p) in probs.iter().enumerate() {
                if p > 0.0 {
                    let mut next = vec![0.0; s];
                    model.update(&predicted, a, o, &mut next).unwrap();
                    q += model.discount * p * expectimax(model, &next, horizon - 1);
                }
            }
            q
        }).fold(f64::NEG_INFINITY, f64::max)
    }

    #[test]
    fn tiger_values_match_the_references_and_expectimax() {
        let tiger = build_tiger();
        let gammas = solve_finite_horizon(&tiger, 10, &test_seed_beliefs(2)).unwrap();
        let references = [(1, -1.0), (2, -1.95), (3, 2.3098), (4, 1.7955442187), (5, 2.7630961931),
                          (10, 6.6933684318)];
        for (h, v) in references {
            let got = gammas[h - 1].best(&[0.5, 0.5]).0;
            assert!((got - v).abs() < 1e-9, "V_{h}(b0) = {got}, reference {v}");
        }
        for h in 1..=5 {
            for i in 0..=10 {
                let p = i as f64 / 10.0;
                let b = [p, 1.0 - p];
                let (got, want) = (gammas[h - 1].best(&b).0, expectimax(&tiger, &b, h));
                assert!((got - want).abs() < 1e-9, "h {h}, p {p}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn prune_keeps_a_subset_within_epsilon() {
        let mut rng = crate::rng::Rng::from_key(&[4]);
        let vectors: Vec<f64> = (0..300 * 3).map(|_| rng.normal()).collect();
        let full = AlphaSet::new(3, vectors, (0..300).collect()).unwrap();
        for eps in [EXACT_PRUNE_EPSILON, 1e-2, 1.0] {
            let kept = prune(&full, eps, &test_seed_beliefs(3)).unwrap();
            for k in 0..kept.len() {
                assert_eq!(kept.row(k), full.row(kept.actions[k]), "kept vectors are input vectors");
            }
            let gap = sup_norm_distance(&full, &kept).unwrap();
            assert!((-1e-12..=eps + 1e-12).contains(&gap), "eps {eps}: gap {gap}");
        }
    }

    #[test]
    fn duplicates_and_dominated_vectors_go_first() {
        let set = AlphaSet::new(2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, -0.0, 1.0, 0.6, 0.6, 0.2, 0.2], (0..6).collect())
            .unwrap();
        let kept = prune(&set, EXACT_PRUNE_EPSILON, &test_seed_beliefs(2)).unwrap();
        assert_eq!(kept.actions, vec![0, 1, 4]);
        // Seeds over another number of states, or rows that are not beliefs, are refused.
        assert!(prune(&set, EXACT_PRUNE_EPSILON, &test_seed_beliefs(3)).is_err());
        assert!(SeedBeliefs::new(2, vec![0.5, 0.6]).is_err() && SeedBeliefs::new(2, vec![1.5, -0.5]).is_err());
    }

    #[test]
    fn infinite_horizon_certifies_the_tiger_optimum() {
        let tiger = build_tiger();
        let seeds = test_seed_beliefs(2);
        let solution = solve_infinite_horizon(&tiger, 0.01, 1e-6, 10_000, &seeds).unwrap();
        assert!(solution.error_bound <= 0.01);
        assert!((solution.value_function.best(&[0.5, 0.5]).0 - 19.3713).abs() < 0.01 + 5e-5);
        assert!(solve_infinite_horizon(&tiger, 1e-6, 1e-6, 10_000, &seeds).is_err());
    }

    /// Section 4: the tiled evaluation equals best_vector bit for bit, on every set, at every belief: partial tiles,
    /// one state, exact ties (duplicated vectors: the first maximiser), zero beliefs and negative entries.
    #[test]
    fn tiled_evaluation_equals_the_one_belief_loop_bit_for_bit() {
        let mut rng = crate::rng::Rng::from_key(&[0x7469_6c65, 5]);
        for &(num_states, num_beliefs) in &[(1usize, 3usize), (2, 8), (2, 17), (5, 9), (26, 61), (14, 1)] {
            let mut sets: Vec<Vec<f64>> = Vec::new();
            for &k in &[1usize, 7, 40] {
                let mut v: Vec<f64> = (0..k * num_states).map(|_| 200.0 * rng.uniform() - 100.0).collect();
                if k > 1 {
                    let first = v[..num_states].to_vec();
                    v[(k - 1) * num_states..].copy_from_slice(&first);     // an exact tie with vector 0
                }
                sets.push(v);
            }
            let mut beliefs = Vec::new();
            for i in 0..num_beliefs {
                if i % 5 == 4 {
                    beliefs.extend(std::iter::repeat_n(0.0, num_states));    // all products 0: the sign of zero
                } else {
                    beliefs.extend(rng.dirichlet(0.3, num_states).unwrap());
                }
            }
            let refs: Vec<&[f64]> = sets.iter().map(|s| s.as_slice()).collect();
            let (values, maximisers) = best_in_sets(&refs, num_states, &beliefs).unwrap();
            assert_eq!(values.len(), num_beliefs * sets.len());
            for (i, belief) in beliefs.chunks(num_states).enumerate() {
                for (g, set) in sets.iter().enumerate() {
                    let (v, k) = best_vector(set, num_states, belief);
                    assert_eq!(values[i * sets.len() + g].to_bits(), v.to_bits(), "S {num_states} belief {i} set {g}");
                    assert_eq!(maximisers[i * sets.len() + g], k);
                }
            }
            let (single, single_k) = best_vectors(&sets[2], num_states, &beliefs).unwrap();
            for i in 0..num_beliefs {
                assert_eq!(single[i].to_bits(), values[i * sets.len() + 2].to_bits());
                assert_eq!(single_k[i], maximisers[i * sets.len() + 2]);
            }
        }
        assert!(best_in_sets(&[&[1.0, 2.0, 3.0]], 2, &[0.5, 0.5]).is_err());
        assert!(best_in_sets(&[], 2, &[0.5, 0.5]).is_err());
        assert!(best_in_sets(&[&[]], 2, &[0.5, 0.5]).is_err());
    }
}
