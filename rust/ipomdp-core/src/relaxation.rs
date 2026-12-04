// ABSOLUTE PATH: rust/ipomdp-core/src/relaxation.rs
// ==============================================================================
// AN UPPER BOUND OF V* BY INFORMATION RELAXATION OVER A FINITE BELIEF GRAPH, RUST CORE
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Role and method: src/ipomdp/domain/bounds.py, section 5, holds the design (why the sawtooth stalls on the folds,
//    why revealing an extra symbol y = reveal(a, history) on every transition gives V*_relaxed >= V*, why the
//    histories make the past readable in the standard form, and the certification of merged beliefs). This file is
//    that algorithm, step for step as in the numpy implementation of tag python-final:
//    - relaxation_histories enumerates the histories (the last memory + 1 states) reachable from the roots' supports,
//      in the numpy code's order (roots first, then a last-in-first-out queue, successors in increasing state);
//    - bounds.py computes the labels reveal(a, history) in Python (the reveal rule is a Python function of the
//      experiment) and passes them here as an |A| x |X| table;
//    - revealed_upper_bound enumerates the relaxed beliefs breadth first from the roots, merging beliefs that agree
//      after rounding to `rounding` (numpy's round-half-to-even), runs value iteration from max R / (1 - gamma)
//      until the largest change is below 1e-10, and adds the merge slack (span / 2) delta / (1 - gamma).
// 2. What changed for speed and memory:
//    - Beliefs over the histories are stored sparse (index, value), not as dense rows: the level-1 delay-2 graph
//      (373,458 beliefs) took about 5 GB dense in numpy.
//    - The merge index keys a 128-bit digest of the rounded belief (two SipHash-1-3 passes with different salts) and
//      verifies every hit against the stored belief's rounding, so a digest collision raises instead of merging two
//      different beliefs (as the numpy code did with its blake2b digests).
//    - Each level's successor beliefs are computed on parallel threads, then inserted in the numpy code's order
//      (action, revealed symbol, observation, parent), so the numbering and every merge decision are independent of
//      the thread count. Value iteration runs its rows in parallel (each row reads only the previous iterate).
// 3. Not bit-identical to numpy: the sums run in another order (sparse rows here, BLAS and pairwise sums there), so
//    a belief whose rounding sits on a boundary can merge differently; the bound is certified either way, and the
//    migration report compares the bounds and graph sizes.
// ==============================================================================

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use rayon::prelude::*;

use crate::pomdp::FinitePOMDP;

/// The relaxed bound (bounds.py, RelaxedBound).
#[derive(Clone, Debug)]
pub struct RelaxedBound {
    /// The bound at b0, merge slack included.
    pub upper: f64,
    /// The bound at every root (b0 first), slack included.
    pub root_values: Vec<f64>,
    /// Every enumerated belief's marginal over the original states, K x S row-major.
    pub beliefs: Vec<f64>,
    /// An upper bound of V* at each of those marginals, slack included.
    pub values: Vec<f64>,
    pub merge_slack: f64,
}

/// Histories (memory + 1 states, oldest first) reachable from the roots' supports, in the numpy code's order
/// (section 1); X x (memory + 1), row-major.
pub fn relaxation_histories(model: &FinitePOMDP, starts: &[f64], memory: usize) -> Result<Vec<usize>, String> {
    let s_n = model.num_states;
    if memory < 1 {
        return Err(format!("memory must be >= 1, got {memory}"));
    }
    if starts.is_empty() || starts.len() % s_n != 0 {
        return Err(format!("the roots must be beliefs over {s_n} states"));
    }
    let successors: Vec<Vec<usize>> = (0..s_n).map(|c| (0..s_n)
        .filter(|&c2| (0..model.num_actions).any(|a| model.t(a, c)[c2] > 0.0)).collect()).collect();
    let mut index: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut order: Vec<Vec<usize>> = Vec::new();
    let mut queue: Vec<Vec<usize>> = Vec::new();
    for start in starts.chunks(s_n) {
        for (c, &p) in start.iter().enumerate() {
            if p > 0.0 {
                let h = vec![c; memory + 1];
                if !index.contains_key(&h) {
                    index.insert(h.clone(), order.len());
                    order.push(h.clone());
                    queue.push(h);
                }
            }
        }
    }
    while let Some(h) = queue.pop() {
        for &c2 in &successors[h[memory]] {
            let mut h2 = h[1..].to_vec();
            h2.push(c2);
            if !index.contains_key(&h2) {
                index.insert(h2.clone(), order.len());
                order.push(h2.clone());
                queue.push(h2);
            }
        }
    }
    Ok(order.into_iter().flatten().collect())
}

/// Sparse beliefs over the histories, stored flat.
struct Store {
    offsets: Vec<usize>,
    index: Vec<u32>,
    value: Vec<f64>,
}

impl Store {
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    fn get(&self, j: usize) -> (&[u32], &[f64]) {
        let (lo, hi) = (self.offsets[j], self.offsets[j + 1]);
        (&self.index[lo..hi], &self.value[lo..hi])
    }

    fn push(&mut self, index: &[u32], value: &[f64]) {
        self.index.extend_from_slice(index);
        self.value.extend_from_slice(value);
        self.offsets.push(self.index.len());
    }
}

/// The rounded belief (index, round_half_even(v / rounding)) without its zero entries: two dense rows round to the
/// same integers exactly when these lists are equal.
fn rounded(index: &[u32], value: &[f64], rounding: f64) -> Vec<(u32, i64)> {
    index.iter().zip(value).filter_map(|(&x, &v)| {
        let r = (v / rounding).round_ties_even() as i64;
        (r != 0).then_some((x, r))
    }).collect()
}

fn digest(key: &[(u32, i64)]) -> u128 {
    let mut first = DefaultHasher::new();
    key.hash(&mut first);
    let mut second = DefaultHasher::new();
    0x5245_4c41_5845_4421u64.hash(&mut second);
    key.hash(&mut second);
    ((first.finish() as u128) << 64) | second.finish() as u128
}

/// L1 distance of two sparse beliefs (sorted indices).
fn l1(a: (&[u32], &[f64]), b: (&[u32], &[f64])) -> f64 {
    let (mut i, mut j, mut total) = (0, 0, 0.0);
    while i < a.0.len() || j < b.0.len() {
        if j >= b.0.len() || (i < a.0.len() && a.0[i] < b.0[j]) {
            total += a.1[i].abs();
            i += 1;
        } else if i >= a.0.len() || b.0[j] < a.0[i] {
            total += b.1[j].abs();
            j += 1;
        } else {
            total += (a.1[i] - b.1[j]).abs();
            i += 1;
            j += 1;
        }
    }
    total
}

/// A candidate successor belief, prepared on a worker thread.
struct Candidate {
    parent: usize,
    probability: f64,
    index: Vec<u32>,
    value: Vec<f64>,
    key: Vec<(u32, i64)>,
    digest: u128,
}

struct Enumeration {
    store: Store,
    lookup: HashMap<u128, u32>,
    merge: f64,
    rounding: f64,
    max_beliefs: usize,
}

impl Enumeration {
    /// The index of the belief (merged or new) and whether it is new.
    fn insert(&mut self, c: &Candidate) -> Result<(usize, bool), String> {
        if let Some(&j) = self.lookup.get(&c.digest) {
            let j = j as usize;
            let stored = self.store.get(j);
            if rounded(stored.0, stored.1, self.rounding) != c.key {
                return Err("belief digest collision".into());
            }
            self.merge = self.merge.max(l1(stored, (&c.index, &c.value)));
            return Ok((j, false));
        }
        let j = self.store.len();
        if j >= self.max_beliefs {
            return Err(format!("the relaxed belief graph exceeds {} beliefs", self.max_beliefs));
        }
        self.lookup.insert(c.digest, j as u32);
        self.store.push(&c.index, &c.value);
        Ok((j, true))
    }
}

/// V*_relaxed at the roots (b0 first) when the agent also observes labels[a, x] on arriving at history x (section 1).
/// `histories` is relaxation_histories(model, starts, memory); `labels` is |A| x |X| row-major.
#[allow(clippy::too_many_arguments)]
pub fn revealed_upper_bound(model: &FinitePOMDP, histories: &[usize], memory: usize, labels: &[i64], starts: &[f64],
                            rounding: f64, max_beliefs: usize) -> Result<RelaxedBound, String> {
    let (a_n, s_n, o_n, gamma) = (model.num_actions, model.num_states, model.num_observations, model.discount);
    let width = memory + 1;
    if histories.is_empty() || histories.len() % width != 0 || histories.iter().any(|&c| c >= s_n) {
        return Err("the histories must be rows of memory + 1 states".into());
    }
    if !(rounding > 0.0 && rounding.is_finite()) {
        return Err(format!("rounding must be positive and finite, got {rounding}"));
    }
    let x_n = histories.len() / width;
    if x_n > u32::MAX as usize || labels.len() != a_n * x_n {
        return Err(format!("labels must be |A| x |X| = {a_n} x {x_n}, got {} entries", labels.len()));
    }
    let rows: Vec<&[usize]> = histories.chunks(width).collect();
    let position: HashMap<&[usize], usize> = rows.iter().enumerate().map(|(x, &h)| (h, x)).collect();
    let last: Vec<usize> = rows.iter().map(|h| h[memory]).collect();
    let state_successors: Vec<Vec<usize>> = (0..s_n).map(|c| (0..s_n)
        .filter(|&c2| (0..a_n).any(|a| model.t(a, c)[c2] > 0.0)).collect()).collect();
    // The augmented successors of every history, in increasing next state.
    let mut successors: Vec<Vec<u32>> = Vec::with_capacity(x_n);
    for h in &rows {
        let mut next = Vec::with_capacity(state_successors[h[memory]].len());
        for &c2 in &state_successors[h[memory]] {
            let mut h2 = h[1..].to_vec();
            h2.push(c2);
            let x2 = *position.get(h2.as_slice()).ok_or("a successor history was not enumerated")?;
            next.push(x2 as u32);
        }
        successors.push(next);
    }
    let symbols: Vec<Vec<i64>> = (0..a_n).map(|a| {
        let mut ys: Vec<i64> = labels[a * x_n..(a + 1) * x_n].to_vec();
        ys.sort_unstable();
        ys.dedup();
        ys
    }).collect();

    let mut graph = Enumeration { store: Store { offsets: vec![0], index: Vec::new(), value: Vec::new() },
                                  lookup: HashMap::new(), merge: 0.0, rounding, max_beliefs };
    // Roots: each start's mass on the constant history of its state.
    let mut roots = Vec::new();
    let mut frontier = Vec::new();
    for start in starts.chunks(s_n) {
        let mut entries: Vec<(u32, f64)> = start.iter().enumerate().filter(|(_, &p)| p > 0.0)
            .map(|(c, &p)| (position[vec![c; width].as_slice()] as u32, p)).collect();
        entries.sort_by_key(|e| e.0);
        let index: Vec<u32> = entries.iter().map(|e| e.0).collect();
        let value: Vec<f64> = entries.iter().map(|e| e.1).collect();
        let key = rounded(&index, &value, rounding);
        let digest = digest(&key);
        let (j, fresh) = graph.insert(&Candidate { parent: 0, probability: 1.0, index, value, key, digest })?;
        roots.push(j);
        if fresh {
            frontier.push(j);
        }
    }
    frontier.sort_unstable();
    frontier.dedup();
    let mut edges: Vec<Vec<(u32, u32, f64)>> = vec![Vec::new(); a_n];
    while !frontier.is_empty() {
        let mut fresh = Vec::new();
        for a in 0..a_n {
            // b T_a on the histories, every parent of the level on a worker thread.
            let store = &graph.store;
            let moved: Vec<(Vec<u32>, Vec<f64>)> = frontier.par_iter().map_init(
                || (vec![0.0f64; x_n], Vec::<u32>::new()),
                |(dense, touched), &j| {
                    let (index, value) = store.get(j);
                    for (&x, &p) in index.iter().zip(value) {
                        let t = model.t(a, last[x as usize]);
                        for &x2 in &successors[x as usize] {
                            let w = t[last[x2 as usize]];
                            if w != 0.0 {
                                if dense[x2 as usize] == 0.0 {
                                    touched.push(x2);
                                }
                                dense[x2 as usize] += p * w;
                            }
                        }
                    }
                    touched.sort_unstable();
                    touched.dedup();
                    let out_index = touched.clone();
                    let out_value: Vec<f64> = touched.iter().map(|&x2| dense[x2 as usize]).collect();
                    for &x2 in touched.iter() {
                        dense[x2 as usize] = 0.0;
                    }
                    touched.clear();
                    (out_index, out_value)
                }).collect();
            for &y in &symbols[a] {
                for o in 0..o_n {
                    let candidates: Vec<Option<Candidate>> = frontier.par_iter().zip(moved.par_iter())
                        .map(|(&parent, (index, value))| {
                            let mut ci = Vec::new();
                            let mut cv = Vec::new();
                            for (&x2, &v) in index.iter().zip(value) {
                                if labels[a * x_n + x2 as usize] == y {
                                    let joint = v * model.o(a, last[x2 as usize])[o];
                                    if joint != 0.0 {
                                        ci.push(x2);
                                        cv.push(joint);
                                    }
                                }
                            }
                            let probability: f64 = cv.iter().sum();
                            if !(probability > 0.0) {
                                return None;
                            }
                            cv.iter_mut().for_each(|v| *v /= probability);
                            let key = rounded(&ci, &cv, rounding);
                            let digest = digest(&key);
                            Some(Candidate { parent, probability, index: ci, value: cv, key, digest })
                        }).collect();
                    for c in candidates.into_iter().flatten() {
                        let (child, new) = graph.insert(&c)?;
                        if new {
                            fresh.push(child);
                        }
                        edges[a].push((c.parent as u32, child as u32, c.probability));
                    }
                }
            }
        }
        frontier = fresh;
    }
    let k_n = graph.store.len();
    // Per-action transition rows of the belief graph, duplicates summed (sorted by parent, then child).
    let step: Vec<(Vec<usize>, Vec<u32>, Vec<f64>)> = edges.into_iter().map(|mut list| {
        list.sort_by_key(|e| (e.0, e.1));
        let mut offsets = vec![0usize; k_n + 1];
        let mut cols: Vec<u32> = Vec::with_capacity(list.len());
        let mut data: Vec<f64> = Vec::with_capacity(list.len());
        let mut previous: Option<(u32, u32)> = None;
        for (p, c, w) in list {
            if previous == Some((p, c)) {
                *data.last_mut().expect("a previous entry") += w;
            } else {
                cols.push(c);
                data.push(w);
                offsets[p as usize + 1] += 1;
                previous = Some((p, c));
            }
        }
        for i in 0..k_n {
            offsets[i + 1] += offsets[i];
        }
        (offsets, cols, data)
    }).collect();
    let last_state: &[usize] = &last;
    let store = &graph.store;
    let reward: Vec<f64> = (0..k_n).into_par_iter().flat_map_iter(|j| {
        let (index, value) = store.get(j);
        (0..a_n).map(move |a| index.iter().zip(value)
            .map(|(&x, &v)| v * model.r(a, last_state[x as usize])).sum::<f64>())
    }).collect();
    let r_max = model.reward.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let r_min = model.reward.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut value = vec![r_max / (1.0 - gamma); k_n];
    let mut next = vec![0.0; k_n];
    let mut converged = false;
    for _ in 0..1_000_000 {
        next.par_iter_mut().enumerate().for_each(|(i, out)| {
            *out = (0..a_n).map(|a| {
                let (offsets, cols, data) = &step[a];
                let future: f64 = (offsets[i]..offsets[i + 1]).map(|e| data[e] * value[cols[e] as usize]).sum();
                reward[i * a_n + a] + gamma * future
            }).fold(f64::NEG_INFINITY, f64::max);
        });
        let change = next.iter().zip(&value).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        std::mem::swap(&mut value, &mut next);
        if change < 1e-10 {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err("value iteration on the relaxed belief graph did not converge".into());
    }
    let span = (r_max - r_min) / (1.0 - gamma);
    let slack = span / 2.0 * graph.merge / (1.0 - gamma);
    let mut beliefs = vec![0.0; k_n * s_n];
    for j in 0..k_n {
        let (index, v) = graph.store.get(j);
        for (&x, &p) in index.iter().zip(v) {
            beliefs[j * s_n + last[x as usize]] += p;
        }
    }
    let values: Vec<f64> = value.iter().map(|v| v + slack).collect();
    let root_values: Vec<f64> = roots.iter().map(|&j| values[j]).collect();
    Ok(RelaxedBound { upper: root_values[0], root_values, beliefs, values, merge_slack: slack })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiger::build_tiger;

    #[test]
    fn an_empty_revelation_gives_the_tiger_optimum_and_the_state_gives_full_observability() {
        let tiger = build_tiger();
        let b0 = tiger.initial_belief.clone();
        let histories = relaxation_histories(&tiger, &b0, 1).unwrap();
        let x_n = histories.len() / 2;
        let nothing = vec![0i64; tiger.num_actions * x_n];
        let bound = revealed_upper_bound(&tiger, &histories, 1, &nothing, &b0, 1e-10, 1_000_000).unwrap();
        assert!((bound.upper - 19.3713).abs() < 1e-3, "{}", bound.upper);
        // Revealing the arrival state: the fully observable value, 10 / (1 - 0.95) - 0.95 ... from b0 the agent first
        // listens once (it learns the state), then opens the treasure door forever: -1 + 0.95 * 10 / 0.05 = 189.
        let state: Vec<i64> = (0..tiger.num_actions).flat_map(|_| (0..x_n).map(|x| histories[x * 2 + 1] as i64))
            .collect();
        let bound = revealed_upper_bound(&tiger, &histories, 1, &state, &b0, 1e-10, 1_000_000).unwrap();
        assert!((bound.upper - 189.0).abs() < 1e-6, "{}", bound.upper);
    }

    #[test]
    fn a_cap_on_beliefs_raises() {
        let tiger = build_tiger();
        let b0 = tiger.initial_belief.clone();
        let histories = relaxation_histories(&tiger, &b0, 1).unwrap();
        let nothing = vec![0i64; tiger.num_actions * histories.len() / 2];
        assert!(revealed_upper_bound(&tiger, &histories, 1, &nothing, &b0, 1e-10, 5).is_err());
    }
}
