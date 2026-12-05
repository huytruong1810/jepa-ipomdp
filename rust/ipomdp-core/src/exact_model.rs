// ABSOLUTE PATH: rust/ipomdp-core/src/exact_model.rs
// ==============================================================================
// THE EXACT SEARCH MODEL OF A FINITE POMDP (THE RUST CORE OF planning/search_model.py's ExactSearchModel)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. What it computes (search_model.py, sections 1-2): for a belief b, every action a and every observation o
//      R(b, a)     = sum_s b(s) R(s, a)
//      b^a         = predict(b, a)                                   (pomdp.rs, section 3)
//      tau(b, a, o) = b^a * O(o | ., a) / P(o | b, a),  P(o | b, a) = sum_s' b^a(s') O(o | s', a)
//      V(tau)      = max_k alpha_k . tau over the leaf vectors, 0 without them.
//    - P(o | b, a) is the normaliser of tau(b, a, o): the same products, summed in the same order as pomdp.rs's
//      update and observation_distribution, so a child equals the exact filter's posterior bit for bit.
//    - A zero-probability observation has weight 0 in every expectation; its child is the predicted distribution b^a,
//      so every child is a valid belief (the rule of the torch implementation this replaces). The filter itself
//      raises on such an observation: a trajectory never contains one.
//    - The leaf value is solver::best_vector, which equals AlphaVectorSet.value (solver::best_in_sets) bit for bit
//      (solver.rs, section 4); without vectors it is 0 (the zero-leaf searches of planner_budget.py).
// 2. One implementation, two drivers (migration 2026-12, phase 5):
//    - expand_batch serves ExactSearchModel.expand: the stepwise tree driven from Python (planning/mcts.py,
//      section 4) and every other caller of expand (tests, wrappers such as PrunedModel).
//    - The native search (tree.rs, section 4; BatchSearch::search_native) runs a whole search without returning to
//      Python and calls the same per-belief arithmetic (expand_row). With the same keyed streams (seed, search,
//      root) the two drivers build the same trees, so a native search equals the Python-driven one bit for bit
//      (tests/test_planner_and_agent.py and reports/2026-12-02_rust_migration/compare_exact_search.py check it).
// 3. Nodes: a native node holds its belief (S floats). The children of an expansion are computed anyway (their leaf
//    values need them), so the model keeps the kept ones: S floats per kept branch (16 bytes on Tiger).
// 4. Fail loudly: a belief that is not a distribution (a non-finite or negative entry, or a sum off 1 by more than
//    1e-9, pomdp.rs's tolerance) and leaf vectors of the wrong width or with non-finite entries are errors.
// ==============================================================================

use rayon::prelude::*;

use crate::pomdp::FinitePOMDP;
use crate::rng::Rng;
use crate::solver::{best_vector, best_vectors, dot};
use crate::tree::{NativeExpansion, NativeModel};

/// A belief's entries may miss 1 by this much (pomdp.rs, section 2: rows of products need the slack).
const BELIEF_ATOL: f64 = 1e-9;
/// expand_batch computes its rows on rayon's pool from this many child entries (N x |A| x |O| x S) on; below it the
/// pool's wake-up costs more than the rows (the tree's rule, tree.rs PARALLEL_MIN_BRANCHES). Results never depend
/// on the choice: rows are independent.
const PARALLEL_MIN_ENTRIES: usize = 32_768;

/// The exact model of a FinitePOMDP with optional leaf vectors (section 1).
#[derive(Clone, Debug)]
pub struct ExactBeliefModel {
    pub pomdp: FinitePOMDP,
    /// K x S leaf vectors, row-major; None gives every leaf the value 0.
    leaf: Option<Vec<f64>>,
}

/// The expansion of N beliefs (search_model.py, section 2), row-major: rewards N x |A|, probabilities and values
/// N x |A| x |O|, children N x |A| x |O| x S.
#[derive(Clone, Debug, Default)]
pub struct BatchExpansion {
    pub rewards: Vec<f64>,
    pub probs: Vec<f64>,
    pub children: Vec<f64>,
    pub values: Vec<f64>,
}

impl ExactBeliefModel {
    pub fn new(pomdp: FinitePOMDP, leaf: Option<Vec<f64>>) -> Result<Self, String> {
        if let Some(vectors) = &leaf {
            let s = pomdp.num_states;
            if vectors.is_empty() || vectors.len() % s != 0 {
                return Err(format!("leaf vectors must be K x S with K >= 1 and S = {s}; got {} entries",
                                   vectors.len()));
            }
            if vectors.iter().any(|v| !v.is_finite()) {
                return Err("leaf vectors contain non-finite entries".into());
            }
        }
        Ok(ExactBeliefModel { pomdp, leaf })
    }

    /// Section 4: a belief of S entries that is a probability distribution.
    pub fn check_belief(&self, belief: &[f64]) -> Result<(), String> {
        let s = self.pomdp.num_states;
        if belief.len() != s {
            return Err(format!("a belief has {s} entries, got {}", belief.len()));
        }
        if belief.iter().any(|p| !(p.is_finite() && *p >= 0.0)) {
            return Err(format!("a belief has a negative or non-finite entry: {belief:?}"));
        }
        let sum: f64 = belief.iter().sum();
        if (sum - 1.0).abs() > BELIEF_ATOL {
            return Err(format!("a belief must sum to 1 (within {BELIEF_ATOL}); this one sums to {sum}"));
        }
        Ok(())
    }

    /// Rewards (|A|), probabilities (|A| x |O|) and children (|A| x |O| x S) of one belief (section 1);
    /// `predicted` is scratch space of S entries.
    fn expand_row(&self, belief: &[f64], rewards: &mut [f64], probs: &mut [f64], children: &mut [f64],
                  predicted: &mut [f64]) {
        let (num_a, num_o, num_s) = (self.pomdp.num_actions, self.pomdp.num_observations, self.pomdp.num_states);
        for a in 0..num_a {
            rewards[a] = dot(&self.pomdp.reward[a * num_s..(a + 1) * num_s], belief);
            self.pomdp.predict(belief, a, predicted);
            for o in 0..num_o {
                let row = a * num_o + o;
                let child = &mut children[row * num_s..(row + 1) * num_s];
                let mut evidence = 0.0;
                for (s, (x, &p)) in child.iter_mut().zip(predicted.iter()).enumerate() {
                    *x = p * self.pomdp.o(a, s)[o];
                    evidence += *x;
                }
                if evidence > 0.0 {
                    child.iter_mut().for_each(|x| *x /= evidence);
                } else {
                    child.copy_from_slice(predicted);
                }
                probs[row] = evidence;
            }
        }
    }

    /// V(child): the best leaf vector's value, or 0 without vectors (section 1).
    #[inline]
    fn leaf_value(&self, child: &[f64]) -> f64 {
        match &self.leaf {
            None => 0.0,
            Some(vectors) => best_vector(vectors, self.pomdp.num_states, child).0,
        }
    }

    /// The expansion of N beliefs (N x S, row-major) for ExactSearchModel.expand (section 2). The leaf values are
    /// evaluated in one pass over the vectors per tile of children (solver::best_vectors), bit-equal to leaf_value.
    pub fn expand_batch(&self, beliefs: &[f64]) -> Result<BatchExpansion, String> {
        let (num_a, num_o, num_s) = (self.pomdp.num_actions, self.pomdp.num_observations, self.pomdp.num_states);
        if beliefs.is_empty() || beliefs.len() % num_s != 0 {
            return Err(format!("beliefs must be N x S with N >= 1 and S = {num_s}; got {} entries", beliefs.len()));
        }
        beliefs.chunks_exact(num_s).try_for_each(|b| self.check_belief(b))?;
        let n = beliefs.len() / num_s;
        let mut e = BatchExpansion { rewards: vec![0.0; n * num_a], probs: vec![0.0; n * num_a * num_o],
                                     children: vec![0.0; n * num_a * num_o * num_s], values: Vec::new() };
        let row = |((belief, rewards), (probs, children)): ((&[f64], &mut [f64]), (&mut [f64], &mut [f64]))| {
            let mut predicted = vec![0.0; num_s];
            self.expand_row(belief, rewards, probs, children, &mut predicted);
        };
        let (width_p, width_c) = (num_a * num_o, num_a * num_o * num_s);
        if e.children.len() >= PARALLEL_MIN_ENTRIES {
            beliefs.par_chunks_exact(num_s).zip(e.rewards.par_chunks_exact_mut(num_a))
                .zip(e.probs.par_chunks_exact_mut(width_p).zip(e.children.par_chunks_exact_mut(width_c)))
                .for_each(row);
        } else {
            beliefs.chunks_exact(num_s).zip(e.rewards.chunks_exact_mut(num_a))
                .zip(e.probs.chunks_exact_mut(width_p).zip(e.children.chunks_exact_mut(width_c)))
                .for_each(row);
        }
        e.values = match &self.leaf {
            None => vec![0.0; n * num_a * num_o],
            Some(vectors) => best_vectors(vectors, num_s, &e.children)?.0,
        };
        Ok(e)
    }
}

impl NativeModel for ExactBeliefModel {
    type Node = Vec<f64>;

    fn expand(&self, nodes: &mut Vec<Vec<f64>>, handle: usize, _rng: &mut Rng,
              out: &mut NativeExpansion<Vec<f64>>) -> Result<(), String> {
        let (num_a, num_o, num_s) = (self.pomdp.num_actions, self.pomdp.num_observations, self.pomdp.num_states);
        out.rewards.clear();
        out.rewards.resize(num_a, 0.0);
        out.probs.clear();
        out.probs.resize(num_a * num_o, 0.0);
        let mut children = vec![0.0; num_a * num_o * num_s];
        let mut predicted = vec![0.0; num_s];
        self.expand_row(&nodes[handle], &mut out.rewards, &mut out.probs, &mut children, &mut predicted);
        out.values.clear();
        out.children.clear();
        for child in children.chunks_exact(num_s) {
            out.values.push(self.leaf_value(child));
            out.children.push(Some(child.to_vec()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiger::build_tiger;
    use crate::tree::{BatchSearch, TreeConfig};

    fn tiger_model(leaf: Option<Vec<f64>>) -> ExactBeliefModel {
        ExactBeliefModel::new(build_tiger(), leaf).unwrap()
    }

    fn cfg(sims: usize, eps: f64, prune: f64) -> TreeConfig {
        TreeConfig { num_actions: 3, num_observations: 2, discount: 0.95, num_simulations: sims, c_puct: 1.25,
                     dirichlet_alpha: 0.3, dirichlet_epsilon: eps, observation_prune: prune }
    }

    #[test]
    fn children_are_the_filter_posteriors_bit_for_bit() {
        let model = tiger_model(Some(vec![-3.0, 7.0, 5.0, -1.0, 2.0, 2.0]));
        let beliefs = [0.5, 0.5, 0.85, 0.15, 0.97, 0.03, 1.0, 0.0];
        let e = model.expand_batch(&beliefs).unwrap();
        let p = &model.pomdp;
        let mut predicted = vec![0.0; 2];
        let mut posterior = vec![0.0; 2];
        let mut distribution = vec![0.0; 2];
        for (i, b) in beliefs.chunks_exact(2).enumerate() {
            for a in 0..3 {
                assert_eq!(e.rewards[i * 3 + a], b[0] * p.r(a, 0) + b[1] * p.r(a, 1));
                p.predict(b, a, &mut predicted);
                p.observation_distribution(&predicted, a, &mut distribution);
                for o in 0..2 {
                    let row = (i * 3 + a) * 2 + o;
                    assert_eq!(e.probs[row].to_bits(), distribution[o].to_bits());
                    let child = &e.children[row * 2..row * 2 + 2];
                    let evidence = p.update(&predicted, a, o, &mut posterior).unwrap();
                    assert_eq!(evidence.to_bits(), e.probs[row].to_bits());
                    assert_eq!(child, posterior.as_slice());
                    let best = (-3.0 * child[0] + 7.0 * child[1]).max(5.0 * child[0] - child[1])
                        .max(2.0 * child[0] + 2.0 * child[1]);
                    assert_eq!(e.values[row], best);
                }
            }
        }
    }

    #[test]
    fn a_zero_probability_observation_gets_the_predicted_child() {
        // Tiger with an exact LISTEN (observation = the true side): from a certain belief the wrong growl has
        // probability 0, and its child must be the predicted distribution (section 1).
        let t = build_tiger();
        let mut observation = t.observation.clone();
        for a in 0..3 {
            for s in 0..2 {
                for o in 0..2 { observation[(a * 2 + s) * 2 + o] = if s == o { 1.0 } else { 0.0 }; }
            }
        }
        let exact = FinitePOMDP::new(3, 2, 2, t.transition.clone(), observation, t.reward.clone(),
                                     t.initial_belief.clone(), t.discount).unwrap();
        let e = ExactBeliefModel::new(exact, None).unwrap().expand_batch(&[1.0, 0.0]).unwrap();
        assert_eq!(e.probs[0 * 2 + 1], 0.0);                       // LISTEN (action 0) hears the right growl: 0
        assert_eq!(&e.children[2..4], &[1.0, 0.0]);                // its child is the predicted (certain) belief
        assert!(e.values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn invalid_beliefs_and_vectors_fail_loudly() {
        let model = tiger_model(None);
        assert!(model.expand_batch(&[0.5, 0.6]).unwrap_err().contains("sum to 1"));
        assert!(model.expand_batch(&[1.5, -0.5]).unwrap_err().contains("negative"));
        assert!(model.expand_batch(&[0.5, 0.5, 1.0]).unwrap_err().contains("N x S"));
        assert!(ExactBeliefModel::new(build_tiger(), Some(vec![1.0, 2.0, 3.0])).unwrap_err().contains("K x S"));
        assert!(ExactBeliefModel::new(build_tiger(), Some(vec![1.0, f64::NAN])).unwrap_err().contains("non-finite"));
    }

    /// The stepwise driver fed by expand_batch, as planning/mcts.py drives it: the kept children's beliefs are kept
    /// by handle, as its state store does.
    fn stepwise(model: &ExactBeliefModel, cfg: &TreeConfig, roots: &[f64], seed: u64, searches: u64) -> BatchSearch {
        let mut search = BatchSearch::new(cfg.clone(), seed).unwrap();
        search.set_rng_state(seed, searches).unwrap();
        search.begin(roots.len() / 2).unwrap();
        let mut store: Vec<Vec<f64>> = roots.chunks_exact(2).map(|b| b.to_vec()).collect();
        let mut states = roots.to_vec();
        loop {
            let e = model.expand_batch(&states).unwrap();
            let (first, kept, finished) = search.submit(&e.rewards, &e.probs, &e.values).unwrap();
            assert_eq!(first as usize, store.len());
            store.extend(kept.iter().map(|&k| e.children[k as usize * 2..k as usize * 2 + 2].to_vec()));
            if finished { break; }
            states = search.select().unwrap().iter().flat_map(|&h| store[h as usize].clone()).collect();
        }
        search
    }

    #[test]
    fn the_native_search_equals_the_stepwise_search_bit_for_bit() {
        let roots = [0.5, 0.5, 0.85, 0.15, 0.97, 0.03, 0.03, 0.97, 0.6, 0.4];
        let leaf = Some(vec![-3.0, 7.0, 5.0, -1.0, 2.0, 2.0]);
        for (sims, eps, prune, temperature) in [(1, 0.0, 0.0, 0.0), (40, 0.25, 0.0, 1.0), (300, 0.25, 0.2, 1.0),
                                                (64, 0.0, 0.2, 0.0)] {
            for model in [tiger_model(None), tiger_model(leaf.clone())] {
                let cfg = cfg(sims, eps, prune);
                let python = stepwise(&model, &cfg, &roots, 7, 3);
                let mut native = BatchSearch::new(cfg.clone(), 7).unwrap();
                native.set_rng_state(7, 3).unwrap();
                native.search_native(&model, roots.chunks_exact(2).map(|b| b.to_vec()).collect()).unwrap();
                assert_eq!(native.rng_state(), (7, 4));
                native.check_invariants().unwrap();
                let (a, b) = (python.finish(temperature).unwrap(), native.finish(temperature).unwrap());
                assert_eq!(a.policy, b.policy);
                assert_eq!(a.visit_counts, b.visit_counts);
                assert_eq!(a.q_values.iter().map(|q| q.to_bits()).collect::<Vec<_>>(),
                           b.q_values.iter().map(|q| q.to_bits()).collect::<Vec<_>>());
                assert_eq!((a.mean_depth.to_bits(), a.max_depth, a.max_pruned_mass.to_bits()),
                           (b.mean_depth.to_bits(), b.max_depth, b.max_pruned_mass.to_bits()));
                for i in 0..roots.len() / 2 {
                    assert_eq!(format!("{:?}", python.export_root(i, 64).unwrap()),
                               format!("{:?}", native.export_root(i, 64).unwrap()));
                }
            }
        }
    }

    #[test]
    fn the_native_search_does_not_depend_on_the_thread_count() {
        let roots: Vec<Vec<f64>> = (0..48).map(|i| { let p = (i as f64 + 0.5) / 48.0; vec![p, 1.0 - p] }).collect();
        let model = tiger_model(Some(vec![-3.0, 7.0, 5.0, -1.0, 2.0, 2.0]));
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let mut s = BatchSearch::new(cfg(200, 0.25, 0.0), 11).unwrap();
                s.search_native(&model, roots.clone()).unwrap();
                let r = s.finish(1.0).unwrap();
                (r.policy, r.visit_counts, r.q_values)
            })
        };
        assert_eq!(run(1), run(4));
    }
}
