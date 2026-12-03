// ABSOLUTE PATH: rust/ipomdp-core/src/pomdp.rs
// ==============================================================================
// FINITE POMDP SPECIFICATION AND THE EXACT BAYES FILTER (RUST CORE)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. The Rust counterpart of src/ipomdp/domain/pomdp.py and belief.py (their headers hold the design): dense float64
//    tables in the same action-major layout, flat row-major:
//      transition[a, s, s'] = T(s' | s, a), observation[a, s', o] = O(o | s', a), reward[a, s] = R(s, a), b0[s].
//    The Python FinitePOMDP keeps its torch tensors (every torch consumer reads them) and builds one of these from
//    them at construction, so the validation below is the only one, and every Rust consumer (the batched env, the
//    exact search model, the solver) reads the same numbers.
// 2. Validation is eager and strict, as before: shapes, finiteness, non-negativity, rows summing to 1 within
//    1e-9 (absolute; tables built by products, e.g. I-POMDP folds, need the slack), discount in (0, 1). Nothing is
//    renormalised.
// 3. The filter: predict b^a(s') = sum_s T(s' | s, a) b(s); P(o | b, a) = sum_s' b^a(s') O(o | s', a);
//    tau(b, a, o) = b^a * O(o | ., a) / P(o | b, a). An observation of probability 0 is an error (the trajectory is
//    inconsistent with the model), never a uniform or unchanged belief.
// 4. Sampling (categorical): inverse CDF on one uniform u in [0, 1): the first index whose cumulative probability
//    exceeds u. Rows sum to 1 only within 1e-9, so u can exceed the last cumulative sum by that much; the draw is
//    then the last index of positive probability (the index the missing mass belongs to). An index of probability
//    0 is never drawn.
// ==============================================================================

use crate::rng::Rng;

const STOCHASTIC_ATOL: f64 = 1e-9;

/// A validated finite POMDP (section 1).
#[derive(Clone, Debug)]
pub struct FinitePOMDP {
    pub num_actions: usize,
    pub num_states: usize,
    pub num_observations: usize,
    pub transition: Vec<f64>,
    pub observation: Vec<f64>,
    pub reward: Vec<f64>,
    pub initial_belief: Vec<f64>,
    pub discount: f64,
}

fn check_rows(name: &str, data: &[f64], width: usize) -> Result<(), String> {
    if data.iter().any(|v| *v < 0.0) { return Err(format!("{name} contains negative probabilities")); }
    for (i, row) in data.chunks(width).enumerate() {
        let sum: f64 = row.iter().sum();
        if (sum - 1.0).abs() > STOCHASTIC_ATOL {
            return Err(format!("{name} rows must sum to 1; row {i} sums to {sum}"));
        }
    }
    Ok(())
}

impl FinitePOMDP {
    #[allow(clippy::too_many_arguments)]
    pub fn new(num_actions: usize, num_states: usize, num_observations: usize, transition: Vec<f64>,
               observation: Vec<f64>, reward: Vec<f64>, initial_belief: Vec<f64>, discount: f64)
               -> Result<Self, String> {
        if num_actions == 0 || num_states == 0 || num_observations == 0 {
            return Err(format!("a FinitePOMDP needs at least one action, state and observation; got \
                                ({num_actions}, {num_states}, {num_observations})"));
        }
        for (name, data, len) in [("transition", &transition, num_actions * num_states * num_states),
                                  ("observation", &observation, num_actions * num_states * num_observations),
                                  ("reward", &reward, num_actions * num_states),
                                  ("initial_belief", &initial_belief, num_states)] {
            if data.len() != len { return Err(format!("{name} must hold {len} entries, got {}", data.len())); }
            if data.iter().any(|v| !v.is_finite()) { return Err(format!("{name} contains non-finite entries")); }
        }
        check_rows("transition", &transition, num_states)?;
        check_rows("observation", &observation, num_observations)?;
        check_rows("initial_belief", &initial_belief, num_states)?;
        if !(discount > 0.0 && discount < 1.0) {
            return Err(format!("discount must lie in (0, 1) for an infinite-horizon POMDP, got {discount}"));
        }
        Ok(FinitePOMDP { num_actions, num_states, num_observations, transition, observation, reward, initial_belief,
                         discount })
    }

    #[inline]
    pub fn t(&self, a: usize, s: usize) -> &[f64] {
        let n = self.num_states;
        &self.transition[(a * n + s) * n..(a * n + s + 1) * n]
    }

    #[inline]
    pub fn o(&self, a: usize, s_next: usize) -> &[f64] {
        let n = self.num_observations;
        &self.observation[(a * self.num_states + s_next) * n..(a * self.num_states + s_next + 1) * n]
    }

    #[inline]
    pub fn r(&self, a: usize, s: usize) -> f64 { self.reward[a * self.num_states + s] }

    pub fn check_action(&self, a: usize) -> Result<(), String> {
        if a < self.num_actions { Ok(()) } else { Err(format!("action {a} out of range [0, {})", self.num_actions)) }
    }

    /// b^a(s') = sum_s T(s' | s, a) b(s) (section 3).
    pub fn predict(&self, belief: &[f64], a: usize, out: &mut [f64]) {
        out.fill(0.0);
        for (s, &p) in belief.iter().enumerate() {
            if p == 0.0 { continue; }
            for (o, &t) in out.iter_mut().zip(self.t(a, s)) { *o += p * t; }
        }
    }

    /// P(o | b, a) (section 3); `predicted` is predict(b, a).
    pub fn observation_distribution(&self, predicted: &[f64], a: usize, out: &mut [f64]) {
        out.fill(0.0);
        for (s, &p) in predicted.iter().enumerate() {
            if p == 0.0 { continue; }
            for (x, &q) in out.iter_mut().zip(self.o(a, s)) { *x += p * q; }
        }
    }

    /// tau(b, a, o) into `out` from predicted = predict(b, a); returns P(o | b, a) (section 3).
    pub fn update(&self, predicted: &[f64], a: usize, observation: usize, out: &mut [f64]) -> Result<f64, String> {
        if observation >= self.num_observations {
            return Err(format!("observation {observation} out of range [0, {})", self.num_observations));
        }
        let mut evidence = 0.0;
        for (s, (x, &p)) in out.iter_mut().zip(predicted).enumerate() {
            *x = p * self.o(a, s)[observation];
            evidence += *x;
        }
        if !(evidence > 0.0) {
            return Err("Observation has zero probability under the model; the trajectory is inconsistent.".into());
        }
        out.iter_mut().for_each(|x| *x /= evidence);
        Ok(evidence)
    }

    /// max |R| / (1 - gamma).
    pub fn value_bound(&self) -> f64 {
        self.reward.iter().fold(0.0f64, |m, r| m.max(r.abs())) / (1.0 - self.discount)
    }
}

/// One categorical draw by inverse CDF (section 4).
#[inline]
pub fn categorical(probabilities: &[f64], rng: &mut Rng) -> usize {
    let u = rng.uniform();
    let mut cumulative = 0.0;
    let mut last = 0;
    for (k, &p) in probabilities.iter().enumerate() {
        if p > 0.0 {
            cumulative += p;
            last = k;
            if u < cumulative { return k; }
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiger::build_tiger;

    #[test]
    fn listen_update_is_the_closed_form() {
        let tiger = build_tiger();
        let (mut pred, mut post) = (vec![0.0; 2], vec![0.0; 2]);
        tiger.predict(&[0.5, 0.5], 0, &mut pred);
        let evidence = tiger.update(&pred, 0, 0, &mut post).unwrap();
        assert!((evidence - 0.5).abs() < 1e-15 && (post[0] - 0.85).abs() < 1e-15);
        tiger.predict(&[0.97, 0.03], 1, &mut pred);    // opening a door resets the belief
        tiger.update(&pred, 1, 1, &mut post).unwrap();
        assert_eq!(post, vec![0.5, 0.5]);
    }

    #[test]
    fn invalid_tables_are_rejected() {
        let t = build_tiger();
        let mut bad = t.transition.clone();
        bad[0] = 0.9;
        assert!(FinitePOMDP::new(3, 2, 2, bad, t.observation.clone(), t.reward.clone(), t.initial_belief.clone(), 0.95)
            .unwrap_err().contains("rows must sum to 1"));
        assert!(FinitePOMDP::new(3, 2, 2, t.transition.clone(), t.observation.clone(), t.reward.clone(),
                                 vec![1.5, -0.5], 0.95).unwrap_err().contains("negative"));
        assert!(FinitePOMDP::new(3, 2, 2, t.transition.clone(), t.observation.clone(), t.reward.clone(),
                                 t.initial_belief.clone(), 1.0).is_err());
    }

    #[test]
    fn categorical_never_draws_a_zero_probability_index() {
        let mut rng = Rng::from_key(&[5]);
        let p = [0.0, 0.3, 0.0, 0.7 - 1e-10, 0.0];
        let mut counts = [0usize; 5];
        for _ in 0..100_000 { counts[categorical(&p, &mut rng)] += 1; }
        assert_eq!(counts[0] + counts[2] + counts[4], 0);
        assert!((counts[1] as f64 / 1e5 - 0.3).abs() < 5.0 * (0.21f64 / 1e5).sqrt());
    }
}
