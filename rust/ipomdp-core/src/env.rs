// ABSOLUTE PATH: rust/ipomdp-core/src/env.rs
// ==============================================================================
// BATCHED, SEEDED SIMULATOR OF A FINITE POMDP (RUST CORE)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. src/ipomdp/domain/env.py's BatchedPOMDPEnv (its header holds the protocol: reset emits nothing, step(a_t)
//    returns (o_{t+1}, r_t, truncated), rows are never auto-reset, `state` is diagnostics only), sampling from the
//    FinitePOMDP's tables and nothing else: s_0 ~ b0, s_{t+1} ~ T(. | s_t, a_t), o_{t+1} ~ O(. | s_{t+1}, a_t),
//    r_t = R(s_t, a_t).
// 2. Randomness: row i owns the stream keyed (seed, i) (rng.rs), and draws from it in a fixed order (s_0 at each
//    reset of the row; s' then o at each step). A row's episode therefore depends on the seed, its index and its
//    own actions only: not on the batch size, the other rows or the device (the torch simulator drew from one
//    generator on its device, so a CPU and a GPU run of one seed differed). The rows' generator states are the
//    whole random state (checkpoints).
// 3. Draws are categorical by inverse CDF (pomdp.rs, section 4).
// ==============================================================================

use crate::pomdp::{categorical, FinitePOMDP};
use crate::rng::Rng;

pub struct BatchedEnv {
    pub model: FinitePOMDP,
    pub max_steps: u32,
    rngs: Vec<Rng>,
    pub state: Vec<u32>,
    pub elapsed: Vec<u32>,
}

/// One step's outputs.
pub struct EnvStep {
    pub observations: Vec<u32>,
    pub rewards: Vec<f64>,
    pub truncated: Vec<bool>,
}

impl BatchedEnv {
    /// B rows, each reset (s_0 ~ b0).
    pub fn new(model: FinitePOMDP, batch_size: usize, max_steps: u32, seed: u64) -> Result<Self, String> {
        if batch_size < 1 || max_steps < 1 {
            return Err(format!("batch_size and max_steps must be >= 1, got {batch_size}, {max_steps}"));
        }
        let rngs = (0..batch_size as u64).map(|i| Rng::from_key(&[seed, i])).collect();
        let mut env = BatchedEnv { model, max_steps, rngs, state: vec![0; batch_size], elapsed: vec![0; batch_size] };
        env.reset_rows(&vec![true; batch_size])?;
        Ok(env)
    }

    pub fn batch_size(&self) -> usize { self.state.len() }

    /// New episodes in the rows where `mask` is true.
    pub fn reset_rows(&mut self, mask: &[bool]) -> Result<(), String> {
        if mask.len() != self.batch_size() {
            return Err(format!("mask must have {} entries, got {}", self.batch_size(), mask.len()));
        }
        for (i, &m) in mask.iter().enumerate() {
            if m {
                self.state[i] = categorical(&self.model.initial_belief, &mut self.rngs[i]) as u32;
                self.elapsed[i] = 0;
            }
        }
        Ok(())
    }

    /// Advances every row by one step (section 1).
    pub fn step(&mut self, actions: &[usize]) -> Result<EnvStep, String> {
        if actions.len() != self.batch_size() {
            return Err(format!("need {} actions, got {}", self.batch_size(), actions.len()));
        }
        for &a in actions { self.model.check_action(a)?; }
        if self.elapsed.iter().any(|&e| e >= self.max_steps) {
            return Err("step() called on a truncated row; call reset_rows() first.".into());
        }
        let n = self.batch_size();
        let mut out = EnvStep { observations: Vec::with_capacity(n), rewards: Vec::with_capacity(n),
                                truncated: Vec::with_capacity(n) };
        for i in 0..n {
            let (a, s) = (actions[i], self.state[i] as usize);
            out.rewards.push(self.model.r(a, s));
            let next = categorical(self.model.t(a, s), &mut self.rngs[i]);
            out.observations.push(categorical(self.model.o(a, next), &mut self.rngs[i]) as u32);
            self.state[i] = next as u32;
            self.elapsed[i] += 1;
            out.truncated.push(self.elapsed[i] >= self.max_steps);
        }
        Ok(out)
    }

    /// The rows' generator states, (B, 4).
    pub fn rng_states(&self) -> Vec<[u64; 4]> { self.rngs.iter().map(|r| r.state()).collect() }

    /// Restores rng_states(), the hidden states and the steps elapsed.
    pub fn restore(&mut self, rngs: Vec<[u64; 4]>, state: Vec<u32>, elapsed: Vec<u32>) -> Result<(), String> {
        let n = self.batch_size();
        if rngs.len() != n || state.len() != n || elapsed.len() != n {
            return Err(format!("environment state must have {n} rows"));
        }
        if state.iter().any(|&s| s as usize >= self.model.num_states) || elapsed.iter().any(|&e| e > self.max_steps) {
            return Err("environment state out of range".into());
        }
        self.rngs = rngs.into_iter().map(Rng::from_state).collect::<Result<_, _>>()?;
        self.state = state;
        self.elapsed = elapsed;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiger::build_tiger;

    #[test]
    fn a_rows_episode_does_not_depend_on_the_batch() {
        let (mut small, mut large) = (BatchedEnv::new(build_tiger(), 3, 10, 4).unwrap(),
                                      BatchedEnv::new(build_tiger(), 9, 10, 4).unwrap());
        for t in 0..10 {
            let a = small.step(&[t % 3, 0, 1]).unwrap();
            let b = large.step(&[t % 3, 0, 1, 2, 2, 2, 0, 0, 0]).unwrap();
            assert_eq!(a.observations[..], b.observations[..3]);
            assert_eq!(small.state[..], large.state[..3]);
        }
        assert!(small.step(&[0, 0, 0]).is_err());
    }
}
