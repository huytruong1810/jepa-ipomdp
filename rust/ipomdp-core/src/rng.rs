// ABSOLUTE PATH: rust/ipomdp-core/src/rng.rs
// ==============================================================================
// SEEDED, KEYED RANDOM STREAMS (xoshiro256++ WITH SPLITMIX64 KEYING)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Why our own generator instead of the `rand` crates:
//    - A run must be identical run to run and across machines (the migration's determinism gate,
//      tools/fingerprint/). The `rand`/`rand_distr` crates change algorithms between major versions (e.g. the
//      gamma sampler, float conversion); a dependency bump would then silently change every number. These ~100
//      lines are fixed by this file alone.
//    - xoshiro256++ (Blackman & Vigna 2019): 256-bit state, passes BigCrush, period 2^256 - 1, a few ns per draw.
//      SplitMix64 expands a 64-bit key into the 256-bit state, the seeding the authors recommend.
// 2. Keyed streams instead of one shared generator:
//    - `Rng::from_key(&[seed, search, root])` gives every (planner seed, search index, root) its own stream. The
//      roots of one search are independent trees; with one stream per root they can be searched in any order and
//      on any number of threads with identical results (rayon in tree.rs). A shared stream would make the result
//      depend on the scheduling.
//    - The key is folded with the SplitMix64 finaliser (a bijection on u64 mixed with each key word), so nearby
//      keys (search 7 and 8) give unrelated streams.
// 3. Floating-point draws:
//    - uniform(): the top 53 bits times 2^-53, in [0, 1), every value a multiple of 2^-53 (exactly representable).
//    - normal(): Box-Muller with u1 in (0, 1] (so ln(u1) is finite); one normal per call, no cached spare, so the
//      stream position never depends on an earlier call's parity.
//    - gamma(alpha): Marsaglia & Tsang (2000) for alpha >= 1; for alpha < 1 the boost
//      Gamma(alpha) = Gamma(alpha + 1) * U^(1/alpha) (same paper, section 6), U in (0, 1].
//    - dirichlet(alpha, n): n gammas normalised by their sum; a zero sum (all gammas underflowed, possible only
//      for extremely small alpha) is an error, never a silent uniform.
// ==============================================================================

/// SplitMix64 step: advances `state` and returns the next output (Steele, Lea & Flood 2014).
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A xoshiro256++ generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// A stream determined by the key words alone (section 2).
    pub fn from_key(key: &[u64]) -> Self {
        let mut folded: u64 = 0x243F_6A88_85A3_08D3; // pi's fraction: a fixed, arbitrary start
        for &word in key {
            folded ^= word;
            let mut t = folded;
            folded = splitmix64(&mut t);
        }
        let mut sm = folded;
        let s = [splitmix64(&mut sm), splitmix64(&mut sm), splitmix64(&mut sm), splitmix64(&mut sm)];
        // SplitMix64 is a bijection of its counter, so four consecutive outputs are never all zero.
        debug_assert!(s.iter().any(|&w| w != 0));
        Rng { s }
    }

    /// The generator's whole state (checkpoints).
    pub fn state(&self) -> [u64; 4] { self.s }

    /// A generator continuing from a state(); the all-zero state is the one xoshiro cannot leave, so it is an error.
    pub fn from_state(s: [u64; 4]) -> Result<Self, String> {
        if s.iter().all(|&w| w == 0) { return Err("the all-zero xoshiro256++ state is invalid".into()); }
        Ok(Rng { s })
    }

    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1) on the 2^-53 grid (section 3).
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Uniform in (0, 1]: for logarithms and powers that must stay finite.
    #[inline]
    pub fn uniform_open0(&mut self) -> f64 {
        1.0 - self.uniform()
    }

    /// Uniform integer in [0, n), by Lemire's multiply-shift with rejection (unbiased).
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "below(0)");
        let threshold = n.wrapping_neg() % n;
        loop {
            let m = (self.next_u64() as u128) * (n as u128);
            if (m as u64) >= threshold {
                return (m >> 64) as u64;
            }
        }
    }

    /// Standard normal by Box-Muller, one value per call (section 3).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform_open0();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Gamma(alpha, 1) (section 3).
    pub fn gamma(&mut self, alpha: f64) -> f64 {
        assert!(alpha > 0.0 && alpha.is_finite(), "gamma shape must be positive and finite, got {alpha}");
        if alpha < 1.0 {
            let boost = self.uniform_open0().powf(1.0 / alpha);
            return self.gamma(alpha + 1.0) * boost;
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v = v * v * v;
            let u = self.uniform_open0();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Symmetric Dirichlet(alpha) over n categories (section 3).
    pub fn dirichlet(&mut self, alpha: f64, n: usize) -> Result<Vec<f64>, String> {
        let draws: Vec<f64> = (0..n).map(|_| self.gamma(alpha)).collect();
        let total: f64 = draws.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return Err(format!("Dirichlet({alpha}) over {n} categories drew a gamma sum of {total}"));
        }
        Ok(draws.into_iter().map(|g| g / total).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_deterministic_and_keyed() {
        let a: Vec<u64> = { let mut r = Rng::from_key(&[1, 2, 3]); (0..8).map(|_| r.next_u64()).collect() };
        let b: Vec<u64> = { let mut r = Rng::from_key(&[1, 2, 3]); (0..8).map(|_| r.next_u64()).collect() };
        let c: Vec<u64> = { let mut r = Rng::from_key(&[1, 2, 4]); (0..8).map(|_| r.next_u64()).collect() };
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    /// Moments within 5 standard errors (the project's statistical tolerance).
    fn check_mean(samples: &[f64], mean: f64, var: f64, what: &str) {
        let n = samples.len() as f64;
        let m = samples.iter().sum::<f64>() / n;
        let se = (var / n).sqrt();
        assert!((m - mean).abs() < 5.0 * se, "{what}: mean {m}, expected {mean} +- {se}");
    }

    #[test]
    fn distribution_moments() {
        let mut r = Rng::from_key(&[20261202]);
        let n = 200_000;
        let u: Vec<f64> = (0..n).map(|_| r.uniform()).collect();
        assert!(u.iter().all(|&x| (0.0..1.0).contains(&x)));
        check_mean(&u, 0.5, 1.0 / 12.0, "uniform");
        let z: Vec<f64> = (0..n).map(|_| r.normal()).collect();
        check_mean(&z, 0.0, 1.0, "normal");
        check_mean(&z.iter().map(|x| x * x).collect::<Vec<_>>(), 1.0, 2.0, "normal^2");
        for alpha in [0.03, 0.3, 1.0, 2.5] {
            let g: Vec<f64> = (0..n).map(|_| r.gamma(alpha)).collect();
            assert!(g.iter().all(|&x| x >= 0.0 && x.is_finite()));
            check_mean(&g, alpha, alpha, &format!("gamma({alpha})"));
        }
        let k: Vec<f64> = (0..n).map(|_| r.below(7) as f64).collect();
        check_mean(&k, 3.0, 4.0, "below(7)");
    }

    #[test]
    fn dirichlet_sums_to_one() {
        let mut r = Rng::from_key(&[5]);
        for _ in 0..1000 {
            let d = r.dirichlet(0.3, 5).unwrap();
            assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(d.iter().all(|&x| x >= 0.0));
        }
    }
}
