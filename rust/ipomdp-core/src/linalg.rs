// ABSOLUTE PATH: rust/ipomdp-core/src/linalg.rs
// ==============================================================================
// DENSE LINEAR SOLVES FOR THE EXACT VALUES OF POLICIES (LU WITH PARTIAL PIVOTING)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. What needs it: the value of a fixed policy is the solution of (I - gamma P) v = r, with P a stochastic matrix:
//    - the blind lower-bound vectors of HSVI, (I - gamma T_a)^{-1} R_a (hsvi.rs, section 2), S x S;
//    - the exact value of a controller acting in a POMDP (policy_graph.rs, evaluate), (N S) x (N S).
//    The torch code used numpy/torch `solve` (LAPACK getrf/getrs). The systems are small (S <= a few dozen, N S <= a
//    few thousand), so a textbook LU with partial pivoting is fast enough and keeps the crate free of BLAS/LAPACK.
// 2. Conditioning: I - gamma P with P stochastic and gamma < 1 is strictly diagonally dominant by rows, so it is
//    non-singular with || (I - gamma P)^{-1} ||_inf <= 1 / (1 - gamma) (20 at gamma = 0.95), and Gaussian elimination
//    is backward stable on it. A zero pivot can therefore only mean a caller error; it raises.
// 3. Determinism: the elimination order is fixed (row by row, columns in order), so the result is identical run to
//    run; it differs from LAPACK's blocked kernels by round-off only.
// ==============================================================================

/// Solves A x = b in place for a dense row-major n x n matrix `a` (overwritten by its LU factors) and right-hand
/// sides `b` (n x m row-major, overwritten by x).
pub fn solve(a: &mut [f64], b: &mut [f64], n: usize, m: usize) -> Result<(), String> {
    if a.len() != n * n || b.len() != n * m {
        return Err(format!("solve: expected a {n} x {n} matrix and {n} x {m} right-hand sides, got {} and {} \
                            entries", a.len(), b.len()));
    }
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err("solve: non-finite entries".into());
    }
    for col in 0..n {
        let (pivot_row, magnitude) = (col..n).map(|r| (r, a[r * n + col].abs()))
            .fold((col, -1.0), |best, cand| if cand.1 > best.1 { cand } else { best });
        if !(magnitude > 0.0) {
            return Err(format!("solve: the matrix is singular (column {col} has no pivot)"));
        }
        if pivot_row != col {
            for j in 0..n {
                a.swap(col * n + j, pivot_row * n + j);
            }
            for j in 0..m {
                b.swap(col * m + j, pivot_row * m + j);
            }
        }
        let p = a[col * n + col];
        for r in col + 1..n {
            let f = a[r * n + col] / p;
            if f == 0.0 {
                continue;
            }
            a[r * n + col] = f;
            for j in col + 1..n {
                a[r * n + j] -= f * a[col * n + j];
            }
            for j in 0..m {
                b[r * m + j] -= f * b[col * m + j];
            }
        }
    }
    for col in (0..n).rev() {
        let p = a[col * n + col];
        for j in 0..m {
            let mut x = b[col * m + j];
            for k in col + 1..n {
                x -= a[col * n + k] * b[k * m + j];
            }
            b[col * m + j] = x / p;
        }
    }
    Ok(())
}

/// The value v of (I - gamma P) v = r for a row-stochastic n x n matrix P (section 1).
pub fn policy_value(transition: &[f64], reward: &[f64], discount: f64, n: usize) -> Result<Vec<f64>, String> {
    if transition.len() != n * n || reward.len() != n {
        return Err(format!("policy_value: expected {n} x {n} transitions and {n} rewards"));
    }
    let mut system: Vec<f64> = transition.iter().map(|p| -discount * p).collect();
    for i in 0..n {
        system[i * n + i] += 1.0;
    }
    let mut value = reward.to_vec();
    solve(&mut system, &mut value, n, 1)?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn solves_random_systems_to_round_off() {
        let mut rng = Rng::from_key(&[3]);
        for n in [1usize, 2, 5, 40] {
            let a: Vec<f64> = (0..n * n).map(|_| rng.normal()).collect();
            let x: Vec<f64> = (0..n * 2).map(|_| rng.normal()).collect();
            let mut b = vec![0.0; n * 2];
            for i in 0..n {
                for j in 0..2 {
                    b[i * 2 + j] = (0..n).map(|k| a[i * n + k] * x[k * 2 + j]).sum();
                }
            }
            let mut lu = a.clone();
            solve(&mut lu, &mut b, n, 2).unwrap();
            let err = b.iter().zip(&x).map(|(u, v)| (u - v).abs()).fold(0.0, f64::max);
            assert!(err < 1e-9, "n {n}: error {err}");
        }
    }

    #[test]
    fn policy_value_of_a_two_state_chain() {
        // Stay in state 0 with reward 1, or move from 1 to 0 with reward 0: v0 = 1/(1-g), v1 = g/(1-g).
        let g = 0.9;
        let v = policy_value(&[1.0, 0.0, 1.0, 0.0], &[1.0, 0.0], g, 2).unwrap();
        assert!((v[0] - 10.0).abs() < 1e-12 && (v[1] - 9.0).abs() < 1e-12, "{v:?}");
    }

    #[test]
    fn singular_systems_raise() {
        let mut a = vec![1.0, 2.0, 2.0, 4.0];
        let mut b = vec![1.0, 1.0];
        assert!(solve(&mut a, &mut b, 2, 1).is_err());
    }
}
