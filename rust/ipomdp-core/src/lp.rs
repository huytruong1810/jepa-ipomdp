// ABSOLUTE PATH: rust/ipomdp-core/src/lp.rs
// ==============================================================================
// THE ONE LINEAR PROGRAM OF THE EXACT SOLVER: THE VALUE OF A MATRIX GAME, WITH A PRIMAL-DUAL CERTIFICATE
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Every linear program of the solver and of the policy graphs is one problem:
//       v = max_{b in simplex} min_k d_k . b
//    - The witness margin of a candidate alpha against a set W (solver.rs, section 4): d_k = alpha - w_k.
//    - One term of the exact sup-norm distance between two PWLC functions (solver.rs, section 5):
//      max_b (alpha . b - max_k beta_k . b) = max_b min_k (alpha - beta_k) . b.
//    It is the value of a zero-sum matrix game: the maximiser mixes over states (b), the minimiser over rows (k).
//    The torch solver (tag python-final) solved its epigraph form with scipy's HiGHS, with about 1 ms of overhead per
//    call; the solver makes tens of thousands of calls.
// 2. Method (the classic reduction of a matrix game to a linear program, Dantzig 1951):
//    - Shift the payoffs to P = D + c with c = 1 - min D, so every entry is at least 1 and the game value v + c is
//      positive. Then
//         max sum_k z_k   s.t.   sum_k P[k, s] z_k <= 1 for every state s,   z >= 0
//      has optimum 1 / (v + c); its dual is min sum_s y_s s.t. sum_s P[k, s] y_s >= 1 for every k, y >= 0.
//    - The origin is feasible (no phase 1), the problem is bounded (P >= 1), and the dense tableau has S rows and
//      K + S columns: each pivot costs O(S (K + S)), and a solve takes a few pivots per state.
//    - Pivoting: Dantzig's rule (largest reduced cost), with exact ratio ties going to the smaller basic index; after
//      32 consecutive degenerate pivots the rule switches to Bland's (smallest entering index), which cannot cycle
//      (Bland 1977). A pivot cap raises instead of returning an unconverged answer.
// 3. The certificate (why the result is a proof, not an estimate):
//    - The final tableau gives a mixed strategy to each player: lambda = z / sum z over the rows and b = y / sum y over
//      the states, y the shadow prices of the S constraints. Both are feasible by construction (non-negative, sum 1),
//      so weak duality gives, for any such pair,
//         lower = min_k d_k . b   <=   v   <=   max_s sum_k lambda_k d_k[s] = upper,
//      both evaluated on the original payoffs d, not on the shifted tableau.
//    - Callers take the side their guarantee needs (solver.rs, sections 4 and 5; policy_graph.rs, section 4): a
//      candidate is discarded only when upper <= epsilon (its true margin is then at most epsilon); a sup-norm
//      distance is reported as its upper side (the error bound stays a proof); a witness belief is accepted only
//      with lower > 0 (b is a belief at which the candidate strictly wins).
//    - The gap upper - lower is checked: above GAP_TOLERANCE (1 + max |d|) the solve raises, so a tableau spoiled by
//      round-off never passes silently. Measured gaps are about 1e-15.
//    - What remains is the round-off of the dot products that evaluate lower and upper, about 1e-16 relative. This
//      replaces the torch solver's weaker statement that HiGHS's optima are accurate to its feasibility tolerance,
//      1e-7.
// ==============================================================================

/// A reduced cost above this enters the basis (the reduced costs are O(1): 1 minus a payoff-weighted sum of prices).
const REDUCED_COST_TOLERANCE: f64 = 1e-12;
/// A pivot element must exceed this (tableau entries are O(1) to O(max |d|)).
const PIVOT_TOLERANCE: f64 = 1e-12;
/// Consecutive degenerate pivots after which Bland's rule takes over (section 2).
const DEGENERATE_LIMIT: usize = 32;
/// Largest accepted certificate gap, relative to 1 + max |d| (section 3).
pub const GAP_TOLERANCE: f64 = 1e-9;

/// The value of the game of section 1 with its certificate (section 3).
#[derive(Clone, Debug)]
pub struct GameValue {
    /// min_k d_k . belief: a value the maximiser attains, a lower bound of v.
    pub lower: f64,
    /// max_s sum_k lambda_k d_k[s]: an upper bound of v.
    pub upper: f64,
    /// The maximiser's optimal mixed strategy b (a belief), length S.
    pub belief: Vec<f64>,
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Gauss-Jordan pivot of the tableau on (row r, column j), objective row included.
fn pivot(tableau: &mut [f64], cost: &mut [f64], width: usize, r: usize, j: usize) {
    let p = tableau[r * width + j];
    let (before, rest) = tableau.split_at_mut(r * width);
    let (row, after) = rest.split_at_mut(width);
    row.iter_mut().for_each(|x| *x /= p);
    row[j] = 1.0;
    for other in before.chunks_mut(width).chain(after.chunks_mut(width)) {
        let f = other[j];
        if f != 0.0 {
            other.iter_mut().zip(row.iter()).for_each(|(x, &y)| *x -= f * y);
            other[j] = 0.0;
        }
    }
    let f = cost[j];
    if f != 0.0 {
        cost.iter_mut().zip(row.iter()).for_each(|(x, &y)| *x -= f * y);
        cost[j] = 0.0;
    }
}

/// v = max_{b in simplex} min_k d_k . b for the rows d_k of `rows` (K x S, row-major), with its certificate
/// (sections 1-3).
pub fn game_value(rows: &[f64], num_states: usize) -> Result<GameValue, String> {
    let s_n = num_states;
    if s_n == 0 || rows.is_empty() || rows.len() % s_n != 0 {
        return Err(format!("a game needs K >= 1 rows of {s_n} >= 1 payoffs; got {} entries", rows.len()));
    }
    if rows.iter().any(|v| !v.is_finite()) {
        return Err("the game's payoffs contain non-finite entries".into());
    }
    let k_n = rows.len() / s_n;
    let (lo, hi) = rows.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
    let scale = lo.abs().max(hi.abs());
    let shift = 1.0 - lo;
    let width = k_n + s_n + 1;
    let rhs = width - 1;
    let mut tableau = vec![0.0; s_n * width];
    for s in 0..s_n {
        let row = &mut tableau[s * width..(s + 1) * width];
        for k in 0..k_n {
            row[k] = rows[k * s_n + s] + shift;
        }
        row[k_n + s] = 1.0;
        row[rhs] = 1.0;
    }
    // Reduced costs of the maximisation; cost[rhs] holds minus the objective.
    let mut cost = vec![0.0; width];
    cost[..k_n].fill(1.0);
    let mut basis: Vec<usize> = (k_n..k_n + s_n).collect();
    let (mut bland, mut degenerate, mut pivots) = (false, 0usize, 0usize);
    let cap = 64 * (k_n + s_n) + 1024;
    loop {
        let entering = if bland {
            (0..rhs).find(|&j| cost[j] > REDUCED_COST_TOLERANCE)
        } else {
            let mut best: Option<usize> = None;
            let mut largest = REDUCED_COST_TOLERANCE;
            for (j, &c) in cost[..rhs].iter().enumerate() {
                if c > largest {
                    largest = c;
                    best = Some(j);
                }
            }
            best
        };
        let Some(j) = entering else { break };
        let mut leave: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        for i in 0..s_n {
            let a = tableau[i * width + j];
            if a > PIVOT_TOLERANCE {
                // A right-hand side is never negative in exact arithmetic; round-off below zero counts as zero.
                let ratio = tableau[i * width + rhs].max(0.0) / a;
                let better = match leave {
                    None => true,
                    Some(l) => ratio < best_ratio || (ratio == best_ratio && basis[i] < basis[l]),
                };
                if better {
                    leave = Some(i);
                    best_ratio = ratio;
                }
            }
        }
        let Some(r) = leave else {
            return Err("the game LP is unbounded, which payoffs >= 1 exclude: the tableau is corrupt".into());
        };
        if best_ratio <= 0.0 {
            degenerate += 1;
            if degenerate >= DEGENERATE_LIMIT {
                bland = true;
            }
        } else {
            degenerate = 0;
        }
        pivot(&mut tableau, &mut cost, width, r, j);
        basis[r] = j;
        pivots += 1;
        if pivots > cap {
            return Err(format!("the game LP did not converge within {cap} pivots ({k_n} rows, {s_n} states)"));
        }
    }
    // Section 3: both mixed strategies, then the bounds on the original payoffs.
    let mut z = vec![0.0; k_n];
    for (i, &j) in basis.iter().enumerate() {
        if j < k_n {
            z[j] = tableau[i * width + rhs].max(0.0);
        }
    }
    let z_sum: f64 = z.iter().sum();
    let y: Vec<f64> = (0..s_n).map(|s| (-cost[k_n + s]).max(0.0)).collect();
    let y_sum: f64 = y.iter().sum();
    if !(z_sum > 0.0 && y_sum > 0.0) {
        return Err(format!("the game LP ended without a strategy (sum z = {z_sum}, sum y = {y_sum})"));
    }
    let belief: Vec<f64> = y.iter().map(|v| v / y_sum).collect();
    let lower = rows.chunks(s_n).map(|d| dot(d, &belief)).fold(f64::INFINITY, f64::min);
    let mut column = vec![0.0; s_n];
    for (k, d) in rows.chunks(s_n).enumerate() {
        if z[k] > 0.0 {
            column.iter_mut().zip(d).for_each(|(c, &v)| *c += z[k] * v);
        }
    }
    let upper = column.iter().map(|c| c / z_sum).fold(f64::NEG_INFINITY, f64::max);
    if upper - lower > GAP_TOLERANCE * (1.0 + scale) {
        return Err(format!("the game LP's certificate has gap {:.3e} (lower {lower}, upper {upper}; {k_n} rows, \
                            {s_n} states)", upper - lower));
    }
    Ok(GameValue { lower, upper, belief })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// max over a fine grid of the segment b = (p, 1 - p): a lower bound of the exact two-state value, tight to the
    /// grid's resolution times the slopes.
    fn grid_value(rows: &[f64]) -> f64 {
        (0..=200_000).map(|i| {
            let p = i as f64 / 200_000.0;
            rows.chunks(2).map(|d| d[0] * p + d[1] * (1.0 - p)).fold(f64::INFINITY, f64::min)
        }).fold(f64::NEG_INFINITY, f64::max)
    }

    #[test]
    fn two_state_games_match_a_fine_grid() {
        let mut rng = Rng::from_key(&[1]);
        for k in [1usize, 2, 3, 7, 40] {
            for _ in 0..20 {
                let rows: Vec<f64> = (0..2 * k).map(|_| 10.0 * rng.normal()).collect();
                let g = game_value(&rows, 2).unwrap();
                let grid = grid_value(&rows);
                assert!(g.upper - g.lower <= 1e-12 * (1.0 + 30.0), "gap {}", g.upper - g.lower);
                assert!(grid <= g.upper + 1e-12 && g.lower >= grid - 1e-3, "grid {grid}, lp [{}, {}]", g.lower, g.upper);
                assert!((g.belief.iter().sum::<f64>() - 1.0).abs() < 1e-15 && g.belief.iter().all(|&b| b >= 0.0));
            }
        }
    }

    #[test]
    fn larger_games_have_tight_certificates() {
        let mut rng = Rng::from_key(&[2]);
        for (k, s) in [(300usize, 3usize), (50, 10), (500, 26), (5, 26)] {
            let rows: Vec<f64> = (0..k * s).map(|_| rng.normal()).collect();
            let g = game_value(&rows, s).unwrap();
            assert!(g.upper - g.lower <= 1e-12, "k {k}, s {s}: gap {}", g.upper - g.lower);
        }
    }

    #[test]
    fn pure_and_degenerate_games() {
        // One row: the maximiser puts all mass on its best state.
        let g = game_value(&[1.0, 3.0, 2.0], 3).unwrap();
        assert_eq!((g.lower, g.upper), (3.0, 3.0));
        // One state: the value is the smallest row.
        let g = game_value(&[4.0, -2.0, 7.0], 1).unwrap();
        assert_eq!((g.lower, g.upper), (-2.0, -2.0));
        // Many identical and dominated rows (degenerate pivots).
        let mut rows = Vec::new();
        for i in 0..200 {
            rows.extend_from_slice(&[1.0, -1.0, 0.0]);
            rows.extend_from_slice(&[-1.0, 1.0, 0.0]);
            rows.extend_from_slice(&[0.0, 0.0, -(i as f64) * 1e-3]);
        }
        let g = game_value(&rows, 3).unwrap();
        assert!(g.upper.abs() < 1e-12 && g.lower.abs() < 1e-12, "[{}, {}]", g.lower, g.upper);
    }

    #[test]
    fn bad_inputs_raise() {
        assert!(game_value(&[], 2).is_err());
        assert!(game_value(&[1.0, 2.0, 3.0], 2).is_err());
        assert!(game_value(&[1.0, f64::NAN], 2).is_err());
    }
}
