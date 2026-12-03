// ABSOLUTE PATH: rust/ipomdp-core/src/tiger.rs
// ==============================================================================
// CANONICAL TIGER POMDP (Kaelbling, Littman & Cassandra, 1998) AS RUST TABLES
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Cassandra's reference file `tiger.95.POMDP`, entry for entry (src/ipomdp/domain/tiger.py, section 1, holds the
//    specification and the guard rails: no observation at t = 0, a door opening re-places the tiger uniformly and
//    emits a uniform observation, the task is continuing). src/ipomdp/domain/tiger.py builds its FinitePOMDP from
//    these tables, so the tensors stay bit-identical to the reference (tests/test_domain.py,
//    test_matches_reference_file). Nothing may be added to or changed in this domain.
// 2. The literals 0.85 and 0.15 are both written out (1 - 0.85 is 0.15000000000000002).
// ==============================================================================

use crate::pomdp::FinitePOMDP;

pub const LISTEN_ACCURACY: f64 = 0.85;
pub const LISTEN_ERROR: f64 = 0.15;
pub const LISTEN_REWARD: f64 = -1.0;
pub const TREASURE_REWARD: f64 = 10.0;
pub const TIGER_REWARD: f64 = -100.0;
pub const DISCOUNT: f64 = 0.95;

/// States TIGER_LEFT, TIGER_RIGHT; actions LISTEN, OPEN_LEFT, OPEN_RIGHT; observations GROWL_LEFT, GROWL_RIGHT.
pub fn build_tiger() -> FinitePOMDP {
    let identity = [1.0, 0.0, 0.0, 1.0];
    let uniform = [0.5, 0.5, 0.5, 0.5];
    let transition = [identity, uniform, uniform].concat();
    let listen = [LISTEN_ACCURACY, LISTEN_ERROR, LISTEN_ERROR, LISTEN_ACCURACY];
    let observation = [listen, uniform, uniform].concat();
    let reward = vec![LISTEN_REWARD, LISTEN_REWARD, TIGER_REWARD, TREASURE_REWARD, TREASURE_REWARD, TIGER_REWARD];
    FinitePOMDP::new(3, 2, 2, transition, observation, reward, vec![0.5, 0.5], DISCOUNT)
        .expect("the canonical Tiger tables are valid")
}
