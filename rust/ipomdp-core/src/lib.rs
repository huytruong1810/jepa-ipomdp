// ABSOLUTE PATH: rust/ipomdp-core/src/lib.rs
// ==============================================================================
// ipomdp-core: THE NON-AUTODIFF CORE (PURE RUST)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Scope (migration plan of 2026-12-02, phases 1-5): the belief-tree search (tree), seeded keyed random streams
//    (rng), Wumpus World rules, exact belief, exact-belief planning model and simulator (wumpus), finite POMDP
//    tables and the exact Bayes filter (pomdp), the canonical Tiger (tiger) and the batched simulator (env); later
//    phases add the I-POMDP folds, solvers and bounds. Nothing here knows about Python;
//    rust/ipomdp-py wraps it as `ipomdp._core`.
// 2. Errors are `Result<_, String>` carrying a message that names the offending value; the bindings raise them as
//    Python ValueError. Nothing is clamped, skipped or replaced by a default (the project's fail-loudly rule).
// ==============================================================================

pub mod env;
pub mod pomdp;
pub mod rng;
pub mod tiger;
pub mod tree;
pub mod wumpus;
