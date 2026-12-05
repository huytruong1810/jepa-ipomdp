// ABSOLUTE PATH: rust/ipomdp-core/src/lib.rs
// ==============================================================================
// ipomdp-core: THE NON-AUTODIFF CORE (PURE RUST)
// ==============================================================================
//
// DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
// 1. Scope (migration plan of 2026-12-02, phases 1-5): the belief-tree search (tree), seeded keyed random streams
//    (rng), Wumpus World rules, exact belief, exact-belief planning model and simulator (wumpus), finite POMDP
//    tables and the exact Bayes filter (pomdp), the canonical Tiger (tiger) and the batched simulator (env); since
//    phase 4 the exact solver (solver, with its certified matrix-game LP in lp and the dense solves in linalg), the
//    certified brackets (hsvi, relaxation), policy graphs (policy_graph) and the two-agent tiger with the I-POMDP
//    folds (interactive); since phase 5 Bayes-adaptive POMCP, the model-learning baseline (ba_pomcp), the
//    exact-belief Wumpus reference agent (wumpus_reference) and the exact search model of a finite POMDP
//    (exact_model). Nothing here knows about Python; rust/ipomdp-py wraps it as `ipomdp._core`.
// 2. Errors are `Result<_, String>` carrying a message that names the offending value; the bindings raise them as
//    Python ValueError. Nothing is clamped, skipped or replaced by a default (the project's fail-loudly rule).
// ==============================================================================

pub mod ba_pomcp;
pub mod env;
pub mod exact_model;
pub mod hsvi;
pub mod interactive;
pub mod linalg;
pub mod lp;
pub mod policy_graph;
pub mod pomdp;
pub mod relaxation;
pub mod rng;
pub mod solver;
pub mod tiger;
pub mod tree;
pub mod wumpus;
pub mod wumpus_reference;
