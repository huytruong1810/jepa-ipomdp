<!-- ABSOLUTE PATH: reports/2026-12-02_rust_migration/README.md -->

# Rust migration of the non-autodiff code

Everything that needs no automatic differentiation moves to Rust (`rust/`, built by maturin into `ipomdp._core`); the networks, their training and their inference stay in PyTorch. The new code is deterministic (seeded, identical run to run and for any thread count) and is proven against the exact references and, statistically, against the Python implementation it replaces. It does not reproduce runs of that implementation bit for bit, so the experiments are run again on it. The last commit of the pure-Python implementation is tagged `python-final` (309817b).

Phases: 1 the belief-tree search; 2 the domain core (tables, folds, batched env, exact filter, Wumpus simulator and tracker); 3 the native exact search models (finite POMDPs, the exact Wumpus planner); 4 solver and bounds (incremental pruning, HSVI, information relaxation); 5 agents, BA-POMCP and the span bounds; 6 throughput (concurrent seeds); 7 the reruns.

## Phase 1: the belief-tree search (2026-12-03)

- `rust/ipomdp-core/src/tree.rs` holds the search: PUCT, Dirichlet root noise, exact observation branching, pruning, expectimax backups with cached values, lazy children, arena storage per root. `rust/ipomdp-core/src/rng.rs` holds the keyed random streams. `src/ipomdp/planning/mcts.py` drives the tree and keeps the contract every `SearchModel` relies on: one batched `model.expand` per simulation step over all roots.
- **Checks.**
  - The Rust unit tests pass: expectimax invariants, determinism, identical results on one thread and on many, pruning, and fail-loud inputs.
  - The fast suite: 349 passed, 2 skipped. The tree tests were ported to `export_root`: exact recomputation of every cached value, frontier depths, and the prefix property in the budget.
  - Golden fingerprints were regenerated. Two runs are byte-equal, the second on one rayon thread. `dqn.txt`, the model-free baseline, has no tree and is unchanged.
- **Same distribution as the Python tree** (`compare_trees.py`, log `compare_trees.log`). Root visit counts and root Q values of independent searches were compared per (root, action) by Welch's z, with the project's tolerance of 5 standard errors:

  | Case | Seeds per implementation | Largest \|z\| |
  |---|---|---|
  | A. Tiger, V_3 leaves, 50 simulations, noise 0.25 | 400 | 1.82 |
  | B. Tiger, zero leaves, 8 simulations | 400 | 1.45 |
  | C. untrained Wumpus learned model, prune 1e-3 | 150 | 2.94 |

- **Speed on the CPU** (one torch thread; 64 roots x 50 simulations; median of 5 searches). The GPU is not used here (it is shared with other projects); the GPU timing of a full collection is a separate measurement, not yet made.

  | Search | Python tree | Rust tree | Speed-up | The model's expansions alone |
  |---|---|---|---|---|
  | exact Tiger, V_3 leaves | 209.5 ms | 16.9 ms | x12.4 | 4.7 ms |
  | Wumpus-shaped replay of one stored 64 x 5 x 33 expansion (tree and driver only) | 418.4 ms | 24.8 ms | x16.9 | none |
  | Wumpus learned model on the CPU | 18.4 s | 18.1 s | x1.0 | 18.7 s |

  The last row is set by running the 128-wide networks on the CPU; on the GPU those expansions are far cheaper. The Python tree's cost per Wumpus collection was about 70 of 87 s (`runs/profile/after_async.log`, 2026-11-15).
- **Two measured design choices.**
  - A step uses rayon's thread pool only from 32,768 branches (roots x |A| x |O|) upwards. With 64 Tiger roots, four threads were 40% slower than one.
  - The state store keeps references to each expansion's block and copies only the leaves it gathers. Copying every kept child cost 90% of a Wumpus-shaped search.
- Not done yet: the GPU timing of a full collection, and the slow suite, including the GPU acceptance test.
