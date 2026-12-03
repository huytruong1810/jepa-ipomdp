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

## Phase 3 (first part) and the Wumpus simulator: the exact-belief Wumpus planner in Rust (2026-12-03)

- `rust/ipomdp-core/src/wumpus.rs` holds the Wumpus rules, the layout table in `domain/wumpus.py`'s order, the bitset belief, the full-information values, the exact-belief planning model and the planner of a batch of games. The model is searched natively: each game's tree runs on its own rayon thread with keyed streams (`tree.rs`, `NativeModel`). `planning/wumpus_exact_model.py` is now a thin agent, `ExactWumpusPlanner`, over it, and `exact_planner_play.py` plays with it on the CPU.
- `domain/wumpus.py`'s `WumpusSimulator` plays its games in Rust. Row i's layout at reset r comes from the stream (seed, r, i). The games therefore depend on the seed only. The torch simulator drew them from its device's generator, so a CPU and a GPU analysis of one seed saw different games (code audit, `exact_planner_play.py` point 1). All 26 Wumpus golden fingerprints changed and were regenerated; `tiger.txt` is unchanged. Two runs are byte-equal, the second on one rayon thread.
- **Equal to the torch implementation of `python-final`** (`compare_wumpus.py`, log `compare_wumpus.log`):

  | Check | Result |
  |---|---|
  | layout table | equal, 16,380 layouts |
  | rules: every (layout, hunter state, action), 256 running and 16 finished states | 0 mismatches in 22,276,800 steps |
  | full-information table V_k, k <= 10 | equal bit for bit (46.3 M entries) |
  | expansions (R, P, full_info leaves) at 6 roots and 6 lazy children | equal (max difference 0) |
  | search: root visit counts and Q, 4 games, 50 simulations, 100 seeds per implementation | largest \|z\| 1.85 (tolerance 5) |

  The torch planner also searched games that were already over (every Q is 0); the Rust planner does not, because they are absorbing.
- **Speed** (CPU; the frozen configuration has 1000 simulations and full_info leaves).

  | Measurement | torch | Rust | Speed-up |
  |---|---|---|---|
  | first decision of 128 games (the costliest: most layouts consistent) | 193 s on the GPU (2026-10-19) | 10.2 s on 4 threads | x19 |
  | 8 games x 50 simulations, same CPU | 13.46 s | 0.045 s | x297 |

  The speed-up comes from the outcome table: the (next hunter, observation, reward) of every (running hunter state, action, layout), packed in 84 MB. An expansion streams one row per action over the consistent layouts. One rules call per (layout, action) cost 1.39 s per game decision on one thread; the table costs 0.31 s. The value table is stored (k, h, l) for the same reason.
- **End to end, the frozen configuration on the development games** (`exact_planner_dev_check.py`, log `exact_planner_dev_check.log`; analysis seed 12345, never a held-out seed). The Rust simulator draws other layouts, so the comparison goes through the heuristic (risk 0.4), which plays the same games in each:

  | Planner | Games | Exact planner | Heuristic | Gap (exact - heuristic) |
  |---|---|---|---|---|
  | torch (stored smoke, 2026-10-19) | 128 | 475.5 +- 41.2 | 543.7 +- 43.9 | -68.2 +- 25.0 |
  | Rust | 512 | 478.5 +- 20.5 | 584.4 +- 19.7 | -105.9 +- 14.3 |

  The gaps differ by -37.7 +- 28.8 (Welch z -1.31, tolerance 5). The Rust planner won 60.4% of the games and lost 2.0%. The torch planner's held-out play (2026-10-19, other games) had a gap of -86.0 +- 13.3 with 62.3% won and 1.6% lost. **The 512 games took 9.7 min on 4 threads; the torch planner's 512-game play took 8.7 h on the GPU.**
- Fast suite: 354 passed, 2 skipped. Rust unit tests: 11 passed.

## Phase 2 (first part): finite-POMDP tables, the canonical Tiger, the exact filter and the batched env (2026-12-03)

- `rust/ipomdp-core/src/pomdp.rs` holds the validated tables and the exact Bayes filter; `tiger.rs` holds the canonical Tiger tables; `env.rs` holds the batched simulator. `FinitePOMDP` (Python) keeps its torch tensors for the torch consumers and builds the native model at construction; that construction is now the only numeric validation. `belief.py` and `BatchedPOMDPEnv` are thin wrappers. The two-agent tables, the policy graphs and the I-POMDP folds stay in Python until phase 4, because they call the solver and HSVI. `tiger.py` keeps the literals they read and checks them against the Rust tables at every build.
- The env draws row i from the stream (seed, i). A row's episode depends on the seed, its index and its own actions only, as for the Wumpus simulator: not on the batch size, the other rows or the device.
- **Against `python-final`** (`compare_domain.py`, log `compare_domain.log`):

  | Check | Result |
  |---|---|
  | Tiger tables | bit-equal |
  | filter (predict, P(o), tau) on Tiger and five random 26-state POMDPs with a third of all entries 0, 4096 beliefs each | max difference 1.7e-16 |
  | sampling law: every (a, s, s') and (a, s', o) cell of a 26-state POMDP, 600,000 transitions | largest \|z\| 3.69 (tolerance 5); no zero-probability draw |
  | Tiger env, 512 rows x 100 steps (CPU) | 55.5 ms torch, 6.5 ms Rust (x8.5) |
  | Tiger filter, 512 beliefs x 100 updates (CPU) | 23.9 ms torch, 8.3 ms Rust (x2.9) |

- `tests/test_domain.py` passes unchanged in substance: the reference tables, the binomial tests of the env against T, O, R and b0, the filter against path enumeration, and the solver's reference values. It gains two tests: a row's episode does not depend on the batch, and `state_dict` continues bit for bit.
