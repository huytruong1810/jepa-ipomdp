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

## Phase 4: the solver, its LPs, HSVI, the information relaxation, the policy graphs and the I-Tiger folds (2026-12-04)

- **What moved** (`rust/ipomdp-core/src/`):
  - `solver.rs`: incremental pruning with ε-pruning, the finite horizon, the infinite horizon with its proven stop, `action_value_functions`, `backup`, the exact sup-norm distance.
  - `lp.rs`: every linear program of the solver and of the policy graphs is the value of a matrix game. A dense simplex (Dantzig's rule, Bland's after 32 degenerate pivots) returns both players' mixed strategies, hence a certified interval [lower, upper] for the value (weak duality, evaluated on the original payoffs). Each caller takes the side its guarantee needs. A vector is pruned only when upper ≤ ε. A witness belief is accepted only when lower > 0. A sup norm is reported by its upper end. Measured gaps are about 1e-15, and a gap above 1e-9 (relative) raises. This replaces scipy's HiGHS, whose answers hold to its feasibility tolerance, 1e-7.
  - `hsvi.rs`: python-final's HSVI, step for step. `relaxation.rs`: the information relaxation. `policy_graph.rs`: policy graphs, their exact values (`linalg.rs`, LU with partial pivoting), envelopes, plan graphs and stationary graphs. `interactive.rs`: GD2005's Table 1, the noise model, observation lumping, the folds and the growl counters.
  - `domain/{solver, bounds, policy_graph, interactive, multiagent_tiger, reduction}.py` are thin wrappers that keep their API and design notes. Python keeps three things:
    - the HSVI trial loop and its checkpoint files, now tagged with the implementation (a checkpoint of python-final is refused);
    - the relaxation's reveal rule;
    - `nested_problem`.
  - `solve_finite_horizon` and `plan_graph` take an optional discount (1.0 for the undiscounted GD2005 examples). It replaces the example script's override of the model's discount.
- **The prune's seed beliefs are an input.** An ε-pruned set is not unique: it depends on the beliefs that seed W in each prune. The pruned set also defines agent j's level-0 controller, and so the I-Tiger folds.
  - The first port seeded W from its own keyed stream. It kept 16 of python-final's 17 level-0 vectors, the level-1 fold had 24 states instead of 26, and two slow tests failed.
  - The prune now takes the seeds as an argument, and `solver.seed_beliefs(S)` passes python-final's draws: the simplex vertices plus 256 Dirichlet(1) draws from numpy's `default_rng(0)`.
  - With them, the folds are python-final's bit for bit. The analysis checks every run's fold against a benchmark file's digest, so the benchmark files of 2026-11-23 remain usable.
- **Against python-final** (`compare_bounds.py`, log `compare_bounds.log`; tolerances fixed before the run):

  | Check | Result |
  |---|---|
  | a. Tiger V_h(b0), h = 1..10 | largest error to the references 5.0e-11; the same number of vectors at every horizon; the two Γ_h within 1.4e-14 (sup norm) |
  | b. Tiger, certified V* (tolerance 1e-3) | 196 iterations each; V*(b0) = 19.3704670113 in both; bound 9.8e-4 |
  | c. ε-pruning of 300 random vectors over 3 states, ε = 1e-9, 1e-2, 1 | the same 10 vectors kept, loss 6.7e-16 |
  | d. the I-Tiger folds | level 1: 26 states, digest 957782ffdac6d103; level 2: 14 states, digest 040365f4b6004495 (both equal); j's level-0 controller bit-equal (17 nodes); controller values 8.23784 and 15.356688 (largest difference 8.9e-15); level-0 bracket [8.238018, 8.287919] (difference 2.8e-14) |
  | e. the information relaxation, delays 0 and 1, both levels | U(b0) equal to 10 decimals (level 1: 20.9197988719, 19.9618695991; level 2: 15.0473498620, 14.5152633982); the same number of beliefs |
  | f. unseeded level-1 HSVI, 100 trials: the bounds within 1e-9 at every report | **FAIL**: the bounds differ by up to 0.37, and the final vectors differ |

- **Why check f failed** (`compare_hsvi.py`, log `compare_hsvi.log`; written after the failure, to find its cause):
  - **Where the two searches part.** They part at the fourth decision of trial 1, at depth 3. That belief follows a door opening, which resets the tiger, so it is left-right symmetric. The probability-weighted excess gaps of GROWL_LEFT|SILENCE and GROWL_RIGHT|SILENCE are therefore equal in exact arithmetic.
    - numpy's sums made GROWL_RIGHT larger by 7.1e-15, about an ulp at 42.
    - Rust's sums made GROWL_LEFT at least as large.
    - Each implementation takes its first maximiser. Both choices are valid HSVI steps, and both brackets are proofs. `hsvi.rs` (section 6) expected such a tie; check f assumed none would occur in 100 trials, and one occurs in the first.
  - **The same algorithm where nothing is tied.** On five random POMDPs (4 to 12 states, one with a third of its entries 0), the two implementations follow the same trajectory for 40 trials. The bounds agree within 2.1e-14 at every trial, and the vector counts, final vectors, actions and successor pointers are equal.
  - **The level-1 runs as two searches.** After 100 trials, L(b0) is 16.4460 (python-final) and 16.4684 (Rust), with 6,746 and 6,884 vectors. Over the ten reports, Rust's L(b0) is higher by 0.0036 to 0.0551.
- **GD2005, Section 7.3** (`gd2005_level1_examples.py`): the output is identical to the stored log apart from the commit line, and the script runs in 4 s.
- **Speed** (CPU; python-final on one numpy thread, Rust on 4 rayon threads; the Rust column includes the Python glue, such as the reveal rule's labels):

  | Step | python-final | Rust | Speed-up |
  |---|---|---|---|
  | Tiger, horizons 1-10 | 0.85 s | 5 ms | x161 |
  | Tiger, certified V* (tolerance 1e-3) | 97.1 s | 0.29 s | x333 |
  | level 1: the nested problem (j's level-0 brackets and controller, the fold) | 24.2 s | 1.9 s | x13 |
  | level 1: relaxation, delay 0 / delay 1 | 15.7 s / 53.4 s | 1.4 s / 4.3 s | x12 / x12 |
  | level 1: HSVI, 100 trials (different paths after trial 1, similar vector counts) | 225.1 s | 20.9 s | x11 |
  | level 2: the nested problem | 23.9 s | 2.2 s | x11 |
  | level 2: relaxation, delay 0 / delay 1 | 6.2 s / 31.0 s | 1.3 s / 3.3 s | x5 / x9 |

- **Tests.**
  - Rust unit tests: 39 passed, 21 of them phase 4's, including thread-count invariance of the HSVI kernels.
  - Fast suite: 356 passed, 2 skipped (CUDA only).
  - The slow CPU tests of the solver and the I-Tiger bounds: 4 passed in 20 s. The exact-model planner: 2 passed in 9.9 s.
- **The I-Tiger benchmark files, rebuilt** (2026-12-04, on `ab24e11`).
  - Script `rebuild_itiger_benchmarks.sh`; logs `itiger_level{1,2}_benchmark.log` and `itiger_level{1,2}_artifact.log`; files in `runs/benchmarks/rust/`, beside the files of 2026-11-23.
  - The check is `check_itiger_benchmarks.py`, log `check_itiger_benchmarks.log`.
  - The recipe is the old one: the relaxation at delays 0, 1 and 2, a seeded HSVI, then 1,000 unseeded HSVI trials whose vectors form the file, with the delay-2 bound as the upper end.
  - The rebuild ran as one CPU unit: nice 19, 4 rayon threads, 54 min of wall time and 3.0 h of CPU time. ipomcp's 16-worker CPU queue ran throughout.

  | | Level 1, 2026-11-23 | Level 1, Rust | Level 2, 2026-11-23 | Level 2, Rust |
  |---|---|---|---|---|
  | fold digest | 957782ffdac6d103 | equal | 040365f4b6004495 | equal |
  | relaxation, delay 2: U(b0) | 19.6692 (4-decimal print) | 19.66921037717995 | 14.2574 (4-decimal print) | 14.257375293123703 |
  | relaxation, delay 2: beliefs, time | 373,458, 1,803 s | 373,458, 55 s | 303,970, 1,002 s | 303,970, 50 s |
  | seeded HSVI (40 and 60 trials): L, U, time | 16.2677, 19.9619, 1,180 s | the same to 4 decimals, 57 s | 13.2220, 14.4251, 740 s | the same to 4 decimals, 37 s |
  | unseeded HSVI, 1,000 trials: L(b0), vectors | 16.550986, 49,909 | 16.552576, 50,898 | 13.2626832451401, 67,241 | the same to the last digit, 67,241 |
  | unseeded HSVI, 1,000 trials: time | about 14.6 h (three launches) | 29 min | 6.6 h | 19 min |
  | the file's bracket | [16.5510, 19.6692] | [16.5526, 19.66921] | [13.2627, 14.2574] | [13.2627, 14.25738] |

  - **Level 2 reproduces the old search.** The two searches never part: the bounds and vector counts equal the old run's at every report. All 67,241 vectors agree within 5.7e-13, and their actions are equal.
  - **Level 1 parts at the tie of trial 1.** Its lower end comes out higher by 0.0016. The two brackets overlap, as two proofs about one fold must.
  - **The old files' upper ends were 4-decimal prints.** At level 1 the print, 19.6692, is 1.04e-5 below the proven bound 19.66921038. Strictly, that upper end is not a proof, though the gap is far below every printed number (the width stays 3.118). At level 2 the print, 14.2574, is 2.5e-5 above the proven 14.25737529, which is valid. The new files store the full values.
  - **The reference agents of the old and new files** (the exact filter and the best lower-bound vector's action) play 512 development episodes (seed 12345, 100 steps).
    - Level 1: both score 16.496 +- 1.302, and their returns differ in 1 episode.
    - Level 2: both score 12.263 +- 1.220, and their returns are identical.
  - **Memory.** The rebuild unit peaked at 2.2 GB of cgroup memory, page cache included; python-final's delay-2 relaxation took 4.5 to 5.8 GB. The HSVI runs held 0.63 to 0.67 GB, against 0.76 to 0.77 GB before.
  - The reruns will use the new files.

## Phase 5: agents, BA-POMCP and the span bounds (2026-12-04)

### Vector sets in tiles, several sets per pass

- **What changed.**
  - `solver.rs`, section 4: the beliefs go through the vectors 8 at a time. Each vector is read once per tile and dotted with the tile's beliefs side by side. Every dot product keeps the summation order of the one-belief loop, so values and first maximisers are unchanged bit for bit (Rust unit test on partial tiles, ties, zero beliefs and one state).
  - `best_in_sets` (`domain/solver.py`, section 6) evaluates several sets in one pass over all their vectors and returns the value and the first maximiser of every set at every belief.
  - `error_bounds` (`interpretability/error_bounds.py`, section 6) now makes two passes, one per belief array; before, it made about ten through the per-set calls. `q_values`, which the exact-belief and decoded-belief agents of the analysis use, now makes one pass instead of |A|.
- **Against the per-set calls and python-final** (`compare_span_bounds.py`, log `compare_span_bounds.log`). The inputs are the exact beliefs of 512 random development episodes of 100 steps, each paired with a "decoded" belief: the exact belief mixed with a Dirichlet draw. The sets are Tiger's certified V* and Q* sets and the reference sets of the level-1 I-Tiger benchmark file.

  | Check | Tiger | Level-1 I-Tiger (50,898 vectors, 51,200 pairs) |
  |---|---|---|
  | a. two passes against the per-set calls of this tree: the 21 report fields | all equal | all equal |
  | b. against python-final (tolerance 1e-9) | largest difference 2.2e-16 | largest difference 5.6e-17 |
  | suboptimal-decision rate (this tree / python-final) | 0.0618 / 0.0618 | 0.0411 / 0.0411 |

- **Seconds per `error_bounds` call at the level-1 I-Tiger scale** (CPU; python-final on one BLAS thread, Rust on 4 threads):

  | python-final | Rust, per-set calls before the tiles | per-set calls with the tiles | two passes |
  |---|---|---|---|
  | 180.5 | 112 | 30.8 | 16.4 |

  The I-Tiger analysis makes two calls per seed, so the span bounds take about 33 s per seed, against about 3.7 min with the per-set calls before the tiles. (The 112 s figure is one timing of the same inputs' shapes on the parent commit, `3ec7d4f`.)

### BA-POMCP

- **What changed.**
  - `rust/ipomdp-core/src/ba_pomcp.rs` holds the agent: its particles, the search (UCB1, one node per simulation, the UNIFORM or EXPECTED_MDP rollout), the rejection-sampling belief update and the expected-model value iteration. It follows the numpy implementation of python-final statement for statement. `baselines/ba_pomcp.py` now only validates, converts and documents.
  - Three deliberate differences (module header, section 7):
    - A simulation reads its particle's counts plus its own increments, in the order it made them, instead of copying 2,496 numbers per step on the level-1 fold. The sums are the same floating-point sums.
    - The rejection cap is counted per attempt (rejection_cap x K attempts) instead of before each batch of 4 K. It is a fail-loud guard that no campaign reached.
    - The EXPECTED_MDP value iteration sums in index order (same tolerance, 1e-10), so a rollout policy can differ from python-final's only at an exact tie.
  - `BAPOMCPBatch` acts and updates its agents on rayon threads. Each agent owns a keyed stream, so the results do not depend on the thread count (tested with 1 and 3 threads).
  - Agents pickle and deep-copy through the Rust state, random stream included, and continue exactly. A python-final pickle is refused.
- **Against python-final, in distribution** (`compare_ba_pomcp.py`, log `compare_ba_pomcp.log`). The two implementations draw different random numbers, so the check runs independent agents in each and compares every statistic by a z score (tolerance 5).

  | Check | Agents per implementation | Statistics | Largest \|z\| |
  |---|---|---|---|
  | A. Tiger, point-mass prior, root decision at six beliefs | 200 per belief | action shares, mean root Q | 2.57 |
  | B. Tiger, the paper's prior, root decision at b0, both rollouts | 200 per rollout | action shares, mean root Q | 1.92 |
  | C. Tiger, three left growls, 2,000 particles: share on TIGER_LEFT | 100 | 0.7760 / 0.7766 (exact posterior 7/9 = 0.7778) | 0.24 |
  | C. Level-1 I-Tiger, C-r's main prior, one update: share on each of the 26 states | 100 | 26 shares | 2.83 |
  | D. Level-1 I-Tiger, main and known_t priors, root decision at b0 | 100 per prior | action shares, mean root Q | 1.87 |
  | E. 256 point-mass episodes of 100 steps, gap to the optimal agent (this tree only) | 256 | -6.58 +- 1.66 against python-final's logged -6.22 +- 3.27 | 0.10 |

  - **The point-mass search is noisy in both implementations.** At 1,000 simulations a door is opened in 5-8% of the searches at P(tiger left) 0.85 and 0.15, and the agent listens in 3-6% at 0.97 and 0.03. The unit test asserted the optimal action for three seeds per belief: python-final's streams passed it, and one seed of the Rust streams failed it. It now asserts a significant majority over 60 agents (the share less 5 standard errors above 1/2).
- **Seconds per call, one agent** (CPU; python-final on one numpy thread, Rust on one thread):

  | Call | python-final | Rust | Speed-up |
  |---|---|---|---|
  | Tiger decision, 1,000 simulations, 1,000 particles (six beliefs, two priors) | 0.055 to 0.075 | 0.0024 to 0.0030 | x21 to x25 |
  | Tiger update, 2,000 particles | 0.0013 | 0.0002 | x7 |
  | Level-1 I-Tiger decision, main / known_t prior | 0.114 / 0.110 | 0.0076 / 0.0076 | x15 / x14 |
  | Level-1 I-Tiger update, 1,000 particles | 0.0150 | 0.0033 | x5 |

  A batch of 256 point-mass agents on 4 threads took 22 s for 25,600 decisions and updates (0.87 ms per decision).

### The C-r campaign and the paired episodes, ported

- **`ba_pomcp_baseline.py` (C-r)** keeps its method, arms, seed streams and quantities. It now writes to `runs/baselines/ba_pomcp_rust/` and reads the rebuilt benchmark file `runs/benchmarks/rust/itiger_level1.pt`; the first campaign's files in `runs/baselines/ba_pomcp/` stay the record of the numpy implementation (its pickled agents are refused). An evaluation copy is a deep copy of the learned agent with its own stream; a chunk's 32 agents act on parallel threads; every worker of `parallel` runs on one rayon thread, at most 4 workers.
- **`paired_episodes.py`** replaces `itiger_paired_episodes.py` (C-s.2) and serves both domains: it plays a sweep's greedy learned planner on C-r's 256 episodes against the exact optimal agent (Tiger) or a benchmark file's reference agent (I-Tiger). Its readout computes BA-POMCP minus ours from the campaign's own evaluation files, so the Tiger comparison no longer reads C-q.3's log of the numpy tree.
- **Smoke runs** (one thread, nice 19):

  | Step | Measured | Before |
  |---|---|---|
  | C-r, seconds per decision from b0 (100 decisions per arm; the simulator step and the update included) | Tiger 0.000 to 0.003; I-Tiger 0.012 to 0.013 | I-Tiger learning about 0.31 (6,135 to 6,322 s per run) |
  | C-r, the smoke's projection per arm (10 runs x 456 episodes) | Tiger 0.0 to 0.4 CPU-hours; I-Tiger 1.5 to 1.6 | the I-Tiger campaign took about 41 h on 4 workers |
  | Paired episodes, one Tiger seed (256 x 100 steps at N = 50, model build included; development seed 12345 on copies of two stored runs) | 61 s, 0.8 GB | not timed on Tiger (C-q.3 played these episodes in its budget sweep) |

  The projection of the whole C-r campaign is about 4 CPU-hours, about an hour on 4 workers; the campaign itself will measure it.

### The exact Wumpus belief and the reference agent

- **What changed.**
  - The exact filter (`wumpus.rs`, section 7) keeps each game's belief as a 16,380-bit mask of consistent layouts and returns integer counts: consistent layouts, and per cell the layouts with a pit, the wumpus and the gold. A marginal is one division of two counts; python-final summed weights 1/n. `WumpusBeliefTracker.filter_episodes` filters whole episodes in one call (games on rayon threads) and returns the T + 1 marginals as before.
  - The reference agent's rules a-e run in `wumpus_reference.rs`. Every probability they test is a ratio of layout counts, so the tests are exact: P = 0 is a zero count, P = 1 a count equal to the consistent layouts. python-final compared float dangers, so two frontier cells of exactly equal danger could be ordered by rounding noise, and a danger exactly at the threshold could fall on either side of it. Here equal dangers go to the nearer stepping-off node, and the gamble test is the count ratio rounded once to float64 against the threshold (module header, section 2).
  - Four Wumpus diagnostics read the Python agent's private fields (`phantom_reward_diag.py`, `coverage_games.py`, `branch_games.py`, `counterfactual_diag.py`). Their headers now state that they run on tag `python-final`; their numbers are a record of that code.
  - `tests/test_wumpus_agents.py` took 1 to 3 minutes and was marked slow; it now takes under a second and runs in the fast suite.
- **Against python-final** (`compare_wumpus_belief.py`, log `compare_wumpus_belief.log`). python-final's agent played 256 games of 50 steps at each of the analysis's three thresholds, on two development seeds. This tree replayed every decision on the recorded histories, so decisions after a difference are compared too. Games run 32 per call: python-final's tracker steps every (game, layout) pair as torch tensors, and one call over 256 games grew past 8 GB (the first attempt was stopped).

  | Check | Result |
  |---|---|
  | a. decisions, threshold 0 (2 x 12,800) | all equal |
  | a. decisions, threshold 0.4, the paper's heuristic (2 x 12,800) | 8 and 12 differ, all at exact danger ties (2 and 3 games of 256) |
  | a. decisions, threshold 1 (2 x 12,800) | 281 and 249 differ (17 and 18 games of 256): 16 and 21 at exact ties; 265 and 228 at a certain death (P = 1 exactly). python-final's float marginals put some of these dangers just above 1, so it idled; this agent takes the gamble that the rule allows at threshold 1 |
  | b. filter on the threshold-0.4 games and on 256 random games: layout counts and hunter states | equal |
  | b. pit, wumpus and gold marginals (tolerance 1e-12) | largest difference 2.9e-15 and 3.8e-15 |
  | c. supervision targets: cell, heading, live flags; soft targets (tolerance 1e-6) | equal; largest difference 0 |

  Any difference outside the two classes would have failed check a.
- **Seconds** (CPU; python-final on one torch thread, Rust on 4 threads; both in calls of 32 games):

  | Call | python-final | Rust | Speed-up |
  |---|---|---|---|
  | the reference agent's 256 games of 50 steps, simulator included (six arms) | 32.3 to 38.4 | 0.27 to 0.59 | x61 to x131 |
  | `filter_episodes`, the 256 threshold-0.4 games | 30.0 | 0.17 | x174 |
  | `filter_episodes`, 256 random games | 32.6 | 0.24 | x139 |

### The exact search model of a finite POMDP, searched natively

- **What changed.**
  - `exact_model.rs` expands beliefs of any finite POMDP: the rewards b . R(., a), the predicted distribution, the observation probabilities as the normalisers of the posteriors, the children and their leaf values (the best vector of a set, or 0). A zero-probability observation gets the predicted distribution as its child, as before. The arithmetic is the exact filter's, so every child equals `belief_update`'s posterior bit for bit, and the leaf values equal `AlphaVectorSet.value` bit for bit. `ExactSearchModel.expand` is one call of it; the torch einsum implementation is gone.
  - `BeliefTreeSearch.search` runs the whole search of an `ExactSearchModel` inside Rust (`TreeSearch.search_exact`, `BatchSearch::search_native`). The roots are keyed exactly as in the stepwise search and the trees are kept, so the statistics, `export_root` and the invariant check read the same trees as before. A wrapper of the exact model (`PrunedModel`, `RiskMarginModel`, ...) changes the expansions in Python and is still driven step by step.
  - `planner_budget.py` read the Python tree's root objects; it now reads `export_root` and was rerun (below). Five Wumpus diagnostics read the same objects (`q_localise_diag.py`, `obs_fit_vs_latent.py`, `target_rule_smoke.py`, `macro_reach_diag.py`, `feature_localise.py`), and a sixth, `self_loop_diag.py`, subclasses the Python tree and edits its nodes; phase 1 missed them, and their headers now state that they run on tag `python-final`.
- **Checks** (`compare_exact_search.py`, log `compare_exact_search.log`). The models: Tiger with V_3 leaves and with zero leaves; Tiger with an exact LISTEN, whose certain beliefs meet zero-probability observations; the level-1 and level-2 I-Tiger folds (26 and 14 states) with zero leaves and with 40 random leaf vectors.

  | Check | Result |
  |---|---|
  | a. native against Python-driven search: 7 models x 24 configurations (budgets 1, 16 and 200; root noise 0 and 0.25; pruning off and on; temperatures 0 and 1) x 3 searches in a row | identical everywhere: policies, root statistics, random states and every node of the exported trees |
  | b. expansions of 512 beliefs per model against python-final's torch model (tolerance 1e-12) | largest differences: rewards 4.3e-14, probabilities 3.3e-16, children 4.4e-16, leaf values 5.7e-14; the exact-LISTEN Tiger's 70 zero-probability branches agree too |
  | c. greedy agent with V_3 leaves at N = 128 on 64 Tiger episodes (independent episodes and streams) | mean discounted return python-final 17.91 +- 3.43, native 19.44 +- 3.21 (z +0.32, tolerance 5) |

  The Rust unit tests add the same equality against the core's own stepwise driver, invariance to the thread count (1 and 4 threads), and that a failed native search leaves no trees for `finish()` to read.
- **Seconds** (CPU; python-final on one torch thread, Rust on 4 threads; medians of 5):

  | Search | python-final | this tree, driven from Python | native | Speed-up against python-final |
  |---|---|---|---|---|
  | 64 Tiger roots x 100 simulations, V_3 leaves | 0.369 | 0.073 | 0.0056 | x66 |
  | 64 level-1 fold roots x 100 simulations | 0.427 | 0.073 | 0.0133 | x32 |
  | greedy agent, 64 Tiger episodes of 100 steps at N = 128 | 59.3 | 11.8 | 0.62 | x96 |

  One expand of 4,096 beliefs: Tiger 3.6 against 1.2 ms (x3), the level-1 fold 34.9 against 8.8 ms (x4).

- **The budget curve, rerun** (`reports/2026-11-16_code_audit/planner_budget.py`, log `planner_budget.log` in this folder; the Python tree's log stays in `2026-11-16_code_audit/`). The whole script took 24 s; on the Python tree it took about an hour (the certified V* solve alone 413 s, now 1 s). Part A's guarantee holds in both runs: the largest (error - bound) is -1.49e-02. The root decision flips over the budgets at the same beliefs in both runs, P(left) 0.95 and 0.97 with zero, V_1 and V_3 leaves (the Python tree also at 0.99 with V_1 leaves, the Rust tree at 0.9 with zero leaves, at N = 1), and never with V_8 or V_12 leaves; at which budgets it flips moves with the random streams. Part B, the greedy agent's discounted return minus the optimal agent's on 256 paired episodes (+- 1.96 standard errors; the two runs play different episodes, as the env's draws changed in phase 2):

  | Leaves, budget | Python tree | Rust, native |
  |---|---|---|
  | zero, N = 2 | -5.44 +- 2.88 | -3.59 +- 3.23 |
  | zero, N = 4 | -5.93 +- 3.06 | -4.29 +- 3.18 |
  | zero, N = 16 | -2.89 +- 2.79 | -5.11 +- 3.08 |
  | zero, N = 32 | -1.06 +- 1.99 | -0.04 +- 2.08 |
  | zero, N = 64 | -0.65 +- 1.62 | -1.41 +- 1.48 |
  | zero, N = 128 | -4.26 +- 2.81 | -1.53 +- 2.54 |
  | V_3, N = 4 | -4.13 +- 2.88 | -3.22 +- 2.83 |
  | V_3, N = 128 | -0.23 +- 0.46 | -0.20 +- 0.83 |
  | V_8, N = 8 | -0.75 +- 1.10 | -0.07 +- 0.66 |
  | V_8, N = 32 to 128 | 0 | 0 |

  Every pair agrees within its noise (the largest |z| is 1.41, zero leaves at N = 128). The finding stands: with biased leaves the return is not monotone in the budget (zero leaves lose about 5 at N = 16 and nothing at N = 32), and better leaves remove the losses. The fall to -4.3 at N = 128 that the Python tree's run showed is not significant in the rerun (-1.5 +- 2.5).

- **Tests** (on this part's commit):
  - Rust unit tests: 59 passed, 6 of them this part's.
  - Fast suite: 370 passed, 2 skipped (CUDA only).
  - Golden CPU fingerprints: unchanged (27 cases and the 24 option checks).
  - Slow CPU tests: 6 passed in 44 s. The exact-model planner's two take about 2 s; they took 9.9 s in phase 4.

## Phase 6: throughput on the GPU (2026-12-05)

The question: with the tree in Rust, how long does a training seed take on the GPU, and do several seeds at once pay? `throughput.py` rebuilds a stored development run, loads its trained networks and times the training loop's own `collect_and_train` and `evaluate` (its header has the design; `throughput.sh` lists the 18 runs, log `throughput.log`). It prints timings only. Each run measures 5 collections and one evaluation per process, with all k processes on the GPU for every measured second. A seed's time is projected from the medians: the configured collections, evaluations and whole-buffer retrains, without checkpoints, figures and the analysis.

- **The headline.** Three settings together decide a seed's time, and the first matters most.
  - **`CUDA_LAUNCH_BLOCKING=1`, which the week queue exports, costs a factor 2.3 to 2.6 on the Tiger-size networks and 16% on the Wumpus recipe.**
  - **Two training processes at once give 1.5 to 1.7 times the seeds per hour, but only with asynchronous launches.** With blocking launches two processes are slower than one.
  - Four processes add nothing over two; threads of one process lose.
- **Minutes per seed for each process, and seeds per hour in brackets** (5 collections per run; one run each unless two are given):

  | Case | Launches | 1 process | 2 processes | 4 processes |
  |---|---|---|---|---|
  | Tiger, default configuration (40 collections) | asynchronous | 21.7 (2.76); again 19.8 (3.03) | 53.7 (2.23); again 23.8 (5.04) | 47.7 (5.03) |
  | Interactive Tiger, level 1, decoder (40 collections) | asynchronous | 20.6 (2.91) | 28.4 (4.23) | 64.0 (3.75) |
  | Wumpus recipe (100 collections, two retrains of 6,400 updates) | asynchronous | 133.5 (0.45) | 169.8 (0.71) | 362.5 (0.66) |
  | Tiger | blocking | 50.3 (1.19) | not run | not run |
  | Interactive Tiger | blocking | 52.9 (1.14) | not run | not run |
  | Wumpus recipe | blocking | 154.4 (0.39) | 366.0 (0.33) | not run |

  - The runs are single measurements on a shared laptop, and they vary. Tiger at one process gave 19.8 and 21.7 min (17.5 in a smoke run before the log). The first Tiger run at two processes (53.7 min) is an outlier that the repeat (23.8 min) did not reproduce; it was not steady in itself (60 s of play in its first collection, 43 s in its last). Read the table to about 10%.
  - The best measured setting is two processes with asynchronous launches: Tiger 5.0 seeds per hour, Interactive Tiger 4.2, the Wumpus recipe 0.71. Against one process with blocking launches, today's queue setting, that is 4.2, 3.7 and 1.8 times.
- **Why two processes help and four do not.** One process keeps one core busy and the GPU 12% (Tiger) or 32% (Wumpus) busy. Two Wumpus processes take the GPU to 91%, so a third finds no room. On Tiger four processes reach 60%, but each runs at the speed of a blocking run (47.7 against 50.3 min). That fits a GPU that serves one process's context at a time and switches between them kernel by kernel; the cause was not isolated.
- **Threads of one process share one context but also the interpreter lock, and lose** (`threads` mode, a timing experiment only): Tiger at two threads 49.7 min per seed (2.42 seeds per hour), at four 154.3 (1.56); the Wumpus recipe at two 205.1 (0.59).
- **Seconds per collection at one process** (play of 64 episodes / 64 updates / one evaluation of 128 episodes):

  | Case | Asynchronous | Blocking | Milliseconds per update (asynchronous / blocking) |
  |---|---|---|---|
  | Tiger | 22.4 / 5.7 / 22.3 | 48.3 / 16.0 / 55.8 | 89 / 250 |
  | Interactive Tiger | 20.6 / 4.2 / 30.3 | 53.9 / 14.2 / 56.0 | 66 / 221 |
  | Wumpus recipe | 22.2 / 16.5 / 42.5 | 33.4 / 16.1 / 55.5 | 257 / 251 |

- **What a process needs.** One core, 2.4 GB of host memory, and on the GPU 370 MiB (Tiger), 474 MiB (Interactive Tiger) or 2,456 MiB (Wumpus recipe, outside a retrain). Two Wumpus processes held 4.9 GB of GPU memory and four held 9.8 GB; `main.py`'s guardrail trips at 13.5 GB device-wide.
- **Against the stored runs of the Python tree** (training time per seed from the stored `main.log` timestamps, medians over the sweep's seeds):

  | Sweep | Stored, Python tree | Now, same launch setting | Factor |
  |---|---|---|---|
  | Tiger, `polyak` (asynchronous launches; the runs predate the blocking setting) | 50 min | 19.8 to 21.7 min | x2.3 to x2.5 |
  | Interactive Tiger level 1, the two E1 arms (blocking) | 71 and 78 min | 52.9 min | x1.3 to x1.5 |
  | Wumpus recipe, held-out seeds 10-14 (blocking) | 192 min | 154.4 min | x1.2 |

  The tree was most of a seed's CPU time, but with it gone the seed is not GPU-bound: it is bound by the launch of small kernels and by the updates.
- **Where the time goes now** (one collection under cProfile with blocking launches, which attribute GPU time to the calling operation).
  - Tiger: of 48 s of play, the model's expand is nearly all. Its 102,500 linear layers take 12 s and its 41,000 RMS normalisations 17 s. The Rust tree's own calls take under 1 s. An expand is about 80 small kernels at about 0.1 ms each on this machine's GPU path (WSL), whatever their size. Asynchronous launches overlap part of that cost with the Python code between two kernels.
  - Wumpus recipe: the updates dominate. A seed makes 19,200 of them (6,400 beside the collections, 12,800 in the two retrains) at 257 ms, 82 of its 133.5 minutes; 98 ms of an update is the backward pass. That part is automatic differentiation and stays in PyTorch.
- **The launch setting and concurrency change no bit** (`gpu_checks.sh`, log `gpu_checks.log`).
  - Two fingerprint cases on the GPU (the tiny Tiger configurations and the tiny Wumpus recipe) are byte-equal with blocking launches, with asynchronous launches, and in two processes at once.
  - A real-size run, `main.py` on canonical Tiger for 7 collections, ends in the same complete state (SHA-256 of every tensor in `latest.pt`) under the same four conditions.
  - So a rerun's numbers do not depend on the setting chosen for speed.
- **The GPU acceptance test passes** (`tests/test_world_model_acceptance.py`, 5 passed in 11 min 10 s with asynchronous launches; 40 to 50 min before the migration). With it every check that phase 1 left open is made.
- **`sweep.py --parallel k`** trains up to k seeds at a time (module header, section 8). Each seed is still its own `main.py` process, so its bits are those of a run alone. The analyses follow one by one. A failed run stops new runs from starting and the sweep then raises (tested with a stand-in for `main.py`). It is not part of a sweep's recorded condition.
- **Tests.** Fast suite: 371 passed, 2 skipped (CUDA only).
- **Not measured.**
  - Three processes.
  - The GPU memory of two Wumpus processes during a retrain, which builds a second set of networks for a moment.
  - The analysis step of a seed.
  - How often the WSL driver fault of 2026-11-14 ("CUDA error: unknown error", three hits that day, the reason for the blocking setting) occurs with asynchronous launches. About two hours of asynchronous runs here saw none.
- **For the reruns** (training only, if level 2 of Interactive Tiger runs like level 1): 20 Tiger seeds, 40 Interactive Tiger seeds and 10 Wumpus seeds take about 78 hours at the queue's present setting (blocking launches, one seed at a time) and about 28 hours with asynchronous launches and two seeds at a time.
- **Since 2026-12-06 the week queue launches asynchronously, one seed at a time** (`runs/week/queue.sh` exports `CUDA_LAUNCH_BLOCKING=0`; `tools/fingerprint/gpu_run.sh` defaults to the same).
  - At one seed at a time a training process keeps its footprint of one core and 2.4 GB, so the gain costs the machine's other project nothing. Two seeds at a time stay an option of `sweep.py --parallel 2` for hours in which a second core and 2.4 GB more are free.
  - The same reruns then take about 43 hours of training: 20 Tiger seeds at 20.7 minutes, 40 Interactive Tiger seeds at 20.6 and 10 Wumpus seeds at 133.5.
  - The driver fault is handled as before: `gstep` reruns a step once and `sweep_retry` reruns a seed from scratch, up to five attempts. Its rate under asynchronous launches is still unmeasured; `runs/week/aborted.log` and `queue.log` will show it.
  - Not tested on the GPU yet: the change is one exported value, and the first queue stage after it is its test.

## Phase 7: the reruns (from 2026-12-08)

The reruns repeat registered designs on the migrated code, frozen at commit `f89acab` with the built extension's SHA-256 (`runs/week/rerun_guard.sh`). The registration is PROTOCOL.md C-u (`reports/2026-10-19_eval_protocol/PROTOCOL.md`); nothing of a rerun is read before its readout.

- **The smoke first** (stage `j0_gap_smoke`, development seeds 100 and 102, asynchronous launches, the process tree pinned to two CPUs; `runs/itiger/gap_smoke/cost.log`):

  | Step | Migrated code | Python tree (`runs/itiger/smoke/cost.log`, stored sweeps) |
  |---|---|---|
  | Tiger seed, training and analysis | 15 min | about 57 + 16 min |
  | Interactive Tiger seed, training (level 1, level 2) | 14 min, 14 min | 65 to 74 min |
  | Interactive Tiger seed, analysis (level 1, level 2) | 4 min, 3 min | 24 to 26 min |
  | Peak process memory, training / analysis of level 1 | 2.7 GB / 2.4 GB | 2.8 GB / 4.9 GB |
  | The 256 paired episodes of one seed, one CPU thread | 155 s, 1.0 GB | about 5 min, 1.1 GB |

  The Python-tree rows ran with blocking kernel launches and unpinned, so the ratio is the migration and the launch setting together.
- **A driver fault in a second form.** The smoke's first try of the level-1 arm (2026-12-07 05:31) died in its last evaluation play with "CUDA error: an illegal memory access was encountered", after its 40 collections.
  - It is the device's fault and not the run's: the queue's own once-a-minute `nvidia-smi` query, another process, stalled for the same 7 min 45 s before the error, and the same play had run eight times in that training.
  - It is one fault in about 3.2 hours of GPU runs with asynchronous launches since 2026-12-05. No fault was seen in the GPU stages with blocking launches from 2026-11-14 to 2026-12-05 (over 100 hours).
  - The queue reran only the text "CUDA error: unknown error". It now reruns both (`runs/week/queue.sh`, `DRIVER_FAULT`; commit `dcdb805`). A rerun starts the seed from scratch, so its result is that of a clean run.
  - For a 15-minute seed a fault costs little. For the Wumpus recipe (133 minutes a seed, and only 16% slower with blocking launches) it would cost more than the setting gains, so the Wumpus stages will export `CUDA_LAUNCH_BLOCKING=1`.
- **What the smoke caught besides:** `runs/week/e1_arm.sh` still called `itiger_paired_episodes.py`, which phase 5 replaced by `paired_episodes.py`; a level-1 arm would have failed after its sweep.
- **Registered and queued (2026-12-08):** C-u.1, the canonical Tiger sweeps for the JEPA and the decoder representation (stage `k0_rust_tiger`, running since 09:31); C-u.2, the four arms of E1 (stages `k1` to `k4`); C-u.3, each rerun against the stored sweep of the same design by Welch's interval (`rerun_against_stored.py`). About 18 hours in all, one training process at a time.
  - `tiger_rerun_readout.py` prints the submission ledger's Tiger quantities; on the stored sweeps it reproduces them (gap +0.0165 with half-width 0.0576; equivalence margins 0.0632, 0.0614 and 0.1043).
- **Canonical Tiger, read 2026-12-08** (C-u.1, C-u.3 and the post hoc control C-u.4; `tiger_rerun_readout.log`, `tiger_stored_on_rust_readout.log`; ten seeds per column, 512 episodes, Student-t 95%):

  | Learned planner minus optimal agent | JEPA | Decoder |
  |---|---|---|
  | Rerun on the migrated code | -0.23 [-0.66, +0.19] | -0.11 [-0.25, +0.03] |
  | Stored Python-code networks, the rerun's episodes | -0.13 [-0.23, -0.03] | -0.10 [-0.21, +0.01] |
  | Stored Python-code networks, their stored reports | +0.02 [-0.04, +0.07] | -0.00 [-0.08, +0.07] |
  | Equivalence margin at alpha = 0.05, in the same order | 0.578, 0.208, 0.063 | 0.226, 0.190, 0.061 |

  - The probes replicate. The stage took 4 h 47 min for twenty seeds, without a driver fault.
  - On the same episodes the rerun's and the stored networks' gaps are not distinguishable (Welch p = 0.59 and 0.89). The stored reports' margin of 0.06 belonged to their episode set: the same networks give 0.21 and 0.19 on the rerun's.
  - One rerun JEPA run (seed 7) is 1.79 under the optimal agent; no stored network is below -0.46 on these episodes. Its selected checkpoint is collection 15 of 40.
  - The stored JEPA networks' mean of -0.13 on this set is inside the prediction interval of the five episode sets analysed on the Python code ([-0.16, +0.14]) and near its lower end. One set neither shows nor excludes a loss of about 0.1 in the migrated evaluation play.
- **Interactive Tiger, level 1, JEPA, read 2026-12-08** (C-u.2 arm 1; `e1_rust_l1_jepa_readout.log`):
  - Learned planner minus reference agent -1.07 [-1.15, -1.00] against the stored arm's -1.73 [-1.85, -1.61]. C-u.3 flags the difference (+0.66 [+0.53, +0.79]); the two arms were analysed on other episodes and against two benchmark files, so the control C-u.5 (the stored networks on the rerun's episodes, stage `k2a_e1_l1_stored_on_rust`) is queued.
  - The representation results and the bounds replicate (agent j's node on the agent's own histories: share 0.144 against 0.142 for the untrained filter).
  - Training took 0.20 h per seed (stored 1.30 h) and the arm 3 h 14 min (stored 21.1 h).
- **Interactive Tiger, level 1, decoder, and the control C-u.5, read 2026-12-09** (`e1_rust_l1_decoder_readout.log`, `e1_l1_stored_on_rust_readout.log`):

  | Learned planner minus reference agent | JEPA | Decoder |
  |---|---|---|
  | Rerun on the migrated code | -1.07 [-1.15, -1.00] | -1.09 [-1.18, -1.00] |
  | Stored Python-code networks, the rerun's episodes | -1.09 [-1.16, -1.01] | -0.97 [-1.24, -0.70] |
  | Stored Python-code networks, their stored reports | -1.73 [-1.85, -1.61] | -1.48 [-1.81, -1.15] |

  - On the same episodes and benchmark file the two implementations' networks are not distinguishable (Welch p = 0.79 and 0.35), and nothing else is flagged. The flags of C-u.3 at level 1 were the episode set.
  - Decoder minus JEPA on the migrated code: -0.02 [-0.11, +0.08], equivalence margin 0.094 (stored margin 0.603).
  - The decoder's latent reads the other agent's node on the agent's own histories (share 0.033 against 0.144 untrained); the JEPA latent does not (0.144 against 0.142). The stored arms said the same.
  - The decoder arm took 4 h 9 min and the control 1 h 58 min, both beside another project's CPU queue.
- **Interactive Tiger, level 2, read 2026-12-09** (C-u.2 arms 3 and 4, the first level-2 runs; `e1_rust_l2_jepa_readout.log`, `e1_rust_l2_decoder_readout.log`; bracket [13.263, 14.257], width 0.995; reference agent 14.646 on the episodes):

  | | JEPA | Decoder |
  |---|---|---|
  | Learned planner minus reference agent | -1.56 [-1.71, -1.42] | -1.64 [-1.84, -1.44] |
  | Decoded-belief agent (MLP probe) minus reference agent | -1.99 [-2.69, -1.28] | -0.72 [-0.93, -0.50] |
  | The other agent's node on the agent's histories: share, untrained share | 0.107, 0.114 | 0.022, 0.124 |

  - The gap exceeds the bracket's width, so the learned planner's loss to the optimum lies between 1.56 and 2.56 (JEPA) and between 1.64 and 2.63 (decoder).
  - Decoder minus JEPA: -0.07 [-0.31, +0.16], equivalence margin 0.262.
  - With the decoder the learned planner is 0.92 [0.67, 1.17] under the decoded-belief agent on every seed: most of its gap is not in the latent.
- **Cost of the reruns so far.** The four arms of E1 took 14 h 34 min of queue time for forty seeds (3 h 14 min, 4 h 9 min, 3 h 40 min, 3 h 31 min; the stored level-1 JEPA arm alone took 21.1 h). Stages `k0` to `k4` and the two controls ran 21.7 hours with asynchronous launches without a driver fault.
- **Not yet registered:** the BA-POMCP campaigns of C-r on the Rust implementation, and the Wumpus recipe with its references.
- **Wumpus development runs on the migrated code (stages l0 and l1, 2026-12-10; development seeds 0 and 1, analysis seed 12345; read freely).**
  - **The recipe (l0, `runs/sweeps/rust_wumpus_dev`):** training took 3.69 h and 3.10 h per seed (the stored seed took 4.4 h on the Python tree); a seed with its analysis took 4.2 h and 3.5 h; peak host memory 2.6 GB. Learned planner 275.9 and 203.8 per game (the stored seeds 0 and 1: 236.7 and 156.8, on other games because the simulator's streams changed); heuristic 587.8, random -397.8; MLP cell accuracy on the agent's histories 0.880 and 0.873 (stored 0.909 and 0.918).
  - **The references (l1, `runs/wumpus/rust_dev_refs`):**
    - EPR on seed 0: the smoke passes (the hybrid model with no exact parts plays the stock planner's actions bit for bit on the Rust tree), the learned replay reproduces report.json, and EPR scores 404.2 against 275.9, paired +128.2 +- 30.5, with no deaths (unfinished 63.7% -> 50.8%).
    - The exact-belief planner scores 486.9 (won 61.7%, died 1.6%) and the baseline 68.7 on seed 0.
    - Costs: EPR 41 min per seed and set; the baseline 13.4 min; the exact planner 7.9 min for 512 games on two threads; the constants 49 s; peak memory 2.7 GB.
  - **l1 failed at its last step, the pairing check, and the failure is understood.** The exact planner's file carries the heuristic's per-game returns computed on the CPU, while the sweep's carry them computed on the GPU. They are the same games: largest difference 3.4e-13, which is summation order. `aggregate.py`'s `_check_pairing` requires `np.array_equal`. The baseline pairs exactly. Fix, outside the frozen `src/`: `exact_planner_play.py` computes the heuristic's pairing rows on the analysis device. Written 2026-12-11. Re-armed, the stage writes the exact planner's file again from its stored chunks, with the heuristic's rows played anew on the GPU (seconds), and reruns the pairing; the planner itself is not replayed.
- **Prepared 2026-12-11 for the held-out rerun (C-v) and the checks C-w; both registered on 2026-12-11, C-w running, C-v queued.** On 2026-12-11 the readout's `--check` reproduced all 46 values of C-o, and its rehearsal passed (logs beside the readout).
  - **Tools, all outside the frozen tree:**
    - `exact_planner_play.py --sims N` writes the exact planner at another budget to its own directory (the equal-budget row at N = 50).
    - `wumpus_returns_play.py` plays an analysis's returns without its probes, on any set and checkpoint; `--check` compares it with a full analysis.
    - `wumpus_analyze_checkpoint.py` runs the full analysis at the last checkpoint (`final_retrain.pt`, written by `final_retrain_checkpoint.py`).
    - `exact_model_play.py --analysis-seed= --output=` plays EPR and the learned planner, at any budget (`--sims=`), on any set.
    - `wumpus_rerun_readout.py` is the crossed readout. Its cited interval is over training seeds × games, with seeds × sets beside it.
    - `wumpus_rerun_readout_rehearsal.py` runs the whole read, its failure paths included, at the real size on synthetic files.
  - **A review of these stages and the readout (2026-12-11, before any of them ran) found:**
    - a syntax error in `wumpus_analyze_checkpoint.py`;
    - a crash in C-v.5 after every held-out value would have printed: Welch's interval on a quantity that is constant in both designs, such as EPR's deaths;
    - a failure message that carried a held-out return;
    - stages that did not check that the scripts they call are committed;
    - a sweep loop that ran sweep.py 55 times instead of 10.

    All are fixed:
    - the read prints nothing until every value is computed;
    - a constant quantity is reported without an interval;
    - every play names its set and budget, and the readout checks both;
    - failure excerpts drop every decimal number;
    - each stage refuses to start unless its scripts are committed and unchanged.
  - **Stages:**
    - `l2_rust_wumpus_dev_tools` runs every new tool end to end on development data before C-v is registered: the returns check, the last checkpoint equal to `best.pt` where both are collection 100, a second set with its pairings, and N = 50 and its pairing. l1 passed its pairing check and l2 passed all of these on 2026-12-11 (l2 in 20 minutes).
    - `m0_rust_wumpus_heldout` (exact planner on five sets, then training and the set-1 analysis of seeds 5-14, about 40 GPU-hours) and `m1_rust_wumpus_heldout_plays` (everything else, about 43) were queued at C-v's registration (2026-12-11, after l1 and l2 passed); m0 started at 13:22 that day, after C-w's GPU checks.
    - `l3_tiger_latest` and `l4_wumpus_value_checks` are C-w's GPU checks. A3 (l3) was read on 2026-12-11. For the learned planner, last minus best contains zero in all four sweeps, and C-u.1's JEPA seed 7 is a selection effect (PROTOCOL "C-w result, A3"). A4 (l4) was read the same day. The value at the Wumpus gold is one error, consistently backed up: a finished game is valued 34 to 44 instead of 0, and both heads of the double value share that error (PROTOCOL "C-w result, A4"). A8 (CPU) was read the same day. On the Interactive Tiger the learned planners take the decisions of the best growl counter, a policy that ignores agent j, in all four arms (PROTOCOL "C-w result, A8"). A1 and A2 (CPU) were read that evening, which completes C-w. Training lowers the Tiger probes' errors 4- to 7-fold against the run's untrained filter, in both sweeps (PROTOCOL "C-w result, A1"). The regret-sum estimator removes the episode-set effect that dominates the decoded-belief agents' paired return gaps, and agrees with them (PROTOCOL "C-w result, A2"). C-z, two Tiger follow-ups of C-w, was registered that evening and runs on the CPU after C-x. They are the decoded-belief agent's decisions on its own histories and A2's regret sum at the last checkpoint. C-x, the BA-POMCP campaign of C-r on the migrated code, was read on 2026-12-12: ours is ahead of every BA-POMCP arm on both domains, as in C-r (PROTOCOL "C-x result").
  - **BA-POMCP:** the UCB constant is fixed in the compiled core as H (max R - min R) = 2200 (`ba_pomcp.rs`). The tuned arm therefore waits for a code change after C-v; the published arm can rerun on the frozen code. The published arms are registered as C-x and the tuned arms as C-y (2026-12-11, before any run of C-x): the constant from 2200 down to 2.2 in half-decades, crossed with N in {50, 10^3, 10^4}, chosen on development runs and a development episode set, with a tuned arm at our budget of N = 50 beside the best overall.
  - **Reads of 2026-12-12** (PROTOCOL "C-x result", "C-x and C-s.2, post hoc", "C-z result"):
    - C-x, the published BA-POMCP arms on the migrated code: ours is ahead on both domains, as in C-r.
    - The post hoc crossed intervals: on one episode set, C-x's Interactive Tiger gap no longer shows the planner below the reference agent.
    - C-z, on the canonical Tiger: the decoded-belief agent's own error rate is 1.75% (JEPA) and 1.29% (decoder) of its decisions with the MLP probe. At the last checkpoint, the planner loses at most 0.016 (JEPA) and 0.036 (decoder) per episode to the optimal agent (95% upper confidence bounds).
    - C-aa (A13, the regret sum against the growl counter on the Interactive Tiger), read the same evening: every learned planner is resolved below the reference agent (about -1.2 to -1.4 at both levels) and sits at the counter's value or just below it. The decoder arm's decoded-belief agent beats the counter, +0.550 [+0.393, +0.708] at level 2 (PROTOCOL "C-aa result").
    - C-ab, on the canonical Tiger, read on 2026-12-13: with a probe fitted on random and planner histories, the decoded-belief agent loses at most 0.076 (JEPA) and 0.054 (decoder) per episode to the optimal agent (95% upper confidence bounds), against 0.336 and 0.412 with the random-fit probe (PROTOCOL "C-ab result").
    - C-v, the held-out Wumpus rerun on ten seeds x five analysis sets, read on 2026-12-14: EPR's gain (+197.3), the baseline gap (+178.7) and the probes reproduce C-o. C-v.5 finds four discrepancies with C-o on set 1: the recipe plays better against the references, and the agent-history pit probe errs more. So the rerun's return (+241.8) waits until they are looked into (PROTOCOL "C-v result").
    - C-v.5 looked into on 2026-12-21, post hoc, from the stored files (`cv5_game_draw.py`): with the draw of the games in the interval every return-side discrepancy contains zero, the sharpest comparison only just (+35.4 [-5.6, +76.3]). C-v.6 (stage `n1_wumpus_stored_on_rust`, registered that day) plays the ten stored networks on the rerun's games.
  - **GPU slots (since 2026-12-21):** the GPU stages of this project run only in time slots agreed with the ipomcp project. `runs/week/slot.sh` holds the checks (start signal, free memory, end), `slot.conf` the terms, `slot_end.sh` stops the queue afterwards. A PAUSE ends a slot and kills the running step.
