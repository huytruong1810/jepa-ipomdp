# ABSOLUTE PATH: reports/2026-10-19_eval_protocol/PROTOCOL.md

# Frozen evaluation protocol (registered 2026-10-19, before any held-out number was read)

## Why
Every Wumpus screen, threshold and design choice up to 2026-10-18 was read on training seeds 0–4 and on the same 512 analysis games (analysis seed 12345). That reuses the test set: pre-registration protects each readout, not the selection made across about 30 readouts (gap 2). The heuristic's risk threshold of 0.4 was also chosen on those games. From now on, headline numbers come only from the held-out set below.

## Sets
| Set | Training seeds | Analysis seed | Output directory | Status |
|---|---|---|---|---|
| Development | 0–4 | 12345 | `analysis/` | Everything read so far. **Exploratory only.** |
| Held-out | 5–9, and 10–14 under C-o | 20261019 | `analysis_heldout/` | Confirmatory. Each claim is read **once**. |

- If a confirmatory interval is too wide to decide a claim, extend the held-out training seeds to 10–14. Never fall back to 0–4.
- Re-analysing development runs (seeds 0–4) on analysis seed 20261019 is allowed and labelled exploratory. It measures how much the 12345 games flattered the development numbers. It does not count as confirmatory, because those training seeds took part in selecting the recipe.
- Before 2026-10-19, no Wumpus run used a training seed ≥ 5 and no script used seed 20261019 (checked by grep and directory listing).

## Frozen choices
- **Agent recipe:** whole-buffer retrain + double value, `runs/sweeps/wumpus_retrain/sweep.json`:
  - `env=wumpus model.representation=decoder model.observation_horizon=5 training.updates_per_collection=64 training.total_episodes=6400 training.store_eval_episodes=true agent.epsilon=0.25 agent.epsilon_min=0.1 model.value_estimator=double training.retrain_every=50 training.retrain_updates=6400`
  - Checkpoint: `best.pt`, as every development number used. `latest.pt` is reported beside it.
- **References:**
  - Uniform random play.
  - The exact-belief heuristic at risk 0.4, the threshold frozen from the development set.
  - The exact-belief online planner (`ExactWumpusSearchModel`). Its simulation count and rollout count are fixed on **development** games, in its module header, before any held-out play. Fixed 2026-10-19 04:20, before any held-out play, by the smoke's pre-written choice rule: full_info leaves, 1000 simulations, no rollouts (476 ± 41 on 128 development games, against 424 ± 41 at 200 and 544 for the heuristic on the same games). It plays once per analysis seed (`exact_planner_play.py`) and enters the aggregate through `sweep.py --exact-planner-games`.
- **Games:** 512 per agent, one simulator stream per analysis seed, so every agent plays the same layouts (paired).
- **Statistics** (`src/ipomdp/experiments/aggregate.py`, sections 2, 3 and 6):
  1. The mean over seeds with a Student-t 95% interval.
  2. The interquartile mean over seeds with a percentile-bootstrap 95% interval (Agarwal et al. 2021).
  3. The hierarchical bootstrap (seeds, then games) 95% interval. For gaps it is computed on per-game paired differences. **This is the interval cited for confirmatory claims**, because it alone contains both training and evaluation noise.

## Confirmatory claims (read once each on the held-out set)
- **C-a (performance).** The recipe's mean discounted return per game, with its paired gaps to random, the heuristic (risk 0.4) and the exact-belief planner. Win, death and unfinished rates are reported beside it. There is no pass threshold: these are the paper's headline numbers.
- **C-b (representation).** MLP-probe cell and heading accuracy and pit hazard error, on random and on agent histories, from the same held-out analysis.
- **C-c (model-free baseline; registered 2026-10-19 ~05:00, before any baseline run on either set).** The recipe against R2D2-lite (`src/ipomdp/baselines/recurrent_dqn.py`: recurrent double DQN, n-step, value rescaling, Ape-X epsilon ladder) at the matched budget (448,000 environment steps, 19,200 updates, the same data schedule including stored greedy evaluations, best checkpoint by the same evaluation). Quantity: the paired gap recipe minus baseline per (training seed, game), hierarchical-bootstrap 95% interval; the baseline's return, win, death and unfinished rates beside it. No pass threshold: it is reported either way.
  - **Development screen** (training seeds 0-2, analysis seed 12345, `--output analysis`; `reports/2026-10-19_eval_protocol/recurrent_dqn_baseline.py`): a 2 x 2 grid of learning rate {1e-4 (R2D2), 3e-4} x n-step {5 (R2D2), 10}, every other field at its default. Choice rule: the highest mean best-network return over the 3 seeds; if the best arm is within one standard error (over seeds) of the R2D2 defaults (1e-4, 5), keep the defaults. The choice is recorded in the module header 4 before the held-out runs.
  - **Held-out run:** the chosen setting on training seeds 5-9, analysis seed 20261019, `--output analysis_heldout`, then paired with the recipe's held-out games.
- **C-d (checkpoint selection; registered 2026-10-27, before any held-out play of the final-retrain networks).** The recipe acting with the networks of its final whole-buffer retrain (`training.checkpoint_selection=final_retrain`, `main.py` section 5) against the same runs' `best.pt` (the best of the 128-game evaluations, the selection behind C-a).
  - **Why the existing held-out runs answer it:** the option changes only which networks are saved, never training. The held-out recipe runs (`runs/sweeps/wumpus_retrain_heldout`, training seeds 5-9) are therefore runs of the recipe under either rule. Their `latest.pt` holds the collection-100 networks, i.e. the final retrain, and nothing has played them on analysis seed 20261019.
  - **Development evidence (exploratory):** +60.4 [+1.7, +119.1] per game over 5 development seeds (seeds 0-2 found after the fact, seeds 3-4 a pre-registered confirmation; `training/run.py` section 14).
  - **Known before the read:** the C-a numbers of the `best.pt` arm, and the `best.pt` collections: 100 / 100 / 95 / 90 / 90 on seeds 5-9. On seeds 5 and 6 both rules select the same networks, so their per-game differences are 0 by construction (their re-analysis must reproduce `analysis_heldout/games.npz` exactly; a mismatch voids the read). Only seeds 7-9 carry the effect.
  - **Procedure:** `reports/2026-10-19_eval_protocol/final_retrain_checkpoint.py` writes each run's `checkpoints/final_retrain.pt` from `latest.pt` (the same networks; it asserts collection 100 is a retrain). Then `sweep.py wumpus_retrain_heldout_final --seeds 5,6,7,8,9 --analysis-seed 20261019 --analysis-output analysis_heldout_final --checkpoint final_retrain.pt <recipe overrides>` runs over the same seed directories (symlinked). The readout is `reports/2026-10-19_eval_protocol/selection_readout.py`, on the CPU from the two `games.npz` per seed.
  - **Quantity:** the per-game paired difference final retrain minus `best.pt`, with its hierarchical-bootstrap 95% interval over the 5 seeds (seeds, then games). Death and unfinished rates of both arms are reported beside it.
  - **Decision rule:**
    - Interval above 0: **PASS**. `final_retrain` becomes the recipe's selection, and later headline numbers use it.
    - Interval contains 0: **UNDECIDED**. Extend to training seeds 10-14 (trained with `final_retrain`, both `best.pt` and `best_eval.pt` analysed), registered here before launch.
    - Interval below 0: **FAIL**. `best.pt` stays.
- **C-e (leave-one-out ablation; registered 2026-10-31, before any ablation run on any held-out seed).** Each arm removes one design decision from the frozen recipe and is trained on the held-out training seeds 5-9 with the recipe's command otherwise unchanged, then analysed on analysis seed 20261019 (`--analysis-output analysis_heldout`, `best.pt`, as C-a). No arm was ever selected on these seeds: the recipe was chosen on development seeds, and the arms are fixed here.
  - **Arms** (sweeps `abl_max`, `abl_noretrain`, `abl_jepa`; recipe overrides as in "Frozen choices" with one change each):
    1. `abl_max`: `model.value_estimator=max` (the plain maximum backup instead of the double value).
    2. `abl_noretrain`: without `training.retrain_every=50 training.retrain_updates=6400` (no whole-buffer retraining).
    3. `abl_jepa`: `model.representation=jepa` (the JEPA filter instead of the decoder).
  - **Quantity:** per arm, the per-game paired difference recipe minus arm (`runs/sweeps/wumpus_retrain_heldout/seed<k>/analysis_heldout/games.npz` against the arm's), hierarchical-bootstrap 95% interval over the 5 seeds, then games. Win, death and unfinished rates and the C-b probes of each arm beside it.
  - **Decision rule, per arm:** interval above 0: the removed component **contributes**. Interval contains 0: **no detectable contribution** (reported as such). Interval below 0: the component **hurts**. Three arms are read; no correction is applied, and the paper states that three intervals were read.
  - **Order and stopping:** arms run in the order 1, 2, 3 in one serial queue. An arm that has not finished all 5 seeds by the end of the week is reported with the seeds it has, labelled incomplete, and not given a verdict.
- **C-f (second tuning round of the model-free baseline; registered 2026-11-03 21:10, before any of its runs).** The C-c screen varied only lr and n-step. C-f varies the two matched-budget levers C-c left at default, so that the baseline in the paper is not under-tuned. The budget is unchanged: 448,000 environment steps, 19,200 updates and the same data schedule.
  - **Development screen** (training seeds 0-2, analysis seed 12345, `--output analysis`, sweep names `r2d2_f1`..`r2d2_f3`; runner `runs/week/stages.d/80_r2d2_tune.sh`). It has three arms against the C-c defaults (`r2d2_lr1e-4_n5`, already run on these seeds):
    - F1: `batch_size=64` (twice the replayed sequences per update).
    - F2: `hidden_dim=512`.
    - F3: `nstep=10 batch_size=64` (C-c's best arm plus F1).
  - **Choice rule.** The arm with the highest mean best-network return over seeds 0-2 is a candidate. It is CHOSEN only if its paired per-seed difference from the defaults has a mean greater than one standard error of that difference. Otherwise the defaults stay, C-f stops, and the paper says that a second screen found no better setting. The choice is recorded in `src/ipomdp/baselines/recurrent_dqn.py` header 4.
  - **Held-out read** (only if an arm is chosen): the chosen arm on held-out training seeds 5-9, analysis seed 20261019, `--output analysis_heldout`, blind. Quantity: recipe minus tuned baseline, per (training seed, game), with a hierarchical-bootstrap 95% interval, plus the tuned baseline's return and its win, death and unfinished rates. There is no threshold and it is reported either way. The paper's model-free row becomes the tuned baseline, and the text states that both settings were run and gives the C-c number.
- **C-g (search budget of the learned planner; registered 2026-11-04 07:30, before any held-out play at another simulation count).** This is descriptive: it fills the search-ablation gap and tests one prediction. The recipe networks (`runs/sweeps/wumpus_retrain_heldout/seed<k>`, best.pt, k = 5..9) play the held-out games (analysis seed 20261019) with their own learned model at N = 10 and N = 100 simulations per decision. N = 50 is the recipe's own count, C-a's `learned_planner.return`.
  - Runner: `reports/2026-10-02_wumpus_diagnostics/exact_model_play.py <run> learned --heldout --sims=<N>`, which writes `analysis_heldout/exact_play_learned_sims<N>.npz` (section 7 of that script). Stage `runs/week/stages.d/90_search_budget.sh`; readout `reports/2026-10-19_eval_protocol/search_budget_readout.py`.
  - Quantities: the return at each N, and the paired per-game differences N100 - N50 and N10 - N50, with hierarchical-bootstrap 95% intervals over seeds and then games. Win, death and unfinished rates are reported beside them.
  - Prediction (from the paper's account): the shortfall is a model error that more search over the same model cannot remove. So N100 - N50 is small next to the exact-model gain of +168 [+139, +195] (held-out). Concretely, the interval's upper end is below +84, half of that gain. If the upper end is at or above +84, the paper reports that search budget is a substantial lever. Either outcome is reported.
- **C-h (Stage-0 estimation fixes; registered 2026-11-10, before any run of its arms).** Development screen only; no held-out claim yet. Four default-off options, each fixing one measured defect of the value estimate (`model.codec_bound=absorbing`: two-hot range of the absorbing game; `model.target_prune=true`: targets pruned like the planner; `model.double_partition=slot`: each stored episode trains one head of the value pair; `trainer.separate_value_clip=true`: the value heads clipped on their own norm). Offline retrain screen on development seeds 0-2 (arms CB, CBP, SLOT, VCLIP against the existing control retrains), defined in `reports/2026-10-02_wumpus_diagnostics/objective_ab.py` header 2r.
  - **Decision rule, per arm:** PLAY passes if arm minus control is positive on 3 of 3 seeds with a mean of at least +20 per game, and deaths rise by no more than 2 points on any seed. For the codec arms, PHANTOM also has to pass: the share of the planner's imagined children valued above 999 must be under 1% on 3 of 3 seeds and below the control's. Four arms are read and no correction is applied.
  - **Consequence:** arms that pass enter the in-agent run R2 (registered here before launch), which gets its own held-out claim. If none passes, the defaults stay.
- **C-i (smoke S-C, the gate of ensemble information-directed collection; registered 2026-11-10, before any run).** On development seeds 0-2, five bootstrapped observation heads are trained on frozen latents. The score span x JSD at the turned latent under FORWARD must rank the declined turn-then-step decisions above the other non-FORWARD decisions with AUC >= 0.65 on 2 of 3 seeds; otherwise augmentation C is closed and not built. Defined in `reports/2026-11-09_augmentations/sc_smoke.py`.
- **C-j (Stage B architecture screen; registered 2026-11-11, before any run of its arms).** Development screen on seeds 0-2. Arms: TR (`model.filter=transformer`), CH (`model.observation_head=chain`) and TRCE (both, plus `model.kinematic_weight=0.1`), each against the existing control retrains. Defined in `objective_ab.py` header 2s.
  - **Decision rule, per arm:** MECHANISM passes if the glitter ratio at the declined turned latents is at least the control's + 0.15 and the "cell ahead unvisited" accuracy there is at least the control's + 0.10, on 2 of 3 seeds. PLAY passes if arm minus control is positive on 2 of 3 seeds and deaths rise by no more than 2 points on any seed. An arm passes only if both pass. Three arms are read and no correction is applied.
  - **Consequence:** passing arms enter R2. If none passes, Stage B is closed and reported as a negative result.
- **C-k (smoke M-A, the gate of chance-constrained search; registered 2026-11-13, before any run).** Development smoke on seeds 0-2. For each stored network set, a dedicated failure head p(death | z, a) is trained by binary cross-entropy on that set's frozen acting latents and its own training games. The sets are the coverage control (`runs/wumpus/coverage/control_seed<s>.pt`), the union of cover and own games (`union_seed<s>.pt`) and random restore (`runs/wumpus/branch/random_seed<s>.pt`). The head is read at the set's own fatal chosen FORWARDs on the 512 analysis games, against the exact danger of the cell ahead. Defined in `reports/2026-11-09_augmentations/failure_head_smoke.py`.
  - **Decision rule (union set):** CALIBRATION passes if, on 2 of 3 seeds, the median of head / exact danger over the fatal chosen FORWARDs is at least 0.25. The observation head's own P(GAME_OVER) reaches 0.02-0.05 there. The head must also not be inflated: on every seed, its mean over risky live states divided by the mean exact danger there must be at most 1.5. Control and random restore are reported only.
  - **Consequence:** if CALIBRATION passes, the constrained search is built and CC-play on the union networks is registered here before it runs (deaths at most control + 2 points, and at least half of the union arm's idling cure kept). Otherwise augmentation A is closed and not built.
- **C-l (deadly-cell encoding probe; registered 2026-11-13, before any run).** Diagnostic on development seeds 0-2. Question: when the agent faces a cell it has proven deadly (exact danger of the cell ahead at least 0.999) and the observation head misses it (max(P_O, P_R) < 0.5, the only provably deadly states it steps into), is "deadly ahead" in the latent?
  - **Method:** an MLP probe is trained on the frozen acting latents of the run's buffer states, with the exact danger ahead as the target (privileged, diagnostic only). It is read at the analysis-game states with a provably deadly cell ahead, split by whether the head flagged or missed them. Network sets: coverage control (decision) and union (reported). Defined in `reports/2026-11-09_augmentations/deadly_probe.py`.
  - **Decision rule (control set):**
    - IN-LATENT if the probe's recall (prediction at least 0.5) at the head-missed states is at least 0.7 on 2 of 3 seeds. The information is there and the head fails to use it, so the next fix targets the head's training signal.
    - NOT-IN-LATENT if that recall is at most 0.4 on 2 of 3 seeds. The next fix targets the representation.
    - MIXED otherwise.
- **C-m (dead-reckoned ego map; registered 2026-11-13, before any run of its arms).** Development screen on seeds 0-2. Arms: EGO1 (`model.ego_map_weight=1.0`) and EGO01 (`model.ego_map_weight=0.1`). Each is compared with the existing control retrains (`runs/wumpus/ve_screen/control_seed<s>.pt`). The term trains a readout of the hunter's own cell, heading and visited cells into the filter. The domain computes these targets from the agent's own actions and BUMP bits (no layout or belief). Defined in `objective_ab.py` header 2t.
  - **MISS RATE** is the share of live analysis-game states with a provably deadly cell ahead (exact danger at least 0.999) at which the observation head's max(P_O, P_R) is below 0.5. It comes from `risk_localise.py` on the arm and on the control, in the same stage.
  - **Decision rule, per arm:** MECHANISM passes if the arm's MISS RATE is at most the control's minus 0.10 on 2 of 3 seeds. PLAY passes if arm minus control is positive on 2 of 3 seeds and deaths rise by no more than 2 points on any seed. An arm passes only if both pass. Two arms are read and no correction is applied.
  - **Consequence:** a passing arm enters R2. If none passes, the ego map is closed.
- **C-n (third tuning round of the model-free baseline; registered 2026-11-14, before any of its runs).** C-c and C-f never screened two of the baseline's choices. First, its exploration: the Ape-X ladder has a fixed mean epsilon of about 0.065 and never anneals, while the planner explores with 0.25 decaying to 0.1. Second, its value rescaling h, which fits E[h(G)] and decodes a biased value for stochastic returns. Both are now default-off options in `src/ipomdp/baselines/recurrent_dqn.py` header 5. The budget is unchanged: 448,000 environment steps, 18,432 updates and the same data schedule.
  - **Development screen** (training seeds 0-2, analysis seed 12345, `--output analysis`; runner `runs/week/stages.d/a6_r2d2_c_n.sh`). Three arms against the C-c defaults (`r2d2_lr1e-4_n5`, already run on these seeds):
    - N1 (`r2d2_n1`): `exploration=anneal`, the planner's schedule: one epsilon for all rows, 0.25, times 0.97 per collection, floor 0.1.
    - N2 (`r2d2_n2`): `value_scale=linear`, targets and Q-values divided by 1000. This is a linear map, so the regression decodes E[G] without bias.
    - N3 (`r2d2_n3`): both.
  - **Choice rule (as C-f).** The arm with the highest mean best-network return over seeds 0-2 is a candidate. It is CHOSEN only if its paired per-seed difference from the defaults has a mean greater than one standard error of that difference. The readout prints the per-seed values, the Student-t 95% interval on the per-seed differences and the standard error.
  - **Held-out read (only if an arm is chosen):** the chosen arm on held-out training seeds 5-9, analysis seed 20261019, `--output analysis_heldout`, blind. It is reported as in C-f, and the paper's model-free row becomes that arm. Either way, the screen is reported.
- Later method claims (for example, a new objective against this recipe) must be added to this file **before** their held-out runs start. Each states its comparison, its interval and its decision rule.
- **C-o (ten held-out training seeds; ordered as W11 by the submission audit on 2026-11-15; registered 2026-11-27, before any run on training seeds 10-14).** The held-out set of "Sets" is extended by training seeds 10-14, the last untouched held-out seeds, for the frozen recipe of "Frozen choices". Nothing about the recipe, the references, the games or the analysis changes. The paper's headline numbers become the ten-seed values.
  - **Guard, before any new seed.** The recipe is trained on held-out seed 5 at the launch commit for its first 5 collections. The `main.log` line of collection 5, every `Train/*` scalar of collections 1-5 and every `Eval/*` scalar of collection 5 must equal the stored run's (`runs/sweeps/wumpus_retrain_heldout/seed5`). If they differ, nothing else runs and the difference is reported: the new seeds must come from the training path that produced seeds 5-9.
  - **Runs,** all on analysis seed 20261019, 512 games per agent, `best.pt`, output `analysis_heldout/`:
    1. the recipe on training seeds 10-14, with the exact-planner games of that analysis seed (`runs/references/wumpus_exact_planner/seed20261019/games.npz`). Sweep directory `runs/sweeps/wumpus_retrain_heldout_w11`, so that no file of seeds 5-9 is rewritten. A seed aborted by the guardrail or by the driver fault is rerun from scratch, as before;
    2. the model-free baseline at its defaults on training seeds 10-14 (`runs/baselines/r2d2_heldout/seed{10..14}`);
    3. the exact one-step model in play (EPR: exact transition and reward, the run's own value and filter) on the recipe's seeds 10-14, as `exact_model_play.py`, section 6. A learned replay on seed 10 must reproduce that seed's `report.json` first.
  - **Quantities.** Per-seed values are always printed. The interval the paper cites is Student-t 95% on the per-seed means (per-seed paired means for gaps); the hierarchical bootstrap (seeds, then games) and the crossed bootstrap are printed beside it and labelled.
    - **C-o.1** the recipe's return per game, with the rates of games won, died and unfinished, and its paired gaps per game to the heuristic (risk 0.4) and to the exact-belief planner.
    - **C-o.2** the recipe minus the baseline, paired per game.
    - **C-o.3** EPR minus the learned planner, paired per game, and EPR's death rate.
    - **C-o.4** the C-b probes (cell and heading accuracy; pit hazard error beside the median constant) on random and on the agent's own histories. The constants are those of the analysis seed's random histories (`runs/wumpus/w7/median_constant.json`); they do not depend on the training seed. The probes are fitted by the code that fitted those of seeds 5-9 (`interpretability/wumpus_latents.py`, unchanged for that reason). Its MLP probe returns the last iterate of a constant-rate Adam fit, the recipe that on Tiger lands on a late rise of the loss about once in 25 to 50 fits (C-q.5, C-q.6; the Tiger probe was changed on 2026-11-24, the Wumpus probe was not, so that the ten seeds share one instrument). C-o.4 prints the per-seed values, so such a fit is visible; none is excluded.
  - **Three reports of each quantity:** seeds 10-14 alone (the replication), seeds 5-9 as already read, and all ten seeds 5-14 (the numbers the paper cites).
  - **Rules.** No pass threshold for C-o.1, C-o.2 and C-o.4: they are reported either way. **Prediction for C-o.3, stated before the run:** the paired gain is positive on at least 4 of the 5 new seeds, and the Student-t interval over the ten seeds excludes zero. Either outcome is reported.
  - **One read.** C-o is read once, after all five new seeds of every part have finished. There is no partial read: the stage prints no return into its own log, each run writes into its own log file, and those files are not opened before the readout except for the last lines of a failed step. Readout: `reports/2026-10-19_eval_protocol/w11_readout.py`, on the CPU from the per-game files; run on seeds 5-9 alone it reproduces the values already read.
  - **Not part of C-o:** ablation arms on seeds 10-14 (the ablation table stays on seeds 5-9, and the paper says so); any world-model baseline.
  - **Afterwards:** ledger ids for the ten-seed and the 10-14-only version of every quantity (the existing `heldout.*` ids stay as the values of seeds 5-9), the ledger rerun, and a report in WORK_ORDERS.md.
- **C-p (training-time belief supervision as a remedy for the one-step model error; development screen, registered 2026-11-15 before any of its runs).** The localisation puts the error in the observation head at the decisions the planner declines, and no head on the frozen latent recovers the exact probability there. The literature offers one remedy that needs neither a calibrated error signal nor data at the declined actions: supervise the filter in training with the hidden state revealed in hindsight (Lee et al. 2023; Lambrechts et al. 2024), so that the latent carries the posterior the head needs. The exact-belief targets of `model.privileged_belief_loss` (cell, heading, per-cell pit / wumpus / gold posteriors, danger ahead; `domain/wumpus.py` section 6) are the zero-variance form of that signal: the cross-entropy minimiser of realised-state targets is the same posterior. They use the known model in training only; the acting agent sees observations only. A claim about hindsight state would need the realised-state implementation, which is built only if G2 passes.
  - **G0 (measurement on stored networks; no training).** Networks: `best.pt` of the three stored runs `runs/wumpus/u64_store_eval_eps_decoder_k5_privileged_double_seed{0,1,2}` (the 2026-10-15 recipe with `model.privileged_belief_loss=true` and `model.value_estimator=double`, no whole-buffer retrain; best.pt from collections 85 / 70 / 65; 216 / 231 / 223 per game with 68-70% of games unfinished on the development analysis games). On analysis seed 12345, per seed: `q_localise_diag.py <run> 512`, `feature_localise.py <run> cuda` (512 games), and `exact_model_play.py <run> learned` and `EPR` on the same 512 games (amended before any run: the first text said 256 games, but the script stores per-game returns and checks the learned replay against `report.json` only for the full 512). Reported per seed: the joint glitter ratio at the declined turned latents (`joint_glitter_ratio_c`; the recipe's is 0.22-0.44), the MLP probe's gold calibration and "cell ahead unvisited" accuracy at those latents, the flip shares under the learned model and under the exact one-step model, and EPR minus learned paired per game with deaths and unfinished games. Readout script `reports/2026-10-02_wumpus_diagnostics/g0_readout.py`.
  - **Readings.** HEAD REPAIRED: joint glitter ratio at least 0.8 on at least 2 of 3 seeds. MODEL STILL BINDS: EPR minus learned at least +50 per game on at least 2 of 3 seeds.
  - **Consequences.** HEAD REPAIRED: G1 arm A is run (the never-run combination: `model.privileged_belief_loss` with the current recipe, whole-buffer retrain and double value, as an offline retrain against the control retrain). Head not repaired and MODEL STILL BINDS: belief supervision does not close a coverage hole in (latent, action) space; only G1 arm B is built (a state-factored observation model in the backup: the belief readout combined with an observation model learned on state-action pairs). Head not repaired and the model does not bind: the screen is closed; on a belief-supervised latent the remaining idling is not a one-step-model error, and that is reported.
  - **G1 and G2 (bars fixed now; arm definitions go into `objective_ab.py`'s header before the first G1 run).** G1, offline retrain on seeds 0-2: MECHANISM joint glitter ratio at least 0.8 on 2 of 3; PLAY paired gain over the control retrain at least +30 per game on 2 of 3; deaths at most the control's plus 2 points on every seed; an arm passes only if all three hold. G2, in-agent on seeds 0-4, only after a G1 pass: paired gain over the recipe at least +50 per game with the Student-t interval above zero and deaths at most the recipe's plus 2 points. A failed gate closes the arm; it is reported as a remedy that failed.
- **C-q (descriptive analyses of stored artifacts, CPU only; each item is registered here before its script first runs on the data).**
  - **C-q.1 (Tiger equivalence; registered 2026-11-15, post hoc: the per-seed gaps it uses were read on 2026-11-03).** "The learned planner matches the optimal agent" is an equivalence claim, and an interval that contains zero does not support it by itself. For the ten per-seed paired gaps (learned planner minus optimal agent on the common analysis games), report the two one-sided tests (TOST) in two forms. First, the smallest margin at which equivalence holds at alpha = 0.05, which is the larger absolute bound of the 90% Student-t interval; no margin is chosen. Second, the TOST p-value at a reference margin of 1% of V*(b0). The same two numbers are reported for the decoder representation's gap and for decoder minus JEPA. Computed in `reports/2026-11-14_submission_audit/ledger.py` (`equivalence`; ids `tiger.*.gap_equivalence_margin`, `tiger.*.gap_tost_p_1pct`). No pass rule: the numbers are reported.
  - **C-q.2 (Tiger write-in intervention; registered 2026-11-15 before its first run).** Probes show that the belief is decodable from the latent; this tests whether the planner uses it. On each Tiger run (JEPA sweep `polyak`, seeds 0-9, best.pt, CPU), a belief-to-latent map mu is fitted on one set of random-policy histories; on a second set, 2048 latents z with exact belief b are moved towards the belief b' of another row: write-in z - mu(b) + mu(b'), replace mu(b'), a random direction of the same length, and no change. The greedy 50-simulation planner's action at the moved latent is compared with the exact optimal action at b' and at b. Reported per seed and as mean with Student-t 95% over seeds: on the rows whose optimal action differs between b and b' (the flip set), the share whose action becomes the optimal action of b' (flip rate) and the share that stays; agreement with the optimal action of b' over all rows; the forward probe's L1 error against b'. Analysis seed 20261115. No pass rule; the expectation stated in advance is that write-in and replace flip the action on most of the flip set and the random direction does not. Defined in `reports/2026-11-15_interpretability/tiger_intervention.py`. Amendment after a smoke on seed 0, before the ten-seed run: the random direction reached a pooled flip rate of 0.48 (write-in 0.83, replace 1.00) because a perturbed latent falls back to LISTEN, which many written beliefs ask for; the flip rate is therefore also reported on the subsets where the written belief asks for LISTEN, for a door, and for the other door than the source's (script header 2b). The door subsets are the discriminating ones.
  - **C-q.3 (search budget of the learned Tiger planner; registered 2026-11-19 before its first run).** On the exact Tiger model the search is consistent (the root error is at most gamma^{d_a} times the leaf error, and d_a only grows with the budget), but its decisions are not monotone in the budget when the leaves are biased (`reports/2026-11-16_code_audit/planner_budget.py`). This item measures the learned planner. On each canonical Tiger JEPA run (`runs/sweeps/polyak`, seeds 0-9, best.pt acting copies, CPU), the greedy learned planner (dirichlet_epsilon 0, the run's c_puct and observation_prune) plays 256 episodes x 100 steps on simulator seed 11 at N in {1, 2, 4, 8, 16, 32, 50, 64, 128} simulations, paired per episode with the exact optimal agent (argmax Q* of the certified solution). Quantity: per seed and N, the mean paired gap; per N, the mean over seeds with a Student-t 95% interval on the per-seed gaps, with the per-seed values beside it. Comparison, not a test: the exact model with zero, V3 and V8 leaves on the same episodes (`planner_budget.py`, part B). No pass rule; it is reported either way. Reading: if the interval contains 0 at every N >= 16, the learned value is accurate enough that the budget does not change Tiger play, and the Wumpus search-budget result (C-g) is attributed to the Wumpus model. Otherwise the learned planner shows the budget effect itself, and the paper says so. Defined in `reports/2026-11-16_code_audit/learned_planner_budget.py`.
  - **C-q.4 (the local form of the span bounds on the canonical Tiger; registered 2026-11-23 before its script first runs on the stored runs; post hoc: the form was derived on 2026-11-23, after every Tiger number had been read).** The error bounds reported for the canonical Tiger use one constant per value function, the largest half-span of its vectors. The local form (`src/ipomdp/interpretability/error_bounds.py`, section 5, with the proof) applies the same lemma to the vectors that are active at the exact and at the decoded belief: |V(b) - V(b')| <= max(span(alpha_b), span(alpha_b')) / 2 x ||b - b'||_1, and for the one-step regret (span(alpha) + span(beta)) / 2 x eps, with alpha active in Q(., a*) at the exact belief and beta active in Q(., a^) at the decoded one. It holds pair by pair and is never above the global form (tested). This item measures how much tighter it is on the canonical Tiger. On each JEPA run (`runs/sweeps/polyak`, seeds 0-9, best.pt acting copies), `analyze_beliefs` is called as the stored analysis called it (the certified solution at tolerance 0.01, the greedy planner at the run's budget, 512 episodes, 3,000 probe steps, analysis seed 12345), on the CPU. The stored reports were made on the GPU, where the same seed draws other episodes, so the global values of this item are a replication on other episodes and are printed beside the stored ones; nothing is written into a run directory. Quantities, per seed and as mean with Student-t 95% over the ten seeds, for the probes fitted and scored on the agent's own histories (MLP and linear): the mean L1 decoding error; the mean half-span of the active vector against L_V; the measured value error with its local and its global bound; the same for the one-step regret; the two policy forms (estimates, as before); the ratios local / global and local / measured. No pass rule: that the local form is not above the global one is a theorem, so the open quantity is the size of the gain. These numbers may be cited only as post hoc. Defined in `reports/2026-11-15_interpretability/tiger_local_bounds.py`. On the Interactive Tiger the same quantities will be registered with that experiment, before any of its runs.
  - **C-q.5 (is the MLP probe's fit stable?; registered 2026-11-23 before its first run at the registered size; post hoc: prompted by the read of C-q.4).** C-q.4 replicated the stored Tiger analysis on the CPU, where the same analysis seed draws other episodes. The linear probe's mean L1 replicated (0.0160 against a stored 0.0161). The MLP probe's replicated on eight of the ten runs (within 0.001) and not on two: seed 1 gave 0.0176 against a stored 0.0049, seed 5 gave 0.0267 against 0.0051, and on both the largest error was below the stored one, so the excess is spread over many histories. The MLP probe is fitted by 3,000 full-batch Adam steps at a constant rate of 3e-3 and the last iterate is taken (`fit_mlp_probe`); such a fit is not a descent method, and a last iterate inside a late rise of the loss would give this picture. This item tests that. On each JEPA run (`runs/sweeps/polyak`, seeds 0-9, best.pt acting copies, CPU) the two data sets of the agent's own histories are rebuilt as the analysis builds them (streams 3 and 4 of analysis seed 12345, 512 episodes) and stored. Faithfulness is checked first and a failure raises: `fit_mlp_probe` itself must reproduce the mean L1 that C-q.4 stored for the run (to 1e-9), and the script's traced loop must end at bit-identical parameters. Then, for fit seeds 0 (the analysis's) to 4, the same network, optimizer and step count are run under two schedules, constant (the code as it is) and cosine (the rate decays to zero over the 3,000 steps), with the training loss and the evaluation L1 traced every 25 steps. Quantities: per run and schedule, the last iterate's mean L1 for the five fit seeds; per run at fit seed 0 and the constant rate, the last iterate against the minimum, median and maximum of the trace over the last 1,000 steps; the number of the 50 fits per schedule above twice the median of the 50; over the ten runs, mean with Student-t 95% of the last iterate's L1 (fit seed 0, and the mean of the five fit seeds) under each schedule and of the paired difference cosine minus constant. No pass rule. Reading stated in advance: if the outlying fits are late rises (last iterate far above the trailing median) and the decayed rate removes them at every fit seed, the instability is the constant-rate last iterate; a change of the fit is then a decision about the instrument, because the stored reports were made with the constant rate, and this item changes nothing in `src/`. The chain was rehearsed on seed 1 at 8 episodes (808 rows, another data set; written outside the registered directory), which says nothing about the fit at the registered size. Defined in `reports/2026-11-15_interpretability/mlp_probe_fit_stability.py`.
  - **C-q.6 (does the lowest-training-loss iterate remove the MLP probe's late rises?; registered 2026-11-24 before its first run at the registered size; post hoc: prompted by the read of C-q.5 and by a look at its stored traces).** C-q.5 showed that the constant-rate last iterate of the MLP probe's fit lands on a late rise about once in 25 fits, and that a cosine rate removes the rises at a fifth more typical error. On C-q.5's traces (points every 25 steps) the point with the lowest training loss of the last 1,000 steps had no rise and a median error of 0.0042 against the last iterate's 0.0045. That rule was read off those traces, so this item tests it on fits that have not been run. On C-q.5's stored data sets of the ten JEPA runs, the fit's own loop (constant rate, `fit_mlp_probe`'s statements in their order) is run with fit seeds 5 to 9, keeping a copy of the iterate with the lowest training loss among the 1,001 iterates theta_2000 to theta_3000, each paired with its own loss; no evaluation history enters the choice. Fit seed 0 is run as well: its last iterate must equal C-q.5's stored value exactly (a failure raises), and its two known rises are an illustration, not a test. Quantities: per run, the mean L1 of the last and of the selected iterate at the five fresh fit seeds, and the selected step; the number of the 50 fresh fits above twice the median of the 50 fresh last iterates, under each rule; over the ten runs, mean with Student-t 95% of the per-run mean under each rule and of the paired difference selected minus last. No pass rule. Reading stated in advance: the rule is supported if no selected iterate is above twice that median and the paired difference is not above zero beyond its interval; if the 50 fresh last iterates hold no rise (probability about 0.12 at the rate C-q.5 saw), the item cannot show the removal on fresh fits and says so. It covers the Tiger probe on the agent's own histories only, and it changes nothing in `src/`: adopting a rule is a decision about the instrument. The chain was rehearsed on seed 1 at 60 steps (written outside the registered directory; the loss still falls there, so it says nothing about the rule), and both branches of the selection were exercised on synthetic data. Defined in `reports/2026-11-15_interpretability/mlp_probe_fit_selection.py`.
  - **C-q.7 (the canonical Tiger re-analysed with the selected-iterate MLP probe; registered 2026-11-24 before its first run at the registered size; post hoc: a change of the instrument after C-q.5 and C-q.6).** Since `8321456` the MLP probe returns the lowest-training-loss iterate of its fit's last 1,000 steps (`interpretability/belief_probe.py`, section 5) and no longer the last iterate; the stored Tiger reports were made with the old fit. The ten JEPA runs (`runs/sweeps/polyak`) and the ten decoder runs (`runs/sweeps/decoder`) are analysed again by the analysis's own call (`analyze_beliefs` as `analyze_run` makes it: best.pt acting copies, the certified solution at tolerance 0.01, 512 episodes, 3,000 probe steps, analysis seed 12345), on the CPU with one thread. Nothing is written into a run directory: the stored reports stay the ledger's inputs until the audit decides otherwise. Two comparisons, kept apart: against the stored reports (GPU, other episodes of the same analysis seed, the old fit) this is a replication on other episodes and a change of the fit at once; against C-q.4, which analysed the JEPA runs on these same CPU episodes with the old fit, only the MLP rows can differ. Faithfulness, raising on failure: on every JEPA run the linear probe's bound report must equal C-q.4's field for field. Quantities, per sweep, mean with Student-t 95% over the ten seeds and the per-seed values: the four probes' mean L1 and KL; every field of the MLP probe's bound report on the agent's histories, with the local form; the four agents' returns and their paired gaps to the optimal agent; each beside the stored report's value and, for the JEPA runs' bound report, beside C-q.4's. No pass rule. Expectation stated in advance, from C-q.6: the MLP probe's mean L1 on the agent's histories near 0.0042 with an interval several times narrower than C-q.4's [0.0022, 0.0135]; the linear rows, the optimal agent's and the learned planner's returns unchanged from a last-iterate analysis of the same episodes (they do not read the MLP probe); the decoded-belief agent's return (it reads the MLP probe fitted on random histories) may move. Which numbers the paper cites is the audit's decision. Rehearsed on seed 1 of each sweep at 16 episodes (written outside the registered directory). Defined in `reports/2026-11-15_interpretability/tiger_reanalysis.py`.
  - **C-q.8 (why does the decoded-belief agent lose more in C-q.7 than in the stored reports: the fit or the episodes?; registered 2026-11-25 before its first run at the registered size; post hoc: prompted by the read of C-q.7).** C-q.7 found the decoded-belief agent with the MLP probe 0.96 [0.69, 1.24] under the optimal agent on the CPU episodes with the new fit (all ten JEPA seeds negative), where the stored reports (GPU episodes, the old fit) have 0.20 [-0.03, 0.44]. Both the fit and the episodes differ between the two, and C-q.4 kept no returns. This item runs the analysis of C-q.7 on the ten JEPA runs once more with the OLD fit (`tiger_reanalysis.py play --fit last`: the selection window set to zero, which leaves the last iterate), on the same CPU episodes. Faithfulness, raising on failure: both bound reports, linear and MLP, must equal C-q.4's field for field, which also proves that the switch restores the old fit; in the comparison the optimal agent's and the learned planner's returns must be equal under both fits. Quantities (`compare`, once): per seed and over the ten seeds with Student-t 95%, the decoded-belief agent's paired gap to the optimal agent under each fit (MLP and linear probe) and the difference selected minus last; the random-history MLP probe's mean L1 under each fit. No pass rule. Reading stated in advance: if the old fit's gap on these episodes is also near -1 and the difference between the fits is small against it, the episodes carry the shift, and the stored interval understates the decoded-belief agent's uncertainty because every seed shares its episodes; if the old fit's gap is near the stored -0.2, the new fit made the decoded-belief agent worse and the change of 2026-11-24 has to be reconsidered. Defined in `reports/2026-11-15_interpretability/tiger_reanalysis.py`, section 5.
  - **C-q.9 (the episode set as a second random factor of the Tiger analysis; registered 2026-11-27 before its first run at the registered size; post hoc: prompted by C-q.7 and C-q.8, ordered by the user on 2026-11-25).** Every run of a sweep is analysed on the same 512 episodes, so the interval over the training seeds that a set of reports gives holds nothing of the episode set. C-q.8 showed that this matters for the decoded-belief agent: its paired gap to the optimal agent is about -0.2 on one episode set and about -1.0 on another, with the same runs and the same fit. This item analyses the ten JEPA runs (`runs/sweeps/polyak`) on four further analysis seeds, 20261127 to 20261130, chosen here before any of them is run, by the call of C-q.7 (CPU, one thread, 512 episodes, the selected-iterate MLP probe). With C-q.7's own seed 12345 that gives a table of ten runs by five episode sets for every quantity. Quantities: the paired gaps of the learned planner and of the two decoded-belief agents to the optimal agent; the optimal agent's return; the four probes' mean L1; the MLP probe's measured value error and regret on the agent's histories with their global and local bounds, the two policy forms and the rate of suboptimal decisions. For each: the Student-t interval over the ten runs within each episode set (what one set of reports gives), and a crossed analysis with runs and episode sets as two random factors without replication: the grand mean, an interval from the variance estimate (MS_run + MS_set - MS_res) / 50 with Satterthwaite's degrees of freedom, and the standard deviations of the run effect, the episode-set effect and the residual. The interval's coverage was checked on synthetic tables before the registration (95.0 to 95.7% in 4,000 tables at three settings, where one set's interval over runs covered 21 to 96%). No pass rule. Expectations stated in advance: the learned planner's gap has a small episode-set component and a crossed interval that contains zero; the decoded-belief agent's gap (MLP probe) has an episode-set component comparable to its mean, and a crossed interval several times wider than the stored "+- 0.24"; the probe errors and the bounds have a small episode-set component. Limits: five episode sets give four degrees of freedom for that component; seed 12345 was looked at before the others were chosen and is kept in the table (dropping it would be a choice made after seeing it); the decoder runs are not part of this item. Which numbers the paper cites is the audit's decision. Rehearsed on run 1 at 16 episodes. Defined in `reports/2026-11-15_interpretability/tiger_reanalysis.py`, section 6.
- **C-r (BA-POMCP, the Bayes-adaptive competitor, on Tiger and Interactive Tiger; registered 2026-11-20 before any run on data, on the user's rulings of 2026-11-19 and 2026-11-20).** BA-POMCP (Katt, Oliehoek & Amato 2017; `src/ipomdp/baselines/ba_pomcp.py`) is told the states, actions, observations and rewards, and starts from a Dirichlet prior over the dynamics. Our agent is told none of these, and every reported row says so. Settings fixed for every arm: expected-model steps, 1000 particles updated by rejection sampling, UCB with c = 20 (max R - min R), and the paper's planning horizon of 20, capped by the steps left in the window. Six arms, 10 independent runs each:
  - **Tiger `main`:** the paper's prior (T known at high confidence; LISTEN's growl 5 / 3; door observations uniform at high confidence), rollouts by the optimal policy of its posterior-mean MDP (EXPECTED_MDP), 1000 simulations.
  - **Tiger `matched`:** the same at 50 simulations, our planner's budget.
  - **Tiger `uniform`:** the paper's prior with uniformly random rollouts, 1000 simulations. This is the faithful default (POMCP's; the paper names none). On the continuing Tiger it listens where the optimum opens, even with the true model (module header 4b).
  - **Tiger `weak`:** LISTEN's growl at 1.25 / 0.75, the same 62.5% mean at a quarter of the confidence; EXPECTED_MDP, 1000. It replaces the uninformed arm first proposed: a symmetric growl prior can never learn which growl is which, because the BA-POMDP does not observe rewards (`tests/test_ba_pomcp.py`).
  - **I-Tiger `main`:** the 26-state fold of `conf/env/itiger.yaml`. BA-POMCP is told the interactive state space, which reveals the size and structure of j's controller. T is uninformed (Dirichlet 1 on every successor). i's own O is oriented: 8 (w O + (1 - w) / Z) counts per row with w = 5 / 14, which is exactly the paper's 5 / 3 on Tiger's LISTEN row. EXPECTED_MDP, 1000.
  - **I-Tiger `known_t`:** T known at high confidence as well, the same O, EXPECTED_MDP, 1000. This is an upper reference.
  - **One run:**
    - a learning period of 200 episodes x 100 steps on the run's own simulator stream: counts carry over, states reset to b0, and each episode's discounted return is a point of the learning curve;
    - then the 256 paired episodes of simulator seed 11 (the episodes of C-q.3). Each starts from a copy of the post-learning posterior and keeps updating within its episode;
    - they are played in chunks of 32. This is exact, because a simulator row's random numbers do not depend on the other rows' actions (tested).
  - **Quantities:**
    - per arm, the per-run paired gap, with Student-t 95% over the 10 runs and the per-run values beside it. On Tiger it is BA-POMCP minus the exact optimal agent. On I-Tiger it is BA-POMCP minus the reference agent of `runs/benchmarks/itiger_level1.pt` (exact filter plus the best lower-bound vector's action), with the arm's mean return set against the certified bracket [L, U];
    - on Tiger, BA-POMCP minus ours by Welch's two-sample t on the per-run against the per-seed gaps. Ours are C-q.3's per-seed gaps at N = 50: the same episodes and the same optimal agent;
    - learning curves against environment steps, beside our greedy evaluations during training (6,400 steps per collection);
    - on I-Tiger no learned agent exists until E1, so BA-POMCP stands against the bracket.
  - **No pass rule.** Each arm is read once and reported either way.
  - **Planning horizon:** an earlier note proposed planning to the end of the window (up to 100 steps). The protocol follows the paper's 20 instead, which also makes each rollout five times cheaper.
  - **Cost:** from a timing smoke on one CPU thread, the Tiger arms take 0.20 / 0.03 / 0.28 / 0.18 s per decision (main / matched / uniform / weak) and the I-Tiger arms 0.25 s. That is about 150 CPU-hours in all: Tiger on at most 8 workers, I-Tiger on 4 (about 1.3 GB each) at nice 19.
  - Defined in `reports/2026-10-19_eval_protocol/ba_pomcp_baseline.py`; outputs in `runs/baselines/ba_pomcp/`.

- **C-s (E1: the learned agent on the nested Interactive Tiger; registered 2026-11-29, before any run of its seeds).** The two-agent tiger game of Gmytrasiewicz & Doshi (2005, Table 1), gamma 0.95, 100-step windows. Agent i learns; agent j executes a fixed controller, and i is told nothing about j, the states or the rewards' structure: it faces the folded problem as it faces the canonical Tiger. The agent's configuration is the canonical Tiger's default (`conf/config.yaml`), unchanged: nothing was tuned on these problems.
  - **Problems** (`conf/env/itiger.yaml`; `src/ipomdp/domain/interactive.py`):
    - **Level 1:** j executes its level-0 controller (11 reachable nodes, certified within 0.050 of j's level-0 optimum). i's problem has 26 states (fold digest 957782ffdac6d103). Certified bracket of V*(b0): [16.5510, 19.6692] (`runs/benchmarks/itiger_level1.pt`).
    - **Level 2:** j executes its level-1 controller, the best of a declared family of 16 growl counters by exact evaluation: 5 nodes, exact value 15.3567 in j's level-1 problem, whose optimum lies in [16.5510, 19.6692]. So j at level 1 is approximate, and every level-2 statement says "against this controller". i's problem has 14 states (digest 040365f4b6004495). Certified bracket: [13.2627, 14.2574], width 0.99 (`runs/benchmarks/itiger_level2.pt`).
    - In both, i's prior over j's first node is j's node at the common prior (i knows that j starts at 0.5).
  - **Arms,** ten training seeds each (0-9):
    1. level 1, JEPA (the default representation);
    2. level 1, decoder (`model.representation=decoder`);
    3. level 2, JEPA;
    4. level 2, decoder (added on the user's ruling of 2026-11-24, before any run of an E1 seed).
  - **Sweeps** (`sweep.py <name> --seeds 0,...,9 --benchmark <file> --analysis-seed 20261124 env=itiger env.level=<l> [model.representation=decoder]`, one queue stage per arm): `itiger_l1_jepa`, `itiger_l1_decoder`, `itiger_l2_jepa`, `itiger_l2_decoder` under `runs/sweeps/`.
  - **Analysis of each run** (the analysis of `analyze.py <run> --benchmark <file>`, run by the sweep; analysis seed 20261124 (a seed no run has been analysed on), 512 episodes, best.pt): the greedy learned planner, the reference agent of the benchmark file (exact filter, best lower-bound vector's action) and the decoded-belief agent play the same episodes.
  - **Quantities.** Per-seed values always printed; Student-t 95% on the per-seed (paired) means is the interval to cite.
    - **C-s.1 (return).** Per arm: the learned planner's return, its paired gap to the reference agent, and the return set against the certified bracket [L, U]. The reference agent's value is at least L; the bracket's width bounds what the reference agent itself may lose to the optimum (3.12 at level 1, 0.99 at level 2).
    - **C-s.2 (the competitor, level 1; arm 1, with arm 2 beside it).** On the 256 episodes of simulator seed 11 (the episodes of C-r), the learned planner's gap to the reference agent per seed, and BA-POMCP minus ours by Welch's test against C-r's per-run gaps (main -30.411 [-33.433, -27.388]; known_t -34.809 [-39.712, -29.906]). BA-POMCP is told the interactive state space and the rewards; ours is told neither. Played on the CPU with one thread, as C-r and C-q.3 (`reports/2026-10-19_eval_protocol/itiger_paired_episodes.py`; the reference agent must reproduce C-r's 16.306 on these episodes).
    - **C-s.3 (representation).** Every MLP probe is `interpretability/belief_probe.py`'s, which returns the lowest-training-loss iterate of its fit's last 1,000 steps (section 5; PROTOCOL C-q.5, C-q.6; adopted 2026-11-24). Probe divergence of the decoded interactive belief from the exact one (KL and L1) on random and on the agent's own histories, and on the two marginals, the tiger's side and j's node; each beside the same probe on the run's untrained filter, paired on the same histories (descriptive). Added 2026-11-23 after the level-1 development seed and before any E1 run: Each KL is also printed as a share of the history-free control's: the best constant decoder, the mean exact posterior of the fit histories, which reads no latent (`experiments/interactive_analysis.py`, section 6). Its mean KL estimates the mutual information between the history and the variable, so the share is the part of the history's information that the decoded belief does not recover: 0 for the exact belief, 1 for a latent that says nothing.
    - **C-s.4 (bounds).** The span-Hoelder bounds beside their measured counterparts. On these problems they are statements about the certified lower bound L (`interpretability/error_bounds.py`, section 4): the value error of L, the regret in the per-action lower bounds, and the policy form, which bounds L(b0) minus the decoded- belief agent's value; adding the bracket's width bounds its loss against the optimum. The property this needs of the benchmark files is checked to 3.4e-13 (`reports/2026-11-16_code_audit/benchmark_improvability.log`). Each bound is reported in two forms: the global one of the canonical Tiger analysis (the largest span of the set), and the local one (the spans of the vectors active at the exact and at the decoded belief; section 5 of that module, added 2026-11-23 before any run), which holds pair by pair and is never above the global one. Expectations stated in advance, from the benchmark files alone: L_Q is 57.75 at level 1 and 56.67 at level 2, so the global policy form is about 2,300 times the mean decoding error and will be far above the measured loss; the active vector's half-span averages 18.9 and 16.8 at the reference agent's beliefs, so the local forms should be about three times tighter. Both are reported either way.
    - **C-s.5 (JEPA against the decoder, at each level).** The difference of arms 2 and 1, and of arms 4 and 3, per training seed (decoder minus JEPA, the learned planner's return on the same analysis episodes), with its smallest equivalence margin, as on the canonical Tiger. The representation quantities of C-s.3 are read per arm; their difference between the two representations at a level is descriptive.
    - **C-s.6 (cost).** Training wall-clock per seed (the sweep's marker) and the peaks of process memory and of allocated GPU memory that each run's own monitor logged.
  - **Readout:** `reports/2026-10-19_eval_protocol/e1_readout.py arm <sweep> --benchmark <file>` (C-s.1, 3, 4, 6), `... compare runs/sweeps/itiger_l<l>_decoder runs/sweeps/itiger_l<l>_jepa --benchmark <file>` (C-s.5, once per level) and `itiger_paired_episodes.py readout <sweep> --seeds 0,...,9` (C-s.2). Each prints nothing unless all ten seeds of the arm are there.
  - **Rules.**
    - No pass threshold for C-s.2 to C-s.6: they are reported either way.
    - **C-s.1, the claim** (decided 2026-11-23): equivalence to the reference agent is reported as on the canonical Tiger (C-q.1): the smallest margin at which the two one-sided tests of the paired gap hold at alpha = 0.05, i.e. the larger absolute bound of the 90% Student-t interval over the ten seeds. No margin is chosen in advance and there is no pass threshold. "Optimal" is claimed nowhere: the reference agent's value is at least L, and the bracket's width is stated with every number.
    - **Level 2's cut rule** (fixed in the plan of 2026-11-16): if the level-2 bracket is wider than the measured gap of the learned agent, level 2 is reported as bracketed and level 1 carries the claim.
  - **One read per arm,** after all ten seeds of the arm are analysed. The smoke uses seeds 100-103, so that no seed of E1 is seen before its read.
  - **Seen before this registration** (development seeds only, never an E1 seed): CPU runs of all four configurations on seed 100 and the GPU smoke on seeds 100-103, their returns and probe numbers included (WORK_ORDERS, addenda of 2026-11-23 to 2026-11-28). They led to two additions, both before any E1 run: the fourth arm (the user's ruling of 2026-11-24) and the history-free control of C-s.3. Nothing of the agent's configuration was changed after them.
  - **Not part of C-s:** the write-in intervention on j's node that the plan of 2026-11-16 lists. It needs no GPU: it is an analysis of the stored runs and is registered as its own descriptive item before it first runs on them (decided 2026-11-23). Also not part of C-s: E2 (learned recursion); any tuning on these problems.
  - **Cost** (measured by the GPU smoke of 2026-11-28, one development seed per arm, `runs/itiger/smoke/cost.log`): training 65, 67, 74 and 63 min and analysis 24, 26, 24 and 24 min for arms 1 to 4; peak process memory 2.7 to 2.9 GB in training and 4.9 GB (level 1) or 3.0 GB (level 2) in the analysis; the training processes' own GPU memory about 0.6 GB. So about 15 to 16.5 GPU-hours per arm and about 63 for the four, plus the paired-episode play of C-s.2 (3.5 min and 1.0 GB per seed on one CPU thread, measured). The plan's estimate had been 1.5 to 3 GPU-hours per seed.
- **C-t (the held-out Wumpus probes under the selected-iterate MLP fit; registered 2026-11-29, before its first run on a held-out run; POST HOC: a change of the instrument after C-o was read on 2026-11-29).** The Wumpus MLP probe (`interpretability/wumpus_latents.py`, `fit_mlp_wumpus_probe`) is 3,000 full-batch Adam steps at a constant rate and returns its last iterate. On Tiger that recipe lands on a late rise of the training loss about once in 25 to 50 fits, and since 2026-11-24 the Tiger probe returns the iterate with the lowest training loss of the last 1,000 steps (C-q.5, C-q.6). The Wumpus probe was left unchanged so that the ten held-out seeds of C-o share one instrument; C-o is read, and the Wumpus probe now gets the same rule. How often a Wumpus fit lands on a rise has not been measured; C-o.4 named seeds 8 and 14 as its lowest probe scores.
  - **Runs:** the ten held-out recipe runs, training seeds 5-9 (`runs/sweeps/wumpus_retrain_heldout`) and 10-14 (`runs/sweeps/wumpus_retrain_heldout_w11`), `best.pt`, analysis seed 20261019, as C-b and C-o.4 analysed them. No network is trained.
  - **Method** (`reports/2026-10-19_eval_protocol/wumpus_probe_refit.py`). Per run, on the GPU: the analysis's two plays are repeated (512 games of the greedy learned planner and of the uniform agent, the analysis's streams), the four data sets are rebuilt as the analysis builds them, and each MLP fit is run once more with the loss of every iterate read. From that one trajectory two probes are scored on the held-out half: the last iterate (the stored instrument) and the selected iterate (the lowest training loss among the last 1,001 iterates; the earliest on a tie; the last one only with a strictly lower loss). The two differ by the rule alone. The choice uses the fit half only.
  - **Faithfulness, raising on failure** (a run that fails writes nothing): the replayed per-game returns of both agents must equal the stored `games.npz` element for element; the linear probe's report and the last iterate's report must equal the stored `report.json` on every stored field (a re-analysis of seed 5 on 2026-11-14 equalled the stored one bit for bit, so no tolerance is given); the library's own fit, run on the same data, must return parameters bit-identical to the traced last iterate.
  - **Quantities** (`readout`, once, after all ten runs; no file of a run is read before it): for the random histories and for the agent's own, under each rule and for their paired difference (selected minus last), mean with Student-t 95% over the ten training seeds and the per-seed values, also for seeds 5-9 and 10-14 apart: cell, heading, arrow and wumpus-life accuracy and the pit, wumpus and gold hazard errors; the linear probe beside them. Per fit (20 fits): the selected step, the training loss of the last iterate over the selected one's, and the largest over the median loss of the tail; the number of fits in which the selected iterate is not the last one.
  - **No pass rule;** it is reported either way. **Reading, stated in advance:** if no fit's last iterate is on a rise (every loss ratio near 1 and the differences within the third decimal), the stored C-o.4 and C-b numbers stand as they are and the rule changes nothing that is cited; if some fits are on a rise, their seeds are named and the selected-iterate rows are offered beside the stored ones. Whether seeds 8 and 14 are such fits is answered by their own rows. Which rows the paper cites is the submission audit's decision.
  - **What does not change:** C-o.1 to C-o.3 and every return (no return depends on a probe; the replayed returns are only compared with the stored ones); the stored reports and the ledger's inputs (nothing is written into a run directory: outputs go to `runs/wumpus/probe_refit/`, the readout's log is copied beside the script).
  - **The library's fit** is changed to the selected-iterate rule in a later commit, after the last arm of C-s has ended (all of C-s runs on one state of `src/`). That commit is accepted only if `wumpus_probe_refit.py verify` shows, on the data sets this item stores, that `fit_mlp_wumpus_probe` returns the traced selected iterate bit for bit on every run and source.
  - **Cost:** about 5 min of GPU per run for the plays (the learned replay of C-o took 4.5 min) and four fits of 3,000 steps; about 1.5 GPU-hours for the ten runs, in the queue behind C-s's fourth arm.
  - **Seen before this registration:** the stored reports of all ten runs (read as C-b and C-o.4). The script was run once on the CPU on development seed 0 (`runs/sweeps/wumpus_retrain/seed0`, 6 games, 1,200 probe steps, no faithfulness check) to prove its machinery; that run reads no held-out file and its numbers mean nothing (three games per half).
- **C-u (reruns of the Tiger and Interactive Tiger headline results on the migrated code; registered 2026-12-08, before any run of a rerun seed).** Between 2026-12-02 and 2026-12-05 everything that needs no automatic differentiation moved from Python to Rust: the tree search, the domain tables, simulators and exact filters, the solver with its linear programmes, the bounds and the benchmark builds (`reports/2026-12-02_rust_migration/README.md`). The networks, their training and the probe fits are unchanged. The tree search now draws from keyed random streams, so a rerun is a fresh sample of a design and not a replay of a stored run. C-u repeats two registered designs without a change: the canonical Tiger sweeps behind C-q.1, and E1 (C-s). Nothing of the agent's configuration, of the analysis or of a rule is changed; what differs is named below.
  - **Code state, frozen:** `src/`, `conf/`, `rust/`, `main.py`, `sweep.py`, `analyze.py`, `pyproject.toml` and `uv.lock` as at commit `f89acab`, with the built extension `src/ipomdp/_core.abi3.so` (SHA-256 `b0aab374f24cb0f0...`). Every stage refuses to start on another state. Kernel launches are asynchronous (`CUDA_LAUNCH_BLOCKING=0`); the fingerprint cases and a real-size Tiger run end in the same bytes under either setting (`reports/2026-12-02_rust_migration/gpu_checks.log`). A step or a seed that hits the WSL driver fault is rerun from scratch (`runs/week/queue.sh`, header); every such rerun is listed with the result.
  - **C-u.1 (canonical Tiger).** Two sweeps of training seeds 0-9 at the default configuration, as the stored sweeps `polyak` and `decoder`: `sweep.py rust_tiger_jepa --seeds 0,...,9` and `sweep.py rust_tiger_decoder --seeds 0,...,9 model.representation=decoder`, with the default analysis (512 episodes, analysis seed 12345, `best.pt`). Tiger has no held-out set: its numbers were development numbers before and stay so.
    - **Quantities,** as the submission ledger computes them for the stored sweeps: return and paired gap to the optimal agent of the learned planner and of both decoded-belief agents; the equivalence statement of C-q.1 (smallest margin at alpha = 0.05, and the TOST p-value at 1% of V*(b0)) for the learned planner's gap, for the decoder's gap and for decoder minus JEPA; the probes' mean L1 error and the share of suboptimal decoded decisions.
    - **Readout:** `reports/2026-12-02_rust_migration/tiger_rerun_readout.py runs/sweeps/rust_tiger_jepa runs/sweeps/rust_tiger_decoder`, once, after all twenty seeds are analysed; it prints nothing before. Checked before this registration on the stored sweeps, where it reproduces the ledger's numbers (gap +0.0165 with half-width 0.0576, margins 0.0632, 0.0614 and 0.1043).
  - **C-u.2 (E1 on the Interactive Tiger).** C-s, word for word: the four arms, training seeds 0-9, analysis seed 20261124, 512 episodes, quantities C-s.1 and C-s.3 to C-s.6, the readouts of `e1_readout.py`, the rule for the claim of C-s.1 and level 2's cut rule. Sweeps `rust_itiger_l1_jepa`, `rust_itiger_l1_decoder`, `rust_itiger_l2_jepa`, `rust_itiger_l2_decoder`, one queue stage per arm, each read once after its ten seeds. Level 2's two arms run for the first time (they were cancelled on the Python code on 2026-12-02).
    - **The benchmark files are the rebuilt ones** (`runs/benchmarks/rust/itiger_level<l>.pt`, built 2026-12-04 by the Rust solver and bounds on folds that equal the Python folds bit for bit, digests 957782ffdac6d103 and 040365f4b6004495). Level 1: certified bracket [16.5526, 19.6692] (the stored file: [16.5510, 19.6692]). Level 2: [13.2627, 14.2574], as stored. So at level 1 the reference agent is the policy of a slightly different, slightly higher lower bound.
    - **C-s.2 (the competitor on the paired episodes) is not part of this item.** The level-1 arms play the 256 paired episodes inside their stages, as before, and print timings only. The BA-POMCP campaign they are compared with (C-r) is rerun on the Rust implementation under its own registration before that comparison is read.
  - **C-u.3 (the two implementations against each other; stated in advance).** If the migration changed nothing that matters, a rerun and the stored sweep of the same design agree within sampling error. For C-u.1's two sweeps and for arms 1 and 2 of C-u.2 (the arms the Python code ran), `reports/2026-12-02_rust_migration/rerun_against_stored.py` prints, for every paired gap of the aggregate, the difference of the two means with Welch's 95% interval. Gaps and not returns are compared, because the analysis episodes of the two implementations differ. No pass rule and no correction for the several gaps: an interval that excludes zero is reported as a discrepancy and looked into before the rerun's number is used. At level 1 the two reference agents differ slightly (above).
  - **C-u.4 (the stored Tiger runs analysed by the migrated code on the rerun's episodes; added 2026-12-08 after the read of C-u.1 and before its first run; POST HOC).** C-u.1 found the learned planner's gap to the optimal agent more spread out than in the stored sweeps, and C-u.3 flagged the decoded-belief agent's gap; C-u.3 cannot say whether the analysis side (the Rust simulator's episodes, the Rust tree in the evaluation play) or the reruns' trained networks carry either, because both differ between its two samples. This item analyses the twenty stored runs (`runs/sweeps/polyak` and `runs/sweeps/decoder`, trained by the Python code, `best.pt`) by the migrated code's own analysis (`analyze.py`, analysis seed 12345, 512 episodes, GPU), which plays them on the same 512 episodes as the reruns. Nothing is written into a stored run: each is analysed through a directory of links (`runs/tiger/rerun/stored_on_rust/<sweep>/seed<k>`), and the stage checks the stored reports' SHA-256 before and after.
    - **Quantities,** once, after all twenty: `tiger_rerun_readout.py` on the two directories, and `rerun_against_stored.py tiger` of each rerun against its stored sweep's directory. Both samples now share the episodes, so an episode-set effect cancels in the difference.
    - **Readings, stated in advance.** (a) The learned planner: on five episode sets the stored runs' gap had a residual standard deviation of 0.12 (C-q.9). If their gaps on this episode set are again that tight (all within about 0.4 of zero), the analysis side is not the source of the reruns' spread, which then lies in the reruns' networks or in which checkpoint each run selected. If they are spread like the reruns' (standard deviation near 0.6 or a run below -1), the analysis side is the source. (b) The decoded-belief agent with the MLP probe: C-q.9 measured an episode-set component of 0.52. If the stored runs' gap on this set is also near -1 on every seed, the flag of C-u.3 is the episode set; if it is near the stored -0.2, the flag is a difference between the reruns' and the stored runs' latents or probes. No pass rule.
    - **Cost:** about a minute of GPU per run (a Tiger seed's training and analysis took 14.4 minutes together in C-u.1).
  - **C-u.5 (the stored level-1 arms of E1 analysed by the migrated code on the rerun's episodes; added 2026-12-08 after the read of arm 1 of C-u.2 and before its first run; POST HOC).** C-u.3 flagged the learned planner's gap to the reference agent at level 1 with JEPA: -1.07 in the rerun against -1.73 in the stored arm. The two differ in the networks' training, in the analysis episodes and in the benchmark file, so C-u.3 cannot say which carries the difference; the stored arm's own result records that the same ten networks lose 1.73 on one episode set and 3.00 on another. As C-u.4 did for Tiger, this item analyses the stored runs of `runs/sweeps/itiger_l1_jepa` and `runs/sweeps/itiger_l1_decoder` (seeds 0-9, `best.pt`, trained by the Python code) by the migrated code's analysis against `runs/benchmarks/rust/itiger_level1.pt` with analysis seed 20261124, which plays them on the rerun's 512 episodes against the rerun's reference agent. Nothing is written into a stored run (directories of links under `runs/itiger/e1/stored_on_rust/`; the stored reports' SHA-256 checked before and after).
    - **Quantities,** once per arm, after its ten runs and after the rerun's arm of the same representation is read: `e1_readout.py arm` on the directory, and `rerun_against_stored.py itiger` of the rerun's arm against it. Both samples share the episodes and the reference agent.
    - **Readings, stated in advance.** If the stored networks' planner gap on these episodes is near the rerun's (-1.07 for JEPA; within the Welch interval), the flag of C-u.3 is the episode set and the benchmark file, and the two implementations' trained agents are not distinguishable. If it stays near -1.73, the reruns' agents are closer to the reference agent than the stored ones, a difference between the implementations' training that then needs its own explanation. No pass rule.
    - **Cost:** about 4 minutes of GPU per run, 80 minutes for the two arms.
  - **Rules.** No pass threshold anywhere. Per-seed values are always printed; Student-t 95% on the ten per-seed (paired) values is the interval to cite. The stored Python-code results (C-q.1, C-s arms 1 and 2) stay in this file as read; the reruns are reported beside them.
  - **Seen before this registration:**
    - every number of the stored sweeps that C-u repeats (C-q.1 and the C-s results of arms 1 and 2), on the same seed numbers and the Python code;
    - the smoke on the migrated code (stage `j0_gap_smoke`, 2026-12-07 and 2026-12-08), development seeds 100 and 102, which no arm uses: on Tiger seed 100 the learned planner and the optimal agent both return 19.12 on the analysis episodes;
    - the throughput and bit checks of 2026-12-05, which rebuilt stored development runs under other seeds and print no return.
    - Nothing of the agent's configuration was changed after any of them.
  - **Not part of C-u:** the Wumpus recipe and its references, and the BA-POMCP campaigns of C-r. Each is registered as its own item before it runs.
  - **Cost** (the smoke, one development seed): a Tiger seed takes 15 minutes for training and analysis together (the stored sweeps: about 57 and 16), so about 5 hours for C-u.1. An Interactive Tiger seed (added 2026-12-08 09:40, when the smoke's two arms had ended and before a stage of C-u.2 was queued; `runs/itiger/gap_smoke/cost.log`): training 14 minutes at either level (65 to 74 on the Python code), analysis 4 minutes at level 1 and 3 at level 2 (24 to 26), peak process memory 2.7 GB in training and 2.4 GB in the analysis (the Python analysis of level 1: 4.9 GB), the process's GPU memory about 0.5 GB. The level-1 arms' play of the 256 paired episodes takes 155 s and 1.0 GB per seed on one CPU thread (`paired_episodes.py`, which replaced `itiger_paired_episodes.py` in the migration; the stages call it with the arm's benchmark file). So about 3.5 hours for a level-1 arm, 3 for a level-2 arm, and about 18 hours for all of C-u. One training process at a time, pinned to two CPUs. The smoke's first try of the level-1 arm (2026-12-07) lost its training to the WSL driver fault in a form the queue did not yet rerun ("illegal memory access" after a device stall of 7 min 45 s); the queue reruns it since commit `dcdb805`, before any C-u seed ran.
- **C-v (the held-out Wumpus results rerun on the migrated code, crossed over five analysis sets; registered 2026-12-11, before any run on a held-out training seed or a held-out analysis set with the migrated code).** C-u reran the Tiger and Interactive Tiger headline results; this item reruns the held-out Wumpus design of C-a and C-o (the frozen recipe of "Frozen choices" on training seeds 5-14, 512 games per agent and set, `best.pt`) with every reference played again on the migrated simulator, on five analysis sets instead of one. The recipe, the references, the analysis and the rules of C-o are not changed; what differs is named below.
  - **Code state, frozen** as for C-u: `src/`, `conf/`, `rust/`, `main.py`, `sweep.py`, `analyze.py`, `pyproject.toml` and `uv.lock` as at `f89acab`, with the extension `b0aab374f24cb0f0...`. **Kernel launches are blocking** (`CUDA_LAUNCH_BLOCKING=1`), as in the development stages: a Wumpus seed is about 3.9 h with its analysis and is not interrupted, blocking costs 16% (README phase 6), and one driver fault restarts the seed. The bits do not depend on the launch setting (`gpu_checks.log`). One seed at a time (ruling of 2026-12-06). Every driver-fault rerun is listed with the result.
  - **What differs from C-o:** the migrated simulator draws its layouts from keyed streams (domain/wumpus.py, header 4), so analysis seed 20261019 gives other games than the stored ones; the tree search draws from keyed streams; the exact-belief planner is the Rust planner in the frozen configuration (`exact_planner_play.py`, checked against the torch planner on development games, `exact_planner_dev_check.log`), and the heuristic rows that pair its games are played on the GPU, as the analysis plays them (float64 sums on the two devices differ by 3.4e-13 and the aggregate pairs with exact equality; l1, 2026-12-10); the heuristic is the Rust agent (it differs from the Python one only at exact danger ties, phase 5). The C-o guard (the first five collections of seed 5 equal the stored run) cannot hold by design and is not run; the development stages l0, l1 and l2 take its place as the end-to-end check.
  - **Design, crossed (ruling of 2026-12-09, after the internal review's ICANN 2027 review, item M2):** C-u.4, C-u.5 and C-q.9 showed that the analysis episode set moves a return or gap by more than the interval over training seeds, so one shared set conditions every interval on it. C-v analyses every training seed on **five analysis sets**: set 1 is analysis seed 20261019 (C-o's seed number; the migrated simulator draws other games from it, so there is no pairing with C-o's games: C-v.5 compares gaps), sets 2-5 are the new held-out analysis seeds 20261210, 20261211, 20261212 and 20261213 (never used before). Each set has 512 games, so each agent has 2,560 games per training seed.
  - **The interval to cite is crossed over training seeds x games:** C-q.9's two-way random-effects analysis of variance without replication with Satterthwaite degrees of freedom (`_crossed` of `reports/2026-11-15_interpretability/tiger_reanalysis.py`) on the 10 x 2,560 table of per-game values. Every game is an independent draw (layouts are keyed per game, the planner's streams per game and search), so the game component is estimated from 2,560 games and not from five set means (the internal review's comment of 2026-12-11, accepted; with sets as the second factor it would have 4 degrees of freedom). Printed beside it and labelled: the same analysis over seeds x sets (the 10 x 5 table of set means), the crossed bootstrap over seeds x games (`aggregate.crossed_bootstrap`), and the Student-t interval over seeds on each set alone. An agent played once per set (random, the heuristic, the exact-belief planners) gets the Student-t interval over its 2,560 games, with the one over its five set means beside it.
  - **Runs** (stages `m0_rust_wumpus_heldout`, then `m1_rust_wumpus_heldout_plays`; nothing prints a return into a stage log; directory names as `wumpus_rerun_readout.py` reads them, `analysis_heldout[_<set>][_latest]`, set 1 without a set suffix):
    1. (m0) the exact-belief planner in its frozen configuration (1000 simulations) on each of the five sets (`runs/references/wumpus_exact_planner_rust/seed<set>/games.npz`), and **the same planner at 50 simulations**, the learned planner's budget, on each set (`runs/references/wumpus_exact_planner_rust_sims50/seed<set>/`; reviewer item M5c);
    2. (m0) the recipe on training seeds 5-14, sweep `runs/sweeps/rust_wumpus_heldout`, trained one seed at a time and analysed on set 1 by the sweep (`--analysis-seed 20261019 --analysis-output analysis_heldout --exact-planner-games` set 1's 1000-simulation file): returns and probes at `best.pt`;
    3. (m1) `best.pt`'s returns on sets 2-5 (`wumpus_returns_play.py`: the agents and streams of the analysis without the probes, which did not move with the episode set in C-u.4 and C-u.5; it equals a full analysis bit for bit on development data, l2), random and the heuristic played inside every analysis;
    4. (m1) **the last checkpoint** beside `best.pt` (review item M3; ruling of 2026-12-11): `final_retrain_checkpoint.py` writes each run's `checkpoints/final_retrain.pt` (`latest.pt`'s networks after the last whole-buffer retrain, which nothing trains after); its full analysis with probes on set 1 (`wumpus_analyze_checkpoint.py`, analyze.py's analysis at that checkpoint) and its returns on sets 2-5. `best.pt` stays the primary selection, for comparability with C-o; both are reported;
    5. (m1) the constant predictors of the probes on set 1's random histories (`wumpus_median_constant.py`, checked against the ten `best.pt` reports);
    6. (m1) the model-free baseline at its defaults on training seeds 5-14 (`runs/baselines/r2d2_rust_heldout/seed{5..14}`), trained and analysed on set 1, then analysed on sets 2-5;
    7. (m1) two learned replays of seed 5 (`exact_model_play.py <run> learned`), on set 1 against the sweep's report.json and on set 2 against the returns play's; each must reproduce it;
    8. (m1) **the learned planner at 1 and 10 simulations** on all five sets at `best.pt` (`exact_model_play.py <run> learned --sims=N --analysis-seed=<set> --output=<dir>`; the internal review's item of 2026-12-11). One simulation is the root's expansion (every action and observation, learned values at the children) plus one deeper expansion of one selected branch (`rust/ipomdp-core/src/tree.rs`, steps 0 to N);
    9. (m1) **EPR on all five sets** at `best.pt` (`exact_model_play.py <run> EPR --analysis-seed=<set> --output=<dir>`; ruling of 2026-12-11), set 1 first.
  - **Quantities C-v.1 to C-v.4** are C-o.1 to C-o.4 on ten seeds and five sets (C-v.4, the probes, on set 1, at `best.pt` and at the last checkpoint and their difference per seed), plus: the references' returns (random, the heuristic, the exact-belief planner at 1000 and at 50 simulations); the recipe minus the exact-belief planner at 50 simulations, paired per game; **EPR minus the exact-belief planner at 50 simulations**, paired per game (both search the exact model at the same budget and differ in the leaf, the learned value or the full-information bound, and in one more respect: the exact planner knows the steps left and the learned value does not); the recipe at 50 simulations minus itself at 1 and at 10, paired per game; the last checkpoint's return and the last checkpoint minus `best.pt`, paired per game; the learning curves, **descriptive** (main.log's 20 training evaluations of 128 games per run; the baseline's evaluations in its `final.pt`).
  - **Exact checks the readout makes** (each raises): on each set, every seed's heuristic and random rows equal at both checkpoints; every report is of the expected set and checkpoint; every EPR and low-budget file names the set and the search budget it was played with; where `best.pt` and the last checkpoint hold the same collection, every row of their games is equal; the exact-belief planners and the baseline pair with the sweep's games (`aggregate.game_metric_rows`).
  - **C-v.5, rerun against stored (C-u.3's statistic, stated in advance), on set 1 only:** for every per-seed quantity of C-v.1 to C-v.4 that C-o reported (the gaps, the rates, the probes), the difference of the rerun's and C-o's means over seeds 5-14 with Welch's 95% interval and p-value. Gaps, rates and probes are compared, not the raw return, because the games differ. A quantity that is constant over the seeds in both designs (EPR's deaths can be 0 on every seed) has no Welch interval: its difference is reported alone and counts as a discrepancy if it is not zero. No pass rule and no correction for multiplicity; an interval that excludes zero is reported as a discrepancy and looked into before the rerun's number is used.
  - **Predictions and readings, stated before the run:** C-o.3's prediction (EPR minus the learned planner is positive on at least 8 of the 10 seeds on set 1, and the Student-t interval over seeds on set 1 excludes zero). The search budget: if the crossed interval of the recipe at 50 simulations minus itself at 1 simulation contains zero, the paper says that the search budget makes no difference it can detect. No threshold for the others; they are reported either way.
  - **One read.** Read once, after every run of both stages has finished, by `reports/2026-12-02_rust_migration/wumpus_rerun_readout.py` (CPU; it refuses to read while a file is missing, the stored C-o files of C-v.5 included; it prints nothing until every value is computed and every check has passed, and if anything raises before that it names only the exception's type and place; its `--check` reproduces every value of C-o's readout from the stored files before the registration, and the whole read was rehearsed on synthetic files at the real size). On a failure only `runs/wumpus/rust_heldout/failure.err` (the failing step's log without any line that may carry a result) and `queue.log` are read.
  - **Cost** (development stages l0-l2, one blocking GPU process pinned to CPUs 0-1 beside ipomcp's CPU workers, under 3 GB of host memory, peak 2.6-2.7 GB): training 3.1-3.7 h per seed (l0: 13,284 and 11,171 s), and 1,486-1,928 s more per seed in the sweep around the training, the set-1 analysis with probes included (l0); that analysis alone takes 295 s (l2, at the last checkpoint); a returns play 155-202 s (l2; the learned planner's 512 games are 152 s of it, l1); the baseline 804 s per seed trained and analysed on set 1 (l1), 8 s per further set (l2); EPR 2,467 s per seed and set (l1); the learned planner at 1 and 10 simulations 11 and 35 s per seed and set (l2); the exact-belief planner 473 s per set at 1000 simulations on two threads (l1) and 87 s at 50 (l2). In all about 83 GPU-hours: m0 about 40 h (the recipe 38.8 h), m1 about 43 h (EPR 34.3 h, the last checkpoint 3.0 h, `best.pt`'s returns on sets 2-5 2.2 h, the baseline 2.3 h, the low budgets 0.6 h). The read itself: under a minute on one CPU thread, at most about 0.8 GB (the rehearsal at the real size).
  - **Not part of C-v:** the ablation arms of the held-out table (C-e, C-h and the others stay records of the Python code); the remedies of C-a to C-n; the analysis of the declined decisions (the glitter ratio and the flip shares stay on the Python code's development seeds); EPR and the low budgets at the last checkpoint; two training seeds at a time with asynchronous launches (the internal review's optional item: one seed at a time, ruling of 2026-12-06, with the blocking launches of the development stages).
  - **Afterwards:** a log beside the readout, the result here, a WORK_ORDERS addendum for the audit session (which decides what the paper cites), README phase 7.
  - **C-v.6 (the stored held-out networks played by the migrated code on the rerun's games; added 2026-12-21 after the read of C-v and before its first run; POST HOC; ordered on the ruling of that day).** C-v.5 flagged the recipe's gaps to the references on set 1. Both the games and the networks differ between the two designs, and the stored files cannot say which carries the difference (section "C-v.5 looked into" below the C-v result). As C-u.4 and C-u.5 did on Tiger and Interactive Tiger, this item lets the ten stored networks (training seeds 5-14 of C-o, trained by the Python code) play the rerun's games on the migrated code.
    - **Runs** (stage `n1_wumpus_stored_on_rust`; code state and blocking launches as for C-v): `best.pt` on set 1 with the probes (`wumpus_analyze_checkpoint.py`) and its returns on sets 2-5 (`wumpus_returns_play.py`); the last checkpoint the same way on the stored seeds where it is not `best.pt` (7, 8, 9 and 14 by the stored reports; the stage verifies tensor by tensor that the other six are equal, and C-v showed that a replay of the same networks repeats every row). Nothing is written into a stored run: each is played through a directory of links (`runs/wumpus/stored_on_rust/seed<k>`), and the stage checks the stored files before and after.
    - **Quantities.** On set 1 the difference rerun minus stored splits exactly into two parts. **N, the networks:** the rerun's minus the stored ones on the same games. **G, the games:** the stored networks on the rerun's games minus on the stored games; with the games go the simulator and the search streams, everything on the analysis side. Reported are N for the return, the won rate and the died rate at `best.pt` over the five sets and per set, and again at the last checkpoint, which is free of the selection of `best.pt`; G for the same quantities and for the gaps to the heuristic and to the exact-belief planner; the rerun's minus the stored networks' probes and number of agent states on set 1, both analysed on the same games; the stored networks' levels on the five sets.
    - **Statistics.** N: Welch's 95% interval over the ten per-seed means of each group, as in C-u.3 to C-u.5. The groups share the games, so the draw of the games cancels. Beside it, the interval that adds a part for games that suit one group more than the other. G: the interval with the games independent between the two sides and the ten networks shared. In simulated designs of ten networks these two cover about 93%.
    - **The rule, fixed before the run** (ruling of 2026-12-21). It reads N for the return at `best.pt` over the five sets, by Welch's interval. If the interval contains zero, the paper's primary Wumpus numbers become C-v's, with C-o's as the record of the Python code, and the text says which difference stays possible. If it excludes zero, the networks differ, and the paper keeps C-o's numbers until the cause is found. An interval that contains zero does not prove equality: at an expected half-width of about 32 per game, a true difference of that size is missed half of the time.
    - **Expected, stated before the run.** If only the two draws (games, trainings) are at work, the +37.1 on set 1 should split into about +12 for N and +25 for G, each with a standard deviation of 13 (`cv5_game_draw.log`).
    - **Exact checks the readout makes** (each raises): on every set, every reference's and the random agent's rows equal the rerun's game for game; every report names its set and checkpoint, and `best.pt`'s collection is the stored run's; N + G equals rerun minus stored to 1e-9.
    - **One read,** after the stage has finished, by `reports/2026-12-02_rust_migration/wumpus_stored_on_rust_readout.py` (CPU, 10 seconds; it refuses to read while a file is missing and prints nothing until every check has passed). It was rehearsed on 2026-12-21 on synthetic files made from the rerun's own: with the rerun's networks, rotated by one seed, in the stored ones' place, N is 0 and G the whole +37.07, and it refused each of four corrupted files.
    - **When it runs:** only in GPU slots agreed with the ipomcp project, which has priority on this machine (`runs/week/slot.sh`, terms in `slot.conf`). A closed slot kills the running step, which is repeated in the next one. A step's result does not depend on when it runs.
    - **Cost:** 70 GPU steps, about 5.4 hours at C-v's step times (359 s for an analysis with probes, 247 and 282 s for a returns play).
- **C-w (five checks of results already read: a probe control, a low-variance loss estimator and the last checkpoint on the canonical Tiger, the learned value at the Wumpus gold, and two references that do not model the other agent on the Interactive Tiger; registered 2026-12-11, before any of them ran on its data).** The internal ICANN 2027 review of 2026-12-09 asked these questions of C-q.1, C-q.9, C-u.1, C-u.2, C-u.4 and of the Wumpus diagnosis (`reports/2026-10-02_wumpus_diagnostics/`); its labels A1-A4 and A8 are kept. Each check is a script in `reports/2026-12-10_review_checks/` whose header holds its design; none writes into a run directory or overwrites an output.
  - **Code state:** the reruns' frozen code (`f89acab`, extension `b0aab374f24cb0f0...`, as C-u) and the scripts as committed with this item. A3 and A4 run as queue stages that check the code state (`runs/week/stages.d/l3_tiger_latest.sh`, `l4_wumpus_value_checks.sh`). A1, A2 and A8 run on the CPU (one thread, nice 19, the GPU hidden), and every output row records the commit.
  - **A1, the untrained-filter control on the canonical Tiger** (`tiger_untrained_control.py`): the 20 runs of C-u.1 (`rust_tiger_jepa`, `rust_tiger_decoder`) at `best.pt`, each against its own initial acting filter, rebuilt from its configuration and seed as the Interactive Tiger analysis builds its control (`interactive_analysis.initial_acting_filter`). The same probes are fitted and scored on the same histories (the streams of analysis seed 12345, 512 episodes).
    - Quantities, for trained, untrained and trained minus untrained, per seed and Student-t 95% over the ten seeds of each sweep: the probes' mean L1 and KL (linear and MLP, random and agent histories); the decisions on the decoded belief (suboptimal-decision rate, one-step regret, value error); the decoded-belief agents' paired return gap to the optimal agent.
    - Reading: what the trained probes gain over the untrained ones is what training adds (an untrained GRU already decodes much of the belief on this domain: R^2 = 0.93).
  - **A2, the regret-sum estimator on the canonical Tiger** (`tiger_regret_sum.py`): the same 20 runs at `best.pt` on five evaluation sets (analysis seeds 12345, 20261127, 20261128, 20261129 and 20261130: C-u.1's and C-q.9's), the analysis's four agents on common episodes.
    - Quantities, per agent (learned planner, decoded MLP, decoded linear) and estimator (the paired return gap; the discounted sum of exact advantages with its residual and truncation terms, header section 2): Student-t 95% over the training seeds within each set; C-q.9's crossed analysis over runs and sets (grand mean, Satterthwaite interval, the standard deviations of the run, set and residual effects); the per-episode standard deviation of each estimator. A2 crosses runs with evaluation sets, as C-q.9 does, so that its table compares with C-q.9's.
    - Built-in checks (each raises): the identity E[X] = V(b0) per agent and run, within the header's tolerance; the one-step backup of the certified value set against the exact filter at 1,027 beliefs, to 1e-5.
    - Stated before any run: the regret-sum estimator's set-effect standard deviation is a small fraction of the paired gap's for the decoded-belief agents, and the two estimators' crossed means agree within their intervals.
    - Scope rule, fixed now: the first registered job, `rust_tiger_jepa` seed 0 on set 12345 at the full size, is timed (its output counts, and that sweep is covered either way; a rehearsal at 32 episodes cannot time it). If it takes above 10 minutes on one thread (the probe fit and one set), A2 covers `rust_tiger_jepa` only. The decision is logged in the change log before the second job, and the readout names the scope (`readout --sweeps`).
  - **A3, the last checkpoint on the canonical Tiger** (`tiger_latest_checkpoint.py`, stage `l3_tiger_latest`): all 40 Tiger runs (C-u.1's 20 reruns, and the 20 stored runs of the Python code, `polyak` and `decoder`) at their last checkpoint (collection 40: `latest.pt`'s networks in a scratch run under `runs/tiger/rerun/latest/`). `analyze.py` analyses them with the default settings (analysis seed 12345, 512 episodes, GPU, asynchronous launches), paired with `best.pt`'s reports of C-u.1 and C-u.4: the same analysis code, settings and episodes.
    - Exact checks (the readout raises): the settings; the optimal agent's return equal in both reports; the last report at collection 40; the learned planner's return equal where `best.pt` is collection 40 too (nine runs).
    - Quantities per sweep, at `best.pt`, at the last checkpoint and their paired difference: the learned planner's and the decoded-belief agents' gaps to the optimal agent; the probes' mean L1 and KL. C-u.1's JEPA seed 7 (gap -1.79, selected at collection 15, the earliest) is printed alone.
    - Reading: if last minus best contains zero for the learned planner's gap in every sweep, the selection by the best evaluation does not drive the Tiger headline. If seed 7's gap at its last checkpoint lies within the other seeds' spread, its loss at `best.pt` is a selection effect.
  - **A4, the learned value at the Wumpus gold** (`wumpus_value_checks.py`, stage `l4_wumpus_value_checks`; DEVELOPMENT data, read at once): development seeds 0 and 1 of the migrated code (`runs/sweeps/rust_wumpus_dev`, `best.pt`, development set 12345, 512 games). The learned planner's games are replayed and must equal `analysis/games.npz` bit for bit.
    - At the latents where the agent stands on the gold (GLITTER; V* = 999): V and both heads of the double value; R(z, GRAB); P(GAME_OVER | z, GRAB); the value of GRAB's game-over child (V* = 0); the one-step Q1(z, a). The test is V - Q1(z, GRAB), with the decomposition V - 999 = [R(z, GRAB) - 999] + gamma sum_o P(o | z, GRAB) V(child) + [V - Q1(z, GRAB)].
    - Also: the value of the latents after the game (V* = 0); the two heads' error correlation where the truth is exact; R(z, GRAB) without GLITTER (exact -1); the two-hot bins near 0, 999 and -1001; the live action mix and idling (GRAB without GLITTER, SHOOT after the first); the replay with no observation prune (delta = 0), paired per game with the stock replay.
    - Reading: if V and Q1(z, GRAB) agree beside V - 999, the value at the gold is a consistent backup of one error (the value after the game is not 0), not two errors that cancel. The delta = 0 replay is expected to change nothing: the death penalty enters through the edge reward, which is never pruned.
  - **A8, two references that do not model the other agent, on the Interactive Tiger, and whose decisions the learned planner takes** (`itiger_no_tom_reference.py`).
    - The level-0 reference: agent i's own level-0 controller, executed in the level-1 and level-2 folds. Its model folds j's actions in as the fixed noise law of the paper's level-0 type, and it is certified as `domain/interactive.py` certifies every level-0 controller. Its tables average j's actions separately, so the creaks carry no information in its model.
    - The node-blind reference: the best of the sixteen growl counters of `domain/interactive.py` (section 7) by exact value in the fold, the first maximum. A counter uses the creaks (a door heard may have re-placed the tiger) and holds nothing about j.
    - Values: each reference's exact value V(b0) in each fold, against the fold's certified bracket [L, U] (`runs/benchmarks/rust/itiger_level<l>.pt`). The optimum exceeds it by an amount in [L - V, U - V], an upper estimate of what modelling j is worth; the better reference gives the tighter one.
    - Returns, on C-u.2's episodes (stream 5 of analysis seed 20261124, 512 episodes): the four arms' learned planner minus each reference, paired, Student-t 95% over the ten runs.
    - Decisions, for each of the forty runs (`decide`): the learned planner plays the first 128 of those episodes on the CPU, and the reference agent and the node-blind counter read its history. D is the set of steps at which those two would act differently. Quantities: the share of D at which the planner takes the counter's action and the share at which it takes the reference agent's (Student-t 95% over an arm's ten runs; also split by who would open a door, pooled over the runs); over all steps, how often its action equals the reference agent's and each counter's.
    - Checks (each raises): the reference agent's return reproduces C-u.2's reports to 1e-9; the counter followed along a history gives its own controller's 512 returns bit for bit. Rules fixed now: if the first check fails only by summation order (a difference below 1e-6), its tolerance becomes 1e-6, with a comment in the script, before the run is repeated; above 1e-6 the returns part is dropped, and the exact values and the decisions alone are reported. The second check has no tolerance, because both sides take integer decisions on the same streams: a miss is an error in the script, fixed and entered in the change log before the run is repeated.
    - Prediction, stated before the run: in each of the four arms the planner takes the counter's action more often than the reference agent's on D. It holds in an arm if the Student-t 95% interval over the ten runs of the per-run difference of the two shares lies above 0, fails if it lies below 0, and is undecided otherwise.
    - Reading: where the prediction holds, that arm's agent plays more like a policy that ignores j than like the reference agent, whatever its latent carries (in the decoder arms the probes read j's node from it; C-u result, C-s.3). A majority does not show that it never uses j: the reference agent's share of D is the most that modelling j can account for (a better rule that also ignores j could choose those actions too), so only a counter's share near 100% says that j is ignored. Where the prediction fails, the agent uses more than the counts, and its loss to the reference agent lies at least partly elsewhere. If L - V of the node-blind reference is small beside the learned planner's gap to the reference agent (1.07 at level 1, 1.56 to 1.64 at level 2), the folds do not reward modelling j enough to test it.
    - Seen before, besides the list below: the sixteen counters' exact values at level 1, where the two agents' folds are one model (`reports/2026-11-16_code_audit/level2_controller.log`, part d). The best is t2.restart_from_growl at 15.3567, 1.196 under L = 16.5526. With the learned planner's loss of 1.07 and 1.09 at level 1, it suggested the prediction.
  - **Rules.**
    - No pass threshold anywhere.
    - Every readout runs once, after all its runs; each script refuses to read a partial set, and its log is written beside it.
    - Per-seed values are always printed. Student-t 95% on the per-seed (paired) values is the interval to cite; A2 also prints the crossed analysis.
    - Rehearsals at a small size (`--episodes 32 --out <scratch>`; for A8's decisions `--episodes 8`) check the code before a full run, and are not part of any quantity.
  - **Seen before this registration:**
    - every number of C-q.1, C-q.9, C-u.1, C-u.2, C-u.4 and C-u.5, and the `best.pt` collections of the 40 Tiger runs;
    - the development reports of stage `l0_rust_wumpus_dev` and the EPR smoke of `l1_rust_wumpus_dev_refs`;
    - the Python code's diagnosis of the learned value at the gold (`exact_model_play.py`, note 3a).
    - No check has run on its data at any size.
  - **Not part of C-w:** the review's checks A5 (the Wumpus model error split by component), A6 (the held-out design, which the Wumpus held-out rerun C-v takes up, registered on its own) and A7 (the BA-POMCP rerun, registered on its own).
  - **Cost:** A3 about 1.3 GPU-hours (40 analyses) and A4 about 0.3 (two seeds, two replays each). A1 takes about 20 to 40 minutes per run on one thread, and A2 four plays per run and set; A2 is timed by its first registered job (the scope rule above). A8 takes minutes for its references and, by estimate, one to two minutes per run for its decisions, about an hour for the forty. The CPU checks run one at a time beside the GPU queue, at the footprint agreed with the other project on this machine.
- **C-x (the BA-POMCP campaign of C-r on the migrated code, with its published settings, and its comparison with the rerun agents of C-u; registered 2026-12-11, before any run of the campaign on the migrated code).** C-r is repeated word for word: the six arms, ten runs each, the learning period of 200 episodes on each run's own stream, the 256 paired episodes of simulator seed 11, the settings (expected-model steps, 1000 particles updated by rejection sampling, UCB constant c = H (max R - min R) = 2200 as published, planning horizon 20 capped by the steps left), the seed streams and the quantities.
  - **What differs:**
    - The agent runs on the Rust core (`rust/ipomdp-core/src/ba_pomcp.rs`, migration phase 5), which follows the numpy implementation statement for statement and draws other random numbers. In distribution the two agree: `reports/2026-12-02_rust_migration/compare_ba_pomcp.log`, five checks, largest |z| 2.83.
    - The Interactive Tiger's reference agent and bracket come from the rebuilt benchmark file `runs/benchmarks/rust/itiger_level1.pt` ([16.5526, 19.6692]), whose fold equals the Python fold bit for bit.
    - Outputs go to `runs/baselines/ba_pomcp_rust/`. The first campaign's files in `runs/baselines/ba_pomcp/` stay its record.
  - **Ours:**
    - Tiger: `paired_episodes.py play` on C-u.1's sweeps `rust_tiger_jepa` and `rust_tiger_decoder`: seeds 0-9, `best.pt`, the learned planner at its trained budget N = 50, one CPU thread.
    - Level-1 Interactive Tiger: the paired files that C-u.2's arms wrote in their stages (`rust_itiger_l1_jepa`, `rust_itiger_l1_decoder`).
  - **Quantities:**
    - C-r's, per arm: the per-run paired gap (to the exact optimal agent on Tiger, to the reference agent on the Interactive Tiger) with Student-t 95% over the runs and the per-run values; the Interactive Tiger arms' mean return against [L, U]; the learning curves.
    - BA-POMCP minus ours by Welch's test, on Tiger for each of the two sweeps.
    - C-s.2 at level 1 for each of the two arms: the learned planner's gap to the reference agent on the paired episodes, and BA-POMCP minus ours by Welch's test.
  - **Readouts, once each, after all their files exist:**
    - `ba_pomcp_baseline.py readout --domain tiger --ours-sweep runs/sweeps/rust_tiger_jepa`;
    - `ba_pomcp_baseline.py readout --domain itiger`;
    - `paired_episodes.py readout <sweep> --seeds 0,...,9 --ba-pomcp runs/baselines/ba_pomcp_rust` for each of the four sweeps, with `--benchmark runs/benchmarks/rust/itiger_level1.pt` for the two level-1 arms.
  - **Code state:** the reruns' frozen code (`f89acab`, as C-u). CPU only, nice 19, one worker on one thread beside the GPU queue (`ba_pomcp_baseline.py parallel --workers 1`).
  - **Not part of C-x: the tuned arm** (the review's A7, ordered on 2026-12-11 beside the published arm).
    - The UCB constant is fixed in the compiled core, so tuning it needs a code change, which waits until the Wumpus held-out rerun is done (C-v, registered once its development stages pass: the code stays frozen until then). The tuned arm is registered on its own before its first tuning run.
    - Its outline is fixed now, so that reading C-x first cannot steer it: the constant on a log grid through 2200; the budget up to 10^4 to 10^5 simulations; both chosen on development runs and a development simulator seed, never seed 11; Tiger and the Interactive Tiger tuned separately; the number of settings tried reported.
  - **Rules:** no pass rule; each readout runs once; Student-t 95% over the runs (over the training seeds for ours).
  - **Seen before this registration:**
    - every number of C-r (the numpy campaign) and of C-s.2 on the stored arms;
    - the migration's in-distribution checks and its smoke of 100 decisions per arm from b0, which printed timings only;
    - every number of C-u.1 and C-u.2.
  - **Cost** (the migration's smoke): about 4 CPU-hours for the campaign (Tiger 0.0 to 0.4 CPU-hours per arm, Interactive Tiger 1.5 to 1.6), and about a minute per Tiger seed for the paired episodes.
- **C-y (the tuned arms of BA-POMCP beside C-x's published arm; registered 2026-12-11, before any run of C-x on the migrated code and before any run of the tuned arms).**
  - **Why:**
    - C-r's post hoc diagnostics put BA-POMCP's deficit in the search, not the learning. With the true model at point-mass confidence it still loses 6.2 per Tiger episode, because the published UCB constant c = H (max R - min R) = 2200 explores almost uniformly (C-r result, Tiger; `src/ipomdp/baselines/ba_pomcp.py`, section 4b).
    - At our planner's budget (N = 50) the published arm lost 41 per episode (C-r's matched arm), with a constant set for budgets in the thousands.
    - A reader will ask whether a tuned BA-POMCP closes either gap. The published arms (C-x) stay the faithful baseline, and these arms stand beside them (the internal review's item A7; ruling of 2026-12-11).
  - **What is tuned:** the UCB constant c and the number of simulations per decision N, nothing else. Every other setting is C-x's main arm on each domain:
    - the paper's prior on Tiger; on the Interactive Tiger, T uninformed and i's own O oriented;
    - EXPECTED_MDP rollouts;
    - 1000 particles updated by rejection sampling;
    - planning horizon 20, capped by the steps left;
    - the learning period of 200 episodes on the run's own stream.
    - The Interactive Tiger's known_t arm is an upper reference, not the competitor: it keeps the published constant and has no tuned twin.
  - **Grid:** c = 2200 x 10^(-k/2) for k = 0, ..., 6 (2200, 696, 220, 69.6, 22, 6.96 and 2.2), crossed with N in {50, 10^3, 10^4}.
    - The c values run in half-decades from the published value down to a thousandth of it. Both domains use the same values: their rewards (-1, -100, +10, i's own action on the Interactive Tiger) give the same published constant.
    - That is 21 settings per domain, 42 in all.
    - N = 50 is our planner's budget and N = 10^4 is 200 times it. N = 10^5 is not tried: its development alone would take about 46 CPU-hours on Tiger and 190 on the Interactive Tiger.
  - **Development (choosing the settings):**
    - **Runs:** for each domain and setting, three development runs on streams outside the registered ten: runs 10, 11 and 12, with learning simulator streams 110-112 and agent streams 210-212, numbered as in `ba_pomcp_baseline.py` section 5.
    - **Episodes:** each run has the full learning period, then 64 episodes of development simulator seed 12 (never seed 11), played from copies of the post-learning posterior reseeded as published.
    - **Score:** a setting's development mean return, the mean over the three runs of each run's mean over its 64 episodes. The return is the arm's own quantity on both domains (the Interactive Tiger has no exact Q*, so A2's regret sum is not used here).
    - **Two choices per domain, by the same rule** (the highest development mean; an exact tie goes to the smaller N, then to the larger c):
      - **tuned:** the best of the 21 settings;
      - **tuned matched:** the best of the seven settings at N = 50.
      - If the tuned setting has N = 50, the two coincide and one set of runs serves both.
    - **Logging:** the choices go into the change log before the first run of a tuned arm. The development table (all 42 settings, each a mean with Student-t 95% over its three runs) is reported beside the result, with the number of settings tried.
  - **The tuned arms:** ten runs per arm at the chosen setting.
    - They use the registered runs' streams (r = 0-9, those of every C-x arm), so the tuned and published arms learn on the same episodes.
    - They are evaluated on the 256 paired episodes of simulator seed 11, as in C-x.
    - The development runs and episodes share no stream with these, so the chosen settings' estimates carry no selection bias.
  - **Quantities:**
    - C-x's quantities for each tuned arm: the paired gap to the optimal agent (Tiger) or to the reference agent (Interactive Tiger), with Student-t 95% over the runs and the per-run values; the Interactive Tiger arm's mean return against [L, U]; the learning curves; BA-POMCP minus ours by Welch's test, on Tiger for both C-u.1 sweeps; and C-s.2 at level 1 for both C-u.2 arms.
    - Beside them, **tuned minus published**, paired per run (the same learning and evaluation episodes) with Student-t 95% over the ten runs: the tuned arm against C-x's main arm, and the tuned matched arm against C-x's matched arm on Tiger. The Interactive Tiger has no published arm at N = 50, so its tuned matched arm is compared with ours only.
  - **Predictions and readings, stated before any run:**
    - Tuning is expected to help on Tiger, where C-r located the loss in the search's exploration, and most at N = 50.
    - **The advantage reading rests on BA-POMCP minus ours (Welch) alone.**
      - Tuned arm: if the interval contains zero, we claim no advantage over a tuned BA-POMCP. If it lies below zero, our advantage holds against a tuned competitor at the chosen budget (up to 200 times ours).
      - Tuned matched arm: the same reading at equal budget.
    - The gap to the optimal agent, or to the reference agent, describes the arms and carries no reading.
    - The Interactive Tiger has the same readings. There BA-POMCP learns a 26-state transition model from an uninformed prior, so tuning the search may help less.
  - **Code state:**
    - The reruns' frozen code holds until C-v is done, so nothing of these arms runs before then.
    - One change follows C-v: the agent takes a required exploration argument (`rust/ipomdp-core/src/ba_pomcp.rs`, the binding, `src/ipomdp/baselines/ba_pomcp.py`), with no default. The published arms pass H (max R - min R) explicitly.
    - Check before the first tuning run: one learning job of C-x's main arm on each domain, rebuilt on the changed code at the published constant, must reproduce C-x's file bit for bit.
    - `ba_pomcp_baseline.py` gains the development command and the tuned arms; its C-x arms are unchanged.
  - **Rules:** no pass rule; each readout runs once; Student-t 95% over the runs.
  - **Seen before this registration:** every number of C-r and of its post hoc diagnostics, and the migration's smoke timings. No number of C-x: none of its runs had started.
  - **Cost** (from the migration smoke's seconds per decision: Tiger up to 0.003 and the Interactive Tiger 0.013 at N = 10^3, proportional to N):
    - development about 26 CPU-hours (Tiger 0.5 at N = 10^3 and 4.6 at 10^4; the Interactive Tiger 1.9 and 19.3; N = 50 adds under 0.2);
    - the tuned arms at most about 20 (Tiger 3.8 and the Interactive Tiger 15.8 at N = 10^4; the tuned matched arms under 0.1).
    - It runs one worker per core on the cores the ipomcp project can spare (asked with these sizes first), or in about two days on CPUs 0-1 alone.
  - **Amendment (2026-12-21, before any run of C-y; four comments of the internal review of 2026-12-12, accepted):**
    - **The interval.** Every quantity of the tuned arms is cited with the crossed interval over runs (or training seeds) x episodes, and the registered Student-t or Welch interval is printed beside it. All runs of an arm and our ten training seeds play the same 256 episodes, and the registered intervals leave that draw out. On the Interactive Tiger one set of 256 adds a standard deviation of 1.08 to our gap and 1.45 to BA-POMCP's ("C-x and C-s.2, post hoc"), which matters once tuning brings the two close. For a paired table (the gap to the optimal or the reference agent, tuned minus published) the interval is C-q.9's `_crossed`. For BA-POMCP minus ours, whose runs and training seeds are different units on the same episodes, it is `shared_difference` of `reports/2026-12-02_rust_migration/wumpus_stored_on_rust_readout.py`, with Satterthwaite degrees of freedom.
    - **The advantage reading rests on that interval** for BA-POMCP minus ours, on both domains. The two outcomes and what they mean stay as registered above.
    - **The grid** is exactly `2200.0 * 10.0 ** (-k / 2.0)` for k = 0, ..., 6; the values above are its rounded display.
    - **The code change.** The exploration constant becomes part of the agent's saved state: an evaluation reloads and copies the learned agent, and a constant lost there would silently be the published one. A test takes an agent with another constant than H (max R - min R) through pickle and deepcopy and compares the constant and the next decisions exactly. The check against C-x's file compares the returns of the learning run and of one evaluation chunk exactly; the pickled agent gains a field and cannot be equal.
    - **Workers:** as many as the ipomcp project agrees to, passed explicitly. The script's fixed cap of four goes.
    - **When:** after C-v.6 and the other GPU stages that need the frozen code, and not before 2027-01-11, because this is CPU work and the ipomcp project has priority on the machine until then (ruling of 2026-12-21).
    - **Open:** a row with the true model at the tuned setting (the internal review's optional item, at most about 2 CPU-hours). It waits for a ruling before C-y starts; C-y stands without it.

- **C-z (two follow-ups of C-w on the canonical Tiger, proposed by the internal review once A1 and A2 were read and ordered on the ruling of 2026-12-11; registered 2026-12-11, before any run at any size).** Both run on the CPU at the agreed footprint (one job, one thread, CPUs 0-1, nice 19), after the C-x campaign, through `runs/week/cz_cpu_jobs.sh`. Each is read once, by its own readout, after all its runs.
  - **C-z.1, the decoded-belief agent's decisions on its own histories** (`reports/2026-12-10_review_checks/tiger_decoded_decisions.py`).
    - **Why.** A1's decision quantities, like the analysis's, use the probe fitted on the planner's histories and scored on the planner's held-out histories. The decoded-belief agent, whose return gap is reported, acts with the probe fitted on random histories, on its own trajectories. A2 finds it off argmax Q* at least once in 78% (JEPA) and 62% (decoder) of its episodes ("C-w result, A1", the note at its end).
    - **Method.** C-u.1's 20 runs at `best.pt`, analysis seed 12345, 512 episodes. A1's trained-filter path is reused unchanged, through A1's own functions: its histories, probes and decoded agents. Each decoded agent's own stream-5 episodes are then replayed through the same filter.
    - **Quantities,** per sweep, Student-t 95% over the ten seeds, per-seed values printed:
      - error_bounds' suboptimal-decision rate, one-step regret, value error and belief L1, over all T + 1 beliefs per episode as in A1. They are given for each probe kind (linear, MLP), each fit source (random, planner) and each scored history set (random held-out, planner held-out, the decoded agent's own);
      - for each decoded agent, over the T decisions it took per episode: the share off argmax Q* on the exact belief, the mean one-step regret per decision, and the share of episodes with at least one such decision;
      - the replay (amended): the decisions at the replayed latents (argmax Q* at the random-fit probe's output, t < T) against the actions played, with the number that differ printed per seed. The expected count is 0. The replay unrolls whole episodes and decodes all their latents at once, while the agent stepped one decision at a time, so float rounding could flip a near tie; a larger count would mean the replayed cells do not describe the agent's decisions;
      - the split (amended): the difference from A1's cell to the agent's own (the random-fit probe on its own histories), split into the probe and the histories in both orders, the probe first and the histories first, with the interaction (the difference of the two probe steps). Each is paired per seed.
    - **Checks** (each raises):
      - the planner-fit probe on the planner's held-out histories reproduces A1's trained decision row, and the decoded agents' paired return gap reproduces A1's, both to 1e-12;
      - the share of episodes with a decision off argmax reproduces A2's at set 12345 exactly;
      - on every run, the per-step regrets agree with A2's per-episode sums.
    - **Implied by A2:** on each run, the decoded agent's share of decisions off argmax is at least its share of episodes with such a decision divided by 100. **Not predicted:** how much of the difference from A1's rates the probe carries and how much the histories carry.
    - **Reading** (descriptive; amended):
      - the decoded agent's share of decisions off argmax is its error rate and the number to cite: it counts the actions the agent played, on the exact belief;
      - the planner-fit probe on the planner's held-out histories gives A1's;
      - the table of error_bounds cells counts T + 1 beliefs per episode, the last with no decision, at replayed latents. It serves only the split of the difference between the probe and the histories;
      - no share of that difference is given to the probe or to the histories: with an interaction the shares depend on the order, so both orders are printed.
  - **C-z.2, A2's regret sum at the last checkpoint** (`reports/2026-12-10_review_checks/tiger_regret_sum_latest.py`).
    - **Why.** A3 compared the last checkpoint with `best.pt` by the paired return gap on one episode set. The regret sum removes the episode-set effect ("C-w result, A2"), so it gives the sharpest statement of the learned planner's distance from the optimal agent, free of `best.pt`'s selection.
    - **Method.** A2's play, unchanged: the module is loaded, and its run and output paths are pointed at a new folder and at A3's last-checkpoint runs (`runs/tiger/rerun/latest/<sweep>/seed<k>`, collection 40). Everything else is A2's: the same four agents, the probes refitted on the last checkpoint's filter as A2 fits them, the five episode sets, and the identity and backup checks.
    - **Quantities,** per sweep (the regret sum is cited; the paired gap is printed beside it):
      - A2's quantities at the last checkpoint: per agent and estimator, Student-t per set and C-q.9's crossed analysis over runs and sets;
      - last minus best, paired per run and set against A2's files, the same two ways, with each seed's mean over the sets;
      - per agent (amended), the one-sided 95% upper confidence bound on its loss to the optimal agent (minus the regret-sum gap), per episode. It is computed by Student-t over the per-seed means over the sets (df 9), with the crossed analysis's bound and its Satterthwaite df beside it. It is given at the last checkpoint and, beside it, at `best.pt` from A2's files.
    - **Checks** (the readout raises):
      - every last-checkpoint row is at collection 40;
      - in the seven runs whose `best.pt` is also collection 40 (C-u.1 JEPA seeds 3, 4, 6 and 9; decoder seeds 3, 4 and 9; "C-w result, A3"), every value of every agent on every set equals A2's exactly.
    - **Reading** (descriptive): the crossed interval of the learned planner's regret sum at the last checkpoint is its distance from the optimal agent at that resolution. Last minus best says whether `best.pt`'s selection changes it.
      - **No equivalence claim (amended).** No margin was fixed in advance, and one chosen now would be chosen after A2 and A3 were read. So C-z.2 cannot support "the planner matches the optimal agent".
      - **What it supports, with no margin:** "the planner loses at most X per episode (95% upper confidence bound)", where X is the bound above. The regret sum is a loss by construction: its main term is minus a discounted sum of one-step regrets, none of them negative, and its correction term was within 0.006 of 0 in every row of A2.
      - **Last minus best (amended)** is exactly 0 by construction in the seven runs named under the checks. Its intervals rest on the other six JEPA runs and seven decoder runs, not on ten comparisons per sweep.
  - **Rules:** as in C-w.
    - No pass threshold.
    - Each readout runs once, after all its runs, refuses a partial set, and writes its log beside its script.
    - Per-seed values are printed, and Student-t 95% on the per-seed values is the interval to cite; C-z.2 also prints the crossed analysis.
    - Rehearsals at 32 episodes with `--out` check the code and are not part of any quantity.
  - **Seen before this registration:** every number of C-w (A1, A2, A3, A4, A8), C-u.1 and C-q.9, including A3's last-checkpoint reports on set 12345 and A2's per-run files. No C-z run at any size.
  - **Amended before any run (2026-12-11 21:41, on four comments of the internal review on the registered text).** The parts marked "amended" above were added: C-z.2's one-sided bound and its no-equivalence reading, the note on its exact zeros, C-z.1's citing rule, its replay count, and its split in both orders. The quantities registered before are unchanged, and both scripts were rehearsed again before the runner's first job. Seen by then: the two first rehearsals at 32 episodes, written to a scratch folder and read only for their files' keys, and no run at the registered size.
  - **Cost:** about 6 to 7 CPU-hours in all, one job at a time, from about midnight on 2026-12-11.
    - C-z.1: about 5 to 9 minutes per run (A1's per-run cost with one filter instead of two), so 2 to 3 hours for the 20 runs.
    - C-z.2: A2's cost, about 1.6 to 2.1 minutes per run and set plus one probe fit per run, so 3.5 to 4 hours.
- **C-aa (A13: the Interactive Tiger agents' value by a regret sum against the best growl counter; proposed by the internal review after the post hoc of 2026-12-12 and ordered on the ruling of that day; registered 2026-12-12, before any run of a learned agent at any size).** It runs on the CPU at the agreed footprint (one job, one thread, CPUs 0-1, nice 19), after C-z, through `runs/week/caa_cpu_jobs.sh`. It is read once, by its readout, after all its runs.
  - **Why:**
    - On one set of episodes, the Interactive Tiger's paired gaps to the reference agent carry about ±2.1 of episode-set noise at level 1 (section "C-x and C-s.2, post hoc"). So one set does not show where the learned agents stand.
    - The learned planners play the best node-blind growl counter at 99.84% to 99.95% of all steps (A8), and the counter's value on the fold is exact (one linear solve, `policy_graph.evaluate`).
    - A2's identity, with the counter in the optimum's place, gives each agent's value with noise only from the steps at which it leaves the counter.
  - **Script:** `reports/2026-12-10_review_checks/itiger_counter_regret_sum.py`, drafted by the internal review and reviewed here; its header holds the design (sections 1-8).
  - **The identity** (header section 2; exact for any history-dependent policy):
    - V^c(b, n) = b . V[n] and Q^c(b, n, a) = b . Qc[n, a], with V the counter's exact value vectors on the fold, and Qc[n, a] = R_a + gamma sum_o T_a O_a(o) V[delta(n, a, o)].
    - delta covers every action by A8's tracker rule: an opening restarts the count at 0; listening moves it by the growl and the creak rule, clipped. It must equal the counter's own successor law at the counter's own action. The graph's rows at other actions are self-loops, a placeholder that never enters its value, and are not used.
    - Per episode, with A_t = V^c(b_t, n_t) - Q^c(b_t, n_t, a_t):
      - Y = V^c(b_0, n_0) - sum_{t<T} gamma^t A_t is unbiased for the exact value of the composite policy "the agent for the 100-step window, then the counter";
      - X = Y - gamma^T V^c(b_T, n_T) is unbiased for the window return E[G_T].
    - A_t is exactly 0 wherever the agent takes the counter's action.
  - **Episode sets:**
    - set A, both levels: C-u.2's 512 analysis episodes (stream 5 of analysis seed 20261124);
    - set B, level 1 only: C-x's 256 paired episodes (simulator seed 11).
  - **Agents per run** (best.pt, CPU, one thread):
    - **The learned planner.** On set A it is built as the analysis builds it, and its CPU decisions may differ from the GPU analysis's at a near-tie. On set B it is built as `paired_episodes.py` builds it, and its returns must equal `paired_seed11.npz["learned"]` bit for bit.
    - **The decoded-belief agent** with the MLP probe, fitted as the analysis fits it, on the CPU. The uniform agent that plays the fit set draws from a device-dependent generator, and the analysis ran on the GPU. So the CPU fit set holds other random histories of the same law, and the agent is a fresh draw of the analysis's decoded agent, not a replay. A8's +0.68 came from one draw per run as well.
    - **References**, once per level and set: the reference agent and the counter.
  - **Checks** (each raises):
    - The reference agent reproduces the C-u.2 reports on set A to 1e-9, and every level-1 paired file's reference returns on set B bit for bit.
    - The counter reproduces A8's node-blind return on set A to 1e-9.
    - The evaluation residual |Qc[n, pi_c(n)] - V[n]| is at most 1e-9 at every (n, s).
    - The tabulated nodes equal A8's CountTracker's at every step of every history, and the executed controller's on its own episodes, where every A_t vanishes.
    - V^c(b_0, n_0) equals the counter's exact value to 1e-12.
    - |mean (G - X)| lies within 5 standard errors for every agent, run and set.
  - **Quantities** (`readout`, once, after the references and all 40 runs exist), per level, set, arm and agent. Each has a Student-t 95% interval over the ten runs and, beside it, the crossed interval over runs x episodes, the one cited for the Interactive Tiger:
    - the composite's value E[Y], and E[Y] - V^c(b_0, n_0);
    - the composite's loss to the optimum: at least L - E[Y] and at most U - E[Y], with one-sided 95% bounds, using the certified bracket of the benchmark file;
    - on the window, the agent minus the counter and minus the reference agent, by X and by G, with the per-episode standard deviation of each;
    - the largest identity |z|, and the shares of steps and of episodes off the counter's action;
    - on set A, the replayed mean returns beside the reports' (not checked).
  - **Expectations stated before any run** (no pass rule):
    - E1: for the JEPA planners, the regret sum's per-episode standard deviation of "agent minus reference agent" is a small fraction of the plain gap's.
    - E2: the planners' composites lose at least about 1.1 (level 1) and 1.0 (level 2) to the optimum. The counter lies 1.196 and 1.037 below L, and A8 put the planners 0.07 to 0.24 below the counter on one set.
    - E3: no expectation on the sign of the decoder arm's decoded agent minus the counter at level 2.
  - **Reading:**
    - The paper's Interactive Tiger rows take the composite's certified loss and the regret-sum window gaps with their crossed intervals, with the plain gaps beside them.
    - For A9 (ruling of 2026-12-12): suppose the decoder arm's decoded agent minus the counter at level 2 has its crossed interval above 0 by the regret sum. Then the latent's information about agent j is usable, and A9 asks why the planner does not use it. If the interval contains 0, A8's +0.68 is not supported.
    - The certificate is about the composite. The agent's own infinite-horizon value differs from E[Y] by gamma^T E[W_T - V^c(b_T, n_T)] (gamma^T = 0.0059), which is not bounded here.
  - **Seen before this registration:**
    - every number of A8, C-x, the post hoc of 2026-12-12, C-u.2 and C-s;
    - the draft's self-test on 128 scratch episodes of simulator seed 424242, with four agents that are not learned;
    - the rehearsal's check and timing fields: the references at full size into a scratch folder, and plays at 8 and 64 episodes. At 8 episodes the identity check raised once (level 1, JEPA planner, set A, z = 5.0), a small-sample effect of the plain return's skew; at 64 episodes the same run passed with |z| <= 1.9.
    - No A13 quantity of a learned agent at any size.
  - **Cost:** about 5 to 7 CPU-hours, one job at a time, after C-z (from about 11:40 on 2026-12-12). That is the draft's estimate of 9 to 12 minutes per level-1 run and 6 to 9 per level-2 run.
    - In the rehearsal, a level-1 run at 64 episodes took 271 s (the planner 106 s on set B and 98 s on set A, the probe fit 52 s), sharing the two CPUs with C-z's job and the GPU queue's process.
    - The references took 98 s.
  - **Rules:** no pass threshold. The readout runs once, after all the runs, refuses a partial set, and writes its log beside its script. The references and the plays print timings and check results only.
- **C-ab (the canonical Tiger's decoded-belief agent with a probe fitted on random and planner histories; proposed by the internal review once C-z was read, and ordered on the ruling of 2026-12-12; registered 2026-12-12, before any run of the registered size).** It runs on the CPU at the agreed footprint (one job, one thread, CPUs 0-1, nice 19), after C-aa, through `runs/week/cab_cpu_jobs.sh`. It is read once, by its readout, after all its runs.
  - **Why:**
    - C-z.1 put the decoded-belief agent's own error rate at 1.75% (JEPA) and 1.29% (decoder) of its decisions with the MLP probe, 12.5 and 14.7 times A1's planner-fit probe's rate. In both orders of its split, the larger step was the probe's fit set (random histories).
    - So the decoded agent's loss (A2's regret sum: -0.299 and -0.284 per episode at `best.pt`) may measure the probe's fit set rather than what the representation supports.
    - A probe fitted on random and planner histories tests that directly: the same latents, the same agent and the same episodes, with only the probe's fit set changed.
  - **Script:** `reports/2026-12-10_review_checks/tiger_mixed_probe.py`; its header holds the design (sections 1-5).
  - **Method** (C-u.1's 20 runs at `best.pt`, A2's runs; CPU, one thread):
    - Histories as A1 and C-z.1 play them (analysis seed 12345): random histories on streams 1 and 2 (a uniform agent on stream 6), and the planner on streams 3 and 4 (streams 7 and 8).
    - **The mixed fit set:** the first 256 episodes of stream 1 (random) and the first 256 of stream 3 (planner), 512 in all, the random fit set's size.
      - The MLP fit is full batch, so against the random-fit probe only the fit set's composition changes, not its size or the fit's cost.
      - The halves are row slices of the full fit sets, so the random half is exactly the first 256 episodes of A2's fit set.
    - **Probes,** fitted as A2 fits them: 3,000 MLP steps, with the linear fit's generator set first.
      - The mixed probe is fitted for both kinds.
      - The random-fit and planner-fit probes are refitted for the linear kind only, as checks. The random-fit MLP agent's values come from A2's and C-z.1's files.
    - **Agents:** the decoded agents with the mixed probes play stream 5 of A2's five evaluation sets beside the optimal agent. They are scored by A2's estimators (the regret-sum gap and the paired gap) and by C-z.1's decision counts.
  - **Checks** (each raises):
    - A2's backup check; the identity |z| <= 5 for every agent, run and set; the per-step regrets against D_adv;
    - the optimal agent's return equals A2's on every set, to 1e-12 (the same episodes);
    - the random-fit linear agent's return, paired gap, regret-sum gap and episode share equal A2's decoded_linear row on every set, to 1e-12 (the same fit set, fit path and episodes);
    - the random-fit and planner-fit linear probes' decision cells on the random and the planner held-out histories equal C-z.1's, to 1e-12 (the same histories).
  - **Quantities** (`readout`, once, after all 20 runs; it refuses a partial set), per sweep and probe kind:
    - **the mixed decoded agent minus the optimal agent,** by the regret sum (cited) and the paired gap (beside);
      - each with Student-t over the per-seed means over the five sets (the interval to cite), Student-t per set, and the crossed analysis over runs and sets (beside);
      - the one-sided 95% upper confidence bound on its loss (Student-t over the per-seed means over the sets, df 9; the crossed bound beside it), with the random-fit agent's bound from A2's files beside it;
    - **mixed minus random,** paired per run and set against A2's decoded agents, by both estimators, the same ways, with the per-seed means over the sets;
    - **on set 12345:** the share of decisions off argmax Q*, the one-step regret per decision and the share of episodes with one or more, beside C-z.1's random-fit values and paired per seed (Student-t over the seeds). Also the mixed agent's share of decisions off argmax over all five sets;
    - **the probe table:** the mixed, random-fit and planner-fit probes on the random and the planner held-out histories (error_bounds' four decision quantities);
    - the identity check's largest |z|, and the cost.
  - **Expectations stated before any run** (no pass rule):
    - E1: the mixed decoded MLP agents lose less than the random-fit ones in both sweeps: mixed minus random by the regret sum has its cited interval above 0. The basis is C-z.1's split, where the probe's fit set made the larger step in both orders.
    - E2: on set 12345, the mixed MLP agents' share of decisions off argmax (mean over the seeds) is below half the random-fit agents' (1.75% and 1.29%) in both sweeps.
    - E3: the mixed MLP probe's suboptimal-decision rate (mean over the seeds) is at most twice the planner-fit probe's (0.0014 and 0.0009) on the planner held-out histories, and at most twice the random-fit probe's (0.0007 and 0.0004) on the random held-out histories. The planner-fit probe errs at 0.0067 and 0.0075 on the random held-out histories, so neither single fit set covers both.
    - No expectation for the linear probe.
  - **Reading:**
    - The mixed decoded MLP agent's loss (its regret sum, with the one-sided bound) is the decoded-belief agent's loss with a probe fitted on both distributions.
    - A probe bounds what the latent supports from one side only. So the representation's cost is at most the smaller of the two agents' losses.
    - Mixed minus random is the part of the random-fit agent's loss that the fit set accounts for.
      - If its interval lies above 0, the paper reports the decoded-belief agent with both probes, and does not present the random-fit agent's loss as the representation's cost.
      - If it contains 0, the fit set does not detectably limit the agent's value, whatever its decision rate.
  - **Seen before this registration:**
    - every number of A1, A2, C-z (including C-z.1's and A2's per-run files) and C-u.1;
    - the rehearsal's check and timing fields, on `rust_tiger_jepa` seed 0: at 32 episodes into a scratch folder (the identity check only: |z| <= 4.1; 218 s), and at the registered size into a scratch folder (every check of the script's section 3 passed; identity |z| <= 2.1; 1,944 s; peak RSS 1.04 GB). Also the readout's code paths, on synthetic files of random numbers;
    - No C-ab quantity at any size.
  - **Cost:** about 3 to 4 CPU-hours: 20 runs, one job at a time, after C-aa (expected to end between about 18:00 and 20:30 on 2026-12-12).
    - C-z.1 plays the same histories and fits one MLP probe more. It took 11.3 to 12.7 minutes per run as the only CPU job beside the GPU queue's process.
    - The rehearsal's run at the registered size took 32 minutes (histories 22.5, fits 9.7, cells and plays 0.2). It shared the two CPUs with C-aa's job and the GPU queue's process.
  - **Rules:** no pass threshold. The readout runs once, after all the runs, refuses a partial set, and writes its log beside its script. The plays print timings and check results only.
- **C-ac (the declined-decision analysis on the held-out Wumpus runs of C-v; the internal review's item A11, ordered on the ruling of 2026-12-12; registered 2026-12-21, before any run on a held-out seed).** Read once, by its script's `readout`, after the ten runs.
  - **Why:** the paper's mechanism rests on the decisions the planner declines. Where the heuristic on the exact belief turns towards a provably safe unvisited cell (or known gold) two actions away and the planner does not, the learned observation head predicts glitter after "turn, then FORWARD" far too rarely, and the exact one-step model in a depth-2 backup flips the ranking towards the turn. Every number of this comes from the five development seeds on the Python code (analysis seed 12345). C-v's runs offer ten new training seeds and new games.
  - **Script:** `reports/2026-12-10_review_checks/wumpus_declined_heldout.py`, one port of `q_localise_diag.py` and `feature_localise.py` to the migrated code; its header holds the design. It was compared with both originals line by line on 2026-12-21: every ported function and both exact arms are equal apart from the changes its section 2 lists.
  - **Runs** (stage `n2_wumpus_declined_heldout`; code state and blocking launches as for C-v): `best.pt` of `runs/sweeps/rust_wumpus_heldout`, training seeds 5-14, on set 1 (analysis seed 20261019, 512 games). One replay per run gives all three state sets. A first step runs the whole path at full size on the development run `runs/sweeps/rust_wumpus_dev/seed0`; if it fails, no held-out run has been touched.
  - **States,** all from the replay: the decisions at which the heuristic turns towards a target two actions away. **Declined:** the planner does not take that turn. **Accepted:** it does, and then steps FORWARD. **All:** both, and turns not followed by FORWARD.
  - **Quantities,** per run and then over the runs:
    - the glitter ratio on each set: the mean learned over the mean exact P(glitter) after FORWARD at the turned latent, and accepted minus declined;
    - at the declined states, the share where the depth-2 backup prefers the turn, with every part learned (M), with exact observation probabilities (EP) and with the exact one-step model (EPR), and EP - M and EPR - M in points;
    - the MLP probe's "cell ahead unvisited" accuracy at the declined roots (b) and at their turned latents (c), and its P(gold ahead) calibration at (c);
    - descriptive: the reverse flip on the turn-taken states, the total variation, and how unfinished games are spent.
  - **Intervals:** all ten runs play the same games, so the cited 95% interval is crossed over runs x games, on each ratio's linearisation per game (script, section 4). In simulated designs it covers 93%, Student-t over the runs 83%. Student-t is printed beside it.
  - **Expectations, stated before any run** (on that interval; the number of runs on the stated side beside each):
    - E1: the declined states' glitter ratio lies below 0.67 (development: 0.22 to 0.44).
    - E2: the accepted states' ratio lies above the declined states' (development: 0.96 to 1.84).
    - E3: EPR - M at the declined states lies above 0 (development: +34 to +70 points).
    - E4: the "cell ahead unvisited" accuracy at (c) lies below the one at (b) (development: 0.65 to 0.81 against 0.90 to 0.96).
  - **Reading:** the paper cites the held-out values with their intervals in place of the development ranges. If E1 or E3 does not hold, the mechanism is a development-seed result and is worded so. The analysis describes the migrated code's networks whatever C-v.6 finds.
  - **Checks** (each raises): the replay's returns equal C-v's stored rows; a fresh expansion of every recorded latent reproduces the tree's exported root edges; the unrolled filter reproduces the recorded latents; the exact probabilities sum to 1, and exact death after the turn is 0; every ratio of the readout equals the one its run stored.
  - **Seen before this registration:** the development results, every number of C-v, and the check and timing fields of two CPU rehearsals at 8 and 16 games on the development run. No quantity of this item on a held-out run.
  - **Cost:** about 15 to 20 minutes of GPU per run (estimated from the two originals' logs), 3.5 hours with the first step. GPU slots only, after C-v.6.
- **C-ad (the model-free baseline at ten times its interaction, held-out Wumpus; the internal review's item A14, ordered on the ruling of 2026-12-12; registered 2026-12-21, before any of its runs).** Read once, by `reports/2026-12-10_review_checks/r2d2_tenfold_readout.py`, after all ten seeds.
  - **Why:** at C-v's budget (448,000 steps) R2D2-lite returns +63.1 per game by not dying (0.2% of its games, random play 55.7%), and it wins about as rarely as random play (11.0% against 11.8%, C-v's files). A reader will ask whether it only lacks data. The paper's comparison stays at equal interaction; this item says what the baseline reaches with ten times as much.
  - **Runs** (stage `n3_r2d2_tenfold`): `recurrent_dqn_baseline.py r2d2_tenfold_heldout <seed> --set total_episodes=64000`, training seeds 5-14, on C-v's code state. Every other setting is C-v's.
    - That is 64,000 collected games (the first 256 random) and 200 greedy evaluations of 128 games, which also enter the replay: 89,600 games, 4.48 million steps, 191,232 updates (C-v: 8,960 games and 18,432 updates).
    - The replay keeps its capacity of 10,000 games. At C-v's budget it never filled; here it is full from about collection 112 on and then holds the most recent ninth of the data. The training on each game stays as in C-v: a game is replayed about 69 times (C-v: 66 on average) and leaves the replay after about 21,400 updates (C-v's oldest game is 18,432 updates old at the end). A replay of all 89,600 games would hold games up to 191,000 updates old. Whether that would serve the baseline better is not tested, and the text says so.
    - Nothing is tuned at this budget. The settings were chosen at C-v's (C-c, C-f, C-n), and the text says so.
  - **Analysis:** `best.pt` (the best of its evaluations, as in C-v) and the final network on C-v's five sets, 512 games each.
  - **Both networks count (amended 2026-12-21, before any run).** `best.pt` is the best of 200 evaluations of 128 games here, against 20 in C-v. One such evaluation has a standard error of 27 per game (C-v's files), so among equal networks the best of 200 looks 75 better by luck alone (of 20: 51). The pick is then close to a draw among the run's networks and can miss a late gain. The final network involves no pick. At C-v's budget the two return the same (+63.1 and +66.9).
  - **Quantities,** each crossed over ten training seeds x 2,560 games (C-v's cited interval), paired by training seed and game: the tenfold baseline's return, won rate and died rate; tenfold minus C-v's baseline; C-v's recipe (its `best.pt`) minus tenfold; tenfold minus random play, won rate. Each at the tenfold run's `best.pt`, and the three returns also at its final network (minus C-v's baseline: final against final). And the learning curve, with the mean evaluation over collections 805-1000 minus 605-800 (Student-t over the seeds).
  - **Readings, fixed before the run:**
    - **Recipe minus tenfold, return.** Above zero for both networks: the recipe returns more than the model-free baseline does after ten times the interaction. Containing zero or below it for either network: the text says that the baseline reaches the recipe with ten times the interaction, and the recipe's advantage is stated as one of data efficiency only.
    - **The curve's last difference.** Above zero: the baseline was still improving, and the text does not call the result an asymptote.
  - **Expected:** the recipe stays above the tenfold baseline. Whether the baseline gains at all is open: C-v's ten curves rise until about collection 40 and then slowly at most (mean evaluation over collections 80-100 minus 55-75: +8.5, standard error 7.1).
  - **Checks** (each raises): C-v's configuration except `total_episodes`; the heuristic's rows equal C-v's on every set; 200 evaluations per curve. Reported: on how many seeds the first 20 evaluations equal C-v's.
  - **C-v.6** decides which design's recipe return is the paper's primary number. This item compares within C-v's design, on one code and the same games, and stands either way.
  - **Cost:** at most 1.7 hours of GPU per seed (ten times C-v's 612 s, measured under blocking launches; these runs use asynchronous ones), 17 hours in all. GPU slots only, after C-ac.
- **C-ae (the frozen-filter control: the whole agent on a recurrent filter that is never trained, canonical Tiger and Interactive Tiger level 1; ruling of 2026-12-21; registered 2026-12-21, before its code is in `src/` and before any run).** Read by `reports/2026-12-21_representation_controls/controls_readout.py frozen`: the analysis reports once after the GPU runs, the primary quantities once after the CPU plays.
  - **Why:** the probes have an untrained control (C-w's A1 on Tiger, C-s.3 on the fold), the planner's return has none. Wang, He and Jin (arXiv 2610.13197) report that agents on a GRU frozen at its random initial weights reach 88.7% of the trained GRU's return on POPGym. On Tiger the untrained latent already decodes the belief to a mean L1 of 0.017 on the agent's histories (trained: 0.004). So a return at the optimal agent's level does not show by itself that the belief had to be learned.
  - **The arm:** `model.representation=decoder model.frozen_filter=true`. The filter (z_0, input network, GRU) keeps its random initial weights: no gradient, no place in the optimiser or the clip norm, and an acting copy that is the initial network bit for bit. The heads, the planner, the data collection and every setting are C-u's. With a frozen filter the two representations differ only by a predictor that nothing reads, so this one arm is the control of both.
  - **Runs** (stage `n4_frozen_filter`), training seeds 0-9 each: canonical Tiger (`runs/sweeps/rust_tiger_frozen`, analysis as C-u.1: seed 12345, 512 episodes) and the level-1 fold (`runs/sweeps/rust_itiger_l1_frozen`, analysis as C-u.2: seed 20261124, 512 episodes, the benchmark file of C-u.2). The initial filter depends on the training seed and not on the representation, so a frozen run starts from the same filter as the two trained runs of its seed.
  - **Code** (C-ae and C-af): the patch `runs/week/drafts/representation_controls.patch` of this commit, two options that are off by default. It has been compiled and not run, because `src/` stays at `f89acab` until C-v.6, C-ac and C-ad have run. Then it is applied, and its commit is written to `runs/week/controls_commit`, which the stages require. The stage begins with three checks, and nothing else starts if one fails: the tests of the two changed test files; the golden fingerprints; C-u.1's JEPA seed 0 trained and analysed again on the patched code, whose final state (networks, optimiser, buffer, simulators, generators), `best.pt` and report must equal the stored ones bit for bit. The trained arms are therefore not rerun. Any change the checks make necessary is added here before a run of a new arm.
  - **Primary quantities,** at `best.pt`, the learned planner, trained minus frozen, once for the JEPA and once for the decoder arm:
    - Tiger: the gap to the optimal agent by A2's regret sum on A2's five episode sets, paired by training seed and set, crossed over runs x sets.
    - The fold: C-aa's regret sum on its sets A and B together (768 episodes), paired by training seed and episode, crossed over runs x episodes.
    - Student-t over the ten per-seed means is printed beside each. The regret sum is used because the paired return gap on 512 episodes carries an episode-set noise of 0.4 to 0.8 per episode (A2), about the size of the expected effect.
  - **Beside them:** the frozen agent's own distance to the optimal agent (Tiger) and to the growl counter and the reference agent (the fold); the plain returns; the probes, the decoded decisions and the bounds of the reports.
  - **Readings, fixed before the run,** for each domain and trained arm, on the crossed interval of the primary quantity (on the Student-t interval if the crossed variance is estimated at or below zero):
    - Above zero: training the filter raises the return by that much. The paper gives the number where it gives the return.
    - Containing zero: the return on that domain does not show that the filter has to be trained. The paper says so where it gives the return, and rests the claim of a learned belief on the probes and the decoded decisions.
    - Below zero: the frozen agent returns more. The paper reports it and credits the trained filter with no return on that domain.
  - **Expected:** on Tiger a small loss, about 0.4 per episode (A1: acting on the belief decoded from the untrained latent costs 0.0185 per decision on the agent's histories, over 1 - gamma), so both differences lie above zero. On the fold open: the trained planners play like a growl counter there, and about agent j's node the JEPA latent holds no more than the untrained one on the agent's histories.
  - **Checks** (each raises): the online and the acting filter of every frozen `best.pt` equal the initial filter rebuilt from the run's configuration and seed; on the fold every MLP probe's gain over the untrained filter is exactly 0 (the linear probes start from the generator's state and are compared, not reproduced), and the untrained filter's probes on the random histories equal those stored by C-u.2 for the same seed; the analysis settings and the optimal (reference) agent's return equal the trained arms'.
  - **Not tested:** a larger random filter, another random initialisation, Wumpus. The text says so.
  - **Seen before this registration:** every number of the trained arms and A1. No run with a frozen filter exists.
  - **Cost** (C-u's measured times): GPU 0.3 h for the reproduction step, 2.4 h for Tiger, 3.2 h for the fold; slots only, after C-ad. CPU about 4.5 h, after 2027-01-11.
- **C-af (self-prediction without a stop-gradient: Slow SVReg on Interactive Tiger level 1; ruling of 2026-12-21; registered 2026-12-21, before its code is in `src/` and before any run).** Read by `reports/2026-12-21_representation_controls/controls_readout.py slow-svreg`: the analysis reports once after the ten seeds, the return once after the CPU plays.
  - **Why:** on the agent's own histories the JEPA latent decodes agent j's node no better than the untrained filter (KL gain +0.002 [-0.004, +0.008], C-u.2), while the decoder's latent does (-0.102 [-0.110, -0.095]). On random histories JEPA gains -0.031 [-0.036, -0.026], the decoder -0.151 [-0.160, -0.142]. This was measured with one recipe, an EMA target behind a stop-gradient. Newer recipes drop the stop-gradient. Slow SVReg (Ren, Wang, Hoang, Kuang and LeCun, arXiv 2611.35007) is one of them and is built to keep factors that change slowly and are hard to predict. If it keeps j's node, the loss belongs to the EMA recipe and not to self-prediction.
  - **The arm:** `model.representation=jepa model.slow_svreg_weight=<lambda>`. Three terms replace the EMA prediction term; nothing is detached and there is no target network. Everything else (reward term, detached value and observation heads, filter, planner, optimiser, budget) is C-u.2's JEPA arm. With s = 0.5 and b the last 4 of the latent's 32 dimensions:
    - prediction: the mean over steps and dimensions of ((z^_{t+1} - z_{t+1}) / s)^2, where z^_{t+1} = z_t + c * f(z_t, a_t) and c is a learned gate per dimension, 0.1 at the start;
    - variance floor: lambda * E_u [max(0, 1 - std(z . u) / s)^2] over 256 fresh random unit vectors u per update, the standard deviation over all latents of the batch;
    - slowness: (1 / lambda) * E |b_{t+1} - b_t|^2 / (2 tr Var(b)).
  - **Adapted or chosen here,** and said so in the text:
    - The unit s. The paper asks for a standard deviation of 1 of an unbounded latent; a GRU state lies in (-1, 1). s is not tuned.
    - The predictor reads z_t, which summarises the history (the paper: the latents of three frames).
    - The paper states neither the number of directions nor whether its code sums or averages over the dimensions.
    - The agent's optimiser settings stay. The paper also tunes the encoder's learning rate per task.
  - **Choosing lambda, on development seeds only** (training seeds 100 and 101, analysis seed 20261222), by `slow_svreg_choice.py`, which the stage calls after every run:
    1. 0.1, 1, 10 and 100 on seed 100. The paper's chosen values are 1 to 100; the lower ones also cover a loss summed over the 32 dimensions.
    2. If the best is 0.1 or 100, one value beyond it (0.01 or 1000) on seed 100.
    3. The two best on seed 101. The lower mean over both seeds is taken; a tie goes to the smaller value.
    - The score is the MLP probe's KL for agent j's node on random histories over the history-free control's. Random histories are the same for every lambda, so none can win by a policy that makes easy histories. The recipe thus gets the benefit of a choice on the question asked. The EMA arm had none.
    - A run that ends in a non-finite loss stops the stage and then counts as the worst of the screen. Among the ten seeds at the chosen lambda no such run is replaced: the readout gives the interval over the others and says how many failed.
  - **Runs** (stage `n5_slow_svreg`, after C-ae's, on the same code): six or seven for the choice, then training seeds 0-9 at the chosen lambda (`runs/sweeps/rust_itiger_l1_slow_svreg`), analysed as C-u.2.
  - **Quantities:**
    - Primary: the gain on agent j's node, the MLP probe's KL on the agent's own histories, trained minus the run's untrained filter, Student-t over the ten seeds.
    - The same gain on random histories, and there also this arm minus the JEPA and minus the decoder arm, paired by seed (one set of histories for all arms). The tiger's side in the same way.
    - The learned planner by C-aa's regret sum, this arm minus the JEPA arm, paired by seed and episode, crossed over runs x episodes.
    - Diagnostics, the mean over the last five collections: the floor term over lambda (0: met, 1: a collapsed latent) and the slowness ratio (1: white noise).
  - **Readings, fixed before the run,** on the primary interval:
    - Below zero: this recipe keeps information about agent j that the EMA recipe does not. The paper restricts its statement to the EMA recipe, gives this number beside it, and says how much of the decoder's gain it is.
    - Containing zero or above it: the loss is not special to the EMA recipe. The paper names both recipes, says that no other was tested, and gives the interval's lower end as the most this one can have gained.
    - The return decides nothing here. It is reported.
  - **Expected:** open. For the recipe: the slow channels and the copying predictor favour persistent factors, and the time since the last opening, on which j's node depends, is predictable from the latent and the action. Against it: the loss charges the latent for whatever the next observation changes in it, and the floor protects the latent's average spread, not a single direction.
  - **Checks** (each raises): lambda in every run's configuration is the one the rule gives when it is applied again to the screen's reports; the untrained filter's probes on the random histories equal C-u.2's for the same seed; the settings and the reference agent's return equal C-u.2's. The tests of the patch hold the three terms against hand computations and check that the gradient passes through the target.
  - **Not tested:** level 2, another s, the recipe on the images it was made for.
  - **Seen before this registration:** every number of C-u.2's arms. No run of this recipe exists.
  - **Cost** (C-u.2's measured times): GPU 2 h for the choice and 3.2 h for the ten seeds, in slots. CPU 2.5 h, after 2027-01-11.

## Confirmatory results (read once, 2026-10-20 22:20)
Recipe: whole-buffer retrain + double value, training seeds 5-9, analysis seed 20261019, 512 games each (`runs/sweeps/wumpus_retrain_heldout/aggregate_analysis_heldout.json`, log `runs/wumpus/heldout_confirmatory_readout.log`). Intervals are hierarchical-bootstrap 95% (seeds, then games); gaps are per-game paired.

- **C-a.** Return **195.6 [155.3, 234.8]** per game (seeds: mean 195.6, t95 ± 58.1). Wins 28.6% [24.5, 32.6], deaths 2.0% [1.0, 3.1], unfinished 69.3% [65.5, 73.4].
  - Gap to random **+615.8 [570.6, 659.3]**.
  - Gap to the heuristic (risk 0.4; 579.9) **-384.2 [-426.5, -345.0]**.
  - Gap to the exact-belief planner (493.9 [476.3, 511.0]; wins 62.3%, deaths 1.6%, unfinished 36.1%) **-298.2 [-340.4, -259.3]**.
  - The exact planner itself is -86.0 [-97.6, -74.4] below the heuristic.
- **C-b.** MLP probes, mean over seeds (t95):
  - on random histories: cell 0.760 (± 0.057), heading 0.833 (± 0.076), pit hazard error 0.059 (± 0.005);
  - on agent histories: cell 0.882 (± 0.043), heading 0.917 (± 0.021).
- **C-c.** R2D2-lite 60.4 [36.4, 90.0] (wins 11.4%, deaths 0.0%, unfinished 88.6%). Recipe minus R2D2-lite, paired: **+135.2 [78.4, 190.7]**.
- The development numbers replicate: development 200 ± 44 vs held-out 196 ± 58. The R2D2-lite development figure was ~90.

## C-d result (read once, 2026-10-27 ~16:00)
Source: `runs/wumpus/heldout_cd_readout.log`, from `selection_readout.py` on `runs/sweeps/wumpus_retrain_heldout`, `analysis_heldout` against `analysis_heldout_final`. The sweep aggregate is `runs/sweeps/wumpus_retrain_heldout_final/aggregate_analysis_heldout_final.json`.

**Verdict: UNDECIDED.** Final retrain minus best.pt is **+7.5 [-21.6, +40.2]** per game (hierarchical bootstrap).
- Seeds 5 and 6 read the same networks and reproduced their games exactly (pairing check passed).
- Per seed, paired difference per game:

  | Seed | Final retrain − best.pt | Deaths (best.pt → final) | Unfinished (best.pt → final) |
  |---|---|---|---|
  | 5 | 0 | — | — |
  | 6 | 0 | — | — |
  | 7 | −35.7 ± 19.4 | 1.8 → 4.3% | — |
  | 8 | +61.8 ± 21.6 | 2.1 → 0.8% | — |
  | 9 | +11.4 ± 21.8 | 2.9 → 8.8% | 71.3 → 59.2% |

- Arms (hierarchical bootstrap):

  | Arm | Return | Deaths | Unfinished |
  |---|---|---|---|
  | best.pt | 195.6 [155.3, 234.8] | 2.0% | 69.3% |
  | Final retrain | 203.2 [171.7, 234.8] | 3.4% | 66.4% |

- On held-out seeds the effect is far smaller than on development seeds (+60.4), and deaths do not fall. The registered next step is seeds 10-14, to be registered here before launch.

## C-e results (each arm read once; `reports/2026-10-19_eval_protocol/ablation_readout.py`, logs `runs/week/readout_<arm>.log`)

### Arm 1, `abl_max` (read 2026-11-01 13:50): NO DETECTABLE CONTRIBUTION

| Training seed | Recipe | Max backup | Recipe - arm (per game, +- s.e.) |
|---|---|---|---|
| 5 | 246.5 | 120.9 | +125.6 +- 21.1 |
| 6 | 229.8 | 137.6 | +92.1 +- 19.3 |
| 7 | 204.6 | 203.6 | +1.0 +- 18.3 |
| 8 | 132.7 | 123.1 | +9.6 +- 16.7 |
| 9 | 164.6 | 225.3 | -60.7 +- 16.7 |

- Hierarchical bootstrap: recipe - arm +33.5 [-25.5, +94.4] per game; recipe 195.6 [155.3, 234.8] (reproduces C-a), arm 162.1 [122.6, 205.1]. Deaths 2.0% vs 2.1%; unfinished 69.3% vs 72.6%.
- Probes: the arm's latent matches the recipe's (linear, agent histories: cell 0.861 vs 0.861, heading 0.897 vs 0.877; random histories: cell 0.682 vs 0.699).
- Reading: the double value helps on two seeds by ~+100, is neutral on two and hurts on one; over five held-out seeds its contribution is not detectable. The paper reports it as such.

### Arm 2, `abl_noretrain` (read 2026-11-02 16:25): CONTRIBUTES

| Training seed | Recipe | No whole-buffer retrain | Recipe - arm (per game, +- s.e.) |
|---|---|---|---|
| 5 | 246.5 | 117.9 | +128.6 +- 22.6 |
| 6 | 229.8 | 211.2 | +18.6 +- 18.7 |
| 7 | 204.6 | 172.2 | +32.4 +- 13.6 |
| 8 | 132.7 | 136.4 | -3.7 +- 24.2 |
| 9 | 164.6 | 140.3 | +24.3 +- 17.9 |

- Hierarchical bootstrap: recipe - arm +40.0 [+2.6, +87.7] per game; arm 155.6 [123.9, 189.8]. Deaths 2.0% vs 2.8%; unfinished 69.3% vs 72.7%.
- Probes (random histories, MLP / linear): cell 0.759 / 0.699 vs 0.574 / 0.542, heading 0.833 / 0.781 vs 0.574 / 0.538; on the agent's own histories the gap is small (linear cell 0.861 vs 0.851, heading 0.877 vs 0.835).
- Reading: whole-buffer retraining contributes on held-out seeds, in return (positive on 4 of 5 seeds) and, most clearly, in the latent: about +18 points of cell and +25 points of heading accuracy on histories the agent did not choose.

### Arm 3, `abl_jepa` (read 2026-11-03 13:40): NO DETECTABLE CONTRIBUTION

| Training seed | Recipe | JEPA representation | Recipe - arm (per game, +- s.e.) |
|---|---|---|---|
| 5 | 246.5 | 68.1 | +178.5 +- 22.0 |
| 6 | 229.8 | 198.1 | +31.7 +- 19.4 |
| 7 | 204.6 | 148.5 | +56.1 +- 15.4 |
| 8 | 132.7 | 105.2 | +27.5 +- 19.5 |
| 9 | 164.6 | 192.5 | -27.9 +- 18.9 |

- Hierarchical bootstrap: recipe - arm +53.2 [-1.0, +120.0] per game; arm 142.5 [95.1, 187.2]. Deaths 2.0% vs 1.9%; unfinished 69.3% vs 76.2%.
- Probes (random histories, MLP / linear): cell 0.759 / 0.699 vs 0.595 / 0.564, heading 0.833 / 0.781 vs 0.641 / 0.616; on the agent's own histories the JEPA latent decodes slightly better (MLP cell 0.906 vs 0.882, heading 0.936 vs 0.917).
- Reading: the decoder is better on 4 of 5 seeds, but the interval just includes 0, so by the registered rule the choice of the decoder over JEPA has no detectable contribution to return. The JEPA latent is more specialised to the agent's own histories and generalises worse to histories it did not choose (~16 / ~19 points lower cell / heading accuracy). Three intervals were read (arms 1-3), no correction.

## C-f result (read 2026-11-03 22:55): DEFAULTS KEPT

Best-network return on the development games (training seeds 0 / 1 / 2, mean): defaults 65 / 70 / 126 (87.2); F1 batch 64 70 / 93 / 78 (80.3); F2 width 512 58 / 46 / 72 (58.6); F3 n 10 + batch 64 62 / 73 / 74 (69.8). The best arm is below the defaults, so none is chosen and C-f stops without a held-out run. The held-out model-free number stays C-c's 60.4 [36.4, 90.0]. Across the two screens, seven settings were tried and the R2D2 defaults remain the best on development.

## C-g result (read 2026-11-04 08:50; `reports/2026-10-19_eval_protocol/search_budget_readout.py`, log `runs/week/readout_search_budget.log`): SEARCH IS NOT THE LEVER (as predicted)

| Training seed | N = 10 | N = 50 (C-a) | N = 100 | deaths N50 -> N100 | unfinished N50 -> N100 |
|---|---|---|---|---|---|
| 5 | 227.5 | 246.5 | 235.0 | 0.2 -> 0.6% | 66.6 -> 67.6% |
| 6 | 206.5 | 229.8 | 203.3 | 3.1 -> 5.7% | 64.3 -> 62.3% |
| 7 | 200.0 | 204.6 | 198.8 | 1.8 -> 4.5% | 68.8 -> 63.9% |
| 8 | 122.0 | 132.7 | 138.0 | 2.1 -> 2.9% | 75.8 -> 74.2% |
| 9 | 110.1 | 164.6 | 162.6 | 2.9 -> 3.7% | 71.3 -> 70.5% |

- Hierarchical bootstrap: N100 - N50 -8.1 [-23.2, +6.2] per game (upper end below the +84 bar); N10 - N50 -22.4 [-43.2, -3.4]; N10 173.2, N100 187.5.
- Descriptive, not registered: at 100 simulations the deaths rise on 5 of 5 seeds (mean 2.0% -> 3.5%) while wins rise and unfinished games fall slightly. Deeper search over the learned model finds more of the steps whose risk the model under-rates, which matches the optimizer's-curse reading of the remedies.
- Reading: the planner's budget is not what limits it. Doubling the search does not recover any of the +168 that the exact one-step model gives at 50 simulations.

## C-h result (development screen, read 2026-11-11 13:30; logs `runs/wumpus/s0_screen/`, phantom `phantom_readout.log`): NO ARM PASSES, DEFAULTS KEPT

Arm minus control per game, paired on the 512 analysis games of training seeds 0 / 1 / 2 (± one standard error); control plays 270.0 / 214.7 / 194.3 with deaths 1.0 / 1.8 / 7.2%.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | Deaths (seeds 0 / 1 / 2) | PHANTOM (0 / 1 / 2) | Verdict |
|---|---|---|---|---|---|---|---|
| CB | −115.5 ± 18.8 | +19.5 ± 14.1 | +42.1 ± 17.5 | −17.9 | 17.6 / 2.3 / 0.0% | 18.7 / 19.8 / 18.7% | FAIL (play, deaths, phantom) |
| CBP | +5.7 ± 14.0 | +41.9 ± 15.2 | +9.8 ± 18.1 | +19.2 | 1.8 / 2.5 / 0.6% | 18.9 / 20.6 / 20.1% | FAIL (mean below +20, phantom) |
| SLOT | +6.3 ± 12.9 | +15.8 ± 16.1 | +22.8 ± 18.4 | +15.0 | 1.8 / 3.5 / 2.3% | — | FAIL (mean below +20) |
| VCLIP | −0.6 ± 13.5 | −133.3 ± 17.1 | +47.7 ± 16.6 | −28.7 | 1.8 / 1.6 / 1.6% | — | FAIL (play) |

- The control's PHANTOM share is 18.4 / 20.3 / 19.9%. The bounded codec (range ±1110 instead of ±100100) leaves it unchanged: the imagined children valued above 999 lie inside the reachable range, so the share measures over-estimation of reachable values, not leakage onto unreachable bins.
- SLOT does not decorrelate the value pair: corr(V_A, V_B) is 0.9996 / 0.9999 / 0.9994 (control 0.9999 / 0.9999 / 0.9998).
- Reported, no verdict: the joint glitter ratio at the declined turned latents (control 0.45 / 0.39 / 0.33) is 0.38 / 0.33 / 0.38 (CB), 0.37 / 0.33 / 0.40 (CBP), 0.43 / 0.31 / 0.33 (SLOT) and 0.43 / 0.25 / 0.38 (VCLIP). The MLP "cell ahead unvisited" accuracy there (control 0.693 / 0.672 / 0.539) rises on 11 of the 12 arm-seeds (0.52–0.84).
- Consequence: no Stage-0 fix enters R2. CBP and SLOT are positive on 3 of 3 seeds but below the registered mean; this is recorded and not re-tested.

## C-i result (development smoke, read 2026-11-11 14:50; logs `runs/wumpus/sc_smoke/seed<s>.log`): PASS BY THE REGISTERED RULE, WITH A CAVEAT

| Seed | Rows (declined) | span x JSD AUC | JSD AUC | span AUC | Within non-wall rows: span x JSD / JSD / span | Within unvisited-target rows: span x JSD / JSD / span |
|---|---|---|---|---|---|---|
| 0 | 11752 (599) | **0.865** | 0.876 | 0.806 | 0.637 / 0.703 / 0.448 | 0.554 / 0.680 / 0.282 |
| 1 | 17566 (993) | **0.664** | 0.610 | 0.593 | 0.538 / 0.583 / 0.436 | 0.471 / 0.589 / 0.330 |
| 2 | 13492 (714) | **0.816** | 0.786 | 0.801 | 0.538 / 0.558 / 0.471 | 0.385 / 0.491 / 0.289 |

- Registered verdict: AUC >= 0.65 on 3 of 3 seeds, so C-i PASSES.
- Caveat (the within-row lines were added after seed 0's first read and are reported, not registered): most of the separation is "the turn faces a wall or not". A wall-facing turn makes FORWARD's outcome certain, so its span and JSD are 0. Among the non-wall rows the score is near chance (0.54-0.64). Among rows whose target cell is unvisited it is at or below chance (0.39-0.55): the value span there points the wrong way (0.28-0.33), and JSD alone stays weakly informative (0.49-0.68).
- Consequence: augmentation C is no longer gated out. Its build is deferred until C-j is read, and the caveat goes with any claim made about it.

## C-j result (development screen, read 2026-11-12 01:00; logs `runs/wumpus/b_screen/`): NO ARM PASSES, STAGE B CLOSED

Arm minus control per game, paired on the 512 analysis games of training seeds 0 / 1 / 2 (± one standard error). The control plays 270.0 / 214.7 / 194.3, with deaths 1.0 / 1.8 / 7.2%, a joint glitter ratio at the declined turned latents of 0.45 / 0.39 / 0.33, and an MLP "cell ahead unvisited" accuracy there of 0.693 / 0.672 / 0.539.

| Arm | Play: seed 0 / 1 / 2 | Deaths | Glitter ratio | Unvisited acc. | Verdict |
|---|---|---|---|---|---|
| TR | −487.6 ± 30.7 / −408.1 ± 28.1 / −425.0 ± 32.3 | 55.1 / 53.9 / 56.1% | 0.20 / 0.23 / 0.25 | 0.279 / 0.174 / 0.216 | FAIL (both) |
| CH | −22.8 ± 15.8 / +41.0 ± 14.4 / −28.9 ± 20.3 | 3.5 / 1.8 / 18.4% | 0.30 / 0.42 / 0.46 | 0.714 / 0.714 / 0.692 | FAIL (both) |
| TRCE | −548.1 ± 33.3 / −392.8 ± 28.5 / −454.2 ± 31.0 | 61.7 / 53.3 / 59.6% | 0.21 / 0.27 / 0.29 | 0.322 / 0.398 / 0.269 | FAIL (both) |

- CH meets the unvisited bar only on seed 2, never meets the glitter bar, and raises deaths by 11 points on seed 2.
- The Transformer arms do not fail through the search path. Token-state latents equal the filter's unroll to 1e-6 on stored games, and the acting and online copies agree. They fail because, with the recipe's optimiser, the history filter learns a weaker latent in 6400 updates:
  - MLP cell / heading 0.69 / 0.65–0.69, against the control's 0.88 / 0.93, 0.87 / 0.91 and 0.82 / 0.86;
  - the head flags certain death 0.16–0.34 of the time (control 0.39–0.68), so the planner steps into risks it does not see (deaths above 50%).
  - Training also takes about 1.4 times as long (about 1800 s vs 1356 s for CH on seed 0).
- Consequence: no Stage-B arm enters R2. This is an architecture A/B negative under the recipe's optimisation settings. The Transformer received no tuning of its own (learning rate, warm-up, depth), and that limits the claim.

## C-k result (development smoke, read 2026-11-13 23:00; logs `runs/wumpus/failure_head/<set>_seed<s>.log`): FAIL, AUGMENTATION A CLOSED

Failure head / exact danger at the set's fatal chosen FORWARDs on the 512 analysis games. The stored column is the observation and reward heads' max(P_O, P_R), as in `risk_localise.py`. Calibration is mean(head) / mean(danger) over risky live states.

| Set | Seed | Fatal FORWARDs | Exact danger (median) | Head / danger: median (mean) | Stored: median | Calibration |
|---|---|---|---|---|---|---|
| union | 0 | 84 | 0.556 | **0.000** (0.022) | 0.026 | 0.861 |
| union | 1 | 27 | 1.000 | **0.000** (0.000) | 0.033 | 0.709 |
| union | 2 | 80 | 1.000 | **0.000** (0.013) | 0.014 | 0.638 |
| control | 0 / 1 / 2 | 23 / 16 / 28 | 0.522 / 1.000 / 0.950 | 0.000 / 0.000 / 0.000 | 0.122 / 0.012 / 0.020 | 0.980 / 1.184 / 0.942 |
| random restore | 0 / 1 / 2 | 0 / 22 / 22 | — / 0.458 / 1.000 | — / 0.002 / 0.009 | — / 0.034 / 0.023 | 0.802 / 0.924 / 0.470 |

- Verdict: the median is below 0.25 on 3 of 3 union seeds, so CALIBRATION fails. The inflation guard holds: at most 1.5 on every seed.
- Reading: averaged over risky states the dedicated head is about calibrated (0.64-1.18), but at the steps the planner dies on it rates the risk at about 0. On several seeds the exact danger there is 1: the cell ahead is provably deadly, and the latent does not carry that. The dedicated head is no better than the stored heads. The AUC for fatal vs survived among chosen risky FORWARDs is 0.07-0.78 (stored 0.09-0.81).
- Consequence: a constraint on any head read from this latent cannot remove these deaths, so the chance-constrained search is not built and CC-play is not run.

## C-l result (diagnostic, read 2026-11-14 00:30; logs `runs/wumpus/deadly_probe/<set>_seed<s>.log`): MIXED

Probe recall (prediction at least 0.5) at live analysis-game states with a provably deadly cell ahead. "Missed" means the observation head's max(P_O, P_R) was below 0.5; "stepped" means the agent moved FORWARD into the cell and died. The floor is a probe on a re-initialised filter.

| Set | Seed | Deadly states (flagged / missed / stepped) | Recall: missed | Recall: flagged | Recall: stepped | Floor: missed |
|---|---|---|---|---|---|---|
| control | 0 | 353 / 113 / 9 | **0.717** | 0.963 | 0.778 | 0.106 |
| control | 1 | 492 / 486 / 13 | **0.344** | 0.904 | 0.308 | 0.101 |
| control | 2 | 129 / 259 / 14 | **0.517** | 0.791 | 0.500 | 0.344 |
| union | 0 / 1 / 2 | 940 / 345 / 38, 226 / 220 / 20, 710 / 298 / 50 | 0.470 / 0.709 / 0.574 | 0.864 / 0.947 / 0.979 | 0.289 / 0.000 / 0.380 | 0.122 / 0.050 / 0.087 |

- Verdict: MIXED. On the control set seed 0 reads IN-LATENT, seed 1 NOT-IN-LATENT and seed 2 MIXED, so no reading holds on 2 of 3 seeds.
- On held-out buffer states the probe's recall at provably deadly cells is 0.72-0.88 (floor 0.24-0.30). The latent carries "deadly ahead" on most of its own states, partly at the states the head misses, and least at the states the agent steps into: recall there is 0.00-0.78, and at most 0.38 on 4 of 6 set-seeds.
- At every provably deadly state the head missed, on all six set-seeds, the hunter's current percept already warned: a breeze for a pit ahead, a stench for a wumpus. The certainty comes from combining that warning with which neighbours are known safe (visited). The deaths therefore sit on the visited-tracking deficit found by the earlier localisation (Step D), not on missing percept information.
- Consequence (no rule-bound action, as the reading is MIXED): both levers remain. One is the head's training signal: P(GAME_OVER | z, FORWARD) is supervised only where FORWARD was taken, which is rare at provably deadly cells. The other is the representation's tracking of visited cells.

## C-m result (development screen, read 2026-11-14 20:15; logs `runs/wumpus/ego_screen/`, readout `readout_cm.log`): NO ARM PASSES, EGO MAP CLOSED

Arm minus control per game, paired on the 512 analysis games of training seeds 0 / 1 / 2 (± one standard error). MISS RATE is the share of live states with a provably deadly cell ahead (exact danger at least 0.999) where max(P_O, P_R) < 0.5. The control plays 270.0 / 214.7 / 194.3, with deaths 1.0 / 1.8 / 7.2% and MISS RATE 0.248 / 0.398 / 0.185.

| Arm | Play: seed 0 / 1 / 2 | Mean, Student-t 95% (nested; crossed) | Deaths | MISS RATE | Steps into deadly cells (control 3 / 4 / 1) | Verdict |
|---|---|---|---|---|---|---|
| EGO1 | −45.0 ± 19.1 / −4.2 ± 14.8 / +14.2 ± 19.8 | −11.7 [−87.0, +63.6] ([−47.7, +22.2]; [−51.0, +26.5]) | 2.7 / 3.3 / 3.5% | 0.168 / 0.057 / 0.180 | 10 / 16 / 18 | FAIL (MECHANISM 1 of 3, PLAY 1 of 3) |
| EGO01 | −102.7 ± 19.4 / +37.4 ± 16.6 / +34.8 ± 19.3 | −10.2 [−209.2, +188.9] ([−99.0, +50.7]; [−94.2, +54.0]) | 2.5 / 2.7 / 2.3% | 0.283 / 0.230 / 0.321 | 8 / 7 / 10 | FAIL (MECHANISM 1 of 3; PLAY 2 of 3) |

- Neither arm passes MECHANISM, so neither passes; EGO01 passes PLAY alone. Deaths stay within control + 2 points on every seed.
- The ego-map readout helps the head recognise provably deadly cells strongly on one seed (EGO1 seed 1: MISS RATE 0.398 to 0.057) and not on the others.
- Both arms face many more provably deadly states than the control (EGO1 980 / 1052 / 1078 against 572 / 432 / 730) and step into them more often (EGO1 10 / 16 / 18 against 3 / 4 / 1). The latent that tracks its own position makes the agent go forward more, and the head's remaining misses then cost more.
- Consequence: the ego map does not enter R2 and is closed.

## C-n result (development screen, read 2026-11-15 06:10; `runs/baselines/readout_c_n.log`): DEFAULTS KEPT

Best-network return on the 512 development games (analysis seed 12345). Paired difference from the defaults (`r2d2_lr1e-4_n5`: 65.4 / 69.8 / 126.4 on seeds 0 / 1 / 2).

| Arm | Return (seeds 0 / 1 / 2, mean) | Arm − defaults per seed | Mean (se); Student-t 95% | Nested; crossed |
|---|---|---|---|---|
| N1 `exploration=anneal` | 64.1 / 72.8 / 92.5 (76.5) | −1.3 / +3.0 / −33.9 | −10.7 (11.6); [−60.8, +39.3] | [−34.6, +10.6]; [−37.9, +14.2] |
| N2 `value_scale=linear` | 72.6 / 53.7 / 46.1 (57.5) | +7.2 / −16.1 / −80.3 | −29.7 (26.2); [−142.4, +82.9] | [−78.5, +7.0]; [−83.4, +6.7] |
| N3 both | 65.0 / 71.6 / 60.6 (65.7) | −0.4 / +1.7 / −65.8 | −21.5 (22.2); [−116.8, +73.8] | [−62.6, +1.6]; [−63.0, +1.6] |

- Every arm has 0% deaths and 10-14% wins. The candidate is N1 (highest mean). Its paired difference, −10.7, is not above one standard error (11.6), so it is NOT CHOSEN. The defaults stay and no held-out run follows.
- Across the three screens (C-c, C-f, C-n), ten settings have been tried; the R2D2 defaults remain the best on development.
- Operational note: r2d2_n3 seed 1 died twice at collections 15-20 with a WSL GPU driver fault ("CUDA error: unknown error"). The registered run is the identical-condition rerun with CUDA_LAUNCH_BLOCKING=1, which uses the same kernels and numerics (`runs/baselines/screen_chain.log`).

## C-o result (read once 2026-11-29 10:25; `reports/2026-10-19_eval_protocol/w11_readout.log` and `.json`; stage g0_w11 at 9aabd06, guard passed 116 of 116): THE HELD-OUT NUMBERS REPLICATE ON SEEDS 10-14; THE C-o.3 PREDICTION HOLDS
- **Guard:** the recipe trained on seed 5 at the launch commit reproduced the stored run's collection-5 line and all 116 Train/Eval scalars of collections 1-5.
- Student-t 95% on the per-seed (paired) means; the readout prints the hierarchical and the crossed bootstrap beside each.

| quantity | seeds 10-14 (replication) | seeds 5-9 (read 2026-10-20) | seeds 5-14 (to cite) |
|---|---|---|---|
| C-o.1 return per game | +210.3 [+172.3, +248.3] | +195.6 [+137.5, +253.8] | **+203.0 [+175.7, +230.2]** |
| C-o.1 games won / died / unfinished | 29.7 / 1.7 / 68.6% | 28.6 / 2.0 / 69.3% | 29.2 / 1.9 / 68.9% |
| C-o.1 minus the heuristic (risk 0.4) | -369.6 [-407.6, -331.6] | -384.2 [-442.3, -326.1] | -376.9 [-404.1, -349.7] |
| C-o.1 minus the exact-belief planner | -283.6 [-321.6, -245.6] | -298.2 [-356.4, -240.1] | -290.9 [-318.2, -263.7] |
| C-o.2 minus the model-free baseline | +150.8 [+113.2, +188.4] | +135.2 [+48.2, +222.3] | **+143.0 [+106.1, +179.9]** |
| C-o.3 EPR minus the learned planner | +192.5 [+136.8, +248.2] | +167.6 [+131.1, +204.1] | **+180.0 [+152.8, +207.3]** |
| C-o.3 EPR deaths | 0.00% | 0.00% | 0.00% |

- **C-o.3's prediction, stated before the run:** positive on at least 4 of the 5 new seeds: HOLDS (5 of 5); the ten-seed interval excludes zero: HOLDS.
- **C-o.4, the probes** (MLP probe, ten seeds): cell accuracy 76.1% [72.2, 80.1] on random and 88.2% [85.9, 90.5] on the agent's histories; heading 82.6% [77.5, 87.7] and 91.8% [90.2, 93.5]; pit hazard error 0.058 [0.055, 0.061] and 0.037 [0.033, 0.042], against the median constant's 0.072. Seed 14 is the lowest on every random-history probe (cell 65.1%, heading 66.5%), as seed 8 was among seeds 5-9 (68.0%, 72.5%); it is also the lowest on the agent's histories (82.1%, 86.7%), where seed 8 is not. The probe's last-iterate fit (registration note) may or may not be behind either; nothing is excluded.
- Every number of seeds 5-9 equals the ledger's (`--check`, 45 of 45). The ledger ids for the ten-seed and the 10-14 versions are the audit session's to add, from `w11_readout.json`.

## C-p result, G0 (development, analysis seed 12345, read once 2026-11-16 08:05; `runs/wumpus/g0/readout.log`, `summary.json`): HEAD NOT REPAIRED, MODEL STILL BINDS
Networks: best.pt of the three stored oracle + double runs (exact-belief targets in training, no whole-buffer retrain). Per seed 0 / 1 / 2, 512 games:
- Joint glitter ratio at the declined turned latents: 0.48 / 0.43 / 0.36 (the recipe's: 0.22-0.44; the registered bar for HEAD REPAIRED was 0.8 on 2 of 3). Probe gold calibration 0.82 / 0.66 / 0.71; "cell ahead unvisited" accuracy 0.89 / 0.84 / 0.86.
- Flip shares (the turn-then-step macro beats the chosen action): learned model 0.10 / 0.11 / 0.08; exact P 0.51 / 0.37 / 0.57; exact P and R 0.66 / 0.60 / 0.81.
- Play, learned planner: 215.7 / 231.4 / 223.1 per game, deaths 2.3 / 1.6 / 1.0%, unfinished 68.2 / 67.8 / 69.5%.
- Play, exact one-step model (EPR): 413.8 / 459.8 / 399.5, deaths 0.0%, unfinished 51.0 / 45.9 / 51.6%. EPR minus learned, paired per game: +198.0 / +228.4 / +176.4 (game-level s.e. 18-20).
- Readings: HEAD REPAIRED NO; MODEL STILL BINDS YES (all three seeds above +50). Registered consequence: only G1 arm B is built (a state-factored observation model in the backup); arm A (belief supervision with the full recipe) is not run.
- What it says: a latent supervised with the exact belief (cell, heading, per-cell pit, wumpus and gold posteriors, danger ahead) leaves the glitter under-prediction at declined turn-then-step states in the same range as the unsupervised recipe, and the exact one-step model is still worth about +200 per game on it. Belief-sufficiency of the latent, as trained here, does not close the policy-induced coverage hole in (latent, action) space. This is a negative result for belief supervision as a remedy and is to be reported as such; the 3 seeds are development seeds and all numbers are exploratory.

## C-q results (descriptive, development artifacts)
- **C-q.1 (Tiger equivalence, computed 2026-11-15).** The learned planner is equivalent to the optimal agent within 0.063 per episode at alpha = 0.05 (0.33% of V*(b0)); TOST p = 3.3e-5 at a margin of 1% of V*(b0). Decoder: margin 0.061, p = 1.1e-4. Decoder minus JEPA: margin 0.104, p = 2.3e-3. Ledger ids `tiger.*.gap_equivalence_margin`, `tiger.*.gap_tost_p_1pct`.
- **C-q.2 (Tiger write-in intervention, read 2026-11-15 19:10; log `runs/interpretability/tiger_intervention/polyak.log`, ten seeds, 2048 rows each, flip set 281 rows: 138 where the written belief asks for LISTEN, 143 for a door).** Mean over seeds with Student-t 95% [min, max]:
  - replace (the belief manifold alone): the planner takes the optimal action of the written belief on 100.0% of all rows on every seed; flip rate 100.0%.
  - write-in (belief component moved, residual kept): flip rate 87.4 +- 2.9% [82.9, 94.7]; to a door 75.9 +- 5.7% [66.4, 90.2]; to LISTEN 99.4%; agreement with the written belief's optimal action 97.9 +- 0.4%.
  - random direction of the same length: to a door 0.07 +- 0.16% [0.0, 0.7]; to LISTEN 94.3% (a perturbed latent falls back to LISTEN); pooled 46.3%.
  - no change: flip rate 0.5%.
  - Reading: the planner's action is determined by the belief the latent encodes (replace 100%); a random move of the same size never opens a door. The residual of the latent beyond the belief matters: keeping it leaves about a quarter of the door flips undone. Ledger ids `tiger.intervention.*`.
- **C-q.3 (search budget of the learned Tiger planner, read once 2026-11-20 00:30; log `reports/2026-11-16_code_audit/learned_planner_budget.log`, run at edb2483; ten JEPA seeds of `runs/sweeps/polyak`, 256 paired episodes each; the optimal agent scores 22.375 on these episodes).** Mean paired gap (learned minus optimal) per episode over the ten seeds, Student-t 95% on the per-seed gaps:

  | N | 1 | 2 | 4 | 8 | 16 | 32 | 50 | 64 | 128 |
  |---|---|---|---|---|---|---|---|---|---|
  | mean | -0.127 | -0.147 | -0.275 | -0.182 | -0.168 | -0.119 | -0.088 | -0.067 | -0.076 |
  | lower | -0.327 | -0.306 | -0.720 | -0.425 | -0.377 | -0.249 | -0.237 | -0.183 | -0.198 |
  | upper | +0.073 | +0.012 | +0.169 | +0.061 | +0.042 | +0.010 | +0.062 | +0.049 | +0.046 |

  - Per-seed values are in the log. Seeds 1 and 6 carry most of the gap: -0.33 and -0.32 at N = 128. Seed 9 is +0.198 at N = 1 and at N >= 50.
  - Reading, by the registered rule: the interval contains 0 at every N >= 16, in fact at every N. The learned value is accurate enough that the search budget does not change Tiger play, and the Wumpus search-budget result (C-g) is attributed to the Wumpus model.
  - Comparison, on the exact model with the same paired episodes (`reports/2026-11-16_code_audit/planner_budget.log`, minus optimal per episode, +- s.e.):
    - zero leaves: -5.44 at N = 2 and -5.93 at N = 4, back to -0.65 at N = 64, then -4.26 +- 2.81 at N = 128;
    - V3 leaves: optimal at N <= 2, -4.13 at N = 4, -0.01 at N = 64, -0.23 at N = 128;
    - V8 leaves: optimal at every N except N = 8 (-0.75 +- 1.10).
    - So with biased leaves the return oscillates with the budget (the horizon effect) instead of improving monotonically. The learned leaves behave like accurate leaves, not like zero leaves.
- **C-q.4 (the local form of the span bounds on the canonical Tiger, read once 2026-11-23 20:22; POST HOC; log `reports/2026-11-15_interpretability/tiger_local_bounds.log`, analysed at 440adad; ten JEPA seeds of `runs/sweeps/polyak`, CPU, 512 episodes, probes fitted and scored on the agent's own histories).** Mean over the ten seeds, Student-t 95%; L_V = L_Q = 55.00, the active vector's half-span is 18.72 on average:

  | quantity | MLP probe | linear probe |
  |---|---|---|
  | mean L1 decoding error | 0.0078 [0.0022, 0.0135] | 0.0160 [0.0147, 0.0172] |
  | value error, measured | 0.0559 [0.0372, 0.0745] | 0.1422 [0.1293, 0.1551] |
  | value error, local bound | 0.0572 [0.0382, 0.0761] | 0.1504 [0.1370, 0.1638] |
  | value error, global bound | 0.4305 [0.1210, 0.7401] | 0.8782 [0.8097, 0.9466] |
  | value error, local / global | 0.173 [0.139, 0.207] | 0.172 [0.161, 0.182] |
  | value error, local bound / measured | 1.02 [1.02, 1.03] | 1.06 [1.05, 1.07] |
  | one-step regret, measured | 0.0012 [0.0008, 0.0015] | 0.0085 [0.0070, 0.0099] |
  | one-step regret, local bound | 0.1113 [0.0741, 0.1484] | 0.2805 [0.2550, 0.3059] |
  | one-step regret, global bound | 0.8611 [0.2420, 1.4802] | 1.7564 [1.6195, 1.8933] |
  | one-step regret, local / global | 0.168 [0.135, 0.201] | 0.160 [0.150, 0.170] |
  | one-step regret, local bound / measured | 96 [83, 110] | 34 [29, 40] |
  | policy form, local (estimate) | 2.23 [1.48, 2.97] | 5.61 [5.10, 6.12] |
  | policy form, global (estimate) | 17.22 [4.84, 29.60] | 35.13 [32.39, 37.87] |

  - The size of the gain: the local form is about a sixth of the global one, for both probes and both quantities (per seed between 0.08 and 0.22). The policy form falls from 17.2 to 2.2 with the MLP probe and from 35.1 to 5.6 with the linear probe, against V*(b0) = 19.37: the global form with the linear probe is above the value itself.
  - The local value bound is within 2% (MLP) and 6% (linear) of the measured error. **This is a property of a two-state problem and is not evidence that the form is tight in general:** with two states |alpha.(b - b')| equals span(alpha)/2 x ||b - b'||_1 exactly whenever one vector is active at both beliefs, so the bound is slack only where the active vector changes. Nothing of the kind holds on the 14- and 26-state folds.
  - The one-step regret bound stays loose: 96 times (MLP) and 34 times (linear) the measured regret. The regret is zero wherever the decoded belief does not change the action (the decoded belief asks for a suboptimal action on 0.11 to 0.34% of the steps with the MLP probe and on 0.8 to 1.8% with the linear one), and a norm bound cannot see that.
  - The largest measured value error and regret are under the largest local bounds on 10 of 10 seeds for both probes (largest value error 1.6 to 3.8, largest local bound 3.4 to 12.3, largest global bound 11.6 to 33.3).
  - **Replication of the stored global form (the registered side comparison).** The linear probe replicates: mean L1 0.0160 against a stored 0.0161, global value bound 0.878 against 0.887. The MLP probe replicates on eight seeds (mean L1 within 0.001) and not on seeds 1 and 5: 0.0176 and 0.0267 against stored 0.0049 and 0.0051. Over the ten seeds the MLP probe's mean L1 is therefore 0.0078 [0.0022, 0.0135] here against a stored 0.0044 [0.0040, 0.0048], and its global value bound 0.43 [0.12, 0.74] against a stored 0.24 [0.22, 0.26]. On both seeds the largest L1 error is below the stored one, so the excess is spread over many histories. Whether the cause is the fit (a last iterate of full-batch Adam at a constant rate) is C-q.5's question; until it is read, the MLP rows of this table carry that caveat and the linear rows do not.
  - Cost: 41.9 min per seed on one CPU thread, beside other jobs.
- **C-q.5 (the stability of the MLP probe's fit, read once 2026-11-24 05:25; POST HOC; log `reports/2026-11-15_interpretability/mlp_probe_fit_stability.log`, played at 28c1df1 to 030d617; the ten JEPA runs of `runs/sweeps/polyak`, the agent's own histories of C-q.4, fit seeds 0-4 under two schedules, 100 fits; no pass rule).** THE CONSTANT-RATE LAST ITERATE IS UNSTABLE; THE READING STATED IN ADVANCE HOLDS, AND THE DECAYED RATE HAS A COST THAT WAS NOT ANTICIPATED.
  - Faithfulness: on every run `fit_mlp_probe` itself reproduced C-q.4's mean L1, and the traced loop ended at its parameters.
  - **Constant rate (the code as it is).** The median of the 50 fits is 0.0045. Two of the 50 are above twice the median: 0.0176 (run 1) and 0.0267 (run 5), both at fit seed 0, the analysis's own. These are the two values that C-q.4 did not replicate. The next largest are 0.0077, 0.0072 and 0.0068.
  - **They are late rises.** At fit seed 0 the last iterate is 3.55 (run 1) and 5.19 (run 5) times the median of its own last 1,000 steps and equals that tail's maximum; on the other eight runs it is 0.89 to 1.13 times the median. Every run's tail holds such rises: its maximum is 1.6 to 5.3 times its median. The training loss varies by 0.0001 to 0.0007 within a tail (of 0.445).
  - **Cosine rate.** Median 0.0054, none of the 50 above twice the median, largest 0.0069. The standard deviation over the five fit seeds, averaged over the runs, falls from 0.0022 to 0.0004.
  - Over the ten runs, mean [Student-t 95%]:

  | mean L1 of the last iterate | constant | cosine | cosine minus constant (paired per run) |
  |---|---|---|---|
  | fit seed 0 (the analysis's) | 0.0078 [0.0022, 0.0135] | 0.0053 [0.0048, 0.0059] | -0.0025 [-0.0080, 0.0030] |
  | mean of the five fit seeds | 0.0053 [0.0041, 0.0064] | 0.0053 [0.0050, 0.0056] | 0.0000 [-0.0011, 0.0011] |

  - **Reading.**
    - The instability is the constant-rate last iterate, as stated in advance: both outlying fits are late rises, and the decayed rate removes them at every fit seed.
    - Not anticipated: the decayed rate is not free. Its typical error is a fifth higher (median 0.0054 against 0.0045), because it trains less in the same 3,000 steps. The two schedules have the same mean; the cosine has the narrower interval and the worse typical fit.
    - The stored reports (mean L1 0.0044 [0.0040, 0.0048], behind the ledger's `tiger.bounds.*`) sit at the constant rate's typical value: none of their ten fits landed on a rise. They are typical fits of an instrument with a heavy right tail, about one fit in 25 here.
  - **Post hoc exploration of the stored traces (2026-11-24; no new fit; not registered).** Within a fit's last 1,000 steps the training loss and the evaluation error rise together: Spearman 0.93 at the median of the 50 constant-rate fits, at least 0.79. Of the 2,000 traced points 84 (4.2%) are above twice their fit's tail median. The traced point with the lowest TRAINING loss of the last 1,000 steps has a median of 0.0042 over the 50 fits and a largest value of 0.0053; at fit seed 0 over the ten runs it gives 0.0042 [0.0039, 0.0046]. So an iterate chosen by the training loss alone, without evaluation data, would remove the rises without the cosine's cost. The rule was read off these traces (points every 25 steps, the loss one step before the evaluated parameters), so it is a candidate to test on other fits, not a result.
  - **Not covered:** the probe fitted on random histories (the decoded-belief agent's), the Wumpus MLP probe (`fit_mlp_wumpus_probe`, the same recipe), and the probes of the Interactive Tiger analysis (26 and 14 states).
  - Nothing in `src/` is changed by this item. Whether the fit changes is a decision about the instrument.
  - Cost: 65.9 min per run on one CPU thread, of which 15.9 min for the two data sets, beside other jobs.
- **C-q.6 (the lowest-training-loss iterate of the MLP probe's fit, read once 2026-11-24 16:02; POST HOC; log `reports/2026-11-15_interpretability/mlp_probe_fit_selection.log`, played at 6114f3d to d65c67a; C-q.5's data sets of the ten JEPA runs, the constant rate, fresh fit seeds 5-9 and the known fit seed 0, 60 fits; no pass rule).** THE RULE IS SUPPORTED: NO RISE AMONG THE SELECTED ITERATES, AND NO COST AT THE TYPICAL FIT.
  - Faithfulness: at fit seed 0 every run reproduced exactly the mean L1 that C-q.5 stored for its last iterate.
  - **Fresh fit seeds (the test), 50 fits.** Last iterate: median 0.0042, one fit above twice the median (0.0289, run 7), two more clearly raised (0.0072, 0.0070). Selected iterate: median 0.0042, none above twice the last iterates' median, largest 0.0055; the three raised fits read 0.0038, 0.0044 and 0.0046. The selected iterate is the last one on 15 of the 50 fits and lies within the last 100 steps on all 50; where it differs from the last one it is never higher by more than 0.00005.
  - Over the ten runs, per-run mean of the five fresh fit seeds [Student-t 95%]: last 0.0049 [0.0039, 0.0059]; selected **0.0042 [0.0040, 0.0045]**; selected minus last -0.0006 [-0.0017, 0.0005]. The standard deviation over the five fit seeds, averaged over runs, falls from 0.0016 to 0.0003.
  - **The known cases (fit seed 0, an illustration):** the two rises of C-q.5 read 0.0046 (run 1, was 0.0176) and 0.0048 (run 5, was 0.0267); over the ten runs the selected iterate gives 0.0042 [0.0039, 0.0046] where the last gives 0.0078 [0.0022, 0.0135].
  - **Reading, as stated in advance:** no selected iterate is above twice the median and the paired difference is not above zero, so the rule is supported. The fresh last iterates held one clear rise (the chance of none was about 0.12), so the removal on fits not looked at before rests on that one case and two smaller ones; the two known cases agree. Against C-q.5's cosine rate (0.0053 [0.0050, 0.0056] on fit seeds 0-4) the selected iterate is as stable and a fifth lower.
  - Scope as registered: the Tiger probe on the agent's own histories. Nothing in `src/` is changed; adopting the rule is a decision about the instrument.
  - Cost: 31.5 min per run on one CPU thread for the six fits.
- **C-q.7 (the canonical Tiger re-analysed with the selected-iterate MLP probe, read once 2026-11-25 13:30; POST HOC; log `reports/2026-11-15_interpretability/tiger_reanalysis.log`; ten JEPA and ten decoder runs, CPU, one thread, analysis seed 12345; no pass rule).** THE PROBE NUMBERS COME OUT AS EXPECTED AND TIGHTER; THE DECODED-BELIEF AGENT LOSES MORE ON THESE EPISODES THAN IN THE STORED REPORTS, WHICH THIS ITEM CANNOT ATTRIBUTE.
  - Faithfulness: on all ten JEPA runs the linear probe's bound report equals C-q.4's field for field.
  - **The MLP probe on the agent's histories, JEPA runs** (mean [Student-t 95%]; "old fit" is C-q.4, the same CPU episodes; "stored" is the GPU report, other episodes):

  | quantity | new fit (this item) | old fit, same episodes | stored |
  |---|---|---|---|
  | mean L1 | 0.0042 [0.0039, 0.0046] | 0.0078 [0.0022, 0.0135] | 0.0044 [0.0040, 0.0048] |
  | value error, measured | 0.0455 [0.0413, 0.0498] | 0.0559 [0.0372, 0.0745] | 0.0461 [0.0415, 0.0507] |
  | value error, global bound | 0.2329 [0.2122, 0.2536] | 0.4305 [0.1210, 0.7401] | 0.2417 [0.2194, 0.2640] |
  | value error, local bound | 0.0467 [0.0421, 0.0512] | 0.0572 [0.0382, 0.0761] | (not stored) |
  | one-step regret, measured | 0.0009 [0.0008, 0.0010] | 0.0012 [0.0008, 0.0015] | 0.0010 [0.0009, 0.0012] |
  | one-step regret, global bound | 0.4658 [0.4245, 0.5072] | 0.8611 [0.2420, 1.4802] | 0.4834 [0.4388, 0.5280] |
  | one-step regret, local bound | 0.0907 [0.0821, 0.0992] | 0.1113 [0.0741, 0.1484] | (not stored) |
  | policy form, global (estimate) | 9.32 [8.49, 10.14] | 17.22 [4.84, 29.60] | 9.67 [8.78, 10.56] |
  | policy form, local (estimate) | 1.81 [1.64, 1.98] | 2.23 [1.48, 2.97] | (not stored) |
  | suboptimal decisions | 0.13% [0.12, 0.15] | 0.17% [0.11, 0.22] | 0.15% [0.12, 0.17] |

  - As expected in advance: the mean L1 is 0.0042 and its interval is 16 times narrower than the old fit's on the same episodes; the linear rows are unchanged; the learned planner's paired gap to the optimal agent is 0.03 [-0.08, 0.14] (JEPA) and -0.05 [-0.17, 0.07] (decoder), as in the stored reports (0.02 [-0.04, 0.07] and -0.00 [-0.08, 0.07]).
  - **Decoder runs:** mean L1 on the agent's histories 0.0038 [0.0036, 0.0040] (stored 0.0042 [0.0034, 0.0049]); global value bound 0.2092 [0.1959, 0.2225] (stored 0.2290 [0.1872, 0.2709]); local forms 0.0410, 0.0805 and 1.61. On random histories the MLP probe's mean L1 is 0.0034 [0.0032, 0.0037] where the stored reports have 0.0050 [0.0024, 0.0076]: two stored fits read 0.0141 and 0.0087 (seeds 6 and 7) and one agent-history fit 0.0070 (seed 4), so **the stored decoder reports hold late rises**, which the stored JEPA reports did not.
  - **The decoded-belief agent, not anticipated in size.** The optimal agent returns 21.77 on these 512 episodes and 18.48 on the stored reports' (V*(b0) = 19.37; one run's standard error is 1.2 to 1.4). Paired gaps to the optimal agent:

  | agent | JEPA, this item | JEPA, stored | decoder, this item | decoder, stored |
  |---|---|---|---|---|
  | decoded belief, MLP probe | **-0.96 [-1.24, -0.69]** | -0.20 [-0.44, 0.03] | **-0.80 [-1.54, -0.05]** | -0.09 [-0.41, 0.22] |
  | decoded belief, linear probe | -7.46 [-9.30, -5.62] | -4.70 [-6.63, -2.78] | -8.63 [-11.56, -5.70] | -5.44 [-8.63, -2.26] |

    - With the MLP probe the gap is negative on all ten JEPA seeds here (-0.45 to -1.71); in the stored reports it ranges from -0.79 to +0.19.
    - This item cannot say why: against the stored reports both the fit and the episodes differ, and C-q.4 kept no returns. Every seed is analysed on the same episodes, so a Student-t interval over seeds holds no contribution of the episode set; a shift shared by all seeds is what an episode-set effect would look like, and it is also what a worse probe would look like. C-q.8 separates the two (the old fit on these episodes, returns kept).
  - Cost: 33.6 min (JEPA) and 25.4 min (decoder) per run on one CPU thread.
- **C-q.8 (the decoded-belief agent's gap in C-q.7: the fit or the episodes?, read once 2026-11-25 15:49; POST HOC; log `reports/2026-11-15_interpretability/tiger_reanalysis_fit_control.log`; the ten JEPA runs with the old fit on C-q.7's CPU episodes; no pass rule).** THE EPISODES CARRY THE SHIFT, NOT THE FIT.
  - Faithfulness: with the old fit every run reproduced both of C-q.4's bound reports field for field, and the optimal agent's and the learned planner's returns are equal under the two fits.
  - The decoded-belief agent with the MLP probe, paired gap to the optimal agent, mean [Student-t 95% over the ten seeds]:

  | | these CPU episodes | the stored reports' GPU episodes |
  |---|---|---|
  | old fit (last iterate) | -1.20 [-1.83, -0.58] | -0.20 [-0.44, 0.03] |
  | new fit (selected iterate) | -0.96 [-1.24, -0.69] | (not analysed) |

  - Selected minus last on the same episodes: +0.24 [-0.31, 0.79]. Six of the ten seeds are equal to three decimals, three differ by under 0.1, and on seed 2 the old fit's probe sat on a rise (mean L1 on random histories 0.0208) and its agent lost 3.44 where the new fit's loses 1.01. So the new fit did not make the decoded-belief agent worse, and where the two differ it is the old fit that was on a rise: its random-history probe reads 0.0122, 0.0208 and 0.0145 on seeds 0, 2 and 3 (0.0074 [0.0029, 0.0118] over the seeds, against 0.0036 [0.0034, 0.0039]).
  - With the linear probe the gap is the same under both fits, as it must be: -7.46 [-9.30, -5.62] here, -4.70 [-6.63, -2.78] in the stored reports.
  - **Reading, as stated in advance:** the old fit's gap on these episodes is also near -1, and the difference between the fits is small against it. The shift from -0.2 to about -1 comes with the episode set. Every seed is analysed on the same 512 episodes, so the stored interval "-0.20 +- 0.24" is an interval over training seeds for ONE episode set and holds nothing of the episode set's own contribution, which two sets now show to be of the order of the gap itself. The change of the fit stands.
  - What two episode sets cannot give: the size of the episode-set component. That takes the same analysis on several analysis seeds.
  - Cost: 25.2 min per run on one CPU thread.
- **C-q.9 (the episode set as a second random factor, read once 2026-11-29 10:26; POST HOC; log `reports/2026-11-15_interpretability/tiger_reanalysis_episode_sets.log`; the ten JEPA runs on five episode sets, analysis seeds 12345 and 20261127 to 20261130, CPU, the selected-iterate fit; no pass rule).** EVERY EXPECTATION STATED IN ADVANCE HOLDS: THE PLANNER'S GAP IS STABLE ACROSS EPISODE SETS, THE DECODED-BELIEF AGENT'S IS NOT.
  - Crossed analysis, runs by episode sets (grand mean [95%, Satterthwaite degrees of freedom]; standard deviations of the run effect, the episode-set effect and the residual):

  | quantity | grand mean [95%] (df) | sd run | sd episode set | sd residual | per-set intervals over runs |
  |---|---|---|---|---|---|
  | learned planner - optimal | -0.010 [-0.076, 0.056] (4.8) | 0.040 | 0.031 | 0.124 | means -0.09 to +0.03 |
  | decoded belief, MLP - optimal | **-0.48 [-1.17, 0.20]** (3.7) | 0.000 | **0.52** | 0.47 | means **-1.08 to +0.25** |
  | decoded belief, linear - optimal | -5.39 [-7.88, -2.90] (12.6) | 2.87 | 1.55 | 0.75 | means -7.46 to -3.36 |
  | optimal agent's return | 19.95 [17.80, 22.10] (4.0) | 0 | 1.73 | 0 | 17.09 to 21.77 |
  | MLP probe, agent histories, mean L1 | 0.0043 [0.0039, 0.0047] (10.0) | 0.0005 | 0.0001 | 0.0000 | 0.0042 to 0.0044 |
  | value error, global bound | 0.235 [0.214, 0.256] (10.0) | 0.029 | 0.005 | 0.003 | 0.229 to 0.242 |
  | value error, local bound | 0.047 [0.042, 0.052] (9.4) | 0.007 | 0.001 | 0.001 | 0.046 to 0.048 |
  | one-step regret, global bound | 0.470 [0.428, 0.513] (10.0) | 0.058 | 0.010 | 0.005 | 0.457 to 0.484 |
  | policy form, global (estimate) | 9.41 [8.56, 10.25] (10.0) | 1.16 | 0.20 | 0.10 | 9.14 to 9.68 |
  | policy form, local (estimate) | 1.83 [1.65, 2.00] (9.3) | 0.25 | 0.02 | 0.02 | 1.80 to 1.85 |

  - **The learned planner:** its gap to the optimal agent is near zero on every episode set, and the crossed interval [-0.08, 0.06] holds the episode set. The equivalence claim of C-q.1 for the planner is supported across episode sets.
  - **The decoded-belief agent (MLP probe):** its gap is set almost entirely by the episode set (sd 0.52 against 0.00 for the runs). Within one set the interval over runs is narrow and excludes zero on four of the five sets, on both sides of it (-1.08 and +0.25). The stored row "-0.20 +- 0.24" is one of five such per-set readings. Over training seeds and episode sets the gap is -0.48 [-1.17, 0.20], with 3.7 degrees of freedom: neither a loss nor equivalence is shown.
  - **The probes and the bounds:** the episode set contributes nothing that matters (its sd is a fiftieth to a fifth of the run's); their per-set intervals are the crossed ones.
  - Cost: 41.1 min per run on one CPU thread.

## C-r result, Tiger (read once 2026-11-21 10:01; `reports/2026-10-19_eval_protocol/ba_pomcp_tiger_readout.log`; campaign at 5609947, log beside it): OURS AHEAD OF EVERY BA-POMCP ARM

On the 256 paired episodes of seed 11 the optimal agent scores 22.375, as in C-q.3. Gap to the optimal agent per episode, Student-t 95% over 10 runs (ours: the ten JEPA seeds at N = 50, from C-q.3):

| Arm | Return | Gap to optimal | BA-POMCP minus ours (Welch) |
|---|---|---|---|
| ours | 22.29 | -0.087 [-0.237, +0.062] | |
| main (paper prior, EXPECTED_MDP, 1000 simulations) | 15.62 | -6.756 [-8.408, -5.104] | -6.669 [-8.323, -5.014] |
| matched (50 simulations) | -18.61 | -40.987 [-42.598, -39.375] | -40.899 [-42.513, -39.285] |
| uniform rollouts (1000) | 8.48 | -13.898 [-14.929, -12.866] | -13.810 [-14.846, -12.774] |
| weak prior (1.25 / 0.75) | -38.84 | -61.215 [-183.484, +61.054] | -61.128 [-183.397, +61.141] |

- Per-run values are in the log. In the weak arm, nine runs lie at -4.4 to -11.0 and run 9 at -547.6.
- Learning curves (mean over runs, per 2,000 environment steps):
  - main: flat, between 5.4 and 18.6 from the first 2,000 steps on (13.14 in the first block, 13.32 in the last);
  - ours, the greedy evaluations during training: -19.88 at 32,000 steps, 17.52 at 96,000, 20.27 at 160,000.
- Reading:
  - Our agent ends ahead of every BA-POMCP arm. Told the states, the rewards and the transitions, BA-POMCP plays its final policy from its first 20 learning episodes on; our agent needs about 100,000 steps to learn a latent model from scratch.
  - BA-POMCP needs its full budget of 1000 simulations: at our 50 it loses 41 per episode, while ours is within 0.1 of the optimum.
- **Post hoc diagnostics** (written after the readout, not registered):
  1. **The models are learned.** In 39 of the 40 runs the post-learning posterior mean of the listening accuracy is 0.84 to 0.86 (truth 0.85), identical across particles. Weak run 9 converged to the MIRRORED model (0.148, every particle): it believes each growl points to the wrong side and opens the wrong door again and again. With rewards unobserved, a weakly oriented prior can tip into the mirror image and lock in; our agent observes rewards. Read from `runs/baselines/ba_pomcp/tiger/<arm>/run<r>_agent.pkl`.
  2. **The deficit is the search, not the learning.** BA-POMCP with the TRUE model at point-mass confidence, everything else as main, loses -6.224 +- 3.267 per episode on the same 256 episodes (1.96 s.e. over episodes; one planner), as much as main with its learned model (-6.756). It opens a wrong door in 7.0% of episodes (gap < -50), and 1.2% of its episodes match the optimal agent's return (`reports/2026-10-19_eval_protocol/ba_pomcp_point_mass_check.py` and `.log`).
     - Its root decisions are optimal at each of the six beliefs the optimal policy reaches. The loss comes from search noise over whole episodes: a UCB constant of 20 (max R - min R) explores almost uniformly [a "correction" dated 2026-12-09 that stood here is WITHDRAWN on 2026-12-11: "20 (max R - min R)" is the product 20 x 110 = 2200, the paper's own constant (Katt, Oliehoek & Amato 2017, Table 1: h (max R - min R); `ba_pomcp.py`, section 4), so this line was right; the misreading was the internal review's. The hold on the C-r rerun (ruling of 2026-12-09) was lifted by the ruling of 2026-12-11: C-x reruns the published configuration on the migrated code, and a tuned arm follows the Wumpus held-out rerun], and a Monte Carlo average sometimes opens a door on the wrong side.
     - Our planner (expectimax over exact observation branching with a learned value leaf) is near the optimum at 50 simulations (C-q.3).

## C-r result, I-Tiger (read once 2026-11-23 00:16; `reports/2026-10-19_eval_protocol/ba_pomcp_itiger_readout.log`; campaign at 5609947, log beside it): BOTH BA-POMCP ARMS ABOUT 30 PER EPISODE BELOW THE REFERENCE AGENT

The benchmark of the 26-state fold (`runs/benchmarks/itiger_level1.pt`, fold digest 957782ffdac6d103): the certified bracket of V*(b0) is [16.5510, 19.6692]. Its lower end is HSVI's after 1,000 trials (49,909 lower-bound vectors; `reports/2026-11-16_code_audit/itiger_benchmark_artifact_rerun.log`), its upper end the information relaxation at delay 2. The reference agent (exact filter, the best lower-bound vector's action) scores 16.306 on the 256 paired episodes of seed 11. Gap to the reference agent per episode, Student-t 95% over 10 runs:

| Arm | Return | Gap to the reference agent |
|---|---|---|
| main (T uninformed, O oriented, EXPECTED_MDP, 1000 simulations) | -14.10 | -30.411 [-33.433, -27.388] |
| known_t (T known as well; the upper reference) | -18.50 | -34.809 [-39.712, -29.906] |

- Per-run values are in the log. Both arms' mean returns lie about 30 below the lower end of the bracket.
- Learning curves (mean over runs, per 2,000 environment steps): main goes from -18.66 in the first block to -12.81 in the last; known_t goes from -5.06 to -13.83.
- No learned agent of ours exists on this problem yet, so by the registration BA-POMCP stands against the bracket. The comparison with our agent follows with the first interactive experiment.
- All 180 jobs of the campaign finished (2 arms x 10 runs x one learning period and 8 evaluation chunks); the campaign log has no error.
- **Two numbers that need an explanation** (the registered readout cannot give one; post hoc diagnostics follow below when they are run, labelled as such):
  1. The upper reference is not above the main arm. Post hoc Welch on the per-run gaps, known_t minus main: -4.399 [-9.826, +1.029] (15.0 df), so the difference is within the noise of ten runs, but its sign is the opposite of what more knowledge should give.
  2. known_t's return falls during its own learning period (-5.06 to -13.83), while main's rises.
- **Post hoc diagnostics** (written after the readout, not registered; `reports/2026-10-19_eval_protocol/ba_pomcp_itiger_diagnostics.py` and `.log`):
  - **A scale for both arms:** always listening is worth -19.88 over the 100-step window. Main (-14.10) and known_t (-18.50) sit between "never open a door" and a few points above it.
  - **1. What each run learned.** Posterior means after the learning period, averaged over the 1,000 particles, with rows weighted by the evidence they received:
    - No run converged to the mirrored model (growl accuracy under 0.5), which the Tiger readout had found once.
    - known_t learned the observation model nearly exactly: growl accuracy 0.835 to 0.857 over the ten runs (truth 0.85; the prior's mean is 0.625), creak accuracy 0.833 to 0.869 (truth 0.9; prior 0.536). So its low return is not a learning failure.
    - main learned it partly: growl accuracy 0.715 to 0.822, creak accuracy 0.673 to 0.777.
    - main's transition rows cannot be scored against the truth row by row. With T uninformed, fold states that share an observation row can swap labels freely, so the total-variation distance the script prints (0.88 to 0.93) measures the relabelling, not what was learned.
  - **2. The deficit is the search, not the learning.** BA-POMCP with the TRUE model at point-mass confidence, everything else as the main arm, returns -19.11 on the same 256 episodes: a gap of -35.419 +- 6.538 to the reference agent (1.96 s.e. over episodes; one planner). That is as much as the arms that learned their models (-30.411 and -34.809).
    - It opens doors in every episode, and in 36.7% of them its gap is under -50 (a wrong door at least once); 31.6% of its episodes are at or above the reference agent's return. On the canonical Tiger the same check found a wrong door in 7.0% of episodes.
    - So 1,000 simulations to a planning horizon of 20 do not plan this 26-state problem, whatever model they are given.
  - **What this says about the two numbers.**
    - known_t is not above main because both sit at the level the search allows. With a nearly exact model, known_t lands on the true-model level (-34.8 against -35.4), and main (-30.4) lies within the noise of it.
    - known_t's return falls during learning because it moves towards that level as its model becomes right. Its early, wrong model (growl accuracy 0.625) made it open less often. The script does not measure how often each arm opened, so this last sentence is a reading, not a measurement.

## C-s result, level 1 JEPA (arm `itiger_l1_jepa`; read once 2026-11-30 07:36; `reports/2026-10-19_eval_protocol/e1_l1_jepa_readout.log`, `.json` and `e1_l1_jepa_paired_readout.log`; stage h1 at 02af2db, ten seeds, analysis seed 20261124, 512 episodes)
Student-t 95% on the per-seed values. Every gap is to the reference agent, whose value is at least L; the certified bracket of V*(b0) is [16.5510, 19.6692], width 3.118, so the reference agent may itself lose up to 3.118 to the optimum.
- **C-s.1, the return.** The learned planner scores 16.130 [16.010, 16.250]; the reference agent 17.863 on the same episodes. **Gap -1.733 [-1.853, -1.613]**, negative on 10 of 10 seeds (-2.03 to -1.52). Equivalence to the reference agent holds at alpha = 0.05 only for margins above **1.830** (no margin was chosen): the learned planner is below the reference agent, by 9.7% of its return. The cut rule's two numbers: bracket width 3.118, absolute measured gap 1.733.
  - The decoded-belief agent (MLP probe, then the reference agent's action): -2.645 [-3.574, -1.716] (per seed -5.04 to -1.34); with the linear probe -14.57 [-18.26, -10.89]. The learned planner minus the decoded-belief agent (MLP): +0.91 [-0.05, +1.88].
- **C-s.2, against BA-POMCP on C-r's 256 paired episodes** (simulator seed 11; the reference agent scores 16.306 there): ours 13.307, **gap to the reference agent -2.999 [-3.085, -2.913]**. BA-POMCP main minus ours **-27.41 [-30.44, -24.39]**, known-T minus ours -31.81 [-36.71, -26.91] (Welch, 9.0 df). Ours is told neither the states nor the rewards; both BA-POMCP variants are told the interactive state space and the rewards.
  - The gap to the reference agent is -1.73 on the analysis episodes and -3.00 on the paired episodes: other episodes, other lengths of the estimate (512 against 256), the same ten networks. As on the canonical Tiger (C-q.9), the episode set is a factor that an interval over training seeds does not contain.
- **C-s.3, the representation** (KL of the decoded from the exact belief; "share" is that KL over the history-free constant's, 0 = exact, 1 = nothing of the history):
  - the tiger's side P(s): MLP share 0.009 on random and 0.014 on the agent's histories; the untrained filter 0.046 and 0.021.
  - **agent j's node P(n_j), agent's histories: MLP KL 0.130 [0.125, 0.135], share 0.140; the run's untrained filter 0.131, share 0.140; gain -0.001 [-0.007, +0.005].** On the histories the agent itself produces, training adds nothing to what an untrained recurrent network already carries about j's node. On random histories the gain is -0.032 [-0.038, -0.026] (share 0.309 against 0.375); with the linear probe -0.086 [-0.101, -0.071] on the agent's histories (share 0.353 against 0.446).
  - the whole interactive state: MLP share 0.234 (random) and 0.109 (agent).
- **C-s.4, the bounds on the lower bound L** (MLP probe, agent's histories): measured value error 0.42 against a local bound of 6.06 and a global bound of 17.80; measured one-step regret 0.049 against 10.9 (local) and 35.6 (global); 3.1% suboptimal decisions. The local form is about a third of the global one. The policy forms (218 local, 712 global) are far above the range of returns and say nothing here; measured, the decoded-belief agent is 1.33 under L(b0).
- **C-s.6, cost per seed:** training 1.30 h (0.98 to 1.81; the first five seeds ran beside other projects' CPU work), peak process memory 2.76 GB, peak GPU memory allocated 146 MB. The arm took 21.1 h of wall clock with its analyses and the paired play, where the smoke had given 15 to 16.5 h.
- C-s.5 (decoder minus JEPA): see "C-s result, level 1 decoder" below.

## C-s result, level 1 decoder, and C-s.5 at level 1 (arm `itiger_l1_decoder`; read once 2026-12-03 01:51; `reports/2026-10-19_eval_protocol/e1_l1_decoder_readout.log`, `.json`, `e1_l1_decoder_paired_readout.log` and `e1_l1_compare_readout.log`; stage h2 at 02af2db, ten seeds, analysis seed 20261124, 512 episodes; the readouts ran on the code of 309817b, the last commit of the Python implementation, CPU, one thread)
Student-t 95% on the per-seed values. Every gap is to the reference agent, whose value is at least L; the certified bracket of V*(b0) is [16.5510, 19.6692], width 3.118, so the reference agent may itself lose up to 3.118 to the optimum.
- **C-s.1, the return.** The learned planner scores 16.384 [16.050, 16.719]; the reference agent 17.863 on the same episodes. **Gap -1.479 [-1.813, -1.145]**, negative on 10 of 10 seeds (-2.13 to -0.77). Equivalence to the reference agent holds at alpha = 0.05 only for margins above **1.750** (no margin was chosen). The cut rule: bracket width 3.118 against an absolute measured gap of 1.479.
  - The decoded-belief agent (MLP probe, then the reference agent's action): -1.083 [-1.364, -0.802]; with the linear probe -7.99 [-9.91, -6.08]. The learned planner minus the decoded-belief agent (MLP): -0.40 [-0.70, -0.09].
- **C-s.2, against BA-POMCP on C-r's 256 paired episodes** (simulator seed 11; the reference agent scores 16.306 there): ours 13.795, **gap to the reference agent -2.512 [-2.764, -2.260]**. BA-POMCP main minus ours **-27.90 [-30.93, -24.87]**, known-T minus ours -32.30 [-37.20, -27.39] (Welch, 9.1 and 9.0 df). Ours is told neither the states nor the rewards; both BA-POMCP variants are told the interactive state space and the rewards.
- **C-s.3, the representation** (KL of the decoded from the exact belief; "share" is that KL over the history-free constant's, 0 = exact, 1 = nothing of the history):
  - the tiger's side P(s): MLP share 0.006 on random and 0.007 on the agent's histories; the untrained filter 0.046 and 0.022.
  - **agent j's node P(n_j), agent's histories: MLP KL 0.049 [0.030, 0.069], share 0.053; the run's untrained filter 0.132, share 0.143; gain -0.083 [-0.104, -0.062].** Unlike the JEPA arm (gain -0.001 [-0.007, +0.005]), the decoder's latent reads j's node on the agent's own histories clearly better than an untrained network. On random histories the gain is -0.132 [-0.156, -0.108] (share 0.099 against 0.375).
  - the whole interactive state: MLP share 0.077 (random) and 0.043 (agent).
- **C-s.4, the bounds on the lower bound L** (MLP probe, agent's histories): measured value error 0.27 against a local bound of 3.13 and a global bound of 9.78; measured one-step regret 0.028 against 5.8 (local) and 19.6 (global); 2.1% suboptimal decisions. The policy forms (116 local, 391 global) are far above the range of returns.
- **C-s.5 at level 1, decoder minus JEPA (the learned planner's return per training seed, same analysis episodes):** **+0.254 [-0.176, +0.685]**; equivalence holds at alpha = 0.05 for every margin above **0.603** (no margin was chosen).
- **C-s.6, cost per seed:** training 1.11 h (0.95 to 1.30), peak process memory 2.66 GB, peak GPU memory allocated 141 MB.
- Level 2 (arms 3 and 4) was not run on this code (change log, 2026-12-02).

## C-u result, canonical Tiger (C-u.1 and C-u.3; read once 2026-12-08 14:19; `reports/2026-12-02_rust_migration/tiger_rerun_readout.log`; stage k0_rust_tiger at code state f89acab, twenty seeds, analysis seed 12345, 512 episodes, asynchronous launches, no driver-fault rerun)

THE PROBES AND THE MEAN GAPS REPLICATE; THE TIGHTNESS OF THE EQUIVALENCE STATEMENT DOES NOT.

- V*(b0) = 19.3618; the optimal agent returns 19.1214 on these 512 episodes (18.4762 on the stored reports' episodes).
- **Paired gaps to the optimal agent, mean [Student-t 95% over the ten seeds], with the stored sweeps beside them:**

  | quantity | JEPA, rerun | JEPA, stored | decoder, rerun | decoder, stored |
  |---|---|---|---|---|
  | learned planner | -0.23 [-0.66, +0.19] | +0.02 [-0.04, +0.07] | -0.11 [-0.25, +0.03] | -0.00 [-0.08, +0.07] |
  | its standard deviation over seeds | 0.59 | 0.08 | 0.20 | 0.10 |
  | equivalence margin at alpha = 0.05 (C-q.1) | **0.578** (2.99% of V*(b0)) | 0.063 (0.33%) | **0.226** (1.16%) | 0.061 (0.32%) |
  | TOST p at a margin of 1% of V*(b0) | 0.58 | 3.3e-5 | 0.11 | 1.1e-4 |
  | decoded belief, MLP probe | **-1.13 [-1.28, -0.98]** | -0.20 [-0.44, +0.03] | **-0.96 [-1.11, -0.80]** | -0.09 [-0.41, +0.22] |
  | decoded belief, linear probe | -3.99 [-5.05, -2.93] | -4.70 [-6.63, -2.78] | -4.17 [-5.38, -2.97] | -5.44 [-8.63, -2.26] |
  | MLP probe on the agent's histories, mean L1 | 0.0043 [0.0039, 0.0047] | 0.0044 [0.0040, 0.0048] | 0.0037 [0.0033, 0.0041] | 0.0042 [0.0034, 0.0049] |
  | linear probe on the agent's histories, mean L1 | 0.0166 [0.0146, 0.0187] | 0.0161 [0.0148, 0.0174] | 0.0161 [0.0141, 0.0181] | 0.0179 [0.0161, 0.0197] |
  | suboptimal decoded decisions, % | 0.14 [0.09, 0.19] | 0.15 [0.12, 0.17] | 0.09 [0.06, 0.12] | 0.08 [0.06, 0.11] |

  - The learned planner's per-seed gaps, seeds 0 to 9. JEPA: -0.44, -0.05, -0.09, 0.00, -0.10, -0.29, 0.00, -1.79, +0.47, -0.04. Decoder: -0.03, -0.20, 0.00, 0.00, +0.01, -0.03, -0.28, -0.59, 0.00, 0.00.
  - Decoder minus JEPA (the learned planner's return): +0.12 [-0.20, +0.45]; equivalence margin 0.386 (stored: -0.02 [-0.12, +0.09], margin 0.104).
- **C-u.3, rerun minus stored, Welch 95%:**
  - learned planner's gap: JEPA -0.25 [-0.68, +0.18] (p = 0.22); decoder -0.11 [-0.26, +0.04] (p = 0.14). No discrepancy by the registered rule.
  - decoded belief, MLP probe: JEPA -0.93 [-1.19, -0.67]; decoder -0.86 [-1.20, -0.53]. **Flagged** by the registered rule (and with it the planner minus the decoded agent, which is the difference of the two rows).
- **Reading.**
  - The representation results replicate: every probe error and the share of suboptimal decoded decisions agree with the stored sweeps.
  - The learned planner's mean gap is not distinguishable from the stored one, but its spread over seeds is seven times larger with JEPA and twice with the decoder. One JEPA run (seed 7) is 1.79 under the optimal agent; no run is excluded. The equivalence statement that the rerun supports is therefore "within 0.58" (JEPA) and "within 0.23" (decoder), not "within 0.06".
  - The flag on the decoded-belief agent is of the size that C-q.9 measured for the episode set as a random factor of that gap (standard deviation 0.52 between episode sets, per-set means from -1.08 to +0.25, with the same runs and the same fit). C-u.3's interval is over training seeds and holds no episode-set term; its registration overlooked C-q.9. It cannot separate the implementation from the episode set. C-u.4 does.
- **Seen after the read (post hoc, descriptive):**
  - The checkpoint each run selected (`best.pt`, the best of eight in-training evaluations of 128 episodes). JEPA seed 7 selected collection 15 and seed 0 collection 20; the decoder's seeds 0 and 7 selected collection 20 and seed 6 collection 25. In the stored sweeps the selections range from collection 20 (15 for one decoder run) to 40 as well, and the runs with an early selection have gaps of -0.01, -0.13 and +0.22. So the large losses of the rerun sit on early selections, and early selections were not more frequent than before.
  - The in-training evaluation curves of the rerun and of the stored sweeps agree at every evaluation point (means over the ten seeds within 1.8, where one mean's standard error is about 0.6 to 1.1): 17.4 to 18.7 at collection 15 and 18.2 to 20.8 from collection 20 on, in all four sweeps. Nothing indicates slower learning on the migrated code.
  - Not established: whether the larger spread is chance (one or two early checkpoints that happened to be immature) or a property of the migrated code. C-u.4 tests the analysis side; a test of the selection (every run analysed at its last checkpoint) is not yet registered.
- **Cost:** 4 h 47 min for the twenty seeds, 14.4 minutes per seed for training and analysis.

## C-u.4 result (the stored Tiger runs analysed by the migrated code on the rerun's episodes; read once 2026-12-08 17:57; POST HOC; `reports/2026-12-02_rust_migration/tiger_stored_on_rust_readout.log`; stage k1a_tiger_stored_on_rust, twenty stored runs, the stored reports unchanged)

THE STORED NETWORKS BEHAVE LIKE THE RERUNS' ON THESE EPISODES. THE TIGHTNESS OF THE STORED REPORTS BELONGED TO THEIR EPISODE SET; THE DECODED-BELIEF AGENT'S FLAG IS THE EPISODE SET.

- **Paired gaps to the optimal agent on the rerun's 512 episodes** (the optimal agent returns 19.1214), mean [Student-t 95% over ten seeds]:

  | quantity | JEPA, stored networks | JEPA, rerun | decoder, stored networks | decoder, rerun |
  |---|---|---|---|---|
  | learned planner | -0.13 [-0.23, -0.03] | -0.23 [-0.66, +0.19] | -0.10 [-0.21, +0.01] | -0.11 [-0.25, +0.03] |
  | its standard deviation over seeds | 0.14 | 0.59 | 0.15 | 0.20 |
  | equivalence margin at alpha = 0.05 | 0.208 | 0.578 | 0.190 | 0.226 |
  | decoded belief, MLP probe | -0.89 [-1.07, -0.71] | -1.13 [-1.28, -0.98] | -0.79 [-0.97, -0.61] | -0.96 [-1.11, -0.80] |

  - The stored networks' per-seed planner gaps. JEPA: -0.02, -0.18, -0.46, 0.00, -0.02, -0.18, -0.19, -0.01, -0.16, -0.06. Decoder: +0.06, -0.14, -0.27, 0.00, -0.05, -0.10, -0.05, 0.00, -0.45, 0.00.
- **Rerun minus stored networks on the same episodes, Welch 95%:** the learned planner's gap, JEPA -0.11 [-0.54, +0.32] (p = 0.59), decoder -0.01 [-0.18, +0.16] (p = 0.89). The decoded-belief agent (MLP): JEPA -0.24 [-0.46, -0.02] (p = 0.03, flagged by the rule of C-u.3), decoder -0.16 [-0.38, +0.06].
- **Readings against what was stated in advance.**
  - (a) The learned planner. Neither stated outcome in full. The stored networks are not spread like the rerun's JEPA arm (0.14 against 0.59, no run below -0.46), so the analysis side does not produce a run 1.79 under the optimal agent: that run (JEPA seed 7, whose `best.pt` is collection 15) is a property of the rerun's training or selection. But they are not as tight as in the stored reports either (0.14 and 0.15 against 0.08 and 0.10), and two runs pass the 0.4 I named. That spread is what C-q.9 measured on the Python code for one run on one episode set (residual 0.12, run 0.04); the stored reports' episode set was a tight one.
  - The mean. The stored JEPA networks are 0.13 under the optimal agent here, and the interval excludes zero. On the Python code their five episode sets gave means of +0.03, +0.01, +0.02, -0.03 and -0.09 (C-q.9). A sixth set at -0.13 lies inside the 95% prediction interval those five give ([-0.16, +0.14]), near its lower end. So nothing shows that the migrated evaluation play loses return, and one episode set cannot exclude a loss of about 0.1.
  - (b) The decoded-belief agent with the MLP probe is near -1 on every stored run on these episodes (-0.51 to -1.35). The flag of C-u.3 is the episode set, as C-q.9 predicted. On the same episodes the rerun's JEPA arm is a further 0.24 lower (p = 0.03, one of six comparisons); it is reported and not followed up.
- **What C-u.1 now supports.** On the migrated code and this episode set the learned planner is within 0.21 (stored networks) and 0.23 (rerun, decoder) of the optimal agent at alpha = 0.05, and within 0.58 for the rerun's JEPA arm because of one run. "Within 0.06" was the stored episode set. An interval that holds the episode set needs several analysis seeds on the migrated code, as C-q.9 had on the Python code; that is not yet run.
- Cost: 1.2 minutes of GPU per run.

## C-u result, level 1 JEPA (C-u.2, arm `rust_itiger_l1_jepa`; read once 2026-12-08 17:57; `reports/2026-12-02_rust_migration/e1_rust_l1_jepa_readout.log`, `runs/sweeps/rust_itiger_l1_jepa/e1_readout.json`; stage k1_rust_e1_l1_jepa at code state f89acab, ten seeds, analysis seed 20261124, 512 episodes, no driver-fault rerun)

Student-t 95% on the per-seed values. Every gap is to the reference agent of the rebuilt benchmark file, whose value is at least L; the certified bracket of V*(b0) is [16.5526, 19.6692], width 3.117. The stored Python-code arm (C-s result, level 1 JEPA) is quoted beside each number.

- **C-s.1, the return.** The learned planner scores 16.441 [16.368, 16.514]; the reference agent 17.514 on the same episodes. **Gap -1.073 [-1.146, -1.000]**, negative on 10 of 10 seeds (-1.25 to -0.96). Stored: -1.733 [-1.853, -1.613]. Equivalence to the reference agent holds at alpha = 0.05 only for margins above 1.132 (stored 1.830). The cut rule's two numbers: bracket width 3.117, absolute measured gap 1.073.
  - The decoded-belief agent (MLP probe): -1.82 [-2.49, -1.15] (stored -2.65 [-3.57, -1.72]); with the linear probe -14.50 [-18.33, -10.67] (stored -14.57). The learned planner minus the decoded-belief agent (MLP): +0.75 [+0.05, +1.44] (stored +0.91 [-0.05, +1.88]).
- **C-u.3, rerun minus stored, Welch 95%.** The learned planner's gap: **+0.66 [+0.53, +0.79], flagged.** The decoded-belief agents' gaps and both probe gains: not flagged (+0.83 [-0.25, +1.90], +0.07 [-4.86, +5.01], -0.000 [-0.008, +0.007], +0.001 [-0.012, +0.015]). The flag is not yet a difference between the implementations: the two arms were analysed on other episodes and against two benchmark files, and the stored arm's own networks lose 1.73 on one episode set and 3.00 on another (C-s result). C-u.5, registered before it runs, analyses the stored networks on the rerun's episodes.
- **C-s.3, the representation** replicates the stored arm:
  - the tiger's side: MLP share 0.010 on random and 0.014 on the agent's histories; the untrained filter 0.048 and 0.021 (stored 0.009, 0.014, 0.046, 0.021).
  - **agent j's node on the agent's histories: MLP KL 0.134 [0.130, 0.138], share 0.144; the run's untrained filter 0.132, share 0.142; gain +0.002 [-0.004, +0.008]** (stored 0.130, 0.140; 0.131, 0.140; -0.001 [-0.007, +0.005]). On the histories the agent itself produces, training again adds nothing to what an untrained recurrent network carries about j's node. On random histories the gain is -0.031 [-0.036, -0.026] (share 0.306 against 0.371; stored -0.032, 0.309 against 0.375).
  - the whole interactive state: MLP share 0.236 (random) and 0.110 (agent) (stored 0.234 and 0.109).
- **C-s.4, the bounds on the lower bound L** (MLP probe, agent's histories): measured value error 0.43 against a local bound of 6.10 and a global bound of 17.90; measured one-step regret 0.050 against 11.0 (local) and 35.8 (global); 3.0% suboptimal decisions (stored 0.42, 6.06, 17.80; 0.049, 10.9, 35.6; 3.1%). Measured, the decoded-belief agent is 0.86 under L(b0) (stored 1.33).
- **C-s.6, cost per seed:** training 0.20 h (stored 1.30 h), peak process memory 2.60 GB, peak GPU memory allocated 125 MB. The arm took 3 h 14 min of wall clock with its analyses and the paired play (stored 21.1 h).
- C-s.2 and C-s.5 are not read here (C-u.2).

## C-u result, level 1 decoder, and C-s.5 at level 1 (C-u.2, arm `rust_itiger_l1_decoder`; read once 2026-12-09 00:05; `reports/2026-12-02_rust_migration/e1_rust_l1_decoder_readout.log`, `runs/sweeps/rust_itiger_l1_decoder/e1_readout.json`; stage k2_rust_e1_l1_decoder at code state f89acab, ten seeds, analysis seed 20261124, 512 episodes, no driver-fault rerun)

Student-t 95% on the per-seed values. Every gap is to the reference agent of the rebuilt benchmark file; bracket [16.5526, 19.6692], width 3.117. The stored Python-code arm (C-s result, level 1 decoder) is quoted beside each number.

- **C-s.1, the return.** The learned planner scores 16.425 [16.337, 16.513]; the reference agent 17.514 on the same episodes. **Gap -1.089 [-1.177, -1.001]**, negative on 10 of 10 seeds (-1.33 to -0.90). Stored: -1.479 [-1.813, -1.145]. Equivalence to the reference agent holds at alpha = 0.05 only for margins above 1.160 (stored 1.750). The cut rule's two numbers: bracket width 3.117, absolute measured gap 1.089.
  - The decoded-belief agent (MLP probe): -0.75 [-1.01, -0.49] (stored -1.08 [-1.36, -0.80]); with the linear probe -5.79 [-7.86, -3.73] (stored -7.99). The learned planner minus the decoded-belief agent (MLP): -0.34 [-0.64, -0.04] (stored -0.40 [-0.70, -0.09]).
- **C-s.5 at level 1, decoder minus JEPA on the migrated code** (the learned planner's return per training seed, the same episodes): **-0.016 [-0.112, +0.080]**; equivalence holds at alpha = 0.05 for every margin above **0.094** (stored +0.254 [-0.176, +0.685], margin 0.603).
- **C-u.3, rerun minus stored, Welch 95%.** The learned planner's gap: +0.39 [+0.05, +0.73], flagged. No other quantity is flagged (the decoded-belief agents' gaps +0.34 [-0.02, +0.69] and +2.20 [-0.42, +4.82]; ten probe gains, the smallest p = 0.068). C-u.5 below resolves the flag.
- **C-s.3, the representation.**
  - the tiger's side: MLP share 0.005 on random and 0.005 on the agent's histories; the untrained filter 0.048 and 0.022 (stored 0.006, 0.007, 0.046, 0.022).
  - **agent j's node on the agent's histories: MLP KL 0.031 [0.025, 0.037], share 0.033; the run's untrained filter 0.133, share 0.144; gain -0.102 [-0.110, -0.095]** (stored 0.049, share 0.053; gain -0.083 [-0.104, -0.062]). As in the stored arms, the decoder's latent reads j's node on the agent's own histories and the JEPA latent does not (gain +0.002 [-0.004, +0.008] above). On random histories the gain is -0.151 [-0.160, -0.142] (share 0.054 against 0.371; stored 0.099 against 0.375).
  - the whole interactive state: MLP share 0.042 (random) and 0.026 (agent) (stored 0.077 and 0.043).
- **C-s.4, the bounds on the lower bound L** (MLP probe, agent's histories): measured value error 0.23 against a local bound of 2.37 and a global bound of 7.64; measured one-step regret 0.020 against 4.5 (local) and 15.3 (global); 1.7% suboptimal decisions (stored 0.27, 3.13, 9.78; 0.028, 5.8, 19.6; 2.1%). Measured, the decoded-belief agent's return is 0.21 above L(b0).
- **C-s.6, cost per seed:** training 0.25 h (0.19 to 0.54; the last three seeds ran beside another project's CPU queue), peak process memory 2.49 GB, peak GPU memory allocated 120 MB. The arm took 4 h 9 min of wall clock.
- C-s.2 is not read here (C-u.2).

## C-u.5 result (the stored level-1 arms analysed by the migrated code on the rerun's episodes; read once per arm 2026-12-09 00:06; POST HOC; `reports/2026-12-02_rust_migration/e1_l1_stored_on_rust_readout.log`; stage k2a_e1_l1_stored_on_rust, twenty stored runs, the stored reports unchanged)

ON THE SAME EPISODES AND AGAINST THE SAME BENCHMARK FILE THE STORED AND THE RERUN NETWORKS ARE NOT DISTINGUISHABLE. THE FLAGS OF C-u.3 AT LEVEL 1 WERE THE EPISODE SET.

- **The learned planner's gap to the reference agent** (17.514 on these episodes), mean [Student-t 95% over ten seeds]:

  | | JEPA | decoder |
  |---|---|---|
  | stored Python-code networks, the rerun's episodes | -1.086 [-1.161, -1.010] | -0.968 [-1.236, -0.701] |
  | rerun on the migrated code | -1.073 [-1.146, -1.000] | -1.089 [-1.177, -1.001] |
  | stored networks in their stored reports (other episodes, the first benchmark file) | -1.733 [-1.853, -1.613] | -1.479 [-1.813, -1.145] |
  | rerun minus stored on the same episodes, Welch 95% | +0.01 [-0.08, +0.11], p = 0.79 | -0.12 [-0.39, +0.15], p = 0.35 |

  - Per seed, stored networks. JEPA: -1.28, -1.02, -1.01, -1.04, -1.23, -1.20, -1.01, -1.01, -1.03, -1.05. Decoder: -1.15, -1.25, -1.38, -0.93, -1.10, -1.10, -1.07, -0.96, -0.04, -0.72.
  - No quantity of `rerun_against_stored.py` is flagged for either arm on the same episodes (decoded-belief agents and every probe gain included).
- **Reading against what was stated in advance:** the first outcome. The stored networks' gap on these episodes is at the rerun's (-1.09 against -1.07 for JEPA), not at the stored report's -1.73. The 0.66 of C-u.3 is the episode set together with the benchmark file: the same ten stored networks lose 1.73, 3.00 (C-s.2's paired episodes) and 1.09 to the reference agent on three episode sets. An interval over training seeds does not contain that factor, at level 1 as on the canonical Tiger (C-q.9, C-u.4).
- **The representation on these episodes,** stored networks: agent j's node on the agent's histories has MLP share 0.141 (JEPA; untrained 0.142, gain -0.001 [-0.008, +0.005]) and 0.054 (decoder; untrained 0.145, gain -0.084 [-0.105, -0.063]). These are the stored reports' values (0.140 and 0.053): the probe results do not move with the episode set, the returns do.
- **Beside the registration** (not among C-u.5's quantities, printed by the same log): decoder minus JEPA on the stored networks and these episodes is +0.117 [-0.145, +0.379], margin 0.330; one decoder run (seed 8) is at -0.04.
- Cost: the stage took 1 h 58 min for twenty analyses beside another project's CPU queue (about 4 minutes each when the machine is free).

## C-u result, level 2 JEPA (C-u.2, arm `rust_itiger_l2_jepa`; read once 2026-12-09 07:19; `reports/2026-12-02_rust_migration/e1_rust_l2_jepa_readout.log`, `runs/sweeps/rust_itiger_l2_jepa/e1_readout.json`; stage k3_rust_e1_l2_jepa at code state f89acab, ten seeds, analysis seed 20261124, 512 episodes, no driver-fault rerun)

Level 2 folds a 5-node growl counter for agent j (14 states). Student-t 95% on the per-seed values. Every gap is to the reference agent, whose value is at least L; the certified bracket of V*(b0) is [13.2627, 14.2574], width 0.995. This arm has no stored counterpart: level 2 was not run on the Python code.

- **C-s.1, the return.** The learned planner scores 13.082 [12.941, 13.223]; the reference agent 14.646 on the same episodes (a return on 512 finite episodes; it is above U, so these episodes are favourable ones). **Gap -1.564 [-1.705, -1.423]**, negative on 10 of 10 seeds (-1.94 to -1.37), 10.7% of the reference agent's return. Equivalence to the reference agent holds at alpha = 0.05 only for margins above **1.678** (no margin was chosen).
  - **Level 2's cut rule:** bracket width 0.995, absolute measured gap 1.564. The bracket is narrower than the gap, so the rule's condition does not hold: level 2 is not merely bracketed. The optimum is at least the reference agent's value and at most the bracket's width above it, so the learned planner's loss to the optimum lies between 1.56 and 2.56 at the measured gap.
  - The decoded-belief agent (MLP probe): -1.99 [-2.69, -1.28] (per seed -4.20 to -1.11); with the linear probe -14.77 [-18.08, -11.46]. The learned planner minus the decoded-belief agent (MLP): +0.43 [-0.31, +1.16].
- **C-s.3, the representation.**
  - the tiger's side: MLP share 0.007 on random and 0.008 on the agent's histories; the untrained filter 0.038 and 0.015.
  - **agent j's node on the agent's histories: MLP KL 0.059 [0.057, 0.062], share 0.107; the run's untrained filter 0.063, share 0.114; gain -0.004 [-0.007, +0.000].** As at level 1, training adds almost nothing to what an untrained recurrent network carries about j's node on the agent's own histories. On random histories the gain is -0.013 [-0.016, -0.010] (share 0.062 against 0.091).
  - the whole interactive state: MLP share 0.053 (random) and 0.077 (agent).
- **C-s.4, the bounds on the lower bound L** (MLP probe, agent's histories): measured value error 0.32 against a local bound of 3.91 and a global bound of 12.93; measured one-step regret 0.020 against 7.5 (local) and 25.9 (global); 2.4% suboptimal decisions. Measured, the decoded-belief agent is 0.61 under L(b0).
- **C-s.6, cost per seed:** training 0.26 h (0.26 to 0.27), peak process memory 2.60 GB, peak GPU memory allocated 125 MB. The arm took 3 h 40 min of wall clock, beside another project's three CPU workers.
- C-s.2 is not read here (C-u.2).

## C-u result, level 2 decoder, and C-s.5 at level 2 (C-u.2, arm `rust_itiger_l2_decoder`; read once 2026-12-09 07:19; `reports/2026-12-02_rust_migration/e1_rust_l2_decoder_readout.log`, `runs/sweeps/rust_itiger_l2_decoder/e1_readout.json`; stage k4_rust_e1_l2_decoder at code state f89acab, ten seeds, analysis seed 20261124, 512 episodes, no driver-fault rerun)

Bracket [13.2627, 14.2574], width 0.995; the reference agent scores 14.646 on the analysis episodes.

- **C-s.1, the return.** The learned planner scores 13.010 [12.810, 13.209]. **Gap -1.637 [-1.836, -1.437]**, negative on 10 of 10 seeds (-2.19 to -1.23), 11.2% of the reference agent's return. Equivalence holds at alpha = 0.05 only for margins above **1.798** (no margin was chosen).
  - **Level 2's cut rule:** bracket width 0.995, absolute measured gap 1.637; the condition does not hold here either. The loss to the optimum lies between 1.64 and 2.63 at the measured gap.
  - The decoded-belief agent (MLP probe): **-0.72 [-0.93, -0.50]**; with the linear probe -6.22 [-7.28, -5.17]. **The learned planner minus the decoded-belief agent (MLP): -0.92 [-1.17, -0.67]**, negative on 10 of 10 seeds. With the decoder's latent, the reference agent's policy applied to the decoded belief loses less than half of what the learned planner loses: at level 2 most of the planner's gap is not in the latent.
- **C-s.5 at level 2, decoder minus JEPA** (the learned planner's return per training seed, the same episodes): **-0.073 [-0.306, +0.161]**; equivalence holds at alpha = 0.05 for every margin above **0.262** (no margin was chosen).
- **C-s.3, the representation.**
  - the tiger's side: MLP share 0.003 on random and 0.003 on the agent's histories; the untrained filter 0.038 and 0.017.
  - **agent j's node on the agent's histories: MLP KL 0.012 [0.008, 0.016], share 0.022; the run's untrained filter 0.068, share 0.124; gain -0.056 [-0.058, -0.053].** On random histories the gain is -0.038 [-0.041, -0.035] (share 0.009 against 0.091).
  - the whole interactive state: MLP share 0.009 (random) and 0.016 (agent).
  - Descriptive, across the two representations at this level: the decoder's latent holds j's node (share 0.022) and the JEPA latent does not (0.107 against 0.114 untrained), as at level 1, and the learned planners' returns do not differ.
- **C-s.4, the bounds on the lower bound L** (MLP probe, agent's histories): measured value error 0.16 against a local bound of 1.47 and a global bound of 5.16; measured one-step regret 0.009 against 2.8 (local) and 10.3 (global); 2.0% suboptimal decisions. Measured, the decoded-belief agent's return is 0.67 above L(b0).
- **C-s.6, cost per seed:** training 0.25 h (0.25 to 0.26), peak process memory 2.49 GB, peak GPU memory allocated 120 MB. The arm took 3 h 31 min of wall clock.
- C-s.2 is not read here (C-u.2).
- **C-u.2 is complete:** four arms, forty seeds, no driver-fault rerun in any stage (`runs/week/aborted.log`).

## C-w result, A3: the last checkpoint on the canonical Tiger (read once 2026-12-11 13:10; `reports/2026-12-10_review_checks/tiger_latest_checkpoint.log`, `runs/tiger/rerun/latest/readout.json`; stage l3_tiger_latest at code state f89acab, 40 runs, analysis seed 12345, 512 episodes, no driver-fault rerun): SELECTION DOES NOT DRIVE THE HEADLINE; SEED 7'S LOSS IS A SELECTION EFFECT

Every interval is Student-t 95% over the ten training seeds of a sweep. "Last" is collection 40, the end of training.

- **Exact checks passed** (the readout raises otherwise):
  - the settings;
  - the optimal agent's return is equal in both reports of every run;
  - every last report is at collection 40;
  - the learned planner's return is equal in the nine runs whose `best.pt` is collection 40 too (C-u.1 JEPA seeds 3, 4, 6 and 9; C-u.1 decoder seeds 3, 4 and 9; seed 7 of each stored sweep).
  - The stage also checked that the 40 `best.pt` reports were unchanged (sha256). Every `best.pt` interval below equals C-u.1's and C-u.4's to their two decimals.
- **The learned planner's gap to the optimal agent** (`best.pt`; last; last minus best):
  - C-u.1 JEPA (migrated code): -0.234 [-0.659, +0.191]; -0.055 [-0.128, +0.018]; **+0.179 [-0.255, +0.613]**.
  - C-u.1 decoder (migrated code): -0.112 [-0.252, +0.029]; -0.089 [-0.169, -0.009]; **+0.023 [-0.086, +0.131]**.
  - Stored JEPA runs (`polyak`, Python code, analysed as in C-u.4): -0.126 [-0.227, -0.026]; -0.028 [-0.088, +0.033]; **+0.098 [-0.011, +0.208]**.
  - Stored decoder runs (`decoder`, Python code, analysed as in C-u.4): -0.101 [-0.211, +0.010]; -0.018 [-0.106, +0.070]; **+0.083 [-0.062, +0.227]**.
  - **Reading, as registered: last minus best contains zero in every sweep, so selecting by the best evaluation does not drive the Tiger headline.**
  - Descriptive: all four differences are positive, so the last checkpoint is, if anything, the better one. Its interval is also the narrower one in each sweep.
- **C-u.1's JEPA seed 7** (`best.pt` at collection 15, the earliest of the 40 runs):
  - Its gap is -1.787 at `best.pt` and -0.026 at the last checkpoint, a difference of +1.761.
  - The other nine seeds' gaps at their last checkpoint lie between -0.325 and +0.019.
  - **Reading, as registered: seed 7's gap at its last checkpoint lies within the other seeds' spread, so its loss at `best.pt` is a selection effect.**
- **The decoded-belief agents' gaps, last minus best** (in the order C-u.1 JEPA, C-u.1 decoder, stored JEPA, stored decoder). All eight intervals contain zero.
  - MLP probe: +0.037 [-0.136, +0.211], +0.040 [-0.124, +0.203], -0.141 [-0.334, +0.053] and -0.068 [-0.201, +0.065].
  - Linear probe: +0.515 [-0.336, +1.366], -0.445 [-1.352, +0.462], +0.054 [-1.024, +1.131] and +0.396 [-1.379, +2.171].
- **The probes' mean L1 and KL, last minus best** (linear and MLP, random and agent histories; no reading was registered):
  - In the C-u.1 sweeps, all 16 intervals contain zero.
  - In the stored sweeps, 10 of 16 exclude zero. Nine of them favour the last checkpoint: for example, the MLP probe's mean L1 on random histories moves by -0.00022 [-0.00042, -0.00002] for JEPA and -0.00029 [-0.00044, -0.00014] for the decoder, from `best.pt` values of 0.0036 and 0.0034.
  - One favours `best.pt`: the stored decoder's linear probe on the agent's histories, +0.00055 [+0.00002, +0.00108], from 0.0178.
- **Cost:** the stage took 60 minutes on the GPU (40 analyses, about 1.5 minutes each). The readout took 4 s on one CPU thread.

## C-w result, A4: the learned value at the Wumpus gold (DEVELOPMENT data, read at once 2026-12-11 13:22; `reports/2026-12-10_review_checks/wumpus_value_checks.log`, `runs/wumpus/review_checks/value_checks/seed{0,1}.json`; stage l4_wumpus_value_checks at code state f89acab; development seeds 0 and 1 of `rust_wumpus_dev`, `best.pt`, development set 12345, 512 games each): ONE ERROR, CONSISTENTLY BACKED UP: A FINISHED GAME IS VALUED 34 TO 44, NOT 0

The two numbers of each pair are seeds 0 and 1. V is the double value, the mean of its heads A and B.

- **Exact check passed:** on both seeds the replayed games of the learned planner equal `analysis/games.npz` bit for bit (175 s and 196 s).
- **The test, at the latents where the agent stands on the gold** (GLITTER, V* = 999; 182 and 168 latents, one per won game):
  - V is +1039.45 and +1032.98, so V - 999 is +40.45 and +33.98; every one of these latents is valued above 999.
  - R(z, GRAB) is 998.48 and 998.60 (exact 999), and P(GAME_OVER | z, GRAB) is 1.0000. **The game-over child of GRAB is valued +44.05 and +34.66 (exact 0).**
  - Q1(z, GRAB) = R + gamma sum_o P V(child) is +1042.10 and +1032.92. **V - Q1(z, GRAB) is -2.65 and +0.06**, with mean |V - Q1| of 3.35 and 2.44.
  - The decomposition V - 999 = reward error + backed-up child + Bellman residual is -0.52 + 43.61 - 2.65 on seed 0 and -0.40 + 34.32 + 0.06 on seed 1.
  - GRAB is the argmax of Q1 at every glitter latent, and the agent grabbed at every one (the next action's Q1 is +1030.40 and +1023.46).
  - **Reading, as registered:** V and Q1(z, GRAB) agree, beside V - 999. The value at the gold is a consistent backup of one error, the value after the game, which is not 0. It is not two errors that cancel.
- **After the game (V* = 0):**
  - The first post-game latent is valued +44.05 (n 186) and +33.91 (n 203). By outcome, won and died are +44.05 and +44.05 on seed 0, and +34.66 and +30.32 on seed 1.
  - The later post-game latents are +43.96 and +30.99 (n 6,739 and 6,970), with |V| at most 44.21 and 36.08.
- **The double value's two heads, where the truth is exact:**
  - Both heads carry the error: at the glitter latents A +38.75 and B +42.15 on seed 0, A +34.73 and B +33.24 on seed 1.
  - Their errors have the same sign at every such latent (share 1.000 in every class).
  - Pearson correlation of the errors: 0.66 and 0.69 at the glitter latents; 0.84 and 0.90 at GRAB's game-over child; 0.81 and 0.93 at the first post-game latents; 0.61 and 0.99 at the later ones; 0.82 and 0.93 at FORWARD's game-over child.
  - The double value does not decorrelate these errors.
- **The reward head where the answer is known:** R(z, GRAB) without GLITTER is -1.01 and -1.00 (exact -1) over 18,861 and 18,630 live latents.
- **FORWARD's game-over branch:**
  - The observation prune keeps it (P >= delta) at 48.5% and 23.5% of the live latents.
  - Its child is valued +44.11 and +30.44 (exact 0).
  - Where it is kept, it adds gamma P V = +19.38 and +7.59 to Q1(z, FORWARD) on average.
- **The two-hot bins:** 255 over +-100,100. They are 0.09 apart at 0 and 93.25 apart at 999 ([981.6, 1074.9]) and at -1001.
- **The live actions** over all 512 games:
  - Seed 0: FORWARD 0.304, TURN_LEFT 0.137, TURN_RIGHT 0.053, GRAB 0.401 and SHOOT 0.105. Of these, idle GRABs (no GLITTER) are 0.392 and idle SHOOTs (arrow spent) 0.090.
  - Seed 1: 0.278, 0.201, 0.077, 0.264 and 0.180, with idle GRABs 0.255 and idle SHOOTs 0.163.
  - Idle GRABs are 0.445 and 0.299 of the actions in the unfinished games (326 and 309 of 512), and 0.053 and 0.039 in the won games.
- **delta = 0 against delta = 0.001**, paired over the 512 games (Student-t over games):
  - The return changes by +7.86 [-2.82, +18.55] and +7.29 [-11.12, +25.69].
  - The win share goes 0.355 -> 0.367 and 0.328 -> 0.328; the death share goes 0.008 -> 0.010 and 0.068 -> 0.057.
  - **No change in the return is detected, as expected.** Individual games do change (155 and 208 of them, at their first changed decision on average at steps 19.5 and 19.0), because one changed decision changes the rest of a game.
- **Cost:** 789 s on the GPU for both seeds (one process, at most 2.25 GB of host memory); the stage took 13 minutes.

## C-w result, A8: two references that do not model agent j on the Interactive Tiger (read once 2026-12-11 13:26; `reports/2026-12-10_review_checks/itiger_no_tom_reference.log`; references and decisions at commit 2c7934b on code state f89acab, CPU; C-u.2's four arms, forty runs): THE PREDICTION HOLDS IN ALL FOUR ARMS; THE JEPA PLANNERS PLAY THE GROWL COUNTER'S POLICY

The node-blind reference is the same counter at both levels: t2.restart_from_growl (the first maximum; t2.one_step_back has the same value). Brackets come from `runs/benchmarks/rust/itiger_level<l>.pt`.

- **Exact values in the folds:**
  - **Level 1** (26 states, bracket [16.5526, 19.6692]):
    - the level-0 controller (17 nodes; 8.2378 on its own level-0 problem, bracket [8.2380, 8.2879]) is worth 12.1299, so the optimum exceeds it by [4.4226, 7.5393];
    - the counter is worth 15.3567, so the optimum exceeds it by [1.1959, 4.3125].
  - **Level 2** (14 states, bracket [13.2627, 14.2574]):
    - the level-0 controller is worth 5.5338, an excess of [7.7289, 8.7236];
    - the counter is worth 12.2262, an excess of [1.0365, 2.0312].
  - The counter is the better reference at both levels, so its interval is the tighter upper estimate of what modelling j is worth.
- **Checks passed:** the reference agent reproduces C-u.2's returns to 1e-9 at both levels (17.514 and 14.646 on C-u.2's 512 episodes). The count tracker replays the counter's 512 episodes bit for bit. No tolerance rule was needed.
- **Returns on C-u.2's episodes** (paired; Student-t 95% over the ten runs; the references' "+-" is the s.e. over episodes):
  - **References:** the reference agent minus the counter is 0.999 +- 0.760 at level 1 and 1.398 +- 0.855 at level 2; minus the level-0 controller, 3.383 +- 1.048 and 5.830 +- 1.088.
  - **The learned planner minus the counter is below zero in all four arms:**

    | Arm | Level 1 | Level 2 |
    |---|---|---|
    | JEPA | -0.074 [-0.147, -0.001] | -0.166 [-0.307, -0.025] |
    | decoder | -0.090 [-0.178, -0.002] | -0.239 [-0.438, -0.039] |

  - **The learned planner minus the level-0 controller:** JEPA 2.310 [2.237, 2.383] and 4.266 [4.125, 4.407]; decoder 2.294 [2.206, 2.381] and 4.193 [3.993, 4.393].
  - **The decoded-belief agent (MLP probe) minus the counter:** JEPA -0.820 [-1.490, -0.150] and -0.591 [-1.296, +0.114]; decoder +0.252 [-0.007, +0.511] and **+0.681 [+0.466, +0.897]**.
- **Decisions.** D, the steps at which the reference agent and the counter would act differently, is 3.33% of the steps at level 1 and 5.81% to 5.94% at level 2 (the first 128 episodes, on each planner's own histories).

  | Arm | Counter's share of D | Reference agent's share of D | Difference (points) | Prediction | Same action as the counter, all steps |
  |---|---|---|---|---|---|
  | level 1, JEPA | 99.7 [99.1, 100.4]% | 0.3 [-0.4, 0.9]% | 99.4 [98.2, 100.7] | **HOLDS** | 99.95% |
  | level 1, decoder | 94.1 [91.2, 97.0]% | 5.9 [3.0, 8.8]% | 88.3 [82.5, 94.0] | **HOLDS** | 99.57% |
  | level 2, JEPA | 98.5 [97.2, 99.8]% | 1.5 [0.2, 2.8]% | 97.1 [94.5, 99.7] | **HOLDS** | 99.84% |
  | level 2, decoder | 79.8 [67.5, 92.1]% | 20.2 [7.9, 32.5]% | 59.6 [35.0, 84.2] | **HOLDS** | 98.21% |

  - The planner never takes a third action at a step of D.
  - Per run, the level-1 JEPA arm takes the counter's action at every step of D in nine of ten runs (97.2% in the tenth). The level-2 decoder arm ranges from 60.4% to 100%.
- **Readings, as registered:**
  - **The prediction holds in all four arms.** Each arm's agent plays more like a policy that ignores j than like the reference agent, whatever its latent carries (in the decoder arms the probes read j's node from it; C-s.3).
  - **The JEPA arms ignore j in their decisions.** Their counter's shares, 99.7% and 98.5%, are near 100%, and over all steps their actions equal t2.restart_from_growl's at 99.95% and 99.84%.
  - **The decoder arms do not show that they never use j.** They take the reference agent's action at 5.9% (level 1) and 20.2% (level 2) of D. Modelling j can account for at most those shares.
  - **The folds reward modelling j enough to test it.** The counter's L - V (1.196 at level 1, 1.037 at level 2) is not small beside the learned planner's gap to the reference agent (1.07 and 1.09 at level 1, 1.56 and 1.64 at level 2).
- **Descriptive:**
  - The learned planners lose to the reference agent what the counter loses, and slightly more (0.07 to 0.24).
  - At level 2, the reference agent's rule applied to the decoder arm's decoded belief beats the counter by 0.68 [0.47, 0.90], while that arm's planner is 0.24 [0.04, 0.44] below it.
- **Cost:** 14 s per level for the references; 83 s (level 1) and 70 s (level 2) per run for the decisions, on one CPU thread; the readout 5 s.

## C-w result, A1: the untrained-filter control on the canonical Tiger (read once 2026-12-11 19:51; `reports/2026-12-10_review_checks/tiger_untrained_control.log`; plays on the CPU at commits 4871b52 to 98049b6, whose script is that of 734a546, on code state f89acab; C-u.1's 20 runs at `best.pt`, analysis seed 12345, 512 episodes): TRAINING ADDS A LARGE AND CONSISTENT GAIN OVER THE UNTRAINED FILTER, ON EVERY QUANTITY AND IN BOTH SWEEPS

- **The control.** The untrained filter is each run's initial acting filter, rebuilt from its configuration and seed.
  - Its initialisation does not depend on the representation, so it is the same network in both sweeps, and its numbers on the random histories are equal in the two.
  - On the agent histories they differ slightly, because each sweep's own trained agent made those histories.
- **Probes** (Student-t 95% over the ten seeds; held-out histories). Every trained-minus-untrained interval lies below zero.

  | Probe, histories, metric | JEPA trained | JEPA untrained | decoder trained | decoder untrained |
  |---|---|---|---|---|
  | MLP, random, mean L1 | 0.0038 [0.0033, 0.0043] | 0.0241 [0.0227, 0.0255] | 0.0033 [0.0030, 0.0036] | 0.0241 [0.0227, 0.0255] |
  | MLP, agent, mean L1 | 0.0043 [0.0039, 0.0047] | 0.0174 [0.0153, 0.0195] | 0.0037 [0.0034, 0.0041] | 0.0174 [0.0151, 0.0196] |
  | linear, random, mean L1 | 0.0225 [0.0198, 0.0251] | 0.1289 [0.1178, 0.1400] | 0.0204 [0.0185, 0.0224] | 0.1289 [0.1178, 0.1400] |
  | linear, agent, mean L1 | 0.0166 [0.0146, 0.0187] | 0.0550 [0.0507, 0.0593] | 0.0161 [0.0141, 0.0181] | 0.0548 [0.0501, 0.0595] |
  | MLP, random, mean KL | 0.00004 [0.00003, 0.00006] | 0.00166 [0.00152, 0.00181] | 0.00003 [0.00002, 0.00004] | 0.00166 [0.00152, 0.00181] |

  - Training lowers the mean L1 by a factor of 3.3 to 7.3 and the KL by an order of magnitude or more.
- **Decisions on the decoded belief** (exact Q*, the agent's held-out histories):
  - MLP probe, suboptimal-decision rate: JEPA 0.00140 [0.00097, 0.00183] trained against 0.02626 [0.02074, 0.03177] untrained; decoder 0.00088 [0.00058, 0.00117] against 0.02646 [0.02103, 0.03190]. That is 19 and 30 times rarer.
  - MLP probe, one-step regret: 0.00098 against 0.01851 (JEPA) and 0.00062 against 0.01862 (decoder).
  - Linear probe, suboptimal-decision rate: 0.0165 against 0.1110 (JEPA) and 0.0172 against 0.1085 (decoder).
- **The decoded-belief agent minus the optimal agent** (paired returns, stream 5):

  | Probe | Sweep | Trained | Untrained | Trained minus untrained |
  |---|---|---|---|---|
  | MLP | JEPA | -1.299 [-1.506, -1.093] | -3.387 [-3.960, -2.815] | 2.088 [1.421, 2.755] |
  | MLP | decoder | -1.023 [-1.205, -0.841] | -3.387 [-3.960, -2.815] | 2.364 [1.689, 3.039] |
  | linear | JEPA | -4.092 [-5.175, -3.009] | -38.501 [-39.262, -37.739] | 34.409 [33.048, 35.769] |
  | linear | decoder | -4.264 [-5.499, -3.028] | -38.501 [-39.262, -37.739] | 34.237 [32.579, 35.895] |

  - The untrained linear probe's agent loses the same 39.003 in eight of the ten runs.
- **Reproduction.** The trained values are recomputed on the CPU and printed beside C-u.1's stored GPU reports.
  - The probe errors agree to the fourth decimal.
  - The decoded-belief agents' paired returns differ by up to 0.17 on average: MLP -1.299 against -1.133 (JEPA) and -1.023 against -0.956 (decoder). A probe fitted on another device flips a few decisions near a threshold, and the paired return amplifies them; A2 measures how noisy that estimator is.
- **Reading, as registered: training adds a large gain on every quantity, in both sweeps.** Everything the trained probes gain over the untrained ones is what training adds.
  - The untrained filter already decodes the belief to a mean L1 of 0.017 to 0.024 with the MLP probe, and its decoded-belief agent loses 3.4 to the optimal agent.
  - Training lowers those errors 4- to 7-fold, makes the MLP probe's suboptimal decisions 19 to 30 times rarer, and cuts the decoded-belief agent's loss by 2.1 to 2.4.
  - Every trained-minus-untrained interval excludes zero, in both sweeps.
- **Cost:** 8.7 min (JEPA) and 10.5 min (decoder) per run on one CPU thread; the readout took 10 s.
- **Note added after the read (2026-12-11 20:00, raised by the internal review; no number changes): which probe and which histories.**
  - The decision quantities above use the probe fitted on the agent's histories, scored on the agent's held-out histories, as the analysis's bounds do (`tiger_untrained_control.py`, `fits["agent"]` on `data["agent"]`).
  - The decoded-belief agent plays with the probe fitted on random histories, on its own trajectories, as `analyze_beliefs` does (`fits["random"]`).
  - In A2 that agent takes at least one action off argmax Q* on the exact belief in 78% (JEPA) and 62% (decoder) of its 100-step episodes. So at least 0.78% and 0.62% of its decisions are off argmax, 5 to 7 times the MLP rates above (0.14% and 0.09%).
  - The two rates describe different probes on different histories: quote each with its probe and its histories.

## C-w result, A2: the regret-sum estimator on the canonical Tiger (read once 2026-12-11 19:52; `reports/2026-12-10_review_checks/tiger_regret_sum.log`; both sweeps under the scope rule, change log 2026-12-11; plays on the CPU at commits 734a546 and 98049b6, the same script, on code state f89acab; per sweep 10 runs x 5 episode sets x 512 episodes, the sets of C-u.1 and C-q.9): THE PREDICTION HOLDS: THE REGRET SUM REMOVES THE SET EFFECT AND AGREES WITH THE PAIRED GAP

- **Checks passed:**
  - the identity E[X] = V(b0) for every agent and run (largest |z| 2.42);
  - the one-step backup of the certified value set at 1,027 beliefs, to 1e-5.
- **The set effect** (the standard deviation of the episode-set effect in C-q.9's crossed analysis):

  | Agent minus optimal | Sweep | Paired gap, set sd | Regret sum, set sd |
  |---|---|---|---|
  | decoded MLP | JEPA | 0.639 | 0.009 |
  | decoded MLP | decoder | 0.770 | 0.008 |
  | decoded linear | JEPA | 0.474 | 0.000 |
  | decoded linear | decoder | 0.420 | 0.034 |
  | learned planner | JEPA | 0.000 | 0.001 |
  | learned planner | decoder | 0.000 | 0.000 |

  - For the decoded-belief agents, the regret sum's set sd is 0% to 8% of the paired gap's. The first part of the prediction holds.
- **Crossed means** (grand mean, Satterthwaite 95%):

  | Agent minus optimal | Sweep | Paired gap | Regret sum |
  |---|---|---|---|
  | decoded MLP | JEPA | -0.526 [-1.324, +0.272] | -0.299 [-0.345, -0.252] |
  | decoded MLP | decoder | -0.451 [-1.411, +0.509] | -0.284 [-0.442, -0.125] |
  | decoded linear | JEPA | -3.236 [-4.340, -2.133] | -3.732 [-4.777, -2.687] |
  | decoded linear | decoder | -3.550 [-4.629, -2.470] | -4.144 [-5.118, -3.171] |
  | learned planner | JEPA | -0.109 [-0.343, +0.124] | -0.135 [-0.350, +0.080] |
  | learned planner | decoder | -0.003 [-0.127, +0.120] | -0.025 [-0.046, -0.004] |

  - The two intervals overlap in all six rows, and the regret sum's mean lies inside the paired gap's interval in all six. The second part of the prediction holds in this reading.
  - In the stricter reading (each mean inside the other's interval), it fails in three rows. There the paired gap's mean lies outside the regret sum's narrow interval: decoded MLP JEPA by 0.18, decoded MLP decoder by 0.009, and the decoder's learned planner by 0.001.
- **What the regret sum adds:**
  - The per-episode sd falls from 13.2-13.8 to 0.43-0.44 for the decoded MLP agents, from 28.7-28.9 to 2.4-3.1 for the linear ones, and from 4.4-7.0 to 0.11-0.66 for the learned planners.
  - It resolves gaps that the paired return cannot:
    - the decoded MLP agents' loss, -0.299 and -0.284, both intervals below zero;
    - the decoder learned planner's -0.025 [-0.046, -0.004].
  - Within one set, the paired gap can even favour the decoded MLP agent over the optimal agent: set 20261129 gives +0.460 [0.167, 0.753] (JEPA) and +0.886 [0.552, 1.220] (decoder), where the regret sum gives -0.311 and -0.297.
  - The residual and truncation term is at most 0.006 in absolute value in every row, so the regret sum is almost entirely the sum of exact advantages along the agent's own trajectory.
- **Descriptive:** the share of episodes with at least one step off argmax Q* is 0.78 (JEPA) and 0.62 (decoder) for the decoded MLP agents, 1.00 for the linear ones, and 0.14 and 0.11 for the learned planners.
- **Cost:** 1.6 min (JEPA) and 2.1 min (decoder) per run and set on one CPU thread, plus one probe fit per run; the readout took 14 s.

## C-x result: the BA-POMCP campaign of C-r on the migrated code (read once 2026-12-12 02:03; logs beside their scripts in `reports/2026-10-19_eval_protocol/`: `ba_pomcp_tiger_readout_rust.log`, `ba_pomcp_itiger_readout_rust.log` and `<sweep>_paired_readout.log` for the four sweeps; runner at 4871b52 on the reruns' code state f89acab): OURS AHEAD OF EVERY BA-POMCP ARM ON BOTH DOMAINS, AS IN C-r

All 540 jobs finished (Tiger: 4 arms x 10 runs x 9 parts; the Interactive Tiger: 2 x 10 x 9), and the campaign logs hold no error. Intervals are Student-t 95% over the 10 runs, or over the 10 training seeds for ours. C-r's numbers are given beside, but they come from other episodes (see "Post hoc" below).

**Tiger.** The optimal agent scores 20.071 on the 256 paired episodes of simulator seed 11. Gap to the optimal agent, per episode:

| Arm | Return | Gap to optimal | BA-POMCP minus ours, JEPA (Welch) | C-r's gap |
|---|---|---|---|---|
| ours, JEPA (`rust_tiger_jepa`, N = 50) | 20.04 | -0.029 [-0.148, +0.091] | | -0.087 [-0.237, +0.062] (C-q.3) |
| ours, decoder (`rust_tiger_decoder`, N = 50) | 19.95 | -0.123 [-0.263, +0.016] | | |
| main (paper prior, EXPECTED_MDP, 1000 simulations) | 13.56 | -6.514 [-7.549, -5.480] | -6.486 [-7.523, -5.448] | -6.756 [-8.408, -5.104] |
| matched (50 simulations) | -21.65 | -41.724 [-43.731, -39.717] | -41.695 [-43.704, -39.687] | -40.987 [-42.598, -39.375] |
| uniform rollouts (1000) | 7.67 | -12.404 [-13.173, -11.635] | -12.375 [-13.148, -11.602] | -13.898 [-14.929, -12.866] |
| weak prior (1.25 / 0.75) | -92.51 | -112.581 [-271.981, +46.819] | -112.552 [-271.952, +46.848] | -61.215 [-183.484, +61.054] |

- **Against the decoder sweep,** BA-POMCP minus ours is: main -6.391 [-7.430, -5.353], matched -41.601 [-43.610, -39.592], uniform -12.280 [-13.055, -11.506], weak -112.458 [-271.857, +46.942].
- **The weak arm:** eight runs lie at -2.6 to -9.1; runs 1 and 5 lie at -537.0 and -533.7.
- **Learning curves** (mean over runs, per 2,000 environment steps):
  - main stays between 9.24 and 16.30, with 15.21 in the first block and 12.44 in the last;
  - ours, the greedy evaluations during training: -19.88 at 32,000 steps, 18.67 at 96,000 and 19.85 at 160,000.

**Interactive Tiger, level 1.** The certified bracket of V*(b0) is [16.5526, 19.6692] (`runs/benchmarks/rust/itiger_level1.pt`), and the reference agent scores 15.702 on the 256 paired episodes. Gap to the reference agent, per episode:

| Arm | Return | Gap to the reference agent | BA-POMCP minus ours, JEPA / decoder (Welch) | C-r's gap; for ours, C-s.2's |
|---|---|---|---|---|
| ours, JEPA (`rust_itiger_l1_jepa`) | 14.33 | -1.373 [-1.469, -1.278] | | -2.999 [-3.085, -2.913] |
| ours, decoder (`rust_itiger_l1_decoder`) | 14.25 | -1.449 [-1.831, -1.067] | | -2.512 [-2.764, -2.260] |
| main (T uninformed, O oriented, EXPECTED_MDP, 1000) | -9.58 | -25.285 [-28.635, -21.934] | -23.911 [-27.263, -20.560] / -23.835 [-27.195, -20.476] | -30.411 [-33.433, -27.388] |
| known_t (T known as well; the upper reference) | -16.87 | -32.573 [-38.464, -26.682] | -31.200 [-37.091, -25.309] / -31.124 [-37.020, -25.229] | -34.809 [-39.712, -29.906] |

- **The bracket:** both BA-POMCP arms' mean returns lie 26 to 33 below its lower end.
- **Learning curves:**
  - main rises from -19.28 in the first block to -7.21 in the last;
  - known_t falls from +4.82 to -18.07, as in C-r (-5.06 to -13.83). C-r's diagnostics put this down to its model becoming right under a search that cannot plan the fold.
- **Cost:**
  - the BA-POMCP campaign took 5.7 h on one thread: Tiger 1.7 h, the Interactive Tiger 4.0 h, against the registered estimate of about 4 CPU-hours;
  - our Tiger plays took 84 to 90 s per seed;
  - BA-POMCP's evaluation processes peaked at 1.9 GB.

**Reading.**
- **Ahead on both domains:** our agent ends ahead of every BA-POMCP arm on both domains.
  - On Tiger, by 6.5 per episode at BA-POMCP's published budget, and by 41.7 at our budget of 50.
  - On the Interactive Tiger, by 23.9 against the main arm.
  - Ours is told neither the states nor the rewards. BA-POMCP is told the states (on the Interactive Tiger, the interactive state space) and the rewards.
- **Not sample-matched,** as in C-r: BA-POMCP plays its final policy after 20,000 learning steps, while ours trains for 256,000 steps and is at -19.88 after 32,000.
- **C-x reproduces C-r:**
  - the same ranking of the arms;
  - every BA-POMCP arm far below ours;
  - the weak prior's mirrored-model failure;
  - known_t below main, with a falling learning curve.

**Post hoc** (written after the read, not registered; `reports/2026-10-19_eval_protocol/cx_post_hoc.py` and `.log`):
1. **The episodes moved.** The migrated simulator draws other episodes from seed 11. The optimal agent scores 20.071 here and 22.375 in C-r, and the reference agent 15.702 and 16.306. So C-x and C-r are not paired.
2. **The weak arm's failures are the mirrored model, as in C-r.** Read from the runs' agent files:
   - Runs 1 and 5 converged to a listening accuracy of 0.150 and 0.154 on every particle, like C-r's run 9 (0.148).
   - The other 38 runs of the four arms learned 0.840 to 0.858 (truth 0.85).
   - Without the mirrored runs, the weak arm's gap is -6.89 over its eight other runs; C-r's nine other runs gave -7.17.
3. **C-x against C-r, per arm** (Welch on the per-run gaps, C-x minus C-r):
   - Tiger: main +0.24 [-1.59, +2.08], matched -0.74 [-3.14, +1.66], uniform +1.49 [+0.29, +2.70], weak -51.4 [-238.8, +136.1];
   - the Interactive Tiger: main +5.13 [+0.93, +9.32], known_t +2.24 [-4.90, +9.37].
   - **The episode-set noise.** These intervals leave out the noise of the shared episode set, which every run of a campaign plays. It can be estimated from C-x's per-episode gaps, as the component common to the ten runs. By that estimate, one set of 256 episodes moves an arm's mean gap with a standard deviation of 0.51 (main), 1.75 (matched), 1.19 (uniform), 1.45 (Interactive Tiger main) and 1.80 (known_t).
   - **Counting that noise for both campaigns,** the Interactive Tiger main's +5.13 is 1.79 standard deviations, uniform's +1.49 is 0.84, and every other arm's difference is smaller.
   - **The implementations:** the migration's in-distribution checks found no difference between them (`reports/2026-12-02_rust_migration/compare_ba_pomcp.log`). Those checks include the Interactive Tiger's root decision at b0 under both priors and its particle update.
4. **Our Interactive Tiger gap moved with the episodes.** Our gap to the reference agent is -1.37 (JEPA) and -1.45 (decoder) here, against C-s.2's -3.00 and -2.51. Two things changed: the arms were retrained on the migrated code (C-u.2; C-u.5 found no difference between the implementations' trained agents), and the episodes differ.
   - The same estimate gives our gap an episode-set standard deviation of 1.08 (JEPA) and 1.06 (decoder). That is about 11 and 3 times the half-widths of the seed intervals.
   - The shifts from C-s.2 (1.63 and 1.06) are 1.1 and 0.7 standard deviations of a difference between two sets.
   - On Tiger, the episode-set standard deviation of our gap is 0.05 (JEPA) and 0.04 (decoder), so there the seed intervals hold.
   - **For the paper:** an Interactive Tiger gap to the reference agent measured on one set of 256 episodes, here and in C-s.2, carries about ±2.1 (95%) of episode-set noise that its seed interval does not show. The difference to BA-POMCP, about 24, is not in question.

## C-x and C-s.2, post hoc: the paired gaps with a crossed seeds x episodes interval (2026-12-12, written after both reads on the internal review's advice; `reports/2026-10-19_eval_protocol/paired_crossed_intervals.py` and `.log`)

Every seed of ours and every run of BA-POMCP plays the same 256 paired episodes of simulator seed 11.
- **The registered interval** (Student-t over the per-run means) treats those episodes as fixed.
- **The crossed interval** treats runs and episodes as two crossed random factors: C-q.9's function on the runs x 256 table of per-episode gaps, with Satterthwaite's df.
  - Episodes are independent within a set, so the episode factor has 255 df. The same argument made the crossed seeds x games interval C-v's cited one.
  - Before anything is printed, the script checks that the files reproduce every readout's per-run values.

| Paired gap, per episode | Registered (Student-t over the 10 runs) | Crossed seeds x episodes (post hoc) | SD that one set of 256 adds |
|---|---|---|---|
| Tiger, ours JEPA (C-x) | -0.029 [-0.148, +0.091] | [-0.197, +0.139] | 0.05 |
| Tiger, ours decoder (C-x) | -0.123 [-0.263, +0.016] | [-0.276, +0.029] | 0.04 |
| Tiger, BA-POMCP main / matched / uniform (C-x) | -6.514 / -41.724 / -12.404 | [-7.905, -5.124] / [-45.615, -37.833] / [-14.851, -9.956] | 0.51 / 1.75 / 1.19 |
| Interactive Tiger, ours JEPA (C-x) | -1.373 [-1.469, -1.278] | [-3.509, +0.763] | 1.08 |
| Interactive Tiger, ours decoder (C-x) | -1.449 [-1.831, -1.067] | [-3.567, +0.669] | 1.06 |
| Interactive Tiger, ours JEPA (C-s.2: Python code, other episodes) | -2.999 [-3.085, -2.913] | [-5.536, -0.462] | 1.29 |
| Interactive Tiger, ours decoder (C-s.2) | -2.512 [-2.764, -2.260] | [-4.756, -0.267] | 1.13 |
| Interactive Tiger, BA-POMCP main / known_t (C-x) | -25.285 / -32.573 | [-29.500, -21.070] / [-39.197, -25.950] | 1.45 / 1.81 |

The weak arm's interval is the spread of its runs either way: [-271.99, +46.82].

**Reading.**
- **Tiger:** the crossed intervals of ours are 1.1 and 1.4 times the registered ones, and the reading does not change: neither sweep is shown away from the optimal agent.
- **Interactive Tiger:** on one set of 256 episodes, the planner's gap to the reference agent carries about ±2.1: -1.37 (JEPA) and -1.45 (decoder), 22 and 5.5 times the registered half-widths.
  - **So C-x no longer shows the planner below the reference agent.**
  - C-s.2's gaps, on the Python code's episodes, still exclude 0.
- **Three other sets agree.** The same ten stored JEPA networks read -1.733, -2.999 and -1.086 on three episode sets: C-s.1's analysis episodes with the first benchmark file, C-s.2's paired episodes, and C-u.5's episodes. Their standard deviation over the three is 0.97, in line with the 1.08 that one set adds here.
- **The analysis-episode gaps** (C-s.1 and C-u.2 at both levels, 512 episodes each) keep no per-episode file, so no crossed interval can be printed for them. If their per-episode component is the same, they carry about ±1.5 at level 1.
- **BA-POMCP:** every arm's crossed interval stays far below ours on both domains. The 24-point margin on the Interactive Tiger is not in question.
- **For the paper** (the internal review's advice): cite the Interactive Tiger gaps with the crossed interval and the registered one beside it. Tiger's keep the registered interval, with the crossed one beside it.

## C-z result: two follow-ups of C-w on the canonical Tiger (read once 2026-12-12 11:42; `reports/2026-12-10_review_checks/tiger_decoded_decisions.log` and `tiger_regret_sum_latest.log`; plays on the CPU through `runs/week/cz_cpu_jobs.sh` from 02:01 to 11:41 on 2026-12-12, at commits 813aa44 (C-z.1, JEPA) and 259ff99 (the other three jobs), whose four scripts are those of 813aa44, on code state f89acab)

Every interval is Student-t 95% over the ten training seeds of a sweep unless it is marked crossed. The crossed ones are C-q.9's analysis over runs x episode sets, with Satterthwaite df.

### C-z.1: the decoded-belief agent's decisions on its own histories (C-u.1's 20 runs at `best.pt`, analysis seed 12345, 512 episodes)

- **Checks passed in every run:**
  - the planner-fit probe on the planner's held-out histories reproduces A1's trained decision row, and the decoded agents' paired return gap reproduces A1's;
  - the share of episodes with a decision off argmax reproduces A2's at set 12345;
  - the per-step regrets agree with A2's per-episode sums.
- **The replay (amended):** in every run and for both probes, none of the 51,200 decisions decodes at the replayed latent to another action than the one played (expected count 0). So the replayed cells describe the agent's own decisions.
- **The decoded-belief agent's error rate, as registered: its share of decisions off argmax Q*, on the exact belief, over the T decisions it took per episode:**

  | Probe | Sweep | Decisions off argmax Q* | One-step regret per decision | Episodes with one or more | A1's rate (planner-fit probe, planner's held-out histories, T + 1 beliefs per episode) |
  |---|---|---|---|---|---|
  | MLP | JEPA | 0.0175 [0.0143, 0.0207] | 0.0130 [0.0106, 0.0154] | 0.781 [0.722, 0.840] | 0.00140 [0.00097, 0.00183] |
  | MLP | decoder | 0.0129 [0.0052, 0.0206] | 0.0096 [0.0036, 0.0156] | 0.605 [0.476, 0.735] | 0.00088 [0.00058, 0.00117] |
  | linear | JEPA | 0.164 [0.135, 0.194] | 0.169 [0.125, 0.212] | 1.000 in every run | 0.0165 [0.0134, 0.0196] |
  | linear | decoder | 0.164 [0.139, 0.189] | 0.158 [0.125, 0.191] | 1.000 in every run | 0.0172 [0.0120, 0.0224] |

  - The MLP agents' error rates are 12.5 (JEPA) and 14.7 (decoder) times A1's rate, and the linear agents' are 10.0 and 9.6 times.
  - **Implied by A2, and it holds in every run:** the share of decisions off argmax is at least the share of episodes with one, divided by 100. For the MLP agents the ratio of the means is 2.2 (JEPA) and 2.1 (decoder), so an episode with an error holds about two of them.
  - The decoder sweep's MLP interval is wide because of seed 7 (0.042, against 0.004 to 0.015 in the other nine seeds).
- **The difference from A1's cell to the agent's own,** in both orders, as registered (no shares). It is given for the suboptimal-decision rate, counted by error_bounds over the T + 1 beliefs at the replayed latents:

  | Probe | Sweep | Total | Probe first: probe, then histories | Histories first: histories, then probe | Interaction |
  |---|---|---|---|---|---|
  | MLP | JEPA | +0.01612 | +0.01297, +0.00315 | +0.00229, +0.01383 | -0.00086 [-0.00136, -0.00037] |
  | MLP | decoder | +0.01204 | +0.01019, +0.00185 | +0.00163, +0.01041 | -0.00022 [-0.00067, +0.00023] |
  | linear | JEPA | +0.14794 | +0.11349, +0.03445 | +0.02906, +0.11888 | -0.00539 [-0.01831, +0.00753] |
  | linear | decoder | +0.14699 | +0.11673, +0.03025 | +0.03303, +0.11396 | +0.00277 [-0.01185, +0.01740] |

  - In both orders and in all four rows, the probe step is the larger one, 3.3 to 6.4 times the histories step.
  - The probe fitted on random histories already errs at 0.0144 (JEPA) and 0.0111 (decoder) on the planner's held-out histories, against 0.0007 and 0.0004 on random held-out histories.
  - The planner-fit probe shows the mirror image: on random held-out histories it errs at 0.0067 and 0.0075, against 0.0014 and 0.0009 on the planner's.
  - Other metrics (log):
    - For the MLP probe, the probe step is also the larger in both orders for the one-step regret, the value error and the belief L1.
    - For the linear probe it is the larger for the one-step regret. For the value error and the belief L1, which step is larger depends on the order.
  - The interaction's interval excludes zero in 10 of the 16 rows (four metrics x two probes x two sweeps; log):
    - for the decision rate, in the JEPA MLP row only;
    - for the one-step regret, in the JEPA MLP, JEPA linear and decoder linear rows;
    - for the value error, in all four rows;
    - for the belief L1, in the JEPA MLP and decoder linear rows.
- **Reading, as registered:**
  - The decoded-belief agent's share of decisions off argmax is its error rate and the number to cite: 1.75% (JEPA) and 1.29% (decoder) of its decisions with the MLP probe, and 16.4% in both sweeps with the linear probe.
  - A1's rates (0.14% and 0.088%) describe the planner-fit probe on the planner's held-out histories: the probe, not the agent whose return gap is reported.
  - For the decision rate, the difference lies mostly in the probe and in small part in the agent's own histories, in both orders. It is not split into shares.
- **Cost:** 11.7 (JEPA) and 11.5 (decoder) minutes per run on one CPU thread, against the registered estimate of 5 to 9. The readout took 7 s.

### C-z.2: A2's regret sum at the last checkpoint (A3's 20 last-checkpoint runs at collection 40, five episode sets of 512)

- **Checks passed:**
  - every last-checkpoint row is at collection 40;
  - in the seven runs whose `best.pt` is also collection 40 (JEPA seeds 3, 4, 6 and 9; decoder seeds 3, 4 and 9), every value of every agent on every set equals A2's exactly;
  - the identity check, with largest |z| 2.42 (JEPA's decoded linear agent) and 2.37 (the decoder's decoded MLP agent);
  - the backup check of the certified value set, to 1.4e-14 at 1,027 beliefs, printed once per job in the play log (`runs/interpretability/review_checks/cz2_play.log`), not in the readout's log.
- **Each agent minus the optimal agent, at the last checkpoint and at `best.pt`.**
  - The values are regret sums, crossed.
  - The loss bound is the one-sided 95% upper confidence bound on the loss per episode, Student-t over the per-seed means over the sets (df 9). The crossed bound equals it within 0.001 in every row.

  | Agent | Sweep | Last checkpoint | Loss bound, last | Loss bound, `best.pt` (A2) | Last minus best (crossed) |
  |---|---|---|---|---|---|
  | learned planner | JEPA | -0.008 [-0.018, +0.002] | 0.016 | 0.309 | +0.127 [-0.091, +0.344] |
  | learned planner | decoder | -0.020 [-0.040, +0.001] | 0.036 | 0.042 | +0.006 [-0.007, +0.018] |
  | decoded MLP | JEPA | -0.360 [-0.464, -0.257] | 0.444 | 0.336 | -0.062 [-0.162, +0.039] |
  | decoded MLP | decoder | -0.250 [-0.338, -0.161] | 0.322 | 0.412 | +0.034 [-0.040, +0.108] |
  | decoded linear | JEPA | -3.202 [-3.841, -2.564] | 3.720 | 4.579 | +0.530 [-0.299, +1.359] |
  | decoded linear | decoder | -4.279 [-5.384, -3.174] | 5.174 | 4.933 | -0.135 [-0.566, +0.297] |

  - **Last minus best is exactly 0 by construction** in the seven runs named under the checks, so its intervals rest on six JEPA runs and seven decoder runs.
  - In the JEPA sweep, the learned planner's last minus best is +0.962 in seed 7 and +0.239 in seed 8, whose `best.pt` are collections 15 and 25. In the other eight seeds it lies between -0.034 and +0.053.
  - **The paired return gaps** are printed beside each row in the log.
    - As in A2, their crossed intervals are 6 to 11 times wider for the planners and the decoded MLP agents.
    - Two of those beside rows are degenerate: the decoder sweep's last minus best for the decoded MLP agent (Satterthwaite df 0.2, an interval of +/-1416) and for the learned planner (df 0.4, +/-14.6).
    - In both, the two variance components are estimated at 0, and the moment combination, with its subtracted residual term, leaves almost no df. Their per-set Student-t intervals, printed beside them, all contain zero.
    - The cited regret-sum rows have df 9.0 to 9.1.
- **Against A3 on set 12345** (post hoc reconciliation of two read files, no new run, on the internal review's question):
  - The learned planner's paired gap at the last checkpoint is -0.070 (JEPA) and -0.061 (decoder) here, against A3's -0.055 and -0.089.
  - A3 analysed on the GPU; C-z.2 replays on the CPU, with the same streams.
  - The optimal agent's returns are equal on the two devices in all 20 runs, so the episodes are the same.
  - The planner's mean return differs in 6 JEPA and 7 decoder runs, by at most 0.12 and 0.29. Its float32 search rounds differently on the two devices, which flips decisions at near ties. The planners leave argmax Q* in 2.4% and 9.1% of their episodes at the last checkpoint.
- **Descriptive:** the share of episodes with at least one step off argmax Q* at the last checkpoint:
  - 0.024 (JEPA) and 0.091 (decoder) for the learned planners, against A2's 0.14 and 0.11 at `best.pt`;
  - 0.80 and 0.58 for the decoded MLP agents;
  - 1.00 for the linear ones.
- **Reading, as registered:**
  - At the last checkpoint, the learned planner loses at most 0.016 per episode to the optimal agent in the JEPA sweep, and at most 0.036 in the decoder sweep (one-sided 95% upper confidence bounds). That is 0.08% and 0.19% of V*(b0) = 19.37.
    - These are bounds on a loss. No margin was fixed, so there is no equivalence claim.
  - Last minus best contains zero for every agent in both sweeps. So `best.pt`'s selection does not change the planner's distance from the optimal agent detectably, which agrees with A3.
  - The JEPA bound at `best.pt` (0.309) is about 19 times the bound at the last checkpoint. Most of it comes from seed 7's early `best.pt`, A3's selection effect.
- **Cost:** 2.8 (JEPA) and 2.9 (decoder) minutes per run and set on one CPU thread, plus 2.9 and 3.2 minutes per probe fit, against the registered estimate of 1.6 to 2.1 plus a fit. The readout took 3 s.

## C-aa result: A13, the Interactive Tiger agents' value by a regret sum against the best growl counter (read once 2026-12-12 22:29; `reports/2026-12-10_review_checks/itiger_counter_regret_sum.log`; references and plays on the CPU through `runs/week/caa_cpu_jobs.sh` from 11:24 to 22:27 on 2026-12-12, at commit 443eef7 on code state f89acab; C-u.2's four arms, forty runs at `best.pt`): THE DECODER ARM'S DECODED-BELIEF AGENT IS ABOVE THE COUNTER AT BOTH LEVELS; THE PLANNERS ARE AT OR JUST BELOW IT

Every interval is crossed over runs x episodes (Satterthwaite df), the one registered for citation on the Interactive Tiger, unless it is marked Student-t (over the ten runs). Set A is C-u.2's 512 analysis episodes (both levels); set B is C-x's 256 paired episodes (level 1).

- **Checks passed** (each raises; the readout exited 0):
  - the reference agent reproduces C-u.2's reports on set A and the paired files on set B; the counter reproduces A8's node-blind return;
  - the counter's evaluation residual is 7.1e-14 (level 1) and 5.7e-14 (level 2); V^c(b0) = 15.3567 and 12.2262;
  - the identity |mean(G - X)| within 5 standard errors in every agent, run and set: the largest |z| is 2.18 (level 2, decoder arm, decoded MLP agent), and 1.55 or less elsewhere.
- **The A9 row** (decoder arm, level 2, set A, decoded MLP agent minus the counter, regret sum): **+0.550 [+0.393, +0.708]** (df 58; Student-t +0.440 to +0.661). The interval is above 0.
  - The same agent is above the counter at level 1 too: +0.535 [+0.409, +0.661] (set A) and +0.485 [+0.315, +0.655] (set B).
  - It leaves the counter's action at 5.6% of steps (level 2) and 1.5% to 1.6% (level 1), in 99.8% and about 80% of episodes.
  - The JEPA arm's decoded MLP agent is not: -1.238 [-1.957, -0.519] at level 1 (set A), -0.197 [-0.582, +0.188] at level 2; its per-run loss L - E[Y] spreads from 0.98 to 3.92 at level 1.
- **The learned planners against the counter** (regret sum, set A): JEPA -0.036 [-0.057, -0.014] (level 1) and -0.033 [-0.086, +0.021] (level 2); decoder -0.095 [-0.209, +0.020] and -0.075 [-0.178, +0.029]. Set B at level 1: JEPA -0.032 [-0.055, -0.008], decoder -0.079 [-0.183, +0.024]. They leave the counter's action at 0.05% to 0.13% (JEPA) and 0.46% to 1.83% (decoder) of steps.
- **Each agent minus the reference agent on the window** (set A; regret sum, with the plain return's crossed interval beside it):

  | Level | Agent | Arm | Regret sum | Plain return |
  |---|---|---|---|---|
  | 1 | planner | JEPA | -1.354 [-1.508, -1.200] | -1.057 [-2.548, +0.434] |
  | 1 | planner | decoder | -1.412 [-1.594, -1.231] | -1.133 [-2.537, +0.270] |
  | 1 | decoded MLP | JEPA | -2.556 [-3.277, -1.835] | -2.508 [-4.120, -0.897] |
  | 1 | decoded MLP | decoder | -0.783 [-0.891, -0.674] | -0.766 [-1.789, +0.257] |
  | 2 | planner | JEPA | -1.208 [-1.377, -1.039] | -1.573 [-3.243, +0.097] |
  | 2 | planner | decoder | -1.251 [-1.429, -1.072] | -1.629 [-3.032, -0.225] |
  | 2 | decoded MLP | JEPA | -1.372 [-1.767, -0.978] | -1.972 [-3.301, -0.643] |
  | 2 | decoded MLP | decoder | -0.626 [-0.761, -0.490] | -0.551 [-1.450, +0.348] |

  On set B (level 1) the planners' regret-sum gaps are -1.215 [-1.411, -1.019] (JEPA) and -1.262 [-1.473, -1.051] (decoder).
- **The composite's certified loss to the optimum** (one-sided 95% lower bounds, crossed; the agent for the 100-step window, then the counter): planners at least 1.214 (JEPA) and 1.198 (decoder) at level 1, set A (1.208 and 1.190 on set B), and 1.025 and 1.026 at level 2. Decoded MLP agents: JEPA at least 1.850 (level 1) and 0.918 (level 2); decoder at least 0.555 and 0.352. The upper ends add the bracket's width (level 1 at most 4.366 for the JEPA planner; level 2 at most 2.108).
- **Expectations:**
  - E1 holds: for the JEPA planners the regret sum's per-episode sd of "agent minus reference agent" is 1.786 against 17.247 for the plain gap (level 1, set A), 1.610 against 17.537 (set B) and 1.954 against 19.399 (level 2), about a tenth.
  - E2 holds: the planners' composites lose at least 1.19 to 1.21 at level 1 and 1.03 at level 2, against "about 1.1 and 1.0".
  - E3 stated no sign; the decoder arm's row is above 0.
- **Reading, as registered:**
  - With the episode-set noise removed, every learned planner is resolved below the reference agent at both levels (every regret-sum interval excludes 0; the plain-return intervals beside them contain 0 in five of the six planner rows, all but the level-2 decoder planner), and its composite loses at least about 1.2 (level 1) and 1.0 (level 2) to the optimum. The planners are at the counter's value or just below it.
  - A9: the decoder arm's decoded-belief agent beats the node-blind counter at level 2 by +0.550 [+0.393, +0.708]. The registered reading is that the latent's information about agent j is usable, and A9 asks why the planner does not use it. A9 goes to the user with this evidence. A8's +0.681 (plain return, set A) is supported in sign; its size by the regret sum is +0.550.
  - The decoded agent acts on the certified lower-bound sets of the benchmark file (argmax of the per-action parts of L on the decoded belief); it is an agent with an exact planner on a decoded belief, not the learned planner. The JEPA arm's decoded agent does not beat the counter, so the statement is about the decoder arm's latent.
  - The certificate is about the composite; the agent's own infinite-horizon value differs by gamma^T E[W_T - V^c(b_T, n_T)] (gamma^T = 0.0059), not bounded here.
- **Descriptive (not checked):** the CPU replay's mean returns on set A differ from the GPU reports by at most 0.16 (level 1) and 0.45 (level 2) for the decoder planners and 0.10 for the JEPA planners (near-tie flips, as in C-z.2), and by up to 2.7 for the decoded agents, which are fresh draws of the fit set (registration).
- **Cost (C-aa):** 12.3 minutes per run at either level on one CPU thread, 8.2 CPU-hours for the 40 runs, against the registered 9 to 12 (level 1) and 6 to 9 (level 2) minutes and 5 to 7 CPU-hours; the runner took 11.1 h of wall time, including its wait for C-z and an ipomcp PAUSE. The readout took about 1 minute.

## C-ab result: the canonical Tiger's decoded-belief agent with a probe fitted on random and planner histories (read once 2026-12-13 01:27; `reports/2026-12-10_review_checks/tiger_mixed_probe.log`; plays on the CPU through `runs/week/cab_cpu_jobs.sh` from 22:28 on 2026-12-12 to 01:25 on 2026-12-13, recorded at commits 40f4af8 (JEPA) and b1064cd (decoder), whose script, `src/`, `rust/` and `conf/` are those of 5a9d231, on code state f89acab): E1, E2 AND E3 HOLD; WITH THE MIXED PROBE THE DECODED-BELIEF AGENT LOSES AT MOST 0.076 (JEPA) AND 0.054 (DECODER) PER EPISODE

Every interval is Student-t 95% over the per-seed means over A2's five episode sets (df 9) unless it is marked crossed (runs x sets, Satterthwaite df) or per set.

- **Checks passed** in every run of both sweeps: A2's optimal agent and random-fit linear agent reproduced on every set, C-z.1's linear decision cells reproduced on both held-out histories, and the identity check with largest |z| 2.42 (JEPA, random-fit linear agent) and 1.4 for the mixed MLP agents.
- **The mixed decoded MLP agent minus the optimal agent** (regret sum, cited; crossed beside):

  | Sweep | Mixed MLP agent | Loss bound, mixed | Loss bound, random fit (A2) | Mixed minus random |
  |---|---|---|---|---|
  | JEPA | -0.060 [-0.080, -0.041] (crossed same) | 0.076 | 0.336 | +0.238 [+0.195, +0.282] |
  | decoder | -0.042 [-0.056, -0.028] (crossed [-0.056, -0.027]) | 0.054 | 0.412 | +0.242 [+0.093, +0.390] |

  - The loss bounds are one-sided 95% upper confidence bounds on the loss per episode; the crossed bounds are equal to three decimals. No equivalence claim (no margin was fixed).
  - Mixed minus random is positive in every one of the ten seeds of both sweeps (per-seed means 0.148 to 0.351, JEPA; 0.094 to 0.811, decoder) and on every set.
  - The paired return gaps, beside: mixed minus optimal -0.215 (JEPA) and -0.185 (decoder) by the per-seed interval, with crossed intervals [-0.505, +0.075] and [-0.373, +0.002]; mixed minus random +0.310 and +0.265, crossed [-0.258, +0.879] and [-0.563, +1.094]. On set 20261129 the paired gap of mixed minus random is negative in both sweeps (-0.279 and -0.880) while the regret sum is +0.245 and +0.255: the episode-set effect again.
- **Decisions on set 12345** (C-z.1's quantities): the mixed MLP agent leaves argmax Q* at 0.291% [0.184, 0.398] (JEPA) and 0.188% [0.128, 0.248] (decoder) of its decisions, against the random-fit agent's 1.749% and 1.291%. That is 6.0 and 6.9 times fewer. Episodes with one or more such decisions: 21.5% and 14.6%, against 78.1% and 60.5%. Over all five sets the mixed rates are 0.313% and 0.206%.
- **The probe table** (MLP, suboptimal-decision rate on held-out histories):
  - planner histories: mixed 0.00256 (JEPA) and 0.00169 (decoder); planner fit 0.00140 and 0.00088; random fit 0.01437 and 0.01106;
  - random histories: mixed 0.00037 and 0.00028; random fit 0.00071 and 0.00040; planner fit 0.00674 and 0.00753.
  - The mixed probe's belief L1 error is above the single-distribution fit's on that fit's own histories (0.0048 against 0.0038 on random histories, JEPA), and its decision rate is below the random fit's there.
- **The linear probe** (no expectation): the mixed decoded linear agent loses -1.475 [-1.680, -1.269] (JEPA) and -1.575 [-1.895, -1.256] (decoder), bounds 1.641 and 1.835 against A2's 4.579 and 4.933; mixed minus random +2.258 [+1.251, +3.265] and +2.569 [+1.771, +3.367]. It still leaves argmax at 8.1% and 7.4% of decisions, in almost every episode.
- **Expectations:**
  - E1 holds: mixed minus random by the regret sum is above 0 in both sweeps.
  - E2 holds: 0.291% and 0.188% are below half of 1.75% and 1.29% (0.875% and 0.645%).
  - E3 holds in both sweeps: on the planner histories 0.00256 <= 2 x 0.0014 and 0.00169 <= 2 x 0.0009 (narrowly), and on the random histories 0.00037 <= 2 x 0.0007 and 0.00028 <= 2 x 0.0004.
- **Reading, as registered:**
  - The decoded-belief agent with a probe fitted on both distributions loses at most 0.076 (JEPA) and 0.054 (decoder) per episode to the optimal agent (one-sided 95%), 0.39% and 0.28% of V*(b0) = 19.37. A probe bounds what the latent supports from one side, so the representation's cost on the canonical Tiger is at most these.
  - Mixed minus random is above 0, so the fit set accounts for most of the random-fit agent's loss (+0.238 of A2's -0.299 for JEPA, +0.242 of -0.284 for the decoder). The paper reports the decoded-belief agent with both probes and does not present the random-fit agent's loss as the representation's cost.
- **Cost:** 9.8 (JEPA) and 7.9 (decoder) minutes per run on one CPU thread, 2.9 CPU-hours for the 20 runs, against the registered 3 to 4. The readout took about 1 minute.

## C-v result: the held-out Wumpus results on the migrated code, crossed over ten training seeds x five analysis sets (read once 2026-12-14 16:04; `reports/2026-12-02_rust_migration/wumpus_rerun_readout.log`; stages m0, 2026-12-11 13:22 to 2026-12-12 19:30, and m1, 2026-12-12 19:43 to 2026-12-14 16:03, at commits 2ad2e9f and 40f4af8 on code state f89acab, extension b0aab374f24cb0f0, blocking launches; no driver-fault rerun): EPR'S GAIN AND THE BASELINE GAP HOLD ON EVERY SEED; THE SEARCH BUDGET MATTERS FROM 1 TO 50 SIMULATIONS; C-v.5 FINDS FOUR DISCREPANCIES WITH C-o, SO THE RERUN'S NUMBERS ARE NOT USED UNTIL THEY ARE LOOKED INTO

Unless marked otherwise, every interval is the registered one to cite: crossed over training seeds x games (10 x 2,560 games per agent), with Satterthwaite df. The agents played once per set get Student-t over their 2,560 games. The log prints beside each one the crossed interval over seeds x sets, the crossed bootstrap and the per-set Student-t intervals.

- **Checks passed:** the readout printed only after every registered exact check had passed: the heuristic and random rows at both checkpoints, the set and checkpoint of every report, the budget recorded in every EPR and low-budget file, equal rows where `best.pt` and the last checkpoint are the same collection (8 of 10 seeds), and the pairing of the exact-belief planners and the baseline with the sweep's games.
- **References** (per game): random -404.7 [-427.1, -382.3]; the heuristic (risk 0.4) 571.7 [554.3, 589.2]; the exact-belief planner 504.5 [486.9, 522.1] at 1000 simulations and 344.7 [327.4, 362.1] at 50.
- **C-v.1, the recipe** (`best.pt`):
  - return **+241.8 [+214.8, +268.7]** (df 18.7; per-seed means 185.6 to 286.9); won 34% [31, 36], died 3% [1, 4], unfinished 64% [60, 67];
  - minus the heuristic -330.0 [-357.0, -302.9]; minus the exact-belief planner at 1000 simulations -262.7 [-289.3, -236.1]; minus the exact-belief planner at the equal budget of 50 simulations -103.0 [-129.6, -76.3].
- **C-v.2, the model-free baseline:** the recipe minus the baseline is **+178.7 [+148.9, +208.6]**, positive on every seed (+117.7 to +236.4). The baseline returns +63.1 [+50.7, +75.5] (best network) and +66.9 [+55.9, +77.9] (final network).
- **C-v.3, EPR** (the exact one-step model in the learned planner's tree):
  - EPR minus the learned planner is **+197.3 [+173.1, +221.5]**, positive on 10 of 10 seeds on set 1 and on 10 of 10 over the five sets. On set 1 it is +198.7 [+176.3, +221.1] (Student-t over seeds). **C-o.3's prediction holds.** EPR dies in no game.
  - EPR minus the exact-belief planner at 50 simulations is **+94.3 [+76.6, +112.0]**. Both search the exact model at the same budget. They differ in the leaf (the learned value against the full-information bound) and in that the exact planner knows the steps left.
- **The search budget:**
  - the recipe at 50 simulations minus itself at 1 is **+114.4 [+75.5, +153.4]**. By the registered reading, the interval excludes zero, so the paper does not say that the search budget makes no difference;
  - 50 minus 10 is +14.4 [-2.3, +31.1], which contains zero.
- **The last checkpoint:** it returns +242.6 [+210.6, +274.5]. Last minus `best.pt` is +0.8 [-14.1, +15.7]: it is 0 on the 8 seeds where the two are the same collection, +47.9 on seed 7 and -40.1 on seed 13.
- **C-v.4, the probes on set 1** (MLP, `best.pt`, Student-t over seeds):
  - random histories: cell 76.5% [74.0, 79.1], heading 84.3% [82.7, 85.8], pit error 0.0614 [0.0592, 0.0636] (constant predictors: median 0.0755, mean 0.0868);
  - agent histories: cell 86.6% [84.5, 88.6], heading 90.8% [89.1, 92.5], pit error 0.0467 [0.0417, 0.0518].
  - Latest minus best contains zero for every probe.
- **C-v.5, rerun minus stored, set 1** (Welch 95% over the per-seed values; no multiplicity correction, as registered). **Four of the twelve intervals exclude zero:**
  - won rate +4.1 points [+0.8, +7.3] (p = 0.017);
  - recipe minus the heuristic +39.6 [+6.8, +72.4] (p = 0.021);
  - recipe minus the exact-belief planner +35.6 [+2.7, +68.4] (p = 0.035);
  - the pit-hazard probe's error on agent histories +0.010 [+0.003, +0.016] (p = 0.005).
  - The other eight contain zero: died rate, the baseline gap (+38.8 [-5.0, +82.5]), EPR's gain (+18.6 [-14.2, +51.5]), and five probes. EPR's deaths are 0 in both designs.
  - The references on set 1 are close to the stored ones (heuristic 577.3 against 579.9; exact-belief planner 495.4 against 493.9). The three return-side discrepancies say the same thing: on the migrated code the recipe plays better, about +37 per game against the references (return on set 1: 240.0 rerun, 203.0 stored).
- **Reading, as registered:**
  - C-o.3's prediction holds. EPR's gain, the baseline gap and the probes reproduce C-o within their intervals.
  - **The rerun's return and its gaps to the references are not used until the discrepancies are looked into** ("an interval that excludes zero is reported as a discrepancy and looked into before the rerun's number is used").
  - Twelve independent tests at 5% would give about 0.6 false discrepancies on average. The tests are not independent: the three return-side ones share the recipe's per-seed returns and are one effect seen three ways. The probe one is a second effect.
  - What the investigation is, and what the paper cites meanwhile, is for the user and the internal review to decide.
- **Learning curves** (descriptive; mean of the ten seeds over 128 evaluation games): the recipe rises from -21 at collection 5 to 241 at collection 100. The baseline's mean fluctuates between 22 and 86 from collection 35 and ends at 80.
- **Cost:** m0 took 30.1 h and m1 44.3 h of wall time, against the registered 40 and 43 GPU-hours. m0's time includes a PAUSE of 5 min. m1's includes an ipomcp PAUSE of 14 min and its memory-gate waits. The read took under a minute on one CPU thread.

## C-v.5 looked into, POST HOC (2026-12-21; stored files only, no run; `reports/2026-12-02_rust_migration/cv5_game_draw.py`, `cv5_game_draw.log`): THE DRAW OF THE GAMES CAN ACCOUNT FOR THE RETURN-SIDE DISCREPANCIES, BUT ONLY JUST; C-v.6 IS THE DIRECT TEST

- **What the registered test leaves out.** C-v.5 compares the ten per-seed means of each design by Welch's test. All ten networks of a design play the same 512 games, and the two designs' games of analysis seed 20261019 are different draws (the heuristic's returns correlate +0.02 across them). A draw that suits the recipe moves all ten means together, and the spread over seeds cannot show that. By C-v's own crossed model, the 5% test flags the return, the won rate and the gaps to the two references with a probability of 22 to 24% when nothing but the two draws is at work.
- **With the draw of the games in the interval** (crossed over seeds x games in each design, the two variances added, 95%), every interval contains zero:

  | rerun minus stored, per game | set 1 of each | the rerun's five sets minus the stored set |
  |---|---|---|
  | return | +37.1 [-15.2, +89.3] | +38.8 [-6.2, +83.8] |
  | won rate, points | +4.1 [-1.3, +9.4] | +4.4 [-0.2, +9.1] |
  | minus the heuristic | +39.6 [-15.9, +95.1] | +46.9 [-1.3, +95.2] |
  | minus the exact-belief planner | +35.6 [-16.9, +88.0] | +28.2 [-17.4, +73.8] |
  | minus the model-free baseline | +38.8 [-12.6, +90.2] | +35.7 [-11.9, +83.4] |
  | EPR minus the recipe | +18.6 [-24.3, +61.6] | +17.2 [-21.7, +56.2] |

- **The references' equal scores carry some weight against this.** Each reference scores almost the same on the two sets 1 (the heuristic 577.3 and 579.9, the exact-belief planner 495.4 and 493.9), and a game's result for the recipe correlates 0.55 to 0.65 with its result for a reference. With both references as covariates the return's difference is +36.8 [-7.4, +80.9] on set 1 (p = 0.10) and +35.4 [-5.6, +76.3] with the rerun's five sets (p = 0.09). The second is the sharpest comparison the stored files allow.
- **The pit probe on the agents' own histories.** The rerun's networks finish their games sooner and leave fewer states (8,860 to 10,373 per network against 9,519 to 11,004). With the number of states as a covariate over the twenty networks, the rerun's part of the error is +0.003 [-0.004, +0.011] instead of +0.010 [+0.003, +0.016]. Dividing by the constant predictor's error does not remove it (p = 0.014). The number of states is itself a result of the networks, so this says what the discrepancy goes with, not what causes it.
- **The selected checkpoint.** `best.pt` is the last retrain in 8 of the 10 rerun networks and 6 of the 10 stored ones, and those fourteen return more (+52.4 [+25.8, +79.1], seeds only). Within a run the last retrain is not better than the earlier selected checkpoint: -35.7, +61.8 and +11.5 on stored seeds 7, 8 and 9 (C-d), +47.9 and -40.1 on rerun seeds 7 and 13. So the runs differ, not the checkpoints.
- **What did not change in the migration:** `src/ipomdp/training/`, `src/ipomdp/models/`, `interpretability/wumpus_latents.py` and `experiments/wumpus.py` are the same files in both code states. The simulator's random streams, the planner's and the exact filter's implementations differ.
- **Reading.** Nothing here shows that the migrated code trains better networks, and nothing excludes it: a difference of up to about 75 to 90 per game stays possible. The rerun's return and its reference gaps stay on hold until C-v.6 is read.

## Change log
Any change after the first held-out read is logged here with its date and reason. A change makes the claims it affects exploratory.

- No change to any claim. Operational note: held-out training seed 7 was aborted at collection 19 on 2026-10-19 by the VRAM guardrail (a diagnostic job beside it, not a property of the recipe). Before any held-out read it was moved to `runs/wumpus/heldout_seed7_aborted_20261019` and retrained from scratch with the identical command (training is deterministic per seed).
- Operational note (2026-11-02): C-e arm 2 (`abl_noretrain`) training seed 5 was aborted at collection 20 on 2026-11-01 22:31 by the VRAM guardrail (an unrelated process on the GPU took ~12 GB during the run; not a property of the arm). Before any read of the arm it was moved to `runs/wumpus/abl_noretrain_aborted_20261101` and the arm restarts from scratch with the identical command (training is deterministic per seed).
- Correction (2026-11-14, no claim affected): the model-free baseline takes 96 x 192 = 18,432 optimiser updates, not 19,200 as C-c and C-f state. It does not train during the 4 warm-up collections; the recipe does. The baseline's header (`recurrent_dqn.py` section 2) is corrected. The paper already gives 18,432.
- Extension (2026-11-27, ordered as W11 by the submission audit on 2026-11-15; registered as C-o before any run on training seeds 10-14): the held-out set gains training seeds 10-14 for the frozen recipe. No claim of seeds 5-9 changes; their values stay as read, and the ten-seed values are reported beside them.
- Addition (2026-11-29): C-s (E1, the learned agent on the nested Interactive Tiger, four arms) is registered before any run of its seeds; it adds a domain to the protocol and changes no earlier claim.
- Addition (2026-11-29, post hoc; decided 2026-11-29, after C-o was read): C-t re-scores the held-out Wumpus probes with the selected-iterate MLP fit beside the stored last-iterate fit. No number of C-a to C-o is changed; the probe rows of C-b and C-o.4 stay as read, and C-t's rows are reported beside them, labelled by fit.
- Cancellation (2026-12-02, before they started): C-s arms 3 and 4 (level 2, JEPA and decoder) and C-t are not run on this code. The code base moves to a new implementation and the experiments are run again on it; their registrations stand for that rerun unless amended there. C-s arm 1 (level 1, JEPA) is read; arm 2 (level 1, decoder) has finished training and analysis and is not read; C-s.5 and the level-2 cut rule are therefore not read.
- Read (2026-12-03 01:51): C-s arm 2 (level 1, decoder) and C-s.5 at level 1 were read once with their registered readouts, on the code of 309817b (the last commit of the Python implementation), before any change of the code; "C-s result, level 1 decoder" above. No other claim changes.
- Addition (2026-12-11): C-w registers five checks of results already read (a probe control, a regret-sum estimator and the last checkpoint on the canonical Tiger, the learned value at the Wumpus gold on development seeds, two references without a model of the other agent on the Interactive Tiger folds, with the learned planner's decisions set against them), before any of them ran on its data. They add rows beside C-q.1, C-u.1, C-u.2 and C-u.4 and change no number of those items. C-x registers the BA-POMCP campaign of C-r on the migrated code with its published settings, before any run of it there; C-r stays as read, and its annotation of 2026-12-11 now records that the hold of 2026-12-09 was lifted that day (wording only).
- Addition (2026-12-11, before A2's second job): C-w's scope rule for A2 is applied. Its first registered job, `rust_tiger_jepa` seed 0 on set 12345 at the full size, took 268 s on one thread (the probe fit and one set, beside one GPU process on the same two CPUs), under 10 minutes, so A2 covers both sweeps; its readout is `readout --sweeps rust_tiger_jepa,rust_tiger_decoder`. The job's built-in checks passed (the backup check to 1.4e-14 at 1,027 beliefs).
- Addition (2026-12-11): C-v registers the held-out Wumpus rerun on the migrated code, crossed over five analysis sets (20261019 and four new ones) with the last checkpoint beside `best.pt`, before any run on a held-out training seed or a held-out analysis set with the migrated code. The development stages l1 and l2 ran every new tool end to end first (development seeds and sets only); C-v's cost line holds their times.
- Addition (2026-12-11): C-y registers the tuned arms of BA-POMCP beside C-x's published arms, before any run of C-x on the migrated code. The constant and the budget are chosen on a grid with development runs and a development episode set, within the outline C-x fixed. N = 50, our planner's budget, is in the grid, with a tuned arm at that budget (the internal review's comment of 2026-12-11).
- Addition (2026-12-11): C-z registers two follow-ups of C-w on the canonical Tiger, proposed by the internal review after A1 and A2 were read and ordered on the ruling of that day: the decoded-belief agent's decisions on its own histories, split by probe and histories (C-z.1), and A2's regret sum at the last checkpoint with last minus best (C-z.2). Both were registered before any run at any size.
- Addition (2026-12-11 21:41, before any C-z run): C-z is amended on four comments of the internal review on its registered text. C-z.2 prints one-sided 95% upper confidence bounds on the loss to the optimal agent and states that it supports no equivalence claim, since no margin was fixed in advance. Its last minus best names the runs that are exact zeros by construction. C-z.1 cites the agent's own count of decisions off argmax as its error rate, prints whether the replay reproduces the agent's decisions, and splits the difference from A1 into the probe and the histories in both orders with the interaction, giving no shares.
- Addition (2026-12-12, post hoc; after C-x and C-s.2 were read): the paired gaps of C-x and C-s.2 are printed with a crossed seeds x episodes interval beside the registered one (`paired_crossed_intervals.py`; section "C-x and C-s.2, post hoc"). No registered number changes.
- Addition (2026-12-12): C-aa registers A13 (ordered on the ruling of that day): the Interactive Tiger agents' value by a regret sum against the best growl counter, on C-u.2's analysis episodes at both levels and C-x's paired episodes at level 1. It was registered before any run of a learned agent at any size.
- Addition (2026-12-12): C-ab registers the canonical Tiger's decoded-belief agent with a probe fitted on random and planner histories (proposed by the internal review once C-z was read, and ordered on the ruling of that day), on C-u.1's runs at `best.pt` and A2's five episode sets. It was registered before any run of the registered size, and it changes no earlier claim.
- Addition (2026-12-21, post hoc; after C-v was read): C-v.5's four discrepancies are looked into from the stored files (section "C-v.5 looked into"), and C-v.6 registers the direct test, before its first run. No registered number changes; C-v's return and reference gaps stay on hold until C-v.6 is read.
- Amendment (2026-12-21, before any run of C-y): C-y takes four comments of the internal review of 2026-12-12: the crossed interval as the cited one and as the basis of the advantage reading, the exact grid, the exploration constant in the agent's saved state with its test, and the number of workers. No run and no code of C-y existed.
- Addition (2026-12-21): C-ac registers the declined-decision analysis on C-v's held-out runs, and C-ad the model-free baseline at ten times its interaction, both before any of their runs.
- Amendment (2026-12-21, before any run of C-ad): the readings of C-ad take the tenfold run's final network beside its `best.pt`, and the recipe must return more than both. The item now says why the replay capacity stays, and what that leaves untested. The readout has the added rows and was rehearsed again on synthetic files.
- Note (2026-12-21): the training times reported as C-s.6 (the sweep's marker) are about 8 to 10% too short. `sweep.py` takes them from the monotonic clock, which ran slow on this machine: in the 27 runs checked, of 2026-11-27 to 2026-12-12, the marker is 0.90 to 0.93 of the calendar time between the run's configuration file and the marker itself. (On 2026-12-21 the same clock ran 10% fast.) Only these cost entries are affected. No result or budget in this file depends on a clock: budgets are numbers of games, updates or simulations, and the code reads a clock only for its progress and cost records and for the wait of the temperature guard.
- Addition (2026-12-21): C-ae registers the frozen-filter control on Tiger and Interactive Tiger level 1, and C-af the self-prediction arm without a stop-gradient on level 1, both before their code is in `src/` and before any of their runs.

## Deviations and post hoc analyses (submission audit, 2026-11-14)
Found by the audit in `reports/2026-11-14_submission_audit/` (`AUDIT_LOG.md`; every number below is recomputed from the per-game files by `ledger.py`, table in `statistics.md`). Nothing above this section was edited.

- **The interval the paper cites (deviation from "Statistics", item 3).** The registered interval is the hierarchical bootstrap. Two defects make it too narrow, so the paper now gives the Student-t 95% interval on the per-seed means (for a gap: on the per-seed means of the paired per-game differences) as its main interval and the registered one beside it, marked as such.
  1. It is a percentile bootstrap over 5 seed clusters. Its seed part is narrower than the Student-t interval by about sqrt(4/5) x 1.96 / 2.78 = 0.63.
  2. Every seed is analysed on the same 512 games, a crossed design, but the games are redrawn independently for every drawn seed. For an agent played once per analysis seed (exact-belief planner, heuristic, random) the row is the same for every seed and the interval is sqrt(5) too narrow. `aggregate.py` section 7 adds `crossed_bootstrap` (seeds and one set of games per resample); `hierarchical_bootstrap` is unchanged, so every readout above reproduces.

  | Quantity | Registered (nested) | Student-t over seeds | Crossed bootstrap |
  |---|---|---|---|
  | C-a return | 195.6 [155.3, 234.8] | [137.5, 253.8] | [146.8, 244.0] |
  | C-a exact-belief planner | 493.9 [476.3, 511.0] | (one play) | [453.9, 532.7] |
  | C-a gap to the exact-belief planner | -298.2 [-340.4, -259.3] | [-356.4, -240.1] | [-349.0, -248.7] |
  | C-c recipe minus R2D2-lite | +135.2 [78.4, 190.7] | [48.2, 222.3] | [74.7, 198.6] |
  | C-e arm 1, recipe minus max backup | +33.5 [-25.5, 94.4] | [-59.4, 126.5] | [-28.3, 98.4] |
  | C-e arm 2, recipe minus no retrain | +40.0 [2.6, 87.7] | [-23.6, 103.7] | [-3.1, 91.9] |
  | C-e arm 3, recipe minus JEPA | +53.2 [-1.0, 120.0] | [-41.8, 148.1] | [-6.1, 124.0] |
  | C-g N100 minus N50 | -8.1 [-23.2, 6.2] | [-22.9, 6.8] | [-26.7, 9.5] |
  | C-g N10 minus N50 | -22.4 [-43.2, -3.4] | [-46.4, 1.6] | [-46.3, 0.4] |
  | Exact one-step model minus learned (post hoc) | +167.6 [139.3, 195.4] | [131.1, 204.1] | [131.6, 202.7] |
  | Even mixture minus learned (post hoc) | +88.7 [52.4, 124.2] | [35.3, 142.1] | [48.5, 128.0] |

  Consequences for verdicts. C-e arm 2 keeps its registered verdict (CONTRIBUTES, by the registered rule on the registered interval), but the other two intervals include zero, and the paper claims no effect of whole-buffer retraining on the return; its effect on the random-history probes holds on every seed (cell 56-59% against 68-79%, heading 54-60% against 72-87%). C-g: the N10 difference is negative on every seed, and only the registered interval excludes zero. Every other reading is the same under the three intervals.
- **What the C-e arms change (clarification).** Arm 3 (`abl_jepa`) keeps `model.observation_horizon=5`, and the multi-step observation term trains the filter in either representation, so the arm replaces only the one-step observation term by latent self-prediction. Arm 2 (`abl_noretrain`) also takes 6,400 optimiser updates where the recipe takes 19,200, so it does not separate re-initialisation from the additional updates.
- **Reads of the held-out set.** Training seeds 5-9 with analysis seed 20261019 have been read for C-a, C-b, C-c, C-d, the three C-e arms and C-g, and, without registration, for the exact one-step model and the even mixture (`exact_model_play.py` section 6). No correction for these reads is applied; the paper says which were registered.
- **The evaluation games are fresh draws, not unseen layouts.** The 512 games of an analysis seed are drawn from the same 16,380 layouts as training; an agent's buffer of 8,960 games covers about 42% of the layouts in expectation (1 - exp(-8960 / 16380)).
