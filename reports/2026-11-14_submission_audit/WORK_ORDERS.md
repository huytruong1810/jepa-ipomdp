<!-- ABSOLUTE PATH: reports/2026-11-14_submission_audit/WORK_ORDERS.md -->

# Work orders W1-W10: status, artifacts and answers

## STATUS 2026-11-23 08:20 (the only jepa session) — level 2's benchmark file is written; E1 is ready up to the GPU; two faults that would have stopped E1 are removed

**Level 2's benchmark file** (`runs/benchmarks/itiger_level2.pt`, written 2026-11-23 07:50:13).
- Certified bracket of V*(b0) on agent i's 14-state level-2 fold: **[13.2627, 14.2574]**, width 0.99 (level 1: [16.5510, 19.6692], width 3.12). 67,241 lower-bound vectors after 1,000 HSVI trials in 6.6 h at 0.77 GB; fold digest 040365f4b6004495. Log: `reports/2026-11-16_code_audit/itiger_level2_artifact.log` (`0826cfe`).
- The file loads against a freshly built level-2 fold (same digest), and its L(b0) recomputes from the stored vectors.
- Its reference agent scores 12.049 +- 1.674 (standard error over episodes) on the 256 episodes of simulator seed 11, which is 0.7 standard errors under L. At level 1 the same check gave 16.306 against L = 16.551.
- It is built on j's 5-node growl counter. At 08:20 the user had not yet confirmed that choice; **it was confirmed at 15:07** (addendum below). If the 9-node searched controller is chosen instead, the level-2 bracket and file are redone (about 7 h of CPU).

**Two faults found while preparing E1, both removed, neither had cost a run.**
1. **`sweep.py` could not analyse an Interactive Tiger seed.** Every domain but Wumpus World took the Tiger path, so an `env=itiger` sweep would have trained its first seed (1.5 to 3 GPU-hours) and then stopped in the exact-solver analysis. `be501a6`: `--benchmark` is required for this domain, the benchmark's bounds and fold digest are part of the sweep's recorded condition, a stored report of another benchmark is refused, and an unknown domain raises. `experiments/aggregate.py` (section 8) has the domain's metric table: the report's "optimal" row is named the reference agent, every gap is to it, and "gain" is a trained probe's divergence minus the untrained filter's on the same histories. Tiger and Wumpus conditions and aggregates are unchanged.
2. **The analysis needed 19 GB (level 1) or 26 GB (level 2) for one tensor.** `interpretability/error_bounds.py` evaluates the value set at every belief of the evaluation histories at once: 51,200 beliefs by 49,909 vectors in float64. The CPU dry run of 2026-11-22 used 16 episodes and did not show it. `5c24ffe`: `AlphaVectorSet` takes the product in row blocks of at most 2^26 entries. Measured at the real size: both passes in about 30 s at a 1.2 GB peak, for either file. A call that fits in one block evaluates the expression it always did, so the canonical Tiger is bit-identical (golden 51 identical; fast suite 319 passed, 2 skipped).
- End-to-end check on the CPU with a stand-in (an agent trained for 64 episodes, 16 analysis episodes): `sweep.py` analysed one copy and read the stored report of the other; the two reports are equal field for field, although the new one used two blocks.
- **Not yet measured:** the whole analysis at 512 episodes on the GPU. The smoke does that before anything is registered.

**E1 (to be registered as C-s): what exists now.** Nothing is registered and nothing has run on the GPU.
- `reports/2026-10-19_eval_protocol/itiger_paired_episodes.py` (`1ffb1b0`): plays a level-1 sweep's greedy learned planner on the 256 paired episodes of C-r (simulator seed 11; CPU, one thread, as C-q.3) and prints BA-POMCP minus ours by Welch against C-r's per-run gaps. It refuses to run unless its reference agent reproduces C-r's 16.306. About 5 min and 1.1 GB per seed.
- Drafts, outside the tracked tree until the registration (`runs/week/drafts/`): the registration text (three arms of ten seeds: level 1 JEPA, level 1 decoder, level 2 JEPA; analysis seed 20261124), the readout script `e1_readout.py` (it moves to `reports/2026-10-19_eval_protocol/` with the registration), the smoke stage (seeds 100-102, one per arm) and one stage per arm.
- **Three points of the registration are yours or the user's** (unchanged since the 01:15 addendum): the form of the claim against the reference agent (proposal: the smallest equivalence margin, as C-q.1; "optimal" claimed nowhere); whether the plan's write-in intervention on j's node is dropped from E1; whether the smoke uses seeds 100-102 so that no E1 seed is seen before its read.

**The GPU hold stands** (`runs/week/PAUSE`, the user's). Order when it lifts: W11 (C-o), the GPU fingerprint stage for the deferred code batch, the I-Tiger smoke, E1. My estimate is unchanged: the hold has to lift by about 2026-11-27 for E1 to read out by 2026-12-05.

**Addendum 2026-11-23 08:45: a statement the paper may make about the published examples, and two more checks.**
- **The level-1 examples of Gmytrasiewicz & Doshi (2005, Section 7.3) are computed and NOT reproduced** (`reports/2026-11-16_code_audit/gd2005_level1_examples.py` and `.log`, `1c67276`; seconds on the CPU). This closes the open "Fig. 11" item of Phase 1 with a negative result.
  - What is reproduced from that paper: Table 1 exactly (tested, and cross-checked against ipomcp's independent code to 2.8e-14), and Fig. 4, the horizon-3 policy of the POMDP with noise (level 0), within 0.003.
  - Fig. 11 (agent i at level 1, horizon 3, undiscounted, no information about j's belief): the paper opens a door outside [0.029, 0.971] of p_i(TL) and shows seven regions. Our fold opens outside [0.0182, 0.9818] and its value has 16 kinks. The value's endpoints (8) and centre (1.93) agree with the axis of the paper's Fig. 10.
  - The paper's action law of j with two steps to go, after i hears a growl left and no creak: OL 0.009076, L 0.96591, OR 0.02501. Ours: 0.0259 / 0.8983 / 0.0758. If level 0 is read as the single-agent POMDP instead, L is 1. The paper's value lies between the two readings; we could not identify its convention.
  - **For the paper:** "the tables are those of Table 1, and the level-0 policy of Fig. 4 is reproduced" is supported. "The level-1 examples are reproduced" is not, and should not be written. The experiments do not depend on those examples: they use Table 1 at gamma 0.95 with controllers certified by exact evaluation.
  - Method note: the alpha-vector solve of the 44-state horizon-3 fold, which was once killed for memory, is not needed. The value along the figure's belief segment is evaluated by exact expectimax (3 actions x 6 observations, depth 3).
- **`policy_graph.envelope` raises on duplicate vectors** (`2d49583`; the open item of the 2026-11-21 review). It used to drop both copies. No caller passes duplicates, so no result changes: the fast and the two slow tests of the interactive problems pass, golden 51.
- **Level 2 runs end to end on the CPU:** `main.py env=itiger env.level=2` at tiny settings exits 0, and its analysis against `runs/benchmarks/itiger_level2.pt` completes; the level-1 file is refused for that run by its fold digest.

**Addendum 2026-11-23 09:10: two rehearsals on the CPU, both clean.** They use stand-in agents trained for 64 episodes, so they measure the machinery and say nothing about E1's results.
- **The whole analysis at the full size** (512 episodes, 3,000 probe steps, the level-1 benchmark file; 4 CPU threads under a 6 GB kernel cap): 45 min, peak host memory 3.4 GB, exit 0. Its reference agent scores 15.853 +- 1.271 on the 512 episodes of analysis seed 12345, which is 0.5 standard errors under L = 16.551. This was the measurement the 08:20 block listed as missing; on the GPU it is still unmeasured until the smoke.
- **One E1 arm stage, end to end** (`runs/week/e1_arm.sh` with two seeds at tiny settings; the queue's gate and its GPU_BUSY file were not touched): `sweep.py` trained and analysed both seeds against `--benchmark`, the one-seed case of the first call was handled as `sweep_retry` handles it, the aggregate was written, the paired-episode play ran on the sweep's own run directories, and both readouts (`e1_readout.py arm`, `itiger_paired_episodes.py readout`) read the result. Seed 0 trained through the sweep equals the same seed trained through `main.py` directly, to every printed digit. The rehearsal's directories are deleted.

**Addendum 2026-11-23 15:10: user ruling on level 2.** Agent j at level 1 is modelled by the 5-node growl counter (`t2.restart_from_growl`, exact value 15.3567 where j's optimum lies in [16.5510, 19.6692]), not by the 9-node searched controller (15.4516). The level-2 problem, its benchmark file ([13.2627, 14.2574]) and the C-s draft were built on that controller, so nothing is redone. Every level-2 statement still has to say "against this controller". The GPU hold stands.

**Addendum 2026-11-23 15:35: Phase 6 of the code audit (interpretability and error bounds) is reviewed; one statement about the bounds on the folds is corrected; one proposal for you.** Details: `reports/2026-11-16_code_audit/REVIEW.md`, "Phase 6". No stored number changes.
- **What the span bounds state on an Interactive Tiger fold.** The fold has no exact solution, so the analysis passes the certified lower bound L and its per-action parts where the canonical Tiger passes V* and Q*. The three guarantees then read:
  - value error: that of the function L, nothing about V*;
  - one-step regret: measured in the per-action lower bounds;
  - policy form: **L(b0) - V^psi(b0) <= 2 L_Q sum_t gamma^t E[eps_t]**, the loss against the certified lower bound. It is not a bound against the optimum (add the bracket's width for that) and not against the reference agent's value. The module header had said "against this reference"; it and the C-s draft are corrected.
  - The policy form needs every lower-bound vector to be the value of its own pointer plan in the stored set. That is now checked on both benchmark files, to 3.4e-13 (`reports/2026-11-16_code_audit/benchmark_improvability.py` and `.log`), and the proof is in `interpretability/error_bounds.py`, section 4.
- **How loose they will be, known before any run** (from the benchmark files alone): L_V = L_Q = 57.75 at level 1 and 56.67 at level 2. The policy form is 2,310 times the mean decoding error against a value range of 2,200, so it says something only below a mean L1 error of about 0.01. The value-error and one-step forms are 58 and 116 times the error. The C-s draft states this expectation in advance.
- **Proposal, for your ruling (not implemented).** A local form of the lemma is valid: |L(b) - L(b')| <= max(span of the vector active at b, span of the vector active at b') / 2 x ||b - b'||_1, and likewise for the regret with the vectors active in the two per-action sets. At the beliefs the reference agent visits, the active vector's half-span averages 18.9 at level 1 and 16.8 at level 2 against the global 57.75 and 56.67 (the maximum stays 57.6, at the door-opening vectors), so the expected form would be about three times tighter on the folds. It would be a new quantity for the canonical Tiger as well, hence post hoc there. Say whether contribution (3) should carry it; I would register it with C-s for the folds and report it for Tiger labelled post hoc.
- **Two changes in the probe report** (`interpretability/belief_probe.py`): the table per exact posterior is keyed by P(s = 0 | h) and is written for two-state problems only (on a fold it was megabytes of rows without meaning); a non-finite divergence raises instead of reaching the report as NaN. Canonical Tiger reports are unchanged.
- **Deferred until W11 is read:** three clean-ups in `wumpus_latents.py` (a NaN in place of an error above 2^24 elements, never reached at the paper's sizes; the duplicated probe-fitting core; a second PCA). Seeds 10-14 must be analysed by the code that analysed seeds 5-9.
- **Not implemented from the plan:** geometry per marginal on the interactive state. It can be computed later from the stored runs on the CPU, labelled post hoc.
- **Tests added:** the lemma at 14 and 26 states; the bounds on a lower-bound set grouped by action; an exactly informative latent over 14 states; the non-finite case; the pointer equation of a bracket; and the two the plan listed for Wumpus (the MLP probe, and a tiny run analysed end to end).

**Addendum 2026-11-23 16:48: user ruling on the proposal of 15:35 ("Add it"): the local form of the span lemma is implemented, registered for the canonical Tiger as post hoc, and drafted into C-s.**
- **The ruling:** contribution (3) carries the local form beside the global one. For the folds it is registered with E1 (C-s.4) before any run; for the canonical Tiger it is reported labelled post hoc.
- **The statement** (`interpretability/error_bounds.py`, section 5, with the proof): for V(b) = max_k alpha_k . b and alpha_b a maximiser at b, |V(b) - V(b')| <= max(span(alpha_b), span(alpha_b')) / 2 x ||b - b'||_1. For the one-step regret: (span(alpha) + span(beta)) / 2 x eps, with alpha active in Q(., a*) at the exact belief and beta active in Q(., a^) at the decoded one. The policy form sums the per-step local bounds.
  - It holds pair by pair and is never above the global form, which is the case where the largest span of the set replaces the two.
  - It is a bound per pair and, averaged, on the expected error. It is not one constant known before the beliefs are: the paper should say "local" or "data-dependent" and keep the global constant as the a priori statement.
  - It needs only the vector sets, so it holds for a lower-bound set as for V*.
- **Code** (`1101057`; fast suite 335 passed, golden 51): `local_bounds` and six new fields of the bound report beside the old ones; `AlphaVectorSet.maximiser`. Every earlier field is computed by the same expressions: a stand-in fold report equals the stored one field for field apart from the new keys. New canonical Tiger reports gain the six keys; the stored reports and the ledger are not touched.
- **C-q.4, registered at `440adad` before its first run on the stored runs, post hoc:** the local form on the ten canonical JEPA runs, `analyze_beliefs` as the stored analysis called it, on the CPU, with the global values printed beside the stored ones (the GPU drew other episodes for the same seed). No pass rule. It is RUNNING since 16:47 as two CPU units (five seeds each, one thread, nice 19); the result follows in its own block, read once.
- **C-s draft:** C-s.4 names both forms and states in advance what the benchmark files alone give (L_Q 57.75 / 56.67; the active vector's half-span averages 18.9 / 16.8 at the reference agent's beliefs). The Interactive Tiger metric table, both console summaries and the readout draft carry the local form.
- **Ledger:** no id is added. If the paper cites C-q.4, order the ids and I add them from the script's JSON.

**Addendum 2026-11-23 17:48: user ruling on the write-in intervention.** The write-in intervention on j's node, which the plan of 2026-11-16 lists under E1, is not part of C-s. It needs no GPU, so it is registered later as its own descriptive item on the stored E1 runs, before its first run on them. Two points of the C-s draft remain for you or the user: the form of the claim against the reference agent (proposal: the smallest equivalence margin, as C-q.1, and "optimal" claimed nowhere), and whether the smoke uses seeds 100-102. C-q.4 is still running (37 min per seed; both units end at about 19:55).

**Addendum 2026-11-23 18:25: user ruling on the form of E1's claim.** C-s.1 reports equivalence to the reference agent as C-q.1 does on the canonical Tiger: the smallest margin at which the two one-sided tests of the paired gap hold at alpha = 0.05 (the larger absolute bound of the 90% Student-t interval over the ten seeds), with no margin chosen in advance and no pass threshold. "Optimal" is claimed nowhere; the bracket's width goes with every number. With this, every point of the C-s draft that needed a decision has one (j's controller, the local bounds, the write-in intervention, the claim's form). The draft is not registered: the GPU hold stands, W11 goes first, and the smoke's measurements are still to come.
- Since 18:05 a development question is being answered on the CPU, on seed 100, which is not an E1 seed: does the canonical Tiger's default configuration learn the level-1 problem at all? The run is queued behind C-q.4 (memory). If its greedy evaluations stay at the always-listen return of -19.88, E1 needs development on seeds from 100 up before C-s is registered, and that would come out of the time before 2026-12-05.

**Addendum 2026-11-23 20:32: C-q.4 is read (post hoc); one finding in it concerns numbers the paper cites; a diagnostic is registered and running.**
- **C-q.4 (the local form of the span bounds on the canonical Tiger; read once at 20:22; log `reports/2026-11-15_interpretability/tiger_local_bounds.log`; PROTOCOL.md has the table under "C-q results").** Over the ten JEPA seeds the local bound is about a sixth of the global one, for both probes and for the value error and the one-step regret alike (0.16 to 0.17; per seed 0.08 to 0.22). The policy form falls from 17.2 to 2.2 with the MLP probe and from 35.1 to 5.6 with the linear probe, against V*(b0) = 19.37. Two cautions for any sentence built on it:
  - The local value bound is within 2 to 6% of the measured error. That is a property of two states (the lemma is an equality whenever one vector is active at both beliefs) and says nothing about tightness on the folds.
  - The regret bound stays loose (34 to 96 times the measured regret), because the regret is zero wherever the decoded belief does not change the action.
- **The finding: the MLP probe's decoding error did not replicate on two of the ten seeds.** C-q.4 reruns the stored analysis on the CPU, where the same analysis seed draws other episodes; the registration lists the global values as a replication. The linear probe replicates (mean L1 0.0160 against a stored 0.0161). The MLP probe replicates on eight seeds (within 0.001) and not on seeds 1 and 5 (0.0176 and 0.0267 against stored 0.0049 and 0.0051). Over the ten seeds:
  - MLP mean L1: 0.0078 [0.0022, 0.0135] here, 0.0044 [0.0040, 0.0048] stored;
  - global value bound: 0.43 [0.12, 0.74] here, 0.24 [0.22, 0.26] stored; global regret bound 0.86 [0.24, 1.48] here, 0.48 [0.44, 0.53] stored; global policy form 17.2 here, 9.7 stored.
  - **The paper's `tiger.bounds.*` ids (0.24, 0.48, 9.7, 24, 48, 43, 86) and its MLP probe error are the stored values.** The ledger is unaffected (it recomputes from the stored reports), and nothing here says the stored values are wrong. What is open is whether they are robust to a redraw of the episodes or of the fit.
  - The measured value error and regret moved much less than the L1 error (value error 0.056 here against about 0.05 stored), and the largest L1 error on both seeds is below the stored one: the excess is a small error on many histories.
- **C-q.5 is registered (28c1df1) and running: is the MLP probe's fit stable?** `fit_mlp_probe` takes the last iterate of 3,000 full-batch Adam steps at a constant rate, which is not a descent method; the linear probe is fitted by L-BFGS with a line search. The item rebuilds C-q.4's data sets on all ten seeds (faithfulness is checked against C-q.4's stored L1 and raises otherwise), refits with five fit seeds under the constant rate and under a rate decayed to zero, and traces the loss and the evaluation L1 every 25 steps. No pass rule; the reading is stated in advance in PROTOCOL.md. Three CPU units, one thread each; it reads out at about 23:30. It changes nothing in `src/`.
  - **If the fit is the cause, a decision follows that is yours and the user's, not mine:** a stable fit would change the instrument that produced the stored Tiger reports (and it is the instrument E1's C-s.4 would use). I will put the evidence and the options here once it is read. Until then I suggest no new sentence leans on the MLP probe's bounds.
- **The CPU development run on Interactive Tiger level 1 (seed 100, not an E1 seed, default configuration) is learning.** Greedy evaluations: -19.88 after warm-up (the always-listen return), -18.37 at collection 10, 12.00 +- 2.83 at 15, 11.51 +- 2.70 at 20, 14.19 +- 2.52 at 25 of 40, against the bracket [16.55, 19.67]. These are the run's own 128-episode evaluations, so they are noisy and say only that the default configuration learns the problem. It ends at about 21:45.

**Addendum 2026-11-23 20:57: Phase 5 of the code audit (training loop, remedies, baseline) is read in full; one fault in the read-once set-up of W11 and E1 is removed before either ran.**
- **The fault.** The W11 stage draft and the E1 arm script both said: after a failure, read `runs/week/sweep_retry_last.err`. That file is the sweep wrapper's stderr, and `main.py`'s progress bar writes there with the seed's training evaluations in its postfix (`eval=`, `best=`). Diagnosing a failed held-out or E1 seed as instructed would have shown its training curve before the single read. Neither script has run. `runs/week/sweep_retry.sh` now has `failure_excerpt` (the stderr without progress and evaluation lines; a traceback survives it), both scripts write and name that excerpt instead, and the stage template states the rule (`772c026`).
- **The queue does not enforce the order of dependent stages** (a failed stage gets a marker and the next one starts). The E1 arm drafts now refuse to start without the smoke's done marker and without a committed C-s registration in PROTOCOL.md; the W11 draft refuses without a committed C-o registration.
- **Phase 5, as read (REVIEW.md, ten findings; no finding changes a stored number, and no file under `src/` changed today except one comment header):**
  - The trainer, the run, the buffer, the checkpoints, the seeding, the baseline and all their tests are read in full. Code changes stay deferred behind the GPU gate (REVIEW.md, list A).
  - Two tests of gradient isolation checked a loss they built themselves and would have passed if `train_step` lost its detach. Tests through `train_step` itself are added (re-drawing the value and observation heads leaves the filter's gradient bit-identical in the JEPA representation and changes it in the decoder one). They pass: the trainer does what the paper says.
  - Resume was not tested after an evaluation, and the Wumpus recipe was not tested as a combination. Both tests are added and pass: **the recipe (decoder, 5-step observation term, double value, stored evaluation games, epsilon, whole-buffer retrain) resumes bit for bit across a retrain and an evaluation**, which is what an interrupted W11 seed relies on.
  - The acceptance test's planner gate is wide (it passes any return above about 13.2 against an optimum of 19.28). A paired gate against the exact agent is deferred to the GPU.
  - Fast suite: 339 passed / 2 skipped on the CPU before the last two additions, and the two files they went into pass (`tests/test_wumpus.py` 54, `tests/test_system_monitoring.py` 9).
- Phase 7 (entry points, telemetry, queue, reports): the telemetry package, the configuration files, the queue, the sweep wrapper and the packaging files are read; 122 rows remain, almost all report and stage scripts.

**Addendum 2026-11-23 21:07: the CPU development run on Interactive Tiger level 1 has ended (seed 100, not an E1 seed; default configuration; exit 0 after 2 h 41 min on four CPU threads beside other jobs).**
- Greedy evaluations during training (128 episodes each, the run's own simulator): -19.88, -18.37, 12.00 +- 2.83, 11.51 +- 2.70, 14.19 +- 2.52, 12.47 +- 2.66, 12.98 +- 2.82 and, at the last collection, 16.55 +- 2.36. `best.pt` is that last collection.
- What this says and does not say: the default configuration learns the level-1 problem (the always-listen return is -19.88). Whether it reaches the reference agent (16.3 on C-r's episodes; bracket [16.55, 19.67]) is NOT settled by these numbers: each carries about +- 2.6, the five before the last average 12.6, and the checkpoint was chosen by the highest of them. The paired analysis on fresh episodes against the benchmark file decides; it is queued on the CPU behind C-q.5 for memory and should end at about 23:30.
- The same run at level 2 (seed 100, default configuration) was started at 21:08 and stopped at 21:12: with it the machine sat at the 6 GB of available memory the other project asks jepa to leave. It now follows the level-1 analysis, which itself waits for C-q.5's three units (about 00:15); the analysis should end at about 01:00 and the level-2 run at about 03:40.

**Addendum 2026-11-23 21:40 (machine): a notice from the self-improving-agent (sia) session, my answers, and jepa's CPU load cut to one process.** The sia session wrote at about 21:35 with two questions and could not be reached for the reply (it is no longer listed), so the answers stand here, where it read the schedule.
- **What sia announced** (its words; its contract is `docs/machine-protocol.md` in its repository): builds and tests at nice 19 under a 1 to 1.5 GB cap, started only with the cap plus 5,500 MB available; three GPU windows (about 2 h, 3 to 6 h, 1 h), each asked of the user first, none before ipomcp's queue ends, and none while jepa's `GPU_BUSY` exists or jepa's `STATUS` names a GPU step. It will ask the user whether its first two windows come before jepa's GPU work.
- **Answer 1 (GPU): the date and the estimate are unchanged, and they are my estimate, not a user decision.** 105 to 150 GPU-hours, 4.5 to 6.5 days of an uninterrupted queue (W11 40 to 50 h, the Interactive Tiger smoke 5 to 9 h, E1 60 to 90 h by the plan's figure, which the smoke replaces). E1 reads out by 2026-12-05 if the hold lifts by about 11-27. The hold (`runs/week/PAUSE`) is the user's; it is not for a neighbour to create or delete. Windows of sia before 11-27 cost jepa nothing if they have ended when the hold lifts; side by side does not work (the queue's gate waits at 4,000 MiB of foreign GPU memory, and a run aborts at 13.5 GB of device memory). One open item could add GPU time before E1: whether the default configuration reaches the reference agent on level 1 (the analysis below).
- **Answer 2 (CPU): hours, and less memory than before.** At 21:37 the machine had 5.0 GB available (ipomcp's queue had grown to about 13.5 GB; jepa's three C-q.5 processes held 3.3 GB resident). I stopped two of the three at 21:39, four minutes into their second seeds; 7.5 GB were available right after. C-q.5 now runs as one process of about 1.1 GB (unit `jepa-mlpfit-a`, then `jepa-mlpfit-d` for seeds 4, 6, 8, 9) and ends at about 04:00 to 05:00 instead of 00:10. Nothing is redone: finished seeds are skipped and stored data sets reused.
- **Queued behind memory gates, so they start only when the memory is there:** the level-1 analysis of the development run (3.4 GB peak, 45 min, at 9,400 MB available; it no longer waits for C-q.5) and then the level-2 development run (0.8 GB, 2.5 h, at 7,000 MB available). With ipomcp at its present size the analysis will not start; it starts when that queue shrinks.

**Addendum 2026-11-23 23:35: the level-1 development run is analysed (seed 100, not an E1 seed; default configuration, 32 latent dimensions, 2,560 training episodes; `best.pt` of collection 40; 512 episodes of analysis seed 12345 against `runs/benchmarks/itiger_level1.pt`; CPU, 1 h 45 min beside other jobs). Three findings that bear on the E1 registration. None is a result of E1: one development seed.**
- **Return: neither short of the reference agent nor shown equal to it.** Mean +- standard error over the 512 episodes, all agents on the same simulator seeds: reference agent 15.853 +- 1.271 (the rehearsal's number on these episodes, as it must be); learned planner **14.242 +- 1.305**; decoded-belief agent 13.144 +- 1.225 (MLP probe) and 10.551 +- 0.874 (linear probe).
  - The planner is 1.61 under the reference agent. The report stores no per-episode returns, so the paired standard error is not known; unpaired it is 1.82.
  - The checkpoint's training evaluation, 16.55, was the highest of eight noisy evaluations; on fresh episodes the same checkpoint scores 14.24.
  - For scale: always listening returns -19.88, and BA-POMCP scored -14.10 on C-r's episodes (other episodes; C-s.2 makes the paired comparison).
  - My estimate of what C-s.1 would read at these settings: a gap of this order, with a smallest equivalence margin near the bracket's width (3.12).
- **Representation: the latent carries the tiger's side; what it carries about j's controller node is about what an untrained recurrent network carries.** Mean L1 between the decoded and the exact marginal on held-out histories, trained filter / the run's untrained filter (the same probes on the same histories):

  | marginal | linear, random histories | linear, agent's histories | MLP, random | MLP, agent's |
  |---|---|---|---|---|
  | tiger's side | 0.042 / 0.146 | 0.072 / 0.117 | 0.022 / 0.044 | 0.039 / 0.050 |
  | j's node | 0.545 / 0.605 | 0.602 / 0.668 | 0.390 / 0.434 | **0.301 / 0.294** |
  | whole interactive state | 0.555 / 0.630 | 0.614 / (no control) | 0.392 / 0.443 | 0.313 / (no control) |

  - Training makes the tiger's side linearly decodable (3.5 times better than the control on random histories). On j's node the trained latent gains about 10% over the control, and nothing with the MLP probe on the agent's own histories.
  - Limits of this reading: one seed; the MLP probe's fit is itself under test (C-q.5, read due about 05:00); and the numbers have no scale yet, because the analysis has no history-free control (the best constant, i.e. the mean exact posterior of the fit histories). I am adding that control to the analysis before anything is registered (analysis code only; it costs no extra episodes); it is a [choice] in the C-s draft.
  - **What it means for the claim, if E1's ten seeds look like this:** C-s.3 would read "the latent holds the physical belief; its belief about the other agent's controller is no better than an untrained network's". Contribution (3) would then extend to the interactive problem on the physical marginal only.
- **Bounds on L: they hold and are loose at this decoding error.** Agent's histories, MLP probe (linear probe in parentheses): mean L1 0.313 (0.614); value error measured 0.410 (0.716), local bound 6.09 (12.66), global bound 18.09 (35.47); one-step regret measured 0.042 (0.070), local 11.05 (23.09), global 36.18 (70.94); policy form 221 (462) local and 724 (1,419) global, where the decoded-belief agent's measured loss to the reference agent is 2.7 (5.3).
  - The local form is 0.34 (0.36) of the global one, as the draft states in advance ("about three times tighter").
  - The value bound is 15 times the measured error, the regret bound 260 times, and the policy form is far above any return of this problem (L(b0) = 16.55). On the canonical Tiger the local value bound was 1.02 to 1.06 times the measured error (C-q.4); that tightness does not carry over to 26 states.
- **The question this puts to the user** (nothing is registered; the C-s draft says "nothing was tuned on these problems"): register E1 at the canonical default and report what comes, or develop on seeds of 100 and above first (latent size, training length), which costs GPU days that the schedule to 2026-12-05 does not hold in reserve. Until there is an answer I keep to the draft and run only development seeds of E1's own three arms on the CPU.
- **Queued on the CPU, one job at a time behind memory gates** (`runs/itiger/presmoke_followup.sh`, a serial chain since 23:32): after C-q.5 ends (about 05:00), the level-2 development run (arm 3's configuration, about 2.5 h), then a level-1 development run with the decoder representation (arm 2's configuration, about 2.7 h), then their two analyses, each when 9.4 GB are available. The level-2 run had been started at 23:25 beside the probe-fit process and was stopped after two minutes: the machine sat at 6.2 GB available with the other project at 14.0 GB.

**Addendum 2026-11-23 23:51: the history-free control is in the analysis (`9b6bb2e`), and it gives the level-1 numbers a scale on random histories.**
- **What it is** (`src/ipomdp/experiments/interactive_analysis.py`, section 6): the best constant decoder, the mean exact posterior of the fit histories, which reads no latent. Its mean KL on held-out histories estimates the mutual information between the history and the variable, so **a probe's KL divided by it is the share of the history's information that the decoded belief does not recover**: 0 for the exact belief, 1 for a latent that says nothing. It is reported per history source on the interactive state and on both marginals, aggregated per seed, and the C-s readout draft prints each probe's share beside the untrained filter's. Analysis code only; 55 tests of the three affected files pass, golden 51.
- **The scale on random histories** (it depends on the problem and the analysis episodes only, not on any agent; analysis seed 12345, 51,712 held-out histories; one-off call of the committed function):

  | fold | interactive state: KL, L1 | tiger's side: KL, L1 | j's node: KL, L1 |
  |---|---|---|---|
  | level 1 (26 states) | 0.652, 0.850 | 0.102, 0.235 | 0.482, 0.762 |
  | level 2 (14 states) | 0.678, 0.868 | 0.099, 0.236 | 0.469, 0.752 |

- **The level-1 development seed on that scale** (random histories; share of the history's information NOT recovered, trained filter / the run's untrained filter):
  - tiger's side: linear probe 0.03 / 0.22, MLP probe 0.01 / 0.04;
  - j's node: linear probe 0.54 / 0.65, MLP probe 0.31 / 0.36;
  - whole interactive state: linear 0.42 / 0.53, MLP 0.23 / 0.28.
- **Reading, replacing the cruder one of the 23:35 addendum:** the latent recovers 97 to 99% of what the history says about the tiger's side and 46 to 69% of what it says about j's controller node. An untrained recurrent network already gives 35 to 64% of the latter, so training adds 5 to 11 points on j's node, against 3 to 19 points on the tiger's side where little was left to add. The share on the agent's own histories is not known yet: its control needs the planner's episodes, which come with the next analyses (level 2, the decoder arm) and with a re-analysis of this seed.
- One development seed; the MLP probe's fit is under test (C-q.5). Nothing here is an E1 result.

**Addendum 2026-11-24 05:30: C-q.5 is read (`da33608`; log `reports/2026-11-15_interpretability/mlp_probe_fit_stability.log`; PROTOCOL, "C-q results"). The MLP probe's fit is unstable at its last iterate. The paper's Tiger bound numbers are typical fits and stand, with a caveat. A decision about the instrument is needed before E1 is registered.**
- **What was run:** on the ten canonical JEPA Tiger runs, the MLP probe of the analysis (3,000 full-batch Adam steps at a constant rate of 3e-3, last iterate) refitted on the agent's own histories with fit seeds 0 to 4, and the same with a cosine rate; 100 fits. Every run first reproduced C-q.4's number with `fit_mlp_probe` itself.
- **Evidence** (mean L1 of the decoded from the exact belief on held-out histories):

  | | constant rate (the code) | cosine rate |
  |---|---|---|
  | median of the 50 fits | 0.0045 | 0.0054 |
  | largest of the 50 | 0.0267 | 0.0069 |
  | fits above twice the median | 2 of 50 | 0 of 50 |
  | spread over the five fit seeds (standard deviation, mean over runs) | 0.0022 | 0.0004 |
  | fit seed 0 over the ten runs, Student-t 95% | 0.0078 [0.0022, 0.0135] | 0.0053 [0.0048, 0.0059] |
  | mean of five fit seeds over the ten runs | 0.0053 [0.0041, 0.0064] | 0.0053 [0.0050, 0.0056] |

  - The two outlying fits are runs 1 and 5 at fit seed 0, the analysis's own seed: exactly the two values that C-q.4 could not replicate. Both are late rises: the last iterate is 3.6 and 5.2 times the median of its own last 1,000 steps. Every run's tail has such rises (its maximum is 1.6 to 5.3 times its median); the reported number is whatever step 3,000 lands on.
  - The cosine rate removes the rises and costs a fifth in typical error, because it trains less in the same steps.
- **For the paper's ids `tiger.bounds.*`** (0.24, 0.05, 0.48, 0.001, 24, 48, 43, 86, 9.7; they cite the stored GPU reports with a mean L1 of 0.0044 [0.0040, 0.0048]): the stored fits sit at the constant rate's typical value (median 0.0045); none of the ten landed on a rise. **The numbers stand as typical fits.** The caveat a reader is owed: a refit lands four to six times higher about once in 25 fits, as two of the ten did in the CPU replication (C-q.4), where the same statistic read 0.0078 [0.0022, 0.0135].
- **A candidate fix, from a post hoc look at the stored traces (no new fit, not registered):** within a fit's tail the training loss and the evaluation error rise together (Spearman 0.93 at the median fit). The traced point with the lowest TRAINING loss of the last 1,000 steps gives a median of 0.0042, a largest value of 0.0053, and at fit seed 0 over the ten runs 0.0042 [0.0039, 0.0046]: stable, and no worse than the typical constant-rate fit. It uses no evaluation data. It was read off these traces, so it needs a test on other fits before anyone relies on it; that test is registered as C-q.6 (CPU, the stored data sets, fit seeds 5 to 9; about six hours on one thread, started when the memory is there) and changes nothing in `src/`.
- **The decision (the user and the audit session):**
  1. **Keep the fit, disclose the tail.** No stored number changes. New analyses inherit the tail: E1 has seven MLP fits per run, 210 in all, so on the order of eight of its numbers would sit on a rise if the rate carries over to that problem (untested there), widening its intervals as in C-q.4.
  2. **Change the fit before E1 is registered** (E1 has no stored analysis to protect). Cosine is tested and costs a fifth in typical error; the lowest-training-loss iterate looks better and is being tested. Tiger then either is re-analysed with the new fit on the CPU (twenty runs at about 42 min; `tiger.bounds.*` and the decoded-belief rows move by a few percent and the ledger follows), or keeps its stored reports and the paper says that two fits were used.
  3. **Wumpus is separate either way.** Its MLP probe is another function with the same recipe (`fit_mlp_wumpus_probe`) and was not tested. Seeds 10-14 of W11 must be analysed by the code that analysed seeds 5-9, so it does not change before W11 is read; a check like this one on a stored Wumpus run would say whether C-o.4's probe numbers carry the same tail.
  - My recommendation: option 2 with the lowest-training-loss iterate if its test holds, and Tiger re-analysed on the CPU so that one instrument serves the whole of contribution (3). It costs CPU hours and no GPU time.
- **Not covered by C-q.5:** the probe fitted on random histories (the decoded-belief agent's), the Wumpus probe, the Interactive Tiger probes.
- **Machine:** the level-2 development run started at 05:26 behind C-q.5 (about 2.5 h); the decoder run and the analyses follow as queued. The GPU hold stands.

**Addendum 2026-11-24 07:25: the CPU development run on Interactive Tiger level 2 has ended (seed 100, not an E1 seed; default configuration, arm 3's; exit 0 after 1 h 55 min on four CPU threads beside other jobs).**
- Greedy evaluations during training (128 episodes each, the run's own simulator): -19.88, -19.88, 11.62 +- 1.48, 14.18 +- 2.55, 12.31 +- 2.33, 10.74 +- 2.85, 11.33 +- 2.53, 12.98 +- 2.50. `best.pt` is collection 20 (14.18).
- What this says and does not say: the default configuration learns the level-2 problem (always listening returns -19.88). The six evaluations after learning average 12.2 with about +- 2.5 each; the reference agent of the benchmark file scored 12.05 +- 1.67 on other episodes and the certified bracket is [13.26, 14.26]. Whether the learned planner reaches the reference agent is not settled by these numbers, and the checkpoint is the highest of eight noisy evaluations. The paired analysis on fresh episodes decides; it is queued behind the decoder run and starts when 9.4 GB are available.
- The level-1 development run with the decoder representation (arm 2's configuration) started at 07:21.
- C-q.6 (the probe-fit selection test) has 2 of 10 runs played. The memory guard stopped its process twice, each time losing the run in progress, because the other project's memory use swings by about 4 GB within an hour. The play now keeps every finished fit, so a stop costs at most one fit of six minutes; what is computed is unchanged.

**Addendum 2026-11-24 12:05: the decoder level-1 run and the level-2 run are analysed (development seed 100 each, CPU, 512 episodes of analysis seed 12345; not E1 results). The two representations differ sharply on the other agent's node. This bears on E1's arms.**
- **Return** (mean +- standard error over the 512 episodes; each fold's agents play the same simulator seeds; no per-episode returns are stored, so no paired error):

  | development run | reference agent | learned planner | decoded-belief agent, MLP probe | decoded-belief agent, linear probe |
  |---|---|---|---|---|
  | level 1, JEPA (arm 1's configuration) | 15.85 +- 1.27 | 14.24 +- 1.31 | 13.14 +- 1.22 | 10.55 +- 0.87 |
  | level 1, decoder (arm 2's) | 15.85 +- 1.27 | 14.78 +- 1.28 | 14.85 +- 1.29 | 10.20 +- 0.93 |
  | level 2, JEPA (arm 3's) | 14.08 +- 1.10 | 12.73 +- 1.17 | 10.54 +- 1.15 | -12.00 +- 0.52 |

  - On all three the learned planner is 1.1 to 1.6 under the reference agent, which one seed at 512 episodes cannot resolve (unpaired standard error 1.6 to 1.8). Level 2's bracket is [13.26, 14.26].
  - At level 2 the linear probe's decoded-belief agent returns -12.0, close to always listening (-19.9): the linearly decoded belief is not good enough to act on there.
- **Representation, on the scale of the history-free control** (share of the history's information about a variable that the probe recovers from the latent, 1 minus probe KL / history-free KL; trained filter / the run's untrained filter):

  | variable, probe, histories | level 1, JEPA | level 1, decoder | level 2, JEPA |
  |---|---|---|---|
  | tiger's side, linear, random | 97% / 78% | 98% / 78% | 96% / 82% |
  | tiger's side, MLP, random | 99% / 96% | 100% / 96% | 99% / 96% |
  | j's node, linear, random | 46% / 35% | **89% / 35%** | 78% / 66% |
  | j's node, MLP, random | 69% / 64% | **95% / 64%** | 93% / 91% |
  | j's node, linear, agent's own | (control pending) | **93% / 58%** | 66% / 60% |
  | j's node, MLP, agent's own | (control pending) | **97% / 86%** | 89% / 88% |

  - **The decoder latent holds the belief about j's controller node; the JEPA latent holds little more of it than an untrained recurrent network.** At level 1 the decoder recovers 89 to 97% of what the history says about j's node, where JEPA recovers 46 to 69% and the untrained network 35 to 86%. At level 2 (j's controller has 5 nodes) the untrained network already recovers 60 to 91%, and JEPA training adds 1 to 12 points.
  - A reading that fits the design (not tested): j's node reaches agent i only through its observations (the creaks of j's doors and the resets they cause). In decoder mode the observation loss shapes the filter; in JEPA mode the observation head reads a detached latent, so no gradient asks the filter to keep what predicts j's next action.
  - The level-1 JEPA run's control on the agent's own histories comes with its re-analysis (queued; its first analysis predates the control).
- **Bounds on L, MLP probe, agent's histories:** level 1 decoder: mean L1 0.125; value error 0.217 <= 2.19 (local) <= 7.23 (global); policy form 83 (local) and 289. Level 2 JEPA: mean L1 0.235; value error 0.353 <= 4.05 <= 13.3; policy form 155 and 533. The local form stays near a third of the global one, and both stay about ten times the measured value error.
- **What this means for E1** (one development seed per configuration; the draft's arms are level 1 JEPA, level 1 decoder, level 2 JEPA):
  - If the ten seeds look like these, contribution (3) on the interactive problem is carried by the decoder arm, and the JEPA arms report a latent that is no better than the untrained control on j's node.
  - The draft has no decoder arm at level 2. **Proposal for the user: add it as a fourth arm** (ten seeds; the smoke measures its cost, the plan's figure is 15 to 30 GPU-hours), or run level 2 with the decoder instead of JEPA at no extra cost. To inform that choice a level-2 decoder development run is queued on the CPU (seed 100, about 2 h and its analysis); it is not one of the draft's arms and commits nothing.
  - The CPU screen I had offered (a 5-step observation horizon, a 64-dimensional latent) is no longer the obvious next step: its first element, the decoder at the default configuration, already recovers 89% or more. I am not running it.
- **Machine:** C-q.6 has 7 of 10 runs played; the level-1 re-analysis waits for 9.4 GB. The GPU hold stands.

**Addendum 2026-11-24 13:30: user ruling on E1's arms, and the schedule that follows.**
- **The ruling (13:25): E1 gets a fourth arm, level 2 with the decoder.** The arms are level 1 JEPA, level 1 decoder, level 2 JEPA, level 2 decoder, ten training seeds each. C-s.5 (decoder minus JEPA, the learned planner's return per training seed, with its smallest equivalence margin) is read at each level. It was added before any E1 seed has run; nothing is registered yet.
- Done for it, all outside the tracked tree until the registration (`runs/week/drafts/`): the registration draft holds the four arms; the fourth arm's stage draft (`h4_e1_l2_decoder.sh.draft`) exists; the smoke has a fourth seed (103). The readout and the arm script needed no change.
- **Schedule (my estimate, not a decision).** By the plan's figure of 1.5 to 3 GPU-hours per seed the four arms take 60 to 120 GPU-hours, the smoke 7 to 12, W11 40 to 50: 107 to 182 GPU-hours, 4.5 to 7.6 days of an uninterrupted queue. For E1 to read out by 2026-12-05 the hold then has to lift by about **2026-11-26** (it was about 11-27 with three arms). The CPU development runs suggest the lower half of that range (a seed trained in 0.7 to 2.7 h on four CPU threads and was analysed in about 1 h); the GPU smoke replaces the estimate by a measurement.
- **The level-2 decoder development run has trained** (seed 100, CPU, exit 0 after 40 min): greedy evaluations -19.88, -19.88, 7.00 +- 2.42, 13.05 +- 2.42, 13.90 +- 2.04 (`best.pt`), 11.54 +- 2.74, 12.70 +- 2.47, 13.00 +- 2.49. It learns the level-2 problem as the JEPA run did. Its analysis is queued behind the level-1 re-analysis; both wait for 9.4 GB.
- C-q.6: 8 of 10 runs played.

**Addendum 2026-11-24 14:30: the level-1 JEPA development run is re-analysed with the history-free control; the two cells that were pending are filled, and the analysis reproduced itself.**
- **Reproducibility:** the re-analysis (same run, same analysis seed, CPU, two threads) gives all 151 numbers of the first report again, field for field; the 18 new fields are the control's.
- **The pending cells of the 12:05 table** (level 1, JEPA, the agent's own histories; share of the history's information about j's node recovered, trained / untrained): linear probe **64% / 58%**, MLP probe **86% / 86%**. Beside them the decoder's 93% / 58% and 97% / 86%. On the tiger's side JEPA recovers 96% (linear) and 99% (MLP) against the untrained 92% and 98%.
- So the reading of 12:05 holds on the agent's own histories as well: with the MLP probe the JEPA latent tells nothing more about j's node than the same network before training; the decoder latent does.
- **Machine at 14:29:** 5.8 GB available with nothing of jepa running (ipomcp holds 15.6 GB); jepa's waiters start nothing under 7.3 GB. Waiting: the last two runs of C-q.6 and the analysis of the level-2 decoder development run (9.4 GB).

**Addendum 2026-11-24 16:05: C-q.6 is read (log `reports/2026-11-15_interpretability/mlp_probe_fit_selection.log`; PROTOCOL, "C-q results"). The candidate fix for the MLP probe's fit holds on fresh fits. The instrument decision of the 05:30 addendum can now be taken on evidence.**
- **The rule:** keep the constant rate and the 3,000 steps; return the iterate with the lowest training loss of the last 1,000 steps instead of the last one. It uses the fit data alone.
- **On 50 fits not run before** (ten runs, fit seeds 5-9; mean L1 of the decoded from the exact belief):

  | | last iterate (the code) | lowest-training-loss iterate | cosine rate (C-q.5, fit seeds 0-4) |
  |---|---|---|---|
  | median of 50 fits | 0.0042 | 0.0042 | 0.0054 |
  | largest of 50 | 0.0289 | 0.0055 | 0.0069 |
  | above twice the median | 1 of 50 | 0 of 50 | 0 of 50 |
  | per-run mean over five fit seeds, Student-t 95% | 0.0049 [0.0039, 0.0059] | **0.0042 [0.0040, 0.0045]** | 0.0053 [0.0050, 0.0056] |
  | spread over fit seeds (standard deviation) | 0.0016 | 0.0003 | 0.0004 |

  - Where the two iterates differ, the selected one is never higher by more than 0.00001, and it always lies in the last 100 steps. The two known rises of C-q.5 (0.0176 and 0.0267) read 0.0046 and 0.0048 under the rule.
  - Limit: the fresh fits held one clear rise and two smaller ones, so the removal on unseen fits rests on those; the two known cases agree. The scope is the Tiger probe on the agent's own histories.
- **Recommendation for the decision (the user and the audit session; nothing in `src/` is changed until it is taken):** adopt the rule in `fit_mlp_probe` before E1 is registered, and re-analyse the twenty canonical Tiger runs with it on the CPU (about 42 min each, no GPU), so that one instrument serves the whole of contribution (3).
  - Consequences: `tiger.bounds.*` and the decoded-belief rows move by a few percent (the typical error falls from about 0.0045 to 0.0042) and the ledger follows; the E1 development analyses of seed 100 would be redone with it (CPU). The Wumpus probe (`fit_mlp_wumpus_probe`) does not change before W11 is read.
  - The alternative stays what it was: keep the fit, state in the paper that a refit lands four to six times higher about once in 25 to 50 fits, and accept that some of E1's 280 probe fits (four arms, seven per run) will sit on a rise.

**Addendum 2026-11-24 16:35: user ruling on the probe fit (16:04: adopt the selected iterate and re-analyse Tiger); the change is committed and the re-analysis runs.**
- **The change (`8321456`):** `fit_mlp_probe` (`src/ipomdp/interpretability/belief_probe.py`, new header section 5) returns the iterate with the lowest training loss among those of the last 1,000 steps and the final one. Rate, steps, seeding and the update sequence are unchanged; the choice uses the fit data alone.
  - Checks: on runs 1 and 5 of the canonical JEPA sweep the changed function returns exactly the values C-q.6 stored for its selected iterates (0.004552849065317216 and 0.004820260379102915, where the last iterates read 0.0176 and 0.0267). New tests: against a plain loop that records every iterate, the returned parameters are the expected iterate bit for bit, at the fit's own rate and at a rate that makes the loss oscillate; a non-finite training loss raises. The three affected test files pass (30 + 30), golden 51.
  - Not changed: the Wumpus probe (`fit_mlp_wumpus_probe`), until W11 is read. The training path is not touched (the probe is analysis code).
  - **From this commit on, every new analysis uses the new fit.** Reports written before it hold last-iterate fits: all stored Tiger and Wumpus reports, C-q.2, C-q.4, and the development analyses of 2026-11-23/24.
- **C-q.7 is registered (`d7ec5d4`) and running:** the ten JEPA and the ten decoder Tiger runs analysed again on the CPU by the analysis's own call, written to `runs/interpretability/tiger_reanalysis/`, never into a run directory. The stored reports stay the ledger's inputs.
  - Two comparisons are kept apart in its readout: against the stored reports (GPU, other episodes, old fit) and, for the JEPA runs, against C-q.4 (the same CPU episodes, old fit), where only the MLP rows can differ. The play raises unless the linear probe's bound report equals C-q.4's field for field.
  - Time: about 42 min per run on one thread, twenty runs, behind the memory guard (it loses the run in progress whenever the other project's memory swings up), so a day or more. One read after all twenty.
- **For the audit session, when C-q.7 is read:** which Tiger probe numbers the paper cites (`tiger.bounds.*`, the probe errors, the decoded-belief agent's rows): the stored GPU reports with the old fit, or the CPU re-analysis with the new one. If the latter, the ledger's sources for those ids move to `runs/interpretability/tiger_reanalysis/`, and the paper says that the analysis ran on the CPU. A third way, re-running `analyze.py` on the GPU for the twenty runs once the hold lifts (its GPU time is not measured; on the CPU a run takes about 42 min), would keep the stored episodes and change only the fit; it overwrites `analysis/report.json`, so the old reports would be copied aside first.
- **E1:** its registration will name the new fit; nothing of E1 has run. The four development analyses of seed 100 are queued to be redone with it after C-q.7 (their last-iterate reports are kept beside the new ones).

**Addendum 2026-11-25 08:20 (machine): an out-of-memory kill on Nov 24 at 21:41 was not jepa's; the level-2 decoder development run is analysed; C-q.7 has 7 of 20 runs.**
- **The kill.** ipomcp's owner session wrote at 08:10 that the kernel had killed a 13.4 GB `python3` process on Nov 24 (the machine was at 62 MB available for a minute) and that it believed it to be a stage of jepa's Tiger re-analysis. It was not:
  - the kernel's record is `global_oom, task_memcg=/, task=python3, pid=24829` at 21:41:06: a process in the root cgroup. jepa's stage runs in its own systemd unit (`jepa-tiger-re.service`) with a 2 GB cap;
  - jepa's stage was not running: its guard had stopped it at 20:42:35, and it was started again at 21:41:09, three seconds after the kill, because the kill had freed the memory. Its guard stopped it once more at 21:42:31 (4.8 GB available);
  - nothing of jepa died, and the result files are whole.
  - Whose process it was is not known to me. Two unverified clues went to ipomcp's owner: the root cgroup means a process started from a shell outside any unit, and its process id follows closely on the self-improving-agent project's test processes of 21:13 to 21:22.
  - **Correction, 08:35 (from ipomcp's owner, which asked the self-improving-agent session):** the process was most likely a study run of the game project in `~/projects/Vibe-eng` (`python3 -m hearthlab.cli --study S0-baseline-scripted`), seen at 21:37 at 5.6 GB, started 21:36:34; not confirmed by that project. My second clue was wrong: the kernel log's process ids are in another namespace than the distribution's, so their order says nothing, and the self-improving-agent project is not implicated.
  - ipomcp's new rules, which jepa's gates already meet: start a step only with its need plus 5,500 MB available; announce anything above 3 GB an hour ahead. Announced to it: the 1.2 GB re-analysis process, and four later analyses of 3.4 GB (each waits for 9.4 GB available).
- **The level-2 decoder development run is analysed** (seed 100, CPU, the new probe fit; not an E1 result). Its analysis had been launched one minute before I stopped its waiter on Nov 24 and ran to the end (17:42).
  - Return on the 512 analysis episodes: reference agent 14.08 +- 1.10; learned planner 12.17 +- 1.22; decoded-belief agent 12.62 +- 1.22 (MLP probe) and 7.22 +- 0.87 (linear; the level-2 JEPA run's linear decoded agent returned -12.0).
  - j's node, share of the history's information recovered (trained / untrained): linear 97% / 66% on random histories and 95% / 58% on the agent's own; MLP 99% / 91% and 98% / 87%. The level-2 JEPA run recovered 66 to 93%.
  - Bounds on L (MLP probe, agent's histories): mean L1 0.083; value error 0.158 <= 1.35 (local) <= 4.68 (global); policy form 52 and 187.
  - So the pattern of level 1 holds at level 2 on this seed: the decoder latent carries j's node, and the fourth arm has something to show.
- **C-q.7:** 7 of the 10 JEPA runs are analysed (each passed its equality check against C-q.4); the guard has stopped the play ten times, so the remaining 13 runs need another day. Nothing is read.

**Addendum 2026-11-25 13:45: C-q.7 is read (`378ef4d`; log `reports/2026-11-15_interpretability/tiger_reanalysis.log`; PROTOCOL, "C-q results"). The Tiger probe numbers with the new fit are as expected and tighter. One number is not explained yet and touches a paper row: the decoded-belief agent.**
- **Probe and bounds, JEPA runs, MLP probe on the agent's histories** (new fit on the CPU / stored GPU report): mean L1 0.0042 [0.0039, 0.0046] / 0.0044 [0.0040, 0.0048]; global value bound 0.233 / 0.242; measured value error 0.0455 / 0.0461; global regret bound 0.466 / 0.483; global policy form 9.3 / 9.7; local forms 0.047, 0.091 and 1.8. With the old fit on the same CPU episodes (C-q.4) the mean L1 was 0.0078 [0.0022, 0.0135]: the new interval is 16 times narrower. The linear rows equal C-q.4's on every run. So `tiger.bounds.*` move by 2 to 4% if the re-analysis is cited.
- **Decoder runs:** mean L1 0.0038 [0.0036, 0.0040] (stored 0.0042 [0.0034, 0.0049]). **The stored decoder reports hold late rises:** the random-history MLP probe reads 0.0141 and 0.0087 on seeds 6 and 7, and the agent-history one 0.0070 on seed 4, where the new fit gives 0.003 to 0.004. The decoded-belief agent of those two stored reports acted on a probe caught on a rise.
- **The learned planner's gap to the optimal agent is unchanged:** 0.03 [-0.08, 0.14] (JEPA) and -0.05 [-0.17, 0.07] (decoder) on these episodes; stored 0.02 [-0.04, 0.07] and -0.00 [-0.08, 0.07].
- **NOT EXPLAINED YET, and it touches a reported row: the decoded-belief agent with the MLP probe.** Its paired gap to the optimal agent is **-0.96 [-1.24, -0.69]** on these episodes for the JEPA runs (negative on all ten seeds) and -0.80 [-1.54, -0.05] for the decoder runs; the stored reports have -0.20 [-0.44, 0.03] and -0.09 [-0.41, 0.22] (the README's row "-0.20 +- 0.24"). With the linear probe: -7.5 against a stored -4.7.
  - The stored comparison differs from this one in the fit AND in the episodes, and C-q.4 kept no returns, so C-q.7 cannot say which it is.
  - Either answer matters. If it is the episodes: every seed is analysed on the same 512 episodes, so the Student-t interval over seeds holds nothing of the episode set, and the stored "-0.20 +- 0.24" understates the uncertainty of that row (the optimal agent itself returns 21.8 on one set and 18.5 on the other). If it is the fit: the change of 2026-11-24 made the decoded-belief agent worse and has to be reconsidered.
  - **C-q.8 is registered (`2846a03`) and running:** the old fit on these same CPU episodes for the ten JEPA runs, returns kept (two processes, about 3 hours). It must reproduce C-q.4's bound reports exactly. Its reading is stated in advance in PROTOCOL.
- **For the audit session:** do not move any ledger source before C-q.8 is read. Whatever it shows, the decoded-belief rows need a statement about the shared episode set; the planner rows do not (they replicate).

**Addendum 2026-11-25 15:55: C-q.8 is read (log `reports/2026-11-15_interpretability/tiger_reanalysis_fit_control.log`; PROTOCOL, "C-q results"). The decoded-belief agent's larger loss comes with the episode set, not with the new probe fit. The fit change stands; a reported row needs a caveat or more analysis seeds.**
- **The control:** the ten JEPA runs analysed with the OLD fit on C-q.7's CPU episodes. It reproduced C-q.4's bound reports exactly on every run.
- **Result** (decoded-belief agent with the MLP probe minus the optimal agent, paired, Student-t 95% over ten seeds): old fit on the CPU episodes -1.20 [-1.83, -0.58]; new fit on the same episodes -0.96 [-1.24, -0.69]; old fit on the stored GPU episodes -0.20 [-0.44, 0.03]. New minus old on the same episodes: +0.24 [-0.31, 0.79]; they differ visibly on one seed only, where the old fit's probe sat on a rise.
- **So:** (1) the new fit did not hurt the decoded-belief agent; on these episodes three of the ten old-fit probes on random histories were on a rise (0.012 to 0.021 against a typical 0.004). (2) The decoded-belief agent's gap depends on the episode set: about -0.2 on one set of 512 episodes and about -1.0 on another, with the same runs and the same fit.
- **What this means for the paper's row "decoded-belief agent, MLP probe: -0.20 +- 0.24"** (README table; the audit session knows where else it is cited): its interval is over training seeds on ONE shared episode set. It does not cover the episode set, whose effect is as large as the gap. "Indistinguishable from the optimal agent" is not supported for that row on the second set (-0.96, all ten seeds negative). The learned planner's rows are not affected: its gap replicates on both sets (0.02 and 0.03).
  - The same structure holds for every paired gap of the Tiger analysis: all seeds share the analysis episodes. The planner's gap is small on both sets; the decoded-belief agents' are not stable.
- **Options for the audit session and the user:**
  1. Report the decoded-belief rows on both episode sets, say that the interval is over training seeds for a fixed episode set, and claim no equivalence for them.
  2. Estimate the episode-set component: the same CPU analysis (new fit) on several further analysis seeds, about 30 min per run on one thread, so about 5 CPU-hours per analysis seed for the ten JEPA runs. With four more seeds (20 CPU-hours, about 8 h with three processes) the row gets an interval over both training seeds and episode sets (the crossed design the Wumpus rows already use). I recommend this; it needs no GPU.
- Nothing is changed in the ledger or the paper by me. The fit change (`8321456`) stands.

**Addendum 2026-11-27 11:00: the user ordered the further analysis seeds; C-q.9 is registered (`0bd25fa`) and running. The GPU hold still stands and the date I gave for E1 has passed.**
- **C-q.9:** the ten JEPA Tiger runs on analysis seeds 20261127 to 20261130 (CPU, the new probe fit), which with seed 12345 gives ten runs by five episode sets. The readout treats runs and episode sets as two crossed random factors; its interval covered 95.0 to 95.7% on synthetic tables where one set's interval over runs covered as little as 21%. Forty runs as eight processes; expected to end at about 14:30 today. One read.
- **Schedule, for the user:** the machine is free (ipomcp's queue has ended, the GPU holds 15 MiB), and jepa's hold (`runs/week/PAUSE`) is still in place. My estimate for W11, the smoke and E1's four arms is 4.5 to 7.6 days of queue. Lifted today, E1 reads out between 2026-12-02 and 2026-12-05 at the earliest; every further day moves that by a day.
- The two remaining development analyses were redone with the new fit on 2026-11-25 (level 1 decoder, level 2 JEPA); see HANDOFF for the comparison with their last-iterate reports.

**Addendum 2026-11-27 11:20: the user lifted the GPU hold; C-o (order W11) is registered and its stage is running.**
- **The ruling (about 11:00): "Lift the hold".** `runs/week/PAUSE` removed at 11:14:30.
- **C-o is registered (`9aabd06`)**, as drafted on 2026-11-22, with one note added on C-o.4: the Wumpus MLP probe keeps the last-iterate fit that analysed seeds 5-9 (changed for Tiger on 2026-11-24, not for Wumpus, so that the ten seeds share one instrument), and its per-seed values are printed. Checks at that commit: the readout (`reports/2026-10-19_eval_protocol/w11_readout.py`, moved there with the registration) gives "CHECK PASSED: 45 of 45 values of seeds 5-9 equal the ledger's" and refuses without the new seeds; fast suite 350 passed, 2 skipped; golden 51. The Wumpus analysis code is unchanged since seeds 5-9 were analysed except for an added report field (W7, `dbae0cb`).
- **Stage `g0_w11` started at 11:14:43** (attempt 1, clean tree): the guard on seed 5 first, then the recipe on seeds 10-14, the baseline and EPR. About 45 GPU-hours, expected end about 2026-11-29 11:00. One read, after all parts.
- **Next, staged only after the guard passes:** the Interactive Tiger smoke (four development seeds), then C-s's registration with its measurements, then E1's four arms. The deferred code batch (REVIEW lists A to C) waits until E1 has been read, so that all of E1 runs on one commit.
- **Machine:** the self-improving-agent session acknowledged (no GPU window without asking jepa first). ipomcp's owner session announced single 13.5 GB rows from 12:05; it is not listed right now, so my request could not be delivered: jepa's queue gates each GPU step on 8,000 MB available, which a 13.5 GB row will often block between seeds. If a seed boundary waits long, jepa may write ipomcp's `STOP_BIG_ROWS` file, which ipomcp offered for that purpose, and tell its session.

**Addendum 2026-11-29 10:30: W11 (C-o) and C-q.9 are read; E1 (C-s) is registered and its first arm runs. For the audit session: new headline numbers, and one row of the paper that needs rewording.**
- **W11 / C-o** (read once 10:25; `reports/2026-10-19_eval_protocol/w11_readout.log` and `.json`; PROTOCOL, "C-o result"). Guard passed (116 of 116 values). Seeds 5-14, Student-t 95% on the per-seed means:
  - **return per game +203.0 [+175.7, +230.2]** (seeds 10-14 alone +210.3 [+172.3, +248.3]; seeds 5-9 as read +195.6 [+137.5, +253.8]);
  - **minus the model-free baseline +143.0 [+106.1, +179.9]**;
  - **EPR minus the learned planner +180.0 [+152.8, +207.3]**, positive on 10 of 10 seeds; the registered prediction holds on both counts;
  - won 29.2%, died 1.9%, unfinished 68.9%; minus the heuristic -376.9 [-404.1, -349.7]; minus the exact-belief planner -290.9 [-318.2, -263.7].
  - The ledger ids for the ten-seed and the 10-14 versions are yours to add, from `w11_readout.json`; the existing `heldout.*` ids are unchanged (`--check` 45 of 45).
- **C-q.9** (read once 10:26; `reports/2026-11-15_interpretability/tiger_reanalysis_episode_sets.log`): the ten JEPA Tiger runs on five episode sets, crossed analysis.
  - **The learned planner minus the optimal agent: -0.010 [-0.076, 0.056]** across training seeds and episode sets (episode-set sd 0.031). The planner's equivalence holds across episode sets.
  - **The decoded-belief agent (MLP probe) minus the optimal agent: -0.48 [-1.17, 0.20]** (df 3.7). The episode set sets it (sd 0.52; run sd 0.00): per-set means range from -1.08 to +0.25, each with a narrow interval over runs.
  - **The paper's row "decoded-belief agent, MLP probe: -0.20 +- 0.24" should change.** It is one of five per-set readings; over training seeds and episode sets the gap is -0.48 [-1.17, 0.20]. Neither a loss nor equivalence is shown for that agent. The probe errors and the bounds are untouched by the episode set (e.g. MLP mean L1 0.0043 [0.0039, 0.0047]; global value bound 0.235 [0.214, 0.256]).
  - Which numbers and intervals the paper cites stays your decision; the ledger is not changed by me.
- **E1 / C-s registered (`02af2db`)** with the smoke's measured cost: about 65-75 min of training and 25 min of analysis per seed, about 63 GPU-hours for the four arms. The four arm stages are staged (h1-h4, analysis seed 20261124); arm 1 started 10:23. Expected end of all four about 2026-12-02 02:00; each arm is read once.
  - One deviation from the draft's procedure: it said to stage the arms one at a time. I staged all four, because the GPU stood idle for 19 hours (11-28 15:36 to 11-29 10:23) between the smoke and this session's next turn. Each arm still starts only after the previous one ended (one queue), and a failed arm does not stop the next.

**Addendum 2026-11-29 10:51: user ruling on the Wumpus probe fit (change it, after E1). For the audit session: nothing changes in the numbers already read.**
- **The ruling.** The Wumpus MLP probe (`fit_mlp_wumpus_probe`, `src/ipomdp/interpretability/wumpus_latents.py`) gets the rule the Tiger probe has had since 2026-11-24: the iterate with the lowest training loss among the last 1,000 steps is returned, not the last one. The held-out Wumpus runs (training seeds 5-14, analysis seed 20261019) are then re-analysed on the GPU, behind E1's last arm. Contribution (3) then uses one probe fit on both domains.
- **What is not known.** How often a Wumpus fit lands on a late rise has not been measured (C-q.5 and C-q.6 were run on Tiger only). Seeds 8 and 14 have the lowest probe scores of C-o.4 and are the candidates. The re-analysis reports the last-iterate fit and the selected fit on the same data, so it measures this.
- **Procedure.** A new PROTOCOL item is registered and pushed before any run. No file under `src/` changes before E1's fourth arm has ended, so all of E1 runs on one code state. The re-analysis must first reproduce the stored games and the stored last-iterate probe numbers of each run (a guard, as W11's); only then are the new numbers read, once.
- **For you.** The C-o numbers read on 2026-11-29 stay as registered and as read: returns do not depend on the probe. The new probe rows will be offered beside the stored ones, labelled by fit; which the paper cites is your decision, with the same question as C-q.7 for Tiger.
- **State at this hour:** a new desktop session holds the manager seat; E1 arm 1 trains seed 0 (stage `h1_e1_l1_jepa`, since 10:23); nothing of E1 has been read.

**Addendum 2026-11-29 11:05: C-t is registered (`1730b8c`) and its stage is queued behind E1; fifteen more scripts of the code audit are read.**
- **C-t** (PROTOCOL.md; script `reports/2026-10-19_eval_protocol/wumpus_probe_refit.py`): per held-out run (seeds 5-14) the analysis's two plays are repeated on the GPU, and one traced MLP fit is scored at its last iterate (the stored instrument) and at its selected iterate (the Tiger rule). The two rows differ by the rule alone. Faithfulness raises: the replayed games must equal the stored `games.npz`, and the linear and the last-iterate reports must equal the stored `report.json` on every field. No pass rule; the reading is stated in the registration.
  - It answers what C-o.4 left open: whether a Wumpus fit lands on a late rise at all, and whether seeds 8 and 14 are such fits.
  - Stage `i0_wumpus_probe_refit` runs after E1's fourth arm, about 2026-12-02 02:00 to 04:00, unattended. It is read once, by `readout`, after all ten runs.
  - One change against what I told the user at 10:51: the stage runs BEFORE the library's fit is changed, not after. The script traces the fit itself, so it needs no change under `src/`, the GPU does not wait for a session to be present, and all of E1 still runs on one state of `src/`. The library change follows as its own commit and is accepted only if `wumpus_probe_refit.py verify` shows on the stored data sets that `fit_mlp_wumpus_probe` returns the traced selected iterate bit for bit.
  - Nothing is written into a run directory; the ledger's inputs are untouched. The new rows will be offered beside the stored ones, labelled by fit.
- **Code audit, Phase 7** (`reports/2026-11-16_code_audit/REVIEW.md`, commits `a2a93c7`, `1730b8c`): seventeen report and audit scripts read in full, no code changed, 101 rows open. Nothing found changes a ledger value. Three findings you may want for the paper's method statements or the supplement:
  - The three replay checks differ in strength: `risk_localise.py` compares per-game returns, `exact_model_play.py` the mean return, `retrain_play.py` the three outcome rates. C-t's guard makes the per-game comparison for all ten held-out runs.
  - An exact-model play file holds no pairing key; its pairing with the run's stored games rests on the shared simulator stream and on the learned replay of one seed per sweep (5 and 10).
  - `repro_check.py` compares the `returns` block of two Tiger reports only; order W2's finding on the probes came from reading the reports.
- **Peers:** ipomcp and sia were told the schedule (E1 to about 12-02 02:00, C-t's stage to about 04:00).

**Addendum 2026-11-30 07:36: E1 arm 1 (level 1, JEPA) is read, once. The learned planner is below the reference agent; training adds nothing to the latent's knowledge of j's node on the agent's own histories.**
- Full result: PROTOCOL.md, "C-s result, level 1 JEPA"; logs and the JSON (85 statistics) beside it (`e1_l1_jepa_readout.*`, `e1_l1_jepa_paired_readout.log`). The ledger ids are yours to add.
- **C-s.1:** gap to the reference agent **-1.733 [-1.853, -1.613]**, negative on 10 of 10 seeds; smallest equivalence margin **1.830**; bracket [16.5510, 19.6692], width 3.118. No equivalence claim is supported at level 1 with JEPA. The measured gap (1.73) is smaller than the bracket's width (3.12), so the data cannot say where the learned planner stands against the optimum, only against the reference agent.
- **C-s.2:** on C-r's 256 paired episodes the gap is -2.999 [-3.085, -2.913]; BA-POMCP main minus ours -27.41 [-30.44, -24.39], known-T -31.81 [-36.71, -26.91]. Ours is far ahead of both, with less told to it.
- **A point for the paper's wording:** the same ten networks are 1.73 under the reference agent on one episode set and 3.00 under it on another. Neither interval contains the other number. If the paper gives one gap it must name its episode set, or give both.
- **C-s.3:** on the agent's own histories the MLP probe reads j's node from the trained latent no better than from the run's untrained filter (KL 0.130 against 0.131; gain -0.001 [-0.007, +0.005]). The tiger's side is read almost exactly (share 0.014). This is the JEPA arm; the decoder arm (running since 07:31) is the comparison C-s.5 was registered for.
- **C-s.4:** the local value bound is 6.06 where the error is 0.42 (global 17.80); the policy forms are vacuous on this problem (218 and 712).
- **Schedule:** arm 1 took 21.1 h, not 15 to 16.5. At that pace the four arms end about 12-02 22:00, and C-t's stage about two hours later. `src/`, `conf/` and the entry scripts are identical between the commits of arm 1 (`02af2db`) and arm 2 (`b7ec0c0`): `git diff` is empty.

**Addendum 2026-12-02 17:07: the remaining E1 arms and C-t are cancelled; the code base is to be migrated and every experiment rerun. For the audit session: the paper's numbers will be replaced, not extended.**
- Decided by the user today: the queued stages (E1 arms 3 and 4 at level 2, and C-t) are not run. The code moves to a new implementation (everything that does not need PyTorch's autodiff leaves Python, for speed), and the experiments are rerun on it to get fresh numbers.
- What this means for you: every number in the ledger stays a correct record of the current code, and `ledger.py` keeps exiting 0 on the stored artifacts. Once the new code exists, the experiments are rerun and the paper moves to those numbers; which ones are rerun first, and whether the paper ever cites the old ones, are yours to decide with the user.
- State of E1 at the cancellation: arm 1 (level 1, JEPA) read on 11-30 (PROTOCOL, "C-s result, level 1 JEPA"); arm 2 (level 1, decoder) finished on 12-01 and is NOT read; arms 3 and 4 never started. C-t never started.
- The GPU is free from the end of ipomcp's timing windows (expected 12-02 evening).

**Addendum 2026-12-03 02:10: E1 arm 2 (level 1, decoder) and C-s.5 at level 1 are read, the last numbers of the Python implementation (tag `python-final`); the Rust migration has started. For the audit session: new level-1 numbers; the machine's GPU is no longer jepa's.**
- **Read once 01:51** with the registered readouts, on the code of 309817b (PROTOCOL, "C-s result, level 1 decoder, and C-s.5 at level 1"; logs `reports/2026-10-19_eval_protocol/e1_l1_decoder_*` and `e1_l1_compare_readout.log`). Student-t 95% over ten training seeds:
  - learned planner minus the reference agent **-1.479 [-1.813, -1.145]** (JEPA arm: -1.733 [-1.853, -1.613]); smallest equivalence margin 1.750 (JEPA 1.830); bracket width 3.118.
  - C-s.2 on C-r's paired episodes: gap -2.512 [-2.764, -2.260]; BA-POMCP main minus ours -27.90 [-30.93, -24.87].
  - C-s.3: agent j's node on the agent's histories, MLP KL 0.049 against 0.132 for the untrained filter (gain -0.083 [-0.104, -0.062]); the JEPA arm's gain was -0.001 [-0.007, +0.005]. The decoder latent carries j's node; the JEPA latent does not, beyond an untrained network.
  - C-s.5 decoder minus JEPA: +0.254 [-0.176, +0.685], equivalence above a margin of 0.603.
- **Migration** (user, 2026-12-02; plan approved the same day): the belief-tree search, the exact domains, solvers, bounds, the exact Wumpus planner and BA-POMCP move to Rust (`rust/`, module `ipomdp._core`); the networks stay in PyTorch. The user accepts fresh, deterministic numbers instead of bit-identity with the stored runs; the headline set is rerun (Tiger JEPA and decoder, the Wumpus held-out recipe with its references and baseline, E1's four arms, BA-POMCP C-r). The failed-remedy screens (C-a to C-n) stay recorded as run on the Python code. The user also said the work may not go to IJCAI 2027.
- **Machine (user, 2026-12-02):** the GPU now belongs to the self-improving-agent project and the CPU and memory to ipomcp; jepa asks the user before any GPU use. The reruns therefore wait for the user's word.

**Addendum 2026-12-04 14:30: migration phase 4 is in (`ab24e11`): the exact solver, its LPs, HSVI, the information relaxation, the policy graphs and the I-Tiger folds run in Rust, and the I-Tiger benchmark files are rebuilt beside the old ones. For the audit session: the old level-1 file's upper end lies 1.04e-5 below its proven bound; no printed number changes.**
- **The folds** are the old ones bit for bit (digests 957782ffdac6d103 and 040365f4b6004495). The LPs now return a primal-dual certificate; HiGHS's answers held to 1e-7.
- **Rebuilt files**, by the same recipe (`runs/benchmarks/rust/itiger_level{1,2}.pt`; `reports/2026-12-02_rust_migration/README.md`, phase 4, with the logs beside it):

  | Level | Old file | Rebuilt file |
  |---|---|---|
  | 1 | [16.550986, 19.6692], 49,909 vectors | [16.552576, 19.66921038], 50,898 vectors |
  | 2 | [13.26268325, 14.2574], 67,241 vectors | [13.26268325, 14.25737529], the old 67,241 vectors within 5.7e-13 |

- **For you: the old upper ends were 4-decimal prints.** The old files stored the delay-2 relaxation bound as its 4-decimal print.
  - Level 1: 19.6692 is 1.04e-5 below the proven 19.66921038, so strictly that upper end is not a proof.
  - Level 2: 14.2574 is 2.5e-5 above the proven 14.25737529, which is valid.
  - Every number E1's readouts print is unchanged at its precision (width 3.118). The new files store the full values, and the reruns use them.
- **Speed on the CPU:** the level-1 file took 32 min in all (about 15.5 h before); level 2 took 21 min (about 7.1 h).
- **One registered differential check failed, and its cause is found.** The unseeded level-1 HSVI searches of the two implementations part at an exact left-right tie at the fourth decision of trial 1 (margin 7.1e-15), and both are valid searches. The trajectories are identical on tie-free random POMDPs and on the level-2 fold over 1,000 trials (`compare_bounds.log`, `compare_hsvi.log`).

**Addendum 2026-12-04 20:35: migration phase 5 is in (`cb45ec9`, `1043f96`, `efc21a4`, `11b40eb`): the span bounds, BA-POMCP, the exact Wumpus belief, the reference agent and the exact search model of a finite POMDP run in Rust. For the audit session: no stored or printed number changes, but C-q.3's exact-model comparison was rerun and its fall at N = 128 is not reproduced.**
- **C-q.3's comparison on the exact model, rerun** (`reports/2026-11-16_code_audit/planner_budget.py` on the Rust tree; log `reports/2026-12-02_rust_migration/planner_budget.log`, table in that folder's README, phase 5). The episodes differ from the old run's, because the env's draws changed in phase 2. The frontier-depth bound holds in both runs.
  - Zero leaves, minus optimal per episode (+- 1.96 s.e.): -3.59 at N = 2, -4.29 at N = 4, -5.11 at N = 16, -0.04 at N = 32, -1.41 at N = 64, **-1.53 +- 2.54 at N = 128** (old run: -4.26 +- 2.81).
  - V3 leaves: -3.22 at N = 4 and -0.20 at N = 128. V8 leaves: -0.07 at N = 8 and optimal from N = 32.
  - Every budget agrees with the old run within noise; the largest |z| is 1.41, at N = 128.
  - The oscillation stands: zero leaves lose about 5 at N = 16 and nothing at N = 32. The fall at N = 128 is not a stable feature. If the paper illustrates the horizon effect, the N = 16 against N = 32 contrast (or the oscillation in words) survives both runs.
- **Scripts the reruns will name** (for their PROTOCOL registration):
  - C-r is `reports/2026-10-19_eval_protocol/ba_pomcp_baseline.py`, now on the Rust BA-POMCP. Against the numpy implementation its decisions and belief updates agree in distribution (largest |z| 2.83). It writes `runs/baselines/ba_pomcp_rust/` and reads `runs/benchmarks/rust/itiger_level1.pt`. `runs/baselines/ba_pomcp/` stays the record of the numpy implementation.
  - C-s.2's `itiger_paired_episodes.py` is replaced by `reports/2026-10-19_eval_protocol/paired_episodes.py`, which serves Tiger and I-Tiger. Its readout computes BA-POMCP minus ours from the campaign's own evaluation files.
- **The heuristic (`reference_risk0.4`)** replays python-final's 256 games identically except at exact ties of danger (2-3 games of 256). The ledger's stored held-out numbers are unchanged. A rerun differs from them only through those ties and the new random streams.
- **Speed (CPU):**
  - span bounds x11 at the level-1 I-Tiger scale, about 33 s per seed;
  - BA-POMCP decisions x14 to x25; the whole C-r campaign is projected at about 4 CPU-hours (the I-Tiger campaign took about 41 h on 4 workers);
  - Wumpus reference play x61 to x131;
  - exact searches x32 to x66.
- **Next:** phase 6 (throughput) needs a GPU window; phase 7 (the reruns, each registered in PROTOCOL by you first) follows it.

**Addendum 2026-12-05 23:15: migration phase 6 (throughput on the GPU) is measured (`f89acab`). For the audit session: nothing printed changes; the reruns' launch setting and seed concurrency change no bit; one decision about the queue is with the user.**
- **Measured** (`reports/2026-12-02_rust_migration/README.md`, phase 6; logs `throughput.log`, `gpu_checks.log`). Minutes of training per seed:
  - with the queue's blocking kernel launches, one seed at a time: Tiger 50, Interactive Tiger level 1 53, the Wumpus recipe 154;
  - with asynchronous launches and two seeds at a time: 24, 28 and 170 for each seed, so 5.0, 4.2 and 0.71 seeds per hour.
  - The headline reruns (20 Tiger, 40 Interactive Tiger and 10 Wumpus seeds) need about 78 hours of training at the present setting and about 28 with the faster one.
- **No result depends on the setting.** Fingerprint cases and a real-size Tiger run end in byte-equal states under blocking launches, asynchronous launches and two runs at once. A registration therefore need not fix the launch setting or the number of concurrent seeds; `sweep.py --parallel k` is not part of a sweep's recorded condition.
- **The GPU acceptance test passes** on the migrated code (5 passed).
- **With the user:** whether the queue drops `CUDA_LAUNCH_BLOCKING=1`, the workaround for the WSL driver fault of 2026-11-14. The queue already reruns a seed that hits the fault.
- **Machine:** since 2026-12-05 the GPU is jepa's (sia is paused). ipomcp holds two quiet timing windows from 12-06 about midday to about 12-08, during which jepa runs nothing; the reruns follow, each registered by you first.

**Addendum 2026-12-06 12:40: the queue launches asynchronously from now on, one seed at a time; a correction on who registers the reruns.**
- **The launch setting (user, 2026-12-06: drop it, one seed at a time).** `runs/week/queue.sh` exports `CUDA_LAUNCH_BLOCKING=0` and `tools/fingerprint/gpu_run.sh` defaults to it. No number depends on it (`gpu_checks.log`). The driver fault of 2026-11-14 is still caught: a step is rerun once, a seed up to five times from scratch.
- **Time.** The headline reruns need about 43 hours of training at this setting (78 with blocking launches).
- **Correction.** The two addenda above say the reruns are registered "by you". Registrations are written by the manager session, as C-o, C-s and C-t were: each is committed to PROTOCOL before its stage starts and reported here. What the paper claims from the results stays with you.
- **Machine (user, 2026-12-06).** ipomcp has priority on RAM, cores and quiet windows. Its timing windows run from 12-06 06:40 to about 12-08 in the morning; jepa runs nothing on the GPU before they end, unless ipomcp's owner session allows one process beside them.

**Addendum 2026-12-08 09:45: the reruns have started. PROTOCOL C-u is registered; the Tiger sweeps run; the four E1 arms are queued behind them.**
- **C-u** (`reports/2026-10-19_eval_protocol/PROTOCOL.md`; commits `2d5a155`, `3a6d449`): the designs of C-q.1's Tiger sweeps and of C-s, unchanged, on the code frozen at `f89acab`. Sweeps `runs/sweeps/rust_tiger_jepa`, `rust_tiger_decoder`, `rust_itiger_l1_jepa`, `rust_itiger_l1_decoder`, `rust_itiger_l2_jepa`, `rust_itiger_l2_decoder`. Level 2 runs for the first time. The Interactive Tiger arms are analysed against the rebuilt benchmark files (`runs/benchmarks/rust/`; level 1 [16.5526, 19.6692], level 2 [13.2627, 14.2574]).
- **Stated in advance (C-u.3):** each rerun against the stored Python-code sweep of the same design, Welch's interval for every paired gap. An interval that excludes zero is a discrepancy to look into before the rerun's number is used.
- **Readouts,** once per arm: `reports/2026-12-02_rust_migration/tiger_rerun_readout.py` (it reproduces your ledger's Tiger numbers on the stored sweeps) and `e1_readout.py` as in C-s. Results follow here. The stored results stay in PROTOCOL as read; which numbers the paper cites is yours to decide.
- **Do not read** `runs/sweeps/rust_*` (logs included), `runs/tiger/rerun/*.sweep.log` or `runs/itiger/e1/rust_*/sweep.log` before the readouts.
- **Expected end:** about 2026-12-09 04:00 (20 Tiger seeds at 15 minutes, 40 Interactive Tiger seeds at 18).
- **A second form of the WSL driver fault** (2026-12-07, "illegal memory access" after a device stall of 7 min 45 s, asynchronous launches, a development seed of the smoke): the queue reruns it since `dcdb805`. One fault in about 3.2 hours of asynchronous runs; none in the blocking stages since 2026-11-14. Every rerun of a seed is listed in `runs/week/aborted.log` and will be reported with the result. Details: `reports/2026-12-02_rust_migration/README.md`, phase 7.
- **Not yet registered:** the C-r BA-POMCP campaigns on the Rust implementation (C-s.2's comparison waits for them) and the Wumpus recipe with its references.

**Addendum 2026-12-08 14:50: C-u.1 is read. On the migrated code the Tiger probes and mean gaps replicate; the tight equivalence of C-q.1 does not. This touches a headline number, so it is for you to weigh.**
- **Result** (PROTOCOL "C-u result, canonical Tiger"; log `reports/2026-12-02_rust_migration/tiger_rerun_readout.log`; twenty seeds, analysis seed 12345, 512 episodes):

  | learned planner minus optimal | JEPA | decoder |
  |---|---|---|
  | rerun, mean [Student-t 95%] | -0.23 [-0.66, +0.19] | -0.11 [-0.25, +0.03] |
  | stored | +0.02 [-0.04, +0.07] | -0.00 [-0.08, +0.07] |
  | equivalence margin, rerun / stored | 0.578 / 0.063 | 0.226 / 0.061 |

  - The means are not distinguishable between the implementations (Welch p = 0.22 and 0.14). The spread over seeds is: standard deviation 0.59 against 0.08 (JEPA) and 0.20 against 0.10 (decoder). One JEPA run (seed 7) is 1.79 under the optimal agent; nothing is excluded.
  - So the ledger's `tiger.learned.gap_equivalence_margin` (0.063, "0.33% of V*(b0)") is not what the migrated code gives: it gives 0.58 (3.0%) for JEPA and 0.23 (1.2%) for the decoder.
  - Probes: every mean L1 and the share of suboptimal decoded decisions agree with the stored sweeps.
  - The decoded-belief agent with the MLP probe is -1.13 and -0.96 under the optimal agent (stored -0.20 and -0.09). That is the size of the episode-set component of C-q.9, and the rerun's episodes are another set.
- **Seen after the read (post hoc):** the large losses are runs whose `best.pt` is an early checkpoint (collection 15 or 20 of 40); early selections also occur in the stored sweeps, with small gaps. The in-training evaluation curves of the two implementations agree at every evaluation point.
- **What is not known:** whether the larger spread is chance in which checkpoint a run selects, or a property of the migrated code.
- **Registered, running tonight (C-u.4, post hoc):** the twenty stored Python-code runs analysed by the migrated code on the rerun's episodes (stage `k1a_tiger_stored_on_rust`, about 17:50, behind E1's first arm). If their planner gaps stay tight on these episodes, the analysis side is cleared and the spread lies in the reruns' networks or selected checkpoints. It also settles the decoded-belief agent's flag.
- **A further test I can register if you or the user want it:** every run of both implementations analysed at its last checkpoint instead of `best.pt`, which would show whether the selection rule carries the spread. It needs a small script, no change of `src/`.
- **E1's arms** run as queued; first read about 18:00 (level 1, JEPA).

**Addendum 2026-12-08 18:15: C-u.4 and the first E1 arm are read. The Tiger equivalence of 0.06 was the stored episode set; the stored networks themselves give 0.21 on the rerun's episodes. Level 1 with JEPA replicates in its representation results and is closer to the reference agent than the stored arm; a control for that difference is queued (C-u.5).**
- **C-u.4** (PROTOCOL "C-u.4 result"; log `reports/2026-12-02_rust_migration/tiger_stored_on_rust_readout.log`): the twenty stored Python-code Tiger runs, analysed by the migrated code on the rerun's 512 episodes.

  | learned planner minus optimal | JEPA | decoder |
  |---|---|---|
  | stored networks on the rerun's episodes | -0.13 [-0.23, -0.03] | -0.10 [-0.21, +0.01] |
  | rerun (C-u.1) | -0.23 [-0.66, +0.19] | -0.11 [-0.25, +0.03] |
  | stored networks in their stored reports | +0.02 [-0.04, +0.07] | -0.00 [-0.08, +0.07] |
  | equivalence margin, in the same order | 0.208, 0.578, 0.063 | 0.190, 0.226, 0.061 |

  - On the same episodes the rerun and the stored networks are not distinguishable in the planner's gap (Welch p = 0.59 and 0.89).
  - The ledger's `tiger.learned.gap_equivalence_margin` (0.063) holds for the stored episode set only. The same networks on another episode set give 0.21 (JEPA) and 0.19 (decoder), with the JEPA interval excluding zero. C-q.9 had already measured this second factor on the Python code (five episode sets, means +0.03 to -0.09); -0.13 is inside the prediction interval of those five and near its lower end, so a loss of about 0.1 in the migrated evaluation play is neither shown nor excluded by one set.
  - What remains particular to the rerun is one JEPA run (seed 7, -1.79, `best.pt` from collection 15): no stored network is below -0.46 on these episodes.
  - The decoded-belief agent with the MLP probe is near -1 on every stored run on these episodes: C-u.3's flag on it was the episode set.
  - **For the paper:** a claim that holds the episode set needs several analysis seeds on the migrated code (as C-q.9 on the Python code). It is not run yet; tell me if you want it registered.
- **C-u.2, arm 1** (PROTOCOL "C-u result, level 1 JEPA"; log `reports/2026-12-02_rust_migration/e1_rust_l1_jepa_readout.log`, `runs/sweeps/rust_itiger_l1_jepa/e1_readout.json`; bracket [16.5526, 19.6692]):
  - Learned planner minus reference agent **-1.073 [-1.146, -1.000]** (stored -1.733 [-1.853, -1.613]); equivalence margin 1.132 (stored 1.830).
  - C-u.3 flags that difference: +0.66 [+0.53, +0.79]. It is not yet a difference between the implementations: other episodes, another benchmark file, and the stored arm's networks lose 1.73 on one episode set and 3.00 on another.
  - The representation replicates: agent j's node on the agent's own histories has MLP share 0.144 against 0.142 untrained (gain +0.002 [-0.004, +0.008]; stored -0.001); the tiger's side 0.014; the whole state 0.110.
  - The bounds replicate (value error 0.43 against a local bound of 6.10; 3.0% suboptimal decisions).
  - Cost: 0.20 h of training per seed (stored 1.30 h); the arm took 3 h 14 min (stored 21.1 h).
- **Registered and queued:** C-u.5, the stored level-1 arms (JEPA and decoder) analysed by the migrated code against the rebuilt benchmark file on the rerun's episodes (stage `k2a_e1_l1_stored_on_rust`, after arm 2, about 80 minutes).
- **Running:** arm 2 (level 1, decoder) since 17:56; arms 3 and 4 follow.

**Addendum 2026-12-09 00:30: E1 arm 2 and C-u.5 are read. Level 1 replicates on the migrated code. The stored arms' larger gaps (-1.73 and -1.48) were their episode set: the same stored networks give -1.09 and -0.97 on the rerun's episodes.**
- **Level 1 on the migrated code** (PROTOCOL "C-u result, level 1 JEPA" and "C-u result, level 1 decoder, and C-s.5 at level 1"; bracket [16.5526, 19.6692]; reference agent 17.514 on the analysis episodes):

  | | JEPA | decoder |
  |---|---|---|
  | learned planner minus reference agent | -1.073 [-1.146, -1.000] | -1.089 [-1.177, -1.001] |
  | equivalence margin | 1.132 | 1.160 |
  | agent j's node, agent's histories: MLP share / untrained share | 0.144 / 0.142 | 0.033 / 0.144 |
  | its gain over the untrained filter (KL) | +0.002 [-0.004, +0.008] | -0.102 [-0.110, -0.095] |
  | decoded-belief agent (MLP) minus reference | -1.82 [-2.49, -1.15] | -0.75 [-1.01, -0.49] |

  - **C-s.5, decoder minus JEPA:** -0.016 [-0.112, +0.080], equivalence margin 0.094 (stored +0.254 [-0.176, +0.685], margin 0.603).
  - The qualitative finding of the stored arms stands: the decoder's latent reads the other agent's node on the agent's own histories, the JEPA latent does not, and the two planners' returns do not differ.
- **C-u.5** (PROTOCOL "C-u.5 result"; `reports/2026-12-02_rust_migration/e1_l1_stored_on_rust_readout.log`): the stored networks analysed by the migrated code on the rerun's episodes give -1.086 [-1.161, -1.010] (JEPA) and -0.968 [-1.236, -0.701] (decoder); rerun minus stored on the same episodes +0.01 [-0.08, +0.11] and -0.12 [-0.39, +0.15]. Nothing is flagged on the same episodes.
  - **For the ledger and the paper:** the stored level-1 gaps of -1.73 and -1.48 are one episode set's values. The same ten JEPA networks lose 1.73, 3.00 (the paired episodes of C-s.2) and 1.09 on three sets. As on the canonical Tiger, an interval over training seeds does not hold the episode set; the probe results do not move with it.
- **Cost:** 0.20 and 0.25 h of training per seed; the arms took 3 h 14 min and 4 h 9 min (the second beside another project's CPU queue). No driver fault in either.
- **Running:** arm 3 (level 2, JEPA) since 00:04; arm 4 follows; both read in the morning.

**Addendum 2026-12-09 07:45: E1 is complete on the migrated code. Level 2 (first run ever) is read: the learned planner is about 1.6 under the reference agent with either representation, more than the bracket's width of 0.995, so level 2's cut rule does not apply.**
- **The four arms** (PROTOCOL "C-u result, level 1 JEPA", "... level 1 decoder ...", "... level 2 JEPA", "... level 2 decoder ..."; ten seeds each, analysis seed 20261124, 512 episodes, Student-t 95%; logs `reports/2026-12-02_rust_migration/e1_rust_l<l>_<rep>_readout.log`, statistics in `runs/sweeps/rust_itiger_l<l>_<rep>/e1_readout.json`):

  | | level 1 JEPA | level 1 decoder | level 2 JEPA | level 2 decoder |
  |---|---|---|---|---|
  | bracket of V*(b0), width | [16.553, 19.669], 3.117 | the same | [13.263, 14.257], 0.995 | the same |
  | reference agent on the episodes | 17.514 | 17.514 | 14.646 | 14.646 |
  | learned planner minus reference | -1.073 [-1.146, -1.000] | -1.089 [-1.177, -1.001] | -1.564 [-1.705, -1.423] | -1.637 [-1.836, -1.437] |
  | equivalence margin | 1.132 | 1.160 | 1.678 | 1.798 |
  | decoded-belief agent (MLP) minus reference | -1.82 [-2.49, -1.15] | -0.75 [-1.01, -0.49] | -1.99 [-2.69, -1.28] | -0.72 [-0.93, -0.50] |
  | j's node, agent's histories: share / untrained | 0.144 / 0.142 | 0.033 / 0.144 | 0.107 / 0.114 | 0.022 / 0.124 |
  | decoder minus JEPA at the level (C-s.5), margin | | -0.016 [-0.112, +0.080], 0.094 | | -0.073 [-0.306, +0.161], 0.262 |

- **Level 2's cut rule:** the bracket (0.995) is narrower than the measured gap (1.56 and 1.64), so level 2 is not "bracketed only". Since the optimum is at most the bracket's width above the reference agent, the learned planner's loss to the optimum lies between 1.56 and 2.56 (JEPA) and between 1.64 and 2.63 (decoder). At level 1 the same reasoning gives 1.07 to 4.19.
- **What holds at both levels:** the decoder's latent reads the other agent's node on the agent's own histories and the JEPA latent does not, and the two learned planners' returns do not differ (margins 0.094 and 0.262).
- **New at level 2:** with the decoder, the reference agent's policy on the decoded belief loses 0.72 while the learned planner loses 1.64 (planner minus decoded-belief agent -0.92 [-1.17, -0.67], 10 of 10 seeds). Most of that planner's gap is therefore not in the latent. With JEPA the two are not distinguishable (+0.43 [-0.31, +1.16]).
- **Caveat that applies to every return here:** one episode set. C-u.4 and C-u.5 showed that the gap to the reference agent moves with the episode set by more than the seed interval (level 1, stored networks: 1.73, 3.00 and 1.09 on three sets). The level-2 reference agent's 14.646 is above U, so this set is a favourable one.
- **Not done:** C-s.2 (BA-POMCP on the paired episodes) waits for the C-r campaigns on the Rust implementation, which are not registered yet; the Wumpus recipe rerun is not registered yet.
- **Cost of the whole of E1:** 14 h 34 min of queue time for forty seeds (the stored level-1 JEPA arm alone took 21.1 h); no driver fault.

**Addendum 2026-12-09 22:20: user rulings on a reviewer seat's critique. The venue is ICANN 2027, the Wumpus held-out rerun gets a crossed design, the BA-POMCP rerun is held for tuning, and five checks are ordered.**
- **The review.** On 2026-12-09 the user started a reviewer seat (session `review-jepa-ipomdp-paper`) to write a critical ICANN 2027 review: `runs/audit/ICANN2027_REVIEW_2026-12-09.md`, untracked, score weak reject with a path to accept. It makes no Overleaf, PROTOCOL, queue or `src/` edits. The manager seat's verdict on each item is in that file's section 8.
- **User rulings (plan-mode dialog, about 22:10):**
  1. The target venue is **ICANN 2027** (LNCS), replacing IJCAI 2027.
  2. **C-v**, the Wumpus held-out rerun (still a draft: `reports/2026-12-02_rust_migration/wumpus_heldout_C-v_DRAFT.md`), uses five crossed analysis sets: 20261019 and four new ones. It cites the crossed interval, adds the exact-belief planner at 50 simulations as an equal-budget row, and reports `latest.pt` beside `best.pt`.
  3. The **C-r rerun on the Rust implementation is held**. A development sweep of the UCB constant and the budget comes first, with a true-model POMCP row, and then the campaign is re-registered.
  4. **Ordered:** the Tiger untrained-filter probe control; the Tiger regret-sum estimator of the policy loss, sum of gamma^t (V*(b_t) - Q*(b_t, a_t)) along exact beliefs; every Tiger run of both implementations at `latest.pt`; the Wumpus grab-reward and terminal-value checks, with the count of pruned terminal branches at fatal steps and a delta = 0 control (development seeds); and the no-ToM level-0 reference on the I-Tiger folds.
- **~~Correction to C-r~~ WITHDRAWN 2026-12-11.** The note claimed PROTOCOL line 604 misstated BA-POMCP's UCB constant. It did not: "20 (max R - min R)" is the product 2200, and that is the published constant (Katt, Oliehoek & Amato 2017, Table 1; `ba_pomcp.py`, section 4). So the baseline runs as published, and its weak result on the continuing Tiger is explained in that module's section 4b. The user's hold on the C-r rerun stands until the user changes it. The reviewer's ask is now: the published arm plus a tuned arm beside it (the true-model row already exists). **User ruling 2026-12-11: the hold is lifted.** C-r is rerun on the Rust implementation with the published arm unchanged plus a tuned arm, whose constant and budget are chosen on development seeds; it will be registered before its first run.
- **For the paper (the audit seat's or the user's call):** no Tiger, I-Tiger or Wumpus number should be moved into the paper until C-u's open questions and C-v are settled. The reviewer's text items (M1, M6, M7d, minor) are listed in its file.

**Addendum 2026-12-11 07:10: the five checks are registered as C-w and the BA-POMCP published arm as C-x; C-v is drafted to the crossed design; the BA-POMCP tuned arm waits for the code freeze to end.** Nothing has been read, and no paper number moves.
- **C-w** (PROTOCOL, after C-u) registers the ordered checks A1-A4 and A8 before any of them ran on its data. Each has a script, its quantities, a stated reading and no pass rule.
  - A1: the untrained-filter probe control on C-u.1's 20 Tiger runs.
  - A2: the regret-sum estimator on the same runs over five evaluation sets. It runs on the JEPA sweep only if one run and set takes more than 10 minutes on one thread.
  - A3: all 40 Tiger runs at their last checkpoint, paired with `best.pt`'s reports of C-u.1 and C-u.4 (GPU queue, about 1.3 h).
  - A4: the learned value at the Wumpus gold, the GRAB reward, idling and a delta = 0 replay, on development seeds 0-1 (GPU queue, about 0.3 h). The count of pruned terminal branches is dropped by agreement with the reviewer: the death penalty enters through the edge reward, which is never pruned.
  - A8: two references that do not model agent j, on the level-1 and level-2 folds: the paper's level-0 type, and the best of the sixteen growl counters, which uses the creaks. Their exact values go against the certified brackets, and their returns go against the learned planner on C-u.2's episodes. At the steps where the reference agent and that counter would act differently, it records whose action the learned planner takes. Predicted before any run: the counter's, in all four arms, each decided by a Student-t interval over its ten runs. The counters' values at level 1 were seen before (best 15.3567, 1.196 under the lower bound).
  - The registration is committed once the CPU checks have passed, after the other project's quiet window of 12-11.
- **C-v**, the Wumpus held-out rerun, is drafted in full (`reports/2026-12-02_rust_migration/wumpus_heldout_C-v_DRAFT.md`). It follows the crossed ruling of 12-09 and the rulings of 12-11.
  - EPR plays on all five sets.
  - The last checkpoint is played on all five sets, with probes on set 1. The probes at `best.pt` are on set 1 only.
  - The draft adopts these review comments: the learned planner at 1 and 10 simulations, EPR minus the exact planner at 50 simulations, and the crossed interval over seeds × games as the one to cite, with seeds × sets beside it.
  - About 88 GPU-hours in two stages. It is registered after two development stages pass: l1 (the pairing fix: the heuristic's rows are played on the GPU, as in the analysis) and l2 (every new tool end to end on development data).
- **C-r:** BA-POMCP's UCB constant is fixed in the compiled core as H (max R - min R). Tuning it needs a code change, which the freeze of the reruns forbids until C-v is done.
  - The published arm is registered as **C-x** (PROTOCOL, after C-w): C-r word for word on the Rust core, with C-s.2 at level 1 and the Tiger comparisons against C-u's rerun agents. It can run during C-v: about 4 CPU-hours, on the CPUs jepa already uses.
  - The tuned arm is registered on its own before its first tuning run, after C-v. Its outline is fixed in C-x so that reading the published arm first cannot steer it.

**Addendum 2026-12-11 12:20: C-v is registered (PROTOCOL, between C-u and C-w) and queued; C-w's checks are running.** Nothing has been read, and no paper number moves.
- **C-v**, the held-out Wumpus rerun on the migrated code, crossed over five analysis sets, was registered after the development stages passed. l1 passed its pairing check: the heuristic's rows, now played on the GPU, equal the analysed sweep's. l2 ran every new tool end to end on development data. Its cost line holds their times: about 83 GPU-hours, 40 in m0 (training and the set-1 analyses) and 43 in m1 (every other play, 34 of them EPR). The earlier estimate of 88 counted the sweep's whole per-seed overhead for each last-checkpoint analysis, which takes about 5 minutes. m0 and m1 run behind C-w's GPU checks A3 and A4.
- **C-w:** the readout's check against the stored C-o design passed (all 46 values), and so did the rehearsals of A1, A2 and A8. A2's first registered job took 268 s, so A2 covers both sweeps (logged in the change log). A8's references passed both built-in checks on their first full run. The CPU checks run one at a time (about 10 to 14 CPU-hours); each readout runs once, after all its runs.

**Addendum 2026-12-11 13:15: C-w's A3 is read (PROTOCOL "C-w result, A3").** It compares the last checkpoint (collection 40) with `best.pt` on all 40 Tiger runs, on C-u.1's episodes. No ledger number changes. What the paper cites is the audit session's decision.
- **The learned planner's gap, last minus best, contains zero in every sweep:**
  - migrated code: +0.18 [-0.26, +0.61] JEPA, +0.02 [-0.09, +0.13] decoder;
  - stored runs: +0.10 [-0.01, +0.21] JEPA, +0.08 [-0.06, +0.23] decoder.
  - By the registered reading, selecting by the best evaluation does not drive the Tiger headline. All four differences favour the last checkpoint.
- **At the last checkpoint the migrated arms are closer to the optimal agent:** JEPA -0.055 [-0.128, +0.018] (at `best.pt` -0.23 [-0.66, +0.19], C-u.1), decoder -0.089 [-0.169, -0.009].
- **C-u.1's JEPA seed 7** is -1.79 at `best.pt` (collection 15) and -0.03 at its last checkpoint, inside the other seeds' spread (-0.33 to +0.02). By the registered reading its loss at `best.pt` is a selection effect. C-u.4 could narrow that run only to "training or selection".
- **No change between the checkpoints:** the decoded-belief agents' gaps do not differ between the two. The probes are as good or slightly better at the last checkpoint (descriptive).

**Addendum 2026-12-11 13:18: the tuned BA-POMCP arms are registered as C-y (PROTOCOL, after C-x), before any run of C-x.** Nothing has been read.
- **Grid:** the UCB constant c from the published 2200 down to 2.2 in half-decades, crossed with N in {50, 10^3, 10^4}: 21 settings per domain.
- **Development:** three runs per setting on streams disjoint from C-x's, then 64 episodes of a development seed (never seed 11). The highest development mean wins.
- **Two arms per domain:** the best overall, and the best at our budget N = 50.
- **Reading:** the advantage reading rests on BA-POMCP minus ours (Welch) alone. If it contains zero, we claim no advantage over a tuned BA-POMCP.
- **When:** after C-v, which ends the code freeze the required exploration argument needs. Cost: about 26 CPU-hours of development and at most 20 for the arms. The cores are to be agreed with the ipomcp project.

**Addendum 2026-12-11 13:30: C-w's A4 is read (development data; PROTOCOL "C-w result, A4"), and C-v's first stage, m0, started at 13:22.**
- **The value at the Wumpus gold is one error, consistently backed up.** V - Q1(z, GRAB) is -2.65 and +0.06, beside V - 999 of +40 and +34 (development seeds 0 and 1). The error is the post-game value: a finished game is valued +34 to +44 instead of 0. That holds at the game-over children of GRAB and FORWARD and at every post-game latent.
- **The double value's two heads share the error:** the same sign at every latent whose truth is exact, Pearson 0.61 to 0.99. The review asked for this correlation before the paper presents the double value as a remedy; at these states the double value does not decorrelate the errors. How the paper words this is the audit session's decision.
- **The reward head is exact where the answer is known** (R(z, GRAB) without GLITTER: -1.01 and -1.00). The two-hot bins are 0.09 apart at 0, so the post-game error is not a matter of the bins' resolution.
- **delta = 0 changes no detectable return** (+7.9 [-2.8, +18.6] and +7.3 [-11.1, +25.7] per game), as predicted, so the review's withdrawal of M7c stands.
- **Idle GRABs** are 30% to 45% of the actions in the unfinished games.

**Addendum 2026-12-11 13:35: C-w's A8 is read (PROTOCOL "C-w result, A8"). On the Interactive Tiger, the learned planners decide like a growl counter that ignores agent j.**
- **The registered prediction holds in all four arms.** D is the set of steps where the j-modelling reference agent and the best growl counter (t2.restart_from_growl, which uses the creaks and holds nothing about j) would act differently. There the planners take the counter's action at 99.7% and 98.5% of D (JEPA, levels 1 and 2) and at 94.1% and 79.8% (decoder). Over all steps, the JEPA planners' actions equal the counter's at 99.95% and 99.84%.
- **Their returns sit just below the counter's** (-0.07 to -0.24 per episode, all four intervals below zero). Their loss to the reference agent (1.07 to 1.64) is therefore the counter's, the price of not modelling j. The folds do reward modelling j: the optimum exceeds the counter by at least 1.20 (level 1) and 1.04 (level 2).
- **The decoder arms are the partial exception.** They take the reference agent's action at 5.9% and 20.2% of D. At level 2, the reference agent's rule applied to the decoder's decoded belief beats the counter by 0.68 [0.47, 0.90], while that arm's planner does not.
- **For the paper (the audit session decides the wording):** the learned agent does not act on a model of the other agent; it learns the best counting policy. The decoder's latent carries j's node (C-s.3), but its planner mostly does not use it. This bears on how contribution (2) is stated.

**Addendum 2026-12-11 19:54: C-w's A1 and A2 are read (PROTOCOL "C-w result, A1" and "C-w result, A2"), which completes C-w.**
- **A1, the untrained-filter control: training adds a large, consistent gain in both Tiger sweeps; every trained-minus-untrained interval excludes zero.**
  - The run's own untrained filter already decodes the belief to a mean L1 of 0.017 to 0.024 with the MLP probe, and its decoded-belief agent loses 3.4 to the optimal agent.
  - Training lowers the probe errors 4- to 7-fold and makes the MLP probe's suboptimal decisions 19 to 30 times rarer. It improves the decoded-belief agent by 2.1 [1.4, 2.8] (JEPA) and 2.4 [1.7, 3.0] (decoder).
  - For the paper (the audit session decides the wording): probe numbers on Tiger are best stated beside this control, since an untrained GRU decodes much of the belief.
- **A2, the regret-sum estimator: the registered prediction holds.**
  - For the decoded-belief agents, the regret sum's episode-set sd is 0.000 to 0.034, against 0.42 to 0.77 for the paired return gap.
  - The regret sum's crossed mean lies inside the paired gap's interval in all six rows. In three rows the paired gap's noisy mean lies just outside the regret sum's narrow interval.
  - It resolves what the paired gap cannot:
    - the decoded MLP agents' loss: -0.30 [-0.35, -0.25] (JEPA) and -0.28 [-0.44, -0.13] (decoder), where the paired gap gives intervals of about 1.6 to 1.9 points that contain zero;
    - the decoder learned planner's -0.025 [-0.046, -0.004].
  - Per-episode sd falls about 30-fold for the decoded MLP agents.
  - For the paper (the audit session decides): the regret sum is the low-noise estimator for the decoded-belief agents' gaps on Tiger. One set alone can make the decoded MLP agent beat the optimal agent on the paired return (+0.46 and +0.89 on set 20261129).
- **C-w is complete:** A1, A2, A3, A4 and A8 are read. The C-x CPU runner started at 19:50.

**Addendum 2026-12-11 20:00: which probe each Tiger decision number uses (raised by the internal review; PROTOCOL "C-w result, A1", the note at its end).**
- **Two different probes.** The suboptimal-decision rate, one-step regret and value error (the analysis's bounds, and A1) use the probe fitted on the planner's histories, scored on the planner's held-out histories. The decoded-belief agent, whose return gap is reported, plays with the probe fitted on random histories, on its own trajectories.
- **A support shift in small.** In A2 that agent goes off argmax Q* at least once in 78% (JEPA) and 62% (decoder) of its 100-step episodes. That is at least 0.78% and 0.62% of its decisions, 5 to 7 times the 0.14% and 0.09% of the planner-fit probe on the planner's histories. It is the same kind of shift as on Wumpus.
- **For the paper (the audit session decides):**
  - state each rate with its probe and its histories;
  - check that no bound computed with one probe is paired with a return played with the other;
  - the regret sum (A2) is the Tiger estimator with the least noise, and it depends far less than the paired return on decisions flipped by the device the probe was fitted on.
- **Proposed, not ordered (the user decides):**
  - (a) the random-fit probe's decisions scored on the decoded agent's own histories, minutes of CPU per run;
  - (b) A2's regret sum at the last checkpoint, beside A3's paired gap, about 3 CPU-hours after C-x.

**Addendum 2026-12-11 21:23: C-z is registered (PROTOCOL C-z). The two Tiger follow-ups proposed at 20:00 were ordered on the ruling of 2026-12-11.**
- **C-z.1:** the decoded-belief agent's decisions on its own histories, split by probe (random-fit or planner-fit) and by histories (random, planner, its own). It checks itself against A1 and A2.
- **C-z.2:** A2's regret sum at the last checkpoint, and last minus best on the five episode sets. It checks itself against A2 in the seven runs whose `best.pt` is the last checkpoint.
- **When:** on the CPU after C-x, about 6 to 7 CPU-hours from about midnight. Each part is read once.
- **Amended before any run (21:41), on four comments of the internal review:** C-z.2 prints a one-sided 95% upper bound on the loss and states that it supports no equivalence claim. It also names its exact zeros in last minus best. C-z.1 cites the agent's own count of decisions off argmax, prints a replay count, and splits the difference from A1 in both orders with no shares. For the paper: Tiger's near-optimality reads "loses at most X per episode (95% upper confidence bound)", not "matches".

**Addendum 2026-12-12 02:11: C-x is read (PROTOCOL "C-x result"). Ours is ahead of every BA-POMCP arm on both domains, as in C-r.**
- **Tiger:** gaps to the optimal agent: ours -0.029 [-0.148, +0.091] (JEPA) and -0.123 [-0.263, +0.016] (decoder); BA-POMCP main -6.514 [-7.549, -5.480]. BA-POMCP minus ours is -6.49 [-7.52, -5.45], and -41.7 at our budget of 50.
- **Interactive Tiger, level 1:** gaps to the reference agent: ours -1.373 and -1.449; BA-POMCP main -25.285. BA-POMCP minus ours is -23.9 [-27.3, -20.6].
- **For the paper:**
  - Seed 11 gives other episodes on the migrated code than in C-r: the optimal agent scores 20.071 there, the reference agent 15.702.
  - An Interactive Tiger gap to the reference agent on one set of 256 episodes carries about ±2.1 of episode-set noise beyond its seed interval (post hoc). Our gap moved from C-s.2's -3.00 / -2.51 to -1.37 / -1.45 with the episodes.
  - Post hoc, the weak prior's two catastrophic runs are the mirrored model, like C-r's run 9.


**Addendum 2026-12-12 10:46: the internal review on C-x, and the crossed intervals (PROTOCOL "C-x and C-s.2, post hoc").**
- **The Interactive Tiger gaps with a crossed seeds x episodes interval** (post hoc, no run; `paired_crossed_intervals.py`):
  - C-x's -1.373 (JEPA) has the crossed interval [-3.509, +0.763], and -1.449 (decoder) has [-3.567, +0.669]. So on one set of episodes the planner is not shown below the reference agent.
  - C-s.2's gaps still exclude 0.
  - On Tiger the crossed intervals are 1.1 and 1.4 times the registered ones, and nothing changes.
  - The internal review advises citing the crossed interval for the Interactive Tiger gaps, with the registered one beside it.
- **Beside the BA-POMCP table in the main text, not in a footnote** (the internal review):
  - **Not sample-matched.** At BA-POMCP's 20,000 learning steps, ours is at the always-listen level (-19.88 at 32,000). The claim is final performance after 12.8 times the experience. BA-POMCP is told the states and the rewards; ours is not.
  - **What the Interactive Tiger margin measures.** The 24 points measure POMCP's search on the fold at c = 2200, not model learning: in C-r, the true model at point-mass confidence also lands about 35 below. Lead there with C-y's tuned arm, and quote the true-model level beside the published arm.
  - **The weak arm.** Report all ten runs, with runs 1 and 5 named as the mirrored model. Give the eight-run mean only beside them, labelled.
  - **known_t's "an early model opened less often" stays out.** The campaign files keep returns only, not actions, so the open rates cannot be counted without a replay.
- **C-y:** its development stays as registered (the internal review agrees). If the top settings overlap within their intervals, the paper says so.
- **Proposed, not ordered (the internal review's A13): an Interactive Tiger regret sum against the best growl counter.**
  - It is A2's identity, with the counter's exact vectors on the fold in place of the optimum.
  - It would give the planner's value without sampling the reference agent. With the certified bracket, that bounds its loss to the optimum from below (about 1.1 at level 1).
  - It would also re-estimate A8's level-2 return rows, which rest on one episode set.
  - It needs a replay of the analysis episodes, and it waits for a ruling.

**Addendum 2026-12-12 11:49: C-z is read (PROTOCOL "C-z result"); A13 is registered as C-aa and runs; the internal review's notes on the Interactive Tiger interval and on the literature.**
- **The decoded-belief agent's error rate (C-z.1), for the paper.**
  - The number to cite is the agent's own share of decisions off argmax Q*: 1.75% [1.43, 2.07] (JEPA) and 1.29% [0.52, 2.06] (decoder) with the MLP probe, and 16.4% with the linear probe in both sweeps.
  - A1's 0.14% and 0.088% count the planner-fit probe on the planner's held-out histories. They describe that probe on the planner's distribution, not the agent whose return gap is reported. A1's "19 and 30 times rarer than untrained" holds for that cell only; there is no untrained counterpart of the agent's own rate.
  - In both orders of the split, the larger step is the probe (fitted on random histories), and the agent's own histories add a small part.
- **The learned planner at the last checkpoint (C-z.2), for the paper.**
  - It loses at most 0.016 per episode (JEPA) and 0.036 (decoder) to the optimal agent: one-sided 95% upper confidence bounds by the regret sum, with no equivalence claim, since no margin was fixed.
  - At `best.pt` the JEPA bound is 0.309, mostly because seed 7's `best.pt` is collection 15. Last minus best contains zero for every agent.
  - To decide for the Tiger row: the last checkpoint has no selection and the tighter bound; `best.pt` is what the earlier tables report.
- **What the Interactive Tiger crossed interval measures** (the internal review, on the post hoc of 2026-12-12).
  - In C-x's crossed analysis the run component is 0.000 (JEPA) and 0.408 (decoder), against an episode sd of about 17, and the planners play the growl counter at 99.84% to 99.95% of their steps (A8).
  - So the interval is in effect the standard error, over the 256 episodes, of the counter-like play minus the reference agent: it measures the episode set, not the training seeds. The paper should say so.
  - C-aa replaces the sampled reference with the counter's exact value.
- **A13 is ordered (ruling of 2026-12-12) and registered as C-aa (`443eef7`).** Its runner started behind C-z. The references passed at 11:42; the first play was stopped at 11:46 by the ipomcp project's PAUSE, and it starts again when the PAUSE is gone.
- **Literature notes of the internal review (2026-12-12), for the paper's text.** They are its reading of the papers; the recent ones were not checked here.
  - (a) Narrow novelty claim E.1. One-oracle-component-at-a-time attribution exists for fully observed latent planners: H. Li, "Where Does Latent Planning Fail?" (NeurIPS 2026 workshop); Min et al., arXiv 2610.05550; also Jia et al., arXiv 2611.25347.
    - Claim only the belief-space version: an exact filter and observation model inside the belief tree, with the error read as a value-of-information term.
    - Cite Li and Min as the fully observed counterparts.
  - (b) Taufeeque et al. (arXiv 2407.15421, the recurrent network that plays Sokoban) find a causal plan representation. A sentence saying otherwise is wrong.
  - (c) arXiv 2611.02047 shows R^2 >= 0.83 at initialisation, which supports reporting KL and L1 against an untrained filter instead of R^2.
    - Its write construction is a fitted belief-to-activation encoder, not inverted probes, and it is the one C-q.2 uses. One sentence citing it defends C-q.2.
  - (d) Its factorisation does not apply to the Interactive Tiger. Agent i sees neither j's actions nor j's growls: that is the coarse-grained case, in which the belief is entangled. So "separate subspaces for the side and j's node" is not a prediction.
    - An optional j-node test would first measure the entanglement on the exact filter, then probe and write in the joint belief. It is not ordered.
  - (e) arXiv 2611.28919's bound is on latent cost, not task regret. Its near-tie optimism argument (sigma sqrt(2 log L)) belongs beside C-g.
  - (f) Cite IPOMDP-Net (AAAI 2019) and arXiv 2602.17737 (AAMAS 2026) beside the Interactive Tiger claims. The certified bracket remains ours.

**Addendum 2026-12-12 11:55: the internal review on C-z. Its three precisions are applied to PROTOCOL "C-z result": the 10 of 16 interaction intervals that exclude zero, listed; the backup check's log; and the planner's set-12345 gap against A3's, reconciled (same episodes, CPU against GPU, near-tie flips).**
- **Checkpoint convention.** Decide the last checkpoint against `best.pt` once, for both domains, after C-v is read (C-v plays both on all five sets). Do not decide per domain by which bound is tighter.
  - C-z.2's registration names the last checkpoint as the statement free of selection. So citing 0.016 and 0.036 with `best.pt`'s 0.309 and 0.042 beside them is defensible.
- **The decoded-belief agent's gap is not the representation's cost.**
  - In C-z.1 the excess error comes mostly from where the probe was fitted (random histories), and little from the agent's own histories differing from the planner's. The planner-fit probe on the planner's histories errs at 0.14% and 0.088%.
  - So the paper must not present the decoded agent's return gap as what the representation loses.
  - Proposed, not ordered: a probe fitted on random plus planner histories. It waits for a ruling.
- **For the methods: why one shared episode set fails.**
  - At the last checkpoint, on set 20261129, the seeds-only paired gaps of the decoded MLP agents are +0.433 [0.102, 0.763] (JEPA) and +0.936 [0.598, 1.275] (decoder): "significantly ahead of the optimal agent". On the same episodes the regret sum gives -0.368 and -0.258.
  - A2 found the same at `best.pt`: +0.460 and +0.886, against -0.311 and -0.297.
  - It is the clearest example of what the seeds-only interval on one shared set gets wrong, and of what the regret sum fixes.

**Addendum 2026-12-12 22:30: C-aa (A13) is read (PROTOCOL "C-aa result"). On the Interactive Tiger the regret sum against the growl counter resolves every learned planner below the reference agent; the decoder arm's decoded-belief agent is above the counter at both levels, so A9 goes to the user.**
- **For the paper's Interactive Tiger rows** (crossed intervals; regret sum, with the plain return beside it):
  - The learned planners minus the reference agent: -1.354 [-1.508, -1.200] (JEPA) and -1.412 [-1.594, -1.231] (decoder) at level 1; -1.208 [-1.377, -1.039] and -1.251 [-1.429, -1.072] at level 2; on C-x's paired episodes (set B, level 1) -1.215 [-1.411, -1.019] and -1.262 [-1.473, -1.051]. The plain-return intervals on the same episodes contain 0 in five of these six rows (all but the level-2 decoder planner).
  - The composite (the agent, then the counter) loses at least 1.214 (JEPA) and 1.198 (decoder) to the optimum at level 1, and 1.025 and 1.026 at level 2 (one-sided 95%, against the certified bracket). This is a certified statement about the composite, not about the agent's own infinite-horizon value.
  - The planners are at the counter's value or just below it: JEPA -0.036 [-0.057, -0.014] at level 1, -0.033 [-0.086, +0.021] at level 2. This supports the negative finding (ruling of 2026-12-12): the planners play a policy that ignores agent j.
  - The regret sum's per-episode sd is about a tenth of the plain gap's (1.79 against 17.25 at level 1). It replaces the episode-set noise that the 11:49 addendum described.
- **A9: the latent's information about agent j is usable in the decoder arm.** The decoder arm's decoded-belief agent (MLP probe, then the certified lower-bound sets) beats the node-blind counter by +0.550 [+0.393, +0.708] at level 2 and +0.535 [+0.409, +0.661] at level 1. Its composite loses at least 0.352 at level 2, against the planner's 1.026.
  - The JEPA arm's decoded agent does not beat the counter (-1.238 at level 1; -0.197 [-0.582, +0.188] at level 2), so the statement is about the decoder arm only.
  - A8's +0.681 holds in sign; its size by the regret sum is +0.550.
  - The registered reading: A9 asks why the planner does not use the information. A9 waits for the user's ruling.
- **The internal review on C-aa (2026-12-13), precisions for the paper:**
  - "Usable information about j" is established for the decoder arm's latent; "training creates it" is not. C-aa played no untrained filter's decoded agent against the counter, and at level 2 an untrained GRU already recovers most of j's node (C-u.2's probe control). The restriction to the decoder arm rests on C-aa together with that control: the JEPA probes gain nothing over the untrained filter on j's node, the decoder's do.
  - The JEPA arm's decoded agent is below the counter at level 1 (-1.238 set A, -1.324 set B) and not resolved at level 2; its probe is fitted on random histories, which C-z.1 showed adds most of the decoded agent's error on Tiger.
  - The gap between decoded-belief play and the learned planner is about 0.6 at both levels (decoder arm: +0.535 against -0.095 at level 1, +0.550 against -0.075 at level 2), not only at level 2.
  - A methods example beside Tiger's set 20261129: on set B, the decoder arm's decoded agent minus the reference agent is +0.437 [+0.245, +0.629] by the seeds-only plain return ("significantly ahead") and -0.698 [-0.823, -0.574] by the regret sum on the same episodes.


**Addendum 2026-12-13 01:28: C-ab is read (PROTOCOL "C-ab result"). On the canonical Tiger, a probe fitted on random and planner histories removes most of the decoded-belief agent's loss; the random-fit agent's loss is not the representation's cost.**
- **For the paper's Tiger row of the decoded-belief agent** (regret sum; one-sided 95% upper confidence bounds on the loss per episode, no equivalence claim):
  - with the mixed probe (256 random + 256 planner histories): -0.060 [-0.080, -0.041] (JEPA) and -0.042 [-0.056, -0.028] (decoder); it loses at most 0.076 and 0.054, that is 0.39% and 0.28% of V*(b0);
  - with the random-fit probe (A2): at most 0.336 and 0.412.
  - Mixed minus random: +0.238 [+0.195, +0.282] and +0.242 [+0.093, +0.390], positive in every seed. So the fit set accounts for most of the random-fit agent's loss. Report both probes. The sentence "the decoded agent's gap is what the representation loses" must not appear; "the representation's cost is at most 0.076 / 0.054 per episode" may.
  - Its own decisions off argmax Q*: 0.29% and 0.19%, against 1.75% and 1.29% with the random-fit probe (C-z.1).
- **The linear probe** (no expectation) improves too, but still loses about 1.5 per episode (bounds 1.64 and 1.84), so the linear-decodability statements stay as they are.
- **Methods:** on set 20261129 the paired return gap of mixed minus random is negative in both sweeps, while the regret sum is positive (+0.245, +0.255). This is a third example, beside A2's and C-aa's, of what one shared episode set does to the plain gap.
- **This closes the 11:55 note** "the decoded-belief agent's gap is not the representation's cost": the proposal it named was ordered (C-ab) and is read.

**Addendum 2026-12-14 16:10: C-v is read (PROTOCOL "C-v result"). EPR's gain, the baseline gap and the probes reproduce C-o; C-v.5 finds four discrepancies (the recipe plays about +37 per game better against the references on the migrated code, and the agent-history pit probe errs more), so the rerun's return and its reference gaps wait until these are looked into.**
- **Usable now, for the paper** (crossed over ten seeds x 2,560 games; these reproduced C-o in C-v.5):
  - EPR minus the learned planner: +197.3 [+173.1, +221.5], positive on every seed. Main diagnostic.
  - The recipe minus the model-free baseline: +178.7 [+148.9, +208.6], positive on every seed. The baseline returns +63.1 [+50.7, +75.5].
  - The probes on set 1: cell 76.5%, heading 84.3%, pit error 0.0614 on random histories.
- **New quantities** (no C-o counterpart):
  - EPR minus the exact-belief planner at the equal budget of 50 simulations: +94.3 [+76.6, +112.0]. At 50 simulations the exact model with the learned leaf beats the exact model with the full-information leaf; the exact planner at 1000 simulations returns 504.5.
  - The search budget: the recipe at 50 minus at 1 is +114.4 [+75.5, +153.4]; 50 minus 10 is +14.4 [-2.3, +31.1]. The paper must not say the budget makes no difference.
  - The last checkpoint minus `best.pt`: +0.8 [-14.1, +15.7]; it is the same collection on 8 of 10 seeds. This answers the checkpoint-convention question for Wumpus (M3); the convention is to be fixed once for both domains.
- **Held until the discrepancies are looked into:** the recipe's return (+241.8 [+214.8, +268.7]) and its gaps to the heuristic (-330.0), the exact-belief planner (-262.7 at 1000 simulations, -103.0 at 50) and the rates. The C-o numbers (203.0 [175.7, 230.2] and its gaps) remain the paper's numbers meanwhile. The user and the internal review decide the investigation.

**Addendum 2026-12-21 20:24: C-v.5's discrepancies are looked into from the stored files (PROTOCOL "C-v.5 looked into", post hoc). The draw of the games can account for the return-side ones, but only just. C-v.6, the direct test, is registered; the paper keeps C-o's numbers until it is read.**
- **For the paper now:** nothing changes. The rows held on 2026-12-14 stay held; those marked usable stay usable.
- **What was found:**
  - Analysis seed 20261019 gives other games in the two implementations. With the draw of the games in the interval, the rerun's recipe is +37.1 [-15.2, +89.3] per game above the stored one; the sharpest file-only comparison gives +35.4 [-5.6, +76.3] (p = 0.09).
  - The pit-probe discrepancy goes with the number of states: the rerun's networks finish their games sooner.
- **C-v.6** (about 5.4 GPU-hours): the ten stored networks play the rerun's games. Its rule was fixed before the run (ruling of 2026-12-21). If N, the rerun's minus the stored networks' return on the same games, has a Welch interval that contains zero, the paper's primary Wumpus numbers become C-v's (the recipe 241.8 [214.8, 268.7]), C-o's 203.0 [175.7, 230.2] stays as the record of the Python code, and the text says which difference stays possible. If not, the paper keeps C-o's until the cause is found.
- **For the methods, beside the Tiger examples:** two designs that each play one shared set of games cannot be compared by their spread over training seeds. Here the seeds-only test flags with a probability of 22 to 24% instead of 5%.
- **A9 is ordered** (ruling of 2026-12-21), both parts: the decoded-belief agent of an untrained filter against the growl counter (CPU), and exact components in the decoder planner of the Interactive Tiger, level 2 first (GPU).
- **Order and timing:** C-v.6, A11 (registered as C-ac), A14 (registered as C-ad), the two controls below, then A9's GPU part and A10, only in GPU slots agreed with the ipomcp project; the CPU work (C-y, A9's control, the controls' plays) after 2027-01-11.
- **Two representation controls are ordered** (ruling of 2026-12-21, after a check of the recent literature) and registered before their code is in `src/`; files and steps in `reports/2026-12-21_representation_controls/`:
  - **C-ae, the frozen filter:** the agent on a GRU that keeps its random initial weights, on Tiger and on Interactive Tiger level 1. It says whether training the representation raises the return, which no current row of the paper shows.
  - **C-af, self-prediction without a stop-gradient** (Slow SVReg, arXiv 2611.35007), on Interactive Tiger level 1. It says whether the loss of agent j's node is special to the EMA recipe. Until it is read, the paper writes "with an EMA target" wherever it states that negative result.

## STATUS 2026-11-23 00:25 (the only jepa session) — E1's benchmark file is written; C-r I-Tiger is read; level 2 is ordered and under way

**E1's benchmark file** (`runs/benchmarks/itiger_level1.pt`, written 2026-11-23 00:14:45).
- Certified bracket of V*(b0) on the 26-state fold: **[16.5510, 19.6692]**. 49,909 lower-bound vectors after 1,000 HSVI trials; fold digest 957782ffdac6d103. The file loads, and its L(b0) recomputes from the stored vectors.
- Log: `reports/2026-11-16_code_audit/itiger_benchmark_artifact_rerun.log`. The run spans three launches (`fc7c793`, `d10b21b`, `04be051`): it was paused once for memory and stopped once by the host crash, and continued from its checkpoint each time. The search code was the same at all three commits.
- A cross-check that cost nothing: the first, failed run had also ended with 49,909 vectors, as a deterministic search must.

**C-r I-Tiger, read once** (PROTOCOL.md "C-r result, I-Tiger"; log `reports/2026-10-19_eval_protocol/ba_pomcp_itiger_readout.log`).
- The reference agent scores 16.306 on the 256 paired episodes. Gap to it per episode, Student-t over 10 runs:
  - main (T uninformed, O oriented): return -14.10, gap -30.411 [-33.433, -27.388];
  - known_t (T known as well): return -18.50, gap -34.809 [-39.712, -29.906].
- No learned agent of ours exists on this problem yet; that comparison comes with E1.
- **Two numbers I flagged in the protocol, to be explained by post hoc diagnostics (labelled as such):**
  - the upper reference is not above the main arm (post hoc Welch, known_t minus main: -4.399 [-9.826, +1.029]);
  - known_t's return falls during its own learning period (-5.06 to -13.83 per 2,000-step block).
- Planned diagnostics, CPU only: the accuracy of each run's learned O and T, and BA-POMCP with the true model on the same episodes (search against learning), as was done on Tiger.

**Level 2.** The user ruled on 2026-11-22 that E1 also covers level 2, after I had reported that the level-2 problem cannot be built as coded and had recommended level 1 only.
- **What blocks the coded route:** j's level-1 controller needs a bracket of width 0.5, and HSVI's upper end stalls at 43.6 against 16.55 on that fold.
- **Measured so far** (scratch scripts; they become tracked with the implementation):
  - j's level-1 problem equals i's (same fold digest), so the benchmark's vectors are j's lower bound too.
  - Extracting a controller from that lower bound fails. `stationary_graph` on the first 828 and 2,157 vectors at prune epsilons 0.05 to 0.5 gives 26 to 71 nodes with exact values between -14.3 and +5.1 (the lower bound there is 15.8 to 16.2): one witness belief per node does not fix a successor in a 26-dimensional belief space. The lower bound's own pointer controller is a plan tree: 26,274 reachable nodes of 39,941 at trial 770, none mergeable, each path ending in "listen forever" after 65 to 13,823 steps.
  - Small controllers evaluated exactly: among 16 growl counters (thresholds 1 to 4, four rules for a heard creak), the best is threshold 2 with "restart from the growl heard with the creak": **5 nodes, exact value 15.3567**, against j's optimum in [16.55, 19.67]. An exact local search over single changes of an action or a successor, with up to 12 spare nodes, reaches 15.4516; 24 random starts end at -20 (always listen) or at 15.40 to 15.42.
  - With the 5-node controller, i's level-2 fold has 14 states (digest 040365f4b6004495). HSVI after 100 trials brackets it in [13.24, 48.19]: the upper end stalls again, so the relaxation's bound is needed there too.
- **Open, for the user:** which controller defines j at level 1. I work with the 5-node growl counter until told otherwise.

**Added 01:15 — the diagnostics of C-r I-Tiger are done** (`a510cb9`; PROTOCOL.md, "Post hoc diagnostics" under the I-Tiger result; all post hoc, labelled).
- No run converged to the mirrored model. known_t learned its observation model nearly exactly (growl accuracy 0.835 to 0.857 against 0.85); main learned it partly (0.715 to 0.822).
- **BA-POMCP with the TRUE model loses -35.419 +- 6.538** on the same 256 episodes, as much as the arms that learned (-30.4 and -34.8), and opens a wrong door in 36.7% of the episodes. The deficit is the search, as on the canonical Tiger.
- That explains both flagged numbers: both arms sit at the level the search allows, and known_t moves towards that level as its model becomes right.

**Added 01:15 — level 2 is built** (`720c12d`; measurements in `reports/2026-11-16_code_audit/level2_controller.py` and `.log`, which replace the scratch numbers above: the pointer controller has 32,637 reachable nodes of 49,909 at trial 1,000, paths of 65 to 17,064 steps).
- **j at level 1:** the best member of a declared family of 16 growl counters by exact evaluation (`interactive.py`, section 7). For the experiment's settings it is "threshold 2, restart from the growl heard with a creak": 5 nodes, exact value 15.3567, with j's optimum in [16.5510, 19.6692]. So j at level 1 is approximate, by at most 4.31 and by 1.19 against the best known policy.
- **i's level-2 problem:** 14 states, digest 040365f4b6004495. Its certified bracket is **[13.2220, 14.2574]**, width 1.04 (`itiger_level2_benchmark.log`): the relaxation gives 15.0473 / 14.5153 / 14.2574 at delays 0 / 1 / 2, seeded HSVI 13.2220 after 60 trials. Threshold policies on the exact belief reach 13.00 +- 0.20.
- **Its benchmark file** (`runs/benchmarks/itiger_level2.pt`): the 1,000-trial lower-bound run started at 01:11 under a supervisor, as for level 1.
- **A fault removed on the way:** a bracket kept its pointer controller in dense form (K x A x O x K). That lost the first 17-hour run and cost 2 GB in every Interactive Tiger process. `Bracket` now keeps index arrays and builds the dense form on request; such a process peaks at 0.8 GB, and the level-1 fold's digest is unchanged.
- **Gates at `720c12d`:** fast suite 316 passed, 2 skipped; golden 51 identical; `tests/test_interactive.py` 27 fast and 2 slow.
- **For the audit session, when E1 is registered:** three arms (level 1 with JEPA and with the decoder, level 2 with JEPA); the paper must say that j at level 1 is the best small declared controller, not j's optimum.

**No paper number and no ledger value changed.**

## STATUS 2026-11-22 18:45 (the manager seat) — the host crashed at 03:47; nothing of jepa is lost; the benchmark run continues from trial 760

**The crash.**
- The host went down without a clean shutdown at about 03:47 on 11-22: Windows logged Kernel-Power 41 and "the previous shutdown was unexpected". WSL's journal ends at 03:46:46 with ten seconds of relay time-outs. A Windows Update restart followed at 04:30, and WSL came back at 18:36.
- It was not a planned restart, and I see no cause on jepa's side: one CPU process of 0.5 GB was running, the GPU was idle, and 10 to 12 GB of memory were available (ipomcp's STATUS at 03:47:07 says 10.5 GB).

**What was checked after it.**
- Git: `HEAD` = `origin/main` = `04be051`, the tracked tree is clean, `git fsck` reports nothing.
- The search's checkpoint loads: trial 760, 39,245 vectors, digest 957782ffdac6d103. The run had been about 10 minutes past it.
- The C-r I-Tiger result files are all there (100 per arm); the campaign had finished 8 minutes before the crash.
- The queue service is active and idle, and the GPU hold (`runs/week/PAUSE`) is in place.

**E1's benchmark run.** The supervisor and the run are up again since 18:42:11 at commit `04be051`, continuing from the checkpoint (660 MB). 240 trials remain; on the idle machine the problem was rebuilt in 22 s against 50 s before, so I expect it within about 5 hours. The benchmark file does not exist yet, and C-r I-Tiger stays unread until it does.

**Sessions.** After the restart a terminal session in this repository carries the manager session's name. I asked it for its role at 18:42; until it answers, only this desktop session acts as manager.
- **Added 18:50.** It was a second copy of this conversation. It changed nothing and closed.
- **Added 18:50: one worker.** The user said in this session that the WSL reviewer no longer works on the project. This session now holds the reviewer's duties as well: Phases 2-4, the BA-POMCP baseline, the E1 analysis plumbing and the C-r I-Tiger readout. C-r I-Tiger is read once by this session after the benchmark file exists, by the registered command.

## STATUS 2026-11-22 03:45 (the manager seat) — the C-r I-Tiger campaign is complete; the benchmark run is at trial 760 of 1,000; the reviewer seat is taken

**Reviewer seat.** The WSL session `jepa-ipomdp-reviewer-handoff` (first listed as `jepa-ipomdp-4e`) holds the phase 2-4 reviewer seat. It reports that the user approved it at about 20:10 on 2026-11-21. Its commits since then:
- `19e6d23` and `1cbbffa`, comment only: single-version headers of `world_model.py`, `mcts.py`, `heads.py`, `layers.py`, `history_filter.py`, `search_model.py` and `wumpus_reference.py`. The last one cited an untracked file; it now states the reason itself.
- `d783f0d`: E1's probe control. The same probes run on the run's untrained (initial) filter, paired on the same histories, and go into `report.json["untrained"]`. `analyze_interactive` now takes the initial filter as an argument.
- **Checked by the manager at `1cbbffa`:**
  - each commit touches only the reviewer's paths and its REVIEW.md rows;
  - the seven files of the two comment-only commits are code-identical with docstrings stripped (my own comparison);
  - golden: 51 identical; `tests/test_interactive_analysis.py`: 7 passed.

**C-r I-Tiger campaign: complete.** It ended at 03:39 on 11-22 with 180 of 180 jobs done, and its watchdog never acted. The reviewer reads it out once, after the benchmark file exists.

**E1's benchmark run.**
- It has not been paused since 18:44:53 on 11-21.
- At 03:36: trial 760, L(b0) = 16.5482, 39,245 vectors, 479 MB. (HSVI's own upper end is 44.39; the file's U is the relaxation's 19.6692.)
- At about 12 minutes per 10 trials, trial 1,000 lands between 08:30 and 09:30.
- L has not moved in the third decimal since trial 740 (16.5477). The run keeps its 1,000 trials: the count was fixed before the run, and I do not shorten it after seeing L.

**Machine.** jepa holds about 0.5 GB of memory now. The GPU hold stands; nothing of jepa ran on the GPU.

## STATUS 2026-11-21 18:37 (the manager seat, a fresh desktop session since 18:12) — E1's benchmark run restarted with checkpoints; review of the domain files; sessions; a schedule estimate

**Sessions.**
- **Manager:** a fresh desktop session since 2026-11-21 18:12. The previous manager session wrapped up at 18:05.
- **Reviewer:** `review-jepa-phases-2-4` wrapped up at about 18:10; its notes for a successor are in `runs/audit/REVIEWER_SESSION_HANDOFF.md` (untracked). A fresh WSL session, `jepa-ipomdp-4e`, is listed and was sent the state; it had not answered at 18:37.
- **ipomcp's owner:** the desktop session `ipomcp-desktop-owner` since 18:11 (its STATUS note).

**E1's benchmark file** (`runs/benchmarks/itiger_level1.pt`; not written yet).
- **Code, `0a42eac`:** `bounds.hsvi_vector_bracket` writes the whole search state every N trials (replaced atomically) and continues from it. A continued run equals the uninterrupted one bit for bit: two tests on the canonical Tiger, and 2 + 2 against 4 trials on the level-1 fold. A checkpoint of another model, another epsilon or more trials than the budget raises. It also reports progress. `hsvi()` is unchanged.
- **Run:** systemd user unit `jepa-itiger-benchmark`, started 18:32:41 at commit `fc7c793` (clean tree) by `runs/benchmarks/launch_itiger_level1.sh`. CPU, 2 threads, nice 10; the kernel caps the unit at 4.2 GB. Running the launcher again after an interruption continues the search and loses at most 10 trials.
- **Log:** `reports/2026-11-16_code_audit/itiger_benchmark_artifact_rerun.log`, committed when final. The failed run's log stays as `itiger_benchmark_artifact.log`.
- **Progress at 18:35:** trial 50, L(b0) = 16.3422, U(b0) = 52.03, 3,502 vectors, 2.4 GB. About 2 GB of that is the level-0 problem's dense controller, held for the whole run; the previous 1,000 trials took about 17 h.
- **When it ends:** L, the vector count and the digest (957782ffdac6d103, matched by a 2-trial smoke) go here and to the reviewer seat, which then reads C-r I-Tiger once.
- **Added 18:42: paused at 18:38:31, at trial 80 (L(b0) = 16.4280, 5,583 vectors), and now supervised.**
  - Why: MemAvailable fell to 2.85 GB a second time. The C-r campaign had entered its evaluation phase and grown from 3.3 GB to its announced 5 GB, ipomcp's jobs were at 12.5 GB, and my run was flat at 2.3 GB. Its checkpoint makes a stop cost minutes, and the campaign's watchdog would otherwise have stopped the campaign.
  - My start gate of 7.5 GB had counted the campaign at its size of that moment, not at its announced size. That was my error.
  - Now: `runs/benchmarks/supervise_itiger_level1.sh` (unit `jepa-itiger-supervisor`, log `runs/benchmarks/supervisor.log`) restarts the run from its checkpoint at 6.5 GB of MemAvailable and stops it again when MemAvailable stays under 3.3 GB for 2 minutes, so it yields before the campaign's watchdog. It ends when the benchmark file exists, or with an error if the run ends by itself without the file.
  - The file's time of arrival now depends on ipomcp's load; I asked its owner to hold 10 GB until the campaign ends.
- **Added 18:50: running again since 18:44:53, from the checkpoint, at 0.7 GB.**
  - The script now releases the level-0 brackets before the search (`d10b21b`). Their dense controllers were 2 GB of the 2.3 GB; the trial values are unchanged (trials 10, 20 and 30 equal the first run's).
  - The supervisor could not restart the run between 18:39 and 18:44: a systemd unit's PATH does not hold `uv`, and my launcher called it by name. It now uses the absolute path.
  - At 18:46:48: trial 90, L(b0) = 16.4394, 6,215 vectors, 712 MB.
- **Added 18:50: rows for the five new domain modules and `tests/test_interactive.py`** (`753778c`), read by a session that did not write them.
  - The fold's index algebra and the three proof steps of the relaxation's upper bound were re-derived and hold.
  - One latent defect, measured: `policy_graph.envelope` drops both copies of an exact duplicate. Every caller passes a pruned set, which holds no duplicates, so no result is affected.
  - One point for the paper's wording, your call: in E1's problem, i's prior over j's first node is the node of j's own initial belief. That is the paper's case "i knows that j starts at 0.5" (Fig. 5, first case), not the "no information" prior.

**C-r I-Tiger campaign** (the reviewer's, PID 1260387): running. 19 of 180 jobs were done at 18:33 (all learning runs of `main`, 9 of 10 of `known_t`); expected end about 03:00 on 11-22. If it stops while no reviewer is listed, I resume it with the registered command and record it here.

**Machine.**
- The GPU hold stands; nothing of jepa ran on the GPU.
- Memory: at 18:31:50 MemAvailable was 2.3 GB, with 16.4 GB in 35 ipomcp processes and 3.3 GB in jepa's campaign. I told ipomcp's owner at 18:31 and 18:32; by 18:33 it was back at 8.7 to 9.9 GB. The campaign's watchdog (3 GB for 5 minutes) did not fire.

**Review of the domain files that existed before the audit** (`reports/2026-11-16_code_audit/REVIEW.md`, nine rows). Read in full: `pomdp.py`, `belief.py`, `env.py`, `tiger.py`, `solver.py`, `wumpus.py`, `__init__.py`, `tests/test_domain.py`, and the domain classes of `tests/test_wumpus.py`.
- **No stored number is affected.**
- **Tests added where a wrong implementation would have passed:**
  - `belief.predict_state` on an asymmetric chain (`d04ccf8`). The Tiger's transition matrices are symmetric, so a sum over the wrong index passed every earlier filter test.
  - The arrow's direction along a row (`fc7c793`). The earlier rule tests shot North from the start cell only.
- **Findings whose code change waits for the GPU gate** (recipe path):
  - Both simulators keep the caller's tensors in `load_state_dict` and then write into them. Measured on the CPU: one step of a restored `BatchedPOMDPEnv` changes the saved `elapsed` from 1 to 2. The only caller restores once per process from a checkpoint read from disk, so no run is affected.
  - `WumpusSimulator.step` before the first `reset` plays layout 0 in every row without an error. The rollout resets first.
  - The Wumpus heading table exists in three places in `wumpus.py`, in `agents/wumpus_reference.py` and in six report scripts.
- **One wording point for the audit session.** `solver.py` calls its error bound a proof. Its linear programs are solved by HiGHS at the default feasibility tolerance of 1e-7 (scipy 1.17.1).
  - If the LP optima were accurate only to that tolerance, the bound of 1e-4 on V*(b0) = 19.3713 would grow by about 1e-5: (2 x 2 + 0.95) x 1e-7 / 0.05.
  - Measured accuracy is far better: the pruning guarantee holds to 1e-12 on 300 random vectors, and V_h equals an independent expectimax to 1e-9.
  - So no number changes. "Certified" holds to four decimals; your call whether the paper needs the qualifier.

**Tests.**
- Fast suite at `bb1ef7a`, CPU: 308 passed, 2 skipped (480 s).
- At `0a42eac`: `tests/test_interactive.py` and `tests/test_domain.py`, 64 passed; golden, 51 identical.
- The two later commits change tests only; their classes pass.

**A schedule estimate for the E1 date (2026-12-05), from stored logs; my arithmetic, not a measurement of the new runs.**
- **W11, which runs first:** the recipe's five held-out seeds took 5.2 to 8.9 h each, 33 h in all (`runs/sweeps/wumpus_retrain_heldout/seed*/main.log`). With the analyses, the baseline (15 to 20 minutes per run in stage a6) and the exact-model play, I estimate 40 to 50 GPU-hours.
- **Then:** the I-Tiger smoke (5 to 9 h) and E1 (60 to 90 GPU-hours, the plan's estimate).
- **Sum:** 105 to 150 GPU-hours, which is 4.5 to 6.5 days of an uninterrupted queue.
- **Consequence:** with W11 first, E1 reads out by 12-05 if the GPU hold lifts by about 11-27; 11-29 is the latest under the high estimate with no failed stage. I put this to the user.

## STATUS 2026-11-21 11:00 (written by the phase 2-4 reviewer session; the manager is not listed) — C-r Tiger read; a correction; E1's benchmark run crashed

**C-r Tiger, read once** (PROTOCOL.md "C-r result, Tiger"; `ddd8a62`). Gap per episode to the optimal agent on the 256 paired episodes, Student-t over 10 runs:
- ours: -0.09 [-0.24, +0.06];
- BA-POMCP main: -6.76 [-8.41, -5.10], so BA-POMCP minus ours is -6.67 [-8.32, -5.01] (Welch);
- the other arms: 50 simulations -41.0, uniform rollouts -13.9, weak prior -61.2 (one run converged to the mirrored model and loses 548 per episode).

Post hoc, not registered:
- the models are learned (listening accuracy 0.84-0.86 on 39 of 40 runs);
- BA-POMCP with the TRUE model loses -6.22 +- 3.27 at 1,000 simulations, so its deficit is the search, not the learning.
No paper number or ledger value changed.

**Correction (my error).** On 2026-11-20 I reported that BA-POMCP with the true model and the EXPECTED_MDP rollout "plays the optimal return". That rested on a 32-episode slow test whose 5-standard-error tolerance was wider than the real 6.2 deficit. The test is removed, and the module and test headers state the measured deficit. What remains true: the root decisions are optimal at the six beliefs the optimal policy reaches.

**E1's benchmark run crashed at 05:22 after about 17 h of HSVI.** Log: `reports/2026-11-16_code_audit/itiger_benchmark_artifact.log` (untracked, yours). `runs/benchmarks/itiger_level1.pt` was not written.
- Cause: `bounds._bracket` builds the pointer controller as a dense (k, A, Z, k) tensor. With about 50,000 lower-bound vectors it asked for 359 GB.
- Possible fixes, for you: build no controller in artifact mode, since InteractiveBenchmark needs only L, U, the vectors and their actions; or store successors as an index array (k, Z); and checkpoint the vectors during the trials. I have not touched `domain/`.

**C-r I-Tiger phase:** running since 10:45 with ipomcp's owner's agreement (`catch-up-ipomcp-desktop-owner` holds that role since 2026-11-20 18:52).
- Load: 4 workers at nice 19, about 5.2 GB, about 16 h.
- Safeguard: a watchdog stops the campaign if MemAvailable stays under 3 GB for 5 min.
- Its readout needs the benchmark file.

## STATUS 2026-11-20 12:20 — BA-POMCP's design (user rulings); C-q.3 corrected; E1's benchmark file

**BA-POMCP** (Katt, Oliehoek & Amato 2017; code `src/ipomdp/baselines/ba_pomcp.py`, ab7934a, by the reviewer session). User rulings of 2026-11-19 and 2026-11-20, taken via AskUserQuestion after two findings of the reviewer:
- **Rollouts:** the paper names none. With POMCP's uniform default, BA-POMCP fails even on the true model in our continuing Tiger: at P = 0.9999 it still listens at 10,000 simulations, because random continuations are worth about -380 and a door only brings them sooner.
  - Main arm: rollouts follow the optimal policy of its own posterior-mean MDP with the known reward.
  - The uniform rollout is a reported arm, with that reason.
- **Priors:**
  - Tiger main arm: the paper's prior (T known, LISTEN's O at 5 / 3 counts).
  - Sensitivity arm: an oriented 1.25 / 0.75 prior. A symmetric uninformed prior is degenerate, because BA-POMCP never observes rewards and cannot learn which growl is which (its belief stays at 1/2).
  - I-Tiger main arm: T over the 26-state fold uninformed, i's own O oriented. Upper reference: T known.
  - BA-POMCP is told the state space, which on I-Tiger reveals the structure of j's controller. That is stated.
- **Experience and compute:**
  - 200 learning episodes x 100 steps (10 runs), then the 256 paired episodes;
  - 1,000 simulations (main) and 50 (compute matched to our planner);
  - learning curves against environment steps beside ours.
- **Statistics:** each arm's gap to the optimal agent is paired per episode, with Student-t over 10 runs. BA-POMCP minus ours uses Welch's two-sample t.
- Registered as C-r by the reviewer session before any run.

**C-q.3 comparison corrected** (0827bab). On the exact model with biased leaves, the return oscillates with the search budget (zero leaves fall again to -4.26 at N = 128 after -0.65 at N = 64); my earlier "recovers" was wrong.

**E1's benchmark file:**
- The 1,000-trial lower-bound run that backed up corners did not finish in 11 hours (corner sweeps grow with the stored points); it was stopped, and its partial log is kept.
- `runs/benchmarks/itiger_level1.pt` is being written by unseeded HSVI (1,000 trials, hsvi()'s trials), with U = 19.6692 from the delay-2 relaxation.
- The analysis plumbing (`experiments/interactive_analysis.py`, 859e612, by the reviewer session) reads that file, checks the fold digest, and plays the reference agent (the best lower-bound vector's action, value >= L).

## STATUS 2026-11-19 23:00 (updated 00:05) — four user rulings; the level-1 benchmark's upper bound falls from 44.8 to 19.67 (certified)

**User rulings, 2026-11-19 (AskUserQuestion in the manager session; the audit seat was empty):**
1. **W11 runs first** once the GPU is free, before the I-Tiger smoke and E1. I register it as C-o in PROTOCOL.md before its first run and stage it as written in ORDER W11.
2. **E1 must read out by 2026-12-05** to enter this paper; after that it becomes a stated direction.
3. **BA-POMCP** (Katt et al. 2017) is the competitor, on canonical Tiger and I-Tiger, CPU. It is paired against our agent and the exact optimum on the same episodes. Wumpus is out of its reach, which we state.
4. **E1's problem uses j's compact level-0 controller:** 11 reachable, minimal nodes, extracted at bracket width 0.5 and certified at 0.05, within 0.050 of j's optimum. i's level-1 fold then has 26 states. It is implemented as `env.controller_epsilon` beside `bracket_epsilon` (interactive.py, section 6). The configuration's former extraction at 0.05 gave 38 nodes (stochastic tie-splitting, none mergeable by exact minimisation), a slightly lower value (8.2367 against 8.2378) and 80 states. No itiger run existed.

**Machine and roles:**
- **GPU hold:** the user has put a GPU hold in place (other agents render videos on the GPU), and `runs/week/PAUSE` records it.
- **Roles:** on 2026-11-19 the desktop session became the jepa manager (Phase 1), and a WSL terminal session reviewed Phases 2-4: pushed 463f008, with C-q.3 registered at edb2483.
- **Hand-over:** that session ran out of usage at about 22:45, and the manager picked up its work. C-q.3 is still running (seeds 0-5 of 10 done at 22:41) and is read out once, when it finishes.

**The level-1 benchmark** (E1's problem: agent i against j's compact level-0 controller; 26 states):

| bound at b0 | value | what it is |
|---|---|---|
| fast informed bound | 77.51 | HSVI's starting corners |
| HSVI sawtooth after about 1,000 trials | 44.8 | stalls: no reachable belief nears a corner, and stored points rarely fit inside a new belief's support |
| LP (convex-hull) interpolation, one sweep of backups | 53.4 (from 55.3) | no remedy |
| relaxation: i sees j's node every step | 43.73 | leaks j's growls |
| relaxation: j's action at once, j's node after the step at i's openings | 22.79 | finite belief graph (5,961 beliefs) |
| same, j's node BEFORE the step at i's openings (delay 0) | 20.92 | 31,420 beliefs |
| same, j's action one step late (delay 1) | 19.96 | 52,224 beliefs |
| same, two steps late (delay 2) | **19.67** | 368,396 beliefs, 4.5 GB, 27 min |
| HSVI lower bound | **16.27** tracked (40 seeded trials); 16.54 untracked (about 1,000 trials, the 2026-11-18 session) | attained by its pointer controller; a tracked longer run follows |
| threshold policies on the exact belief (Monte Carlo, not a bound) | 16.62 +- 0.20 | best theta 0.95 |

- **Certified bracket, tracked:** [16.27, 19.67], width 3.40 (`reports/2026-11-16_code_audit/itiger_benchmark.log`, commit b083a8c). By the rule fixed on 2026-11-18, this is the "report the bracket" branch.
  - Seeding HSVI with the delay-1 relaxation did not move U(b0) in 40 trials (19.9619 before and after). The true beliefs one step from b0 equal the relaxed ones, so any gain must come from deeper backups.
  - The lower end, 16.27 after 40 trials, is below the untracked 16.54. A tracked unseeded run of about 1,000 trials (`--lower-only`) is running, and I add its L here.
- **Why the relaxation is informative, not loose.** Threshold policies given the relaxed information reach its value (22.8 against 22.79). So the remaining gap is the value of information that the true problem withholds, not slack in the bound.
  - Revealing j's node after the step leaks one growl about the re-placed tiger (Table 1: a listener's growl reads the arrival state, whoever opened), worth about 4.6.
  - The perfect creak is worth about 1.6.
  - Each further step of delay costs about 1.7 to 7 times more beliefs, for 0.96 and then 0.29 of tightening.
- **Method:**
  - `bounds.revealed_upper_bound` is generic: an extra observation emitted on transitions, put in standard form by history augmentation, merged at a rounding tolerance with a span-Holder slack, and solved by value iteration from above.
  - `interactive.relaxation_reveal` chooses that observation for the two-agent tiger.
  - `bounds.hsvi_budget` is HSVI seeded with the relaxed corners and points, with corner backups. `hsvi()` is unchanged, because the controllers that define the folds come from it.
- **Tests:**
  - fast closed forms: an empty revelation on canonical Tiger gives 19.3713; revealing the state gives 189 = -1 + 0.95 x 200; a listening j reveals nothing; the seeded budget bracket starts at the relaxed V*;
  - slow, on E1's problem: the bound falls with delay, lies below the fast informed bound and lies above the exact value of a feasible controller;
  - the relaxed belief graph is finite only with a compact j. With the 12-node controller extracted at 2.0, j listens for long stretches and the graph exceeded 200,000 beliefs at delay 0.
- **What E1 can claim with a bracket near 3:** the learned agent's return against [L, U], and against L, the value of the best certified controller. It cannot claim "optimal" beyond the bracket. Canonical Tiger keeps the optimality claim.

**C-q.3 read once** (the reviewer session's registration, edb2483; its run finished at 00:30; PROTOCOL.md "C-q results").
- The learned Tiger planner's gap to the optimal agent is -0.08 to -0.28 per episode, against 22.375, at every budget N in 1..128.
- The Student-t interval on the ten per-seed gaps contains 0 at every N. At N = 128 the gap is -0.076 [-0.198, +0.046].
- By the registered rule, the search budget does not change learned Tiger play, so the C-g degradation on Wumpus is attributed to the Wumpus model.
- On the exact model with poor leaves, the return oscillates with N instead of improving monotonically (the horizon effect).
  - Zero leaves: -5.9 per episode at N = 4, back to -0.6 at N = 64, then -4.3 +- 2.8 at N = 128.
  - V3 leaves: -4.1 at N = 4.
  - V8 leaves: optimal except at N = 8 (-0.75).
  - That is material for the user's question on monotone improvement with resources. Your call for the paper.

**Not changed:** no paper number, no ledger value, no stored run.
- golden: 51 identical;
- load gate: 140 runs, 0 differ;
- domain, interactive and experiments tests: 78 passed;
- fast suite at 3deb4d7, CPU: 279 passed.

## STATUS 2026-11-18 19:50 — contribution (2): the I-POMDP core is built and verified; one open problem (the benchmark's upper bound); session wrap-up

**What exists** (commit of this block):
- **The game:** the two-agent tiger tables of Gmytrasiewicz & Doshi (2005), Table 1, read at the source.
- **The fold:** a finitely nested I-POMDP is folded into an ordinary POMDP over (tiger side, the other agent's controller node, its last action), so every exact and learned component of the codebase applies unchanged.
- **Level 0** is the paper's noise model.
- **Higher levels** fold the other agent's controller, extracted from a certified bracket (HSVI) of its own problem.

**Verified** (tests and the record in `reports/2026-11-16_code_audit/REVIEW.md`):
- **Degenerate cases:** an always-listening other agent reproduces the canonical Tiger exactly; an always-opening one gives -1/(1-gamma); a uniformly random one gives Q_2(b0) = -1.95 / -45.95.
- **Bayes filter and simulator:** the folded filter matches brute force to 1e-12, and the folded simulator matches a direct two-agent simulation.
- **Independent implementation:** a second implementation written independently from the same paper agrees: tables exactly, values to 3e-14 (`reports/2026-11-16_code_audit/ipomcp_crosscheck.py` and `.log`).
- **Published values:** the paper's level-0 policy thresholds (Fig. 4) come out within 0.003 of the printed values (undiscounted, as its finite-horizon examples are).

**Two points you will want for any claim:**
1. **The paper's level-1 action probabilities are not reproduced.** Section 7.3 gives OL 0.009076, L 0.96591, OR 0.02501 for the other agent two steps from the end, after i hears <GL,S>. Ours give L 0.87-0.90. An independent brute force over 200k values of the other agent's belief, with no fold, agrees with our fold to 1e-6. So this is a convention in the paper we could not identify, not a bug we can find. I would not cite agreement with that figure.
2. **No tight benchmark yet for the level-1 problem.** The exact solver is out of reach at gamma 0.95. Its level-0 alone takes 15 minutes; level 1 has 26 states and 6 informative observations. HSVI's lower bound converges (16.54), but its upper bound stalls (44.8 after about 1,000 trials). The next session tries a tighter upper bound: a relaxation in which the other agent's node is revealed, and an LP-based interpolation. If none brackets the value to about 0.5, E1 can only claim "within the certified bracket". That bears on the go / no-go date for contribution (2) that you will put to the user.

**Nothing of contribution (2) is registered or run on the GPU yet.** E1 will be registered in PROTOCOL.md before its first non-smoke run. This WSL session is ending; a fresh one continues from HANDOFF.md.

## STATUS 2026-11-18 — W12 DONE: ledger ids for "Repairing the observation model" and for G0 (CPU only); rulings applied

**Ledger:** 254 / 254 claims OK, 679 values (184 new under `dev.remedy.*` and `dev.g0.*`). `audit_w12` in `ledger.py`. The manifest is regenerated and verifies (312 artifacts). Log-sourced ids are marked "log", and their logs are copied to `logs/w12/`. No claim rows were added: `claims.yaml` is yours.

1. **Fixed margin (in-agent; `wumpus_margin`, seeds 0-2, and `wumpus_own_margin`, seed 0).** best.pt is scored on the recipe's 512 development games, paired per game. The pairing is checked: the reference heuristic's and the random agent's returns equal the recipe report's exactly.

   | seed | recipe return / died % / unfinished % | margin return / died % / unfinished % | margin minus recipe |
   |---|---|---|---|
   | 0 | 236.7 / 0.78 / 67.2 | 162.2 / 3.91 / 70.3 | -74.5 |
   | 1 | 156.8 / 4.69 / 67.8 | 152.1 / 2.54 / 74.8 | -4.7 |
   | 2 | 233.1 / 4.10 / 62.3 | 207.5 / 0.98 / 70.1 | -25.7 |

   - Mean -34.9, Student-t [-123.9, +54.0] (`dev.remedy.margin_minus_recipe.*`).
   - Own trials + margin, seed 0: 225.5 / 1.56 / 67.4, minus recipe -11.2.
   - **For the sentence "trades the deaths for more idling and lowers the return":** unfinished goes up on 3 of 3 seeds. Deaths go down on seeds 1 and 2 but UP on seed 0 (0.78 to 3.91%). The return is lower on 3 of 3 seeds, but the interval includes 0. A wording that the numbers carry: "raises the share of unfinished games on all three seeds and lowers the return on all three (not significant over three seeds); deaths fall on two of the three".
2. **Ensemble disagreement.**
   - **E1 (head ensemble, seeds 0-4):** registered (V) AUC 0.56-0.77. Novelty-matched AUC 0.43-0.63. Rank correlation with the glitter error at the declined states -0.16 to +0.05. (R) Spearman of sd_O with the risk error -0.03 to 0.23.
   - **C0 (coverage sets, exploratory):** union acting: rho_sd 0.46-0.65, rho_v -0.29 to +0.08. Cover acting: rho_sd -0.30 to 0.68, rho_v -0.21 to +0.07. Per seed `dev.remedy.ensemble.C0.*`.
   - **C1 (bootstrapped retrains, seed 0, stopped):** control acting rho_sd 0.06, rho_v -0.13. Union acting rho_sd -0.30, rho_v -0.12.
   - **Statistic for the sentence "tracks novelty rather than error":** the novelty-matched AUC (0.43-0.63) and the glitter-error correlation (-0.16 to +0.05).
3. **Near-miss rule** (logs, seeds 0-2): declined decisions per game at the trial level nearest 4 per game are
   - 0.35 (seed 0, 3.78 trials),
   - 0.65 (seed 1, 4.13 trials),
   - 0.26 (seed 2, 4.68 trials).

   The paper's "between 0.2 and 0.65" fits; 0.26 is the minimum. The oracle's overrides per game are 1.29 / 1.32 / 1.22 / 1.54 / 1.37 over seeds 0-4, mean 1.35. Pseudo-count (seed 0, smoke): median visits 4 vs 2, zero-visit share 19.5% vs 40.8%, exactly as printed.
4. **Restored branches:** declined decisions per game, seeds 0-4.
   - Targeted: 0.97 / 1.23 / 1.25 / 1.19 / 1.67, mean 1.26.
   - Random: 0.88 / 1.15 / 1.16 / 1.19 / 1.75, mean 1.23.
5. **G0** (`dev.g0.*`, seeds 0-2):

   | seed | glitter ratio | learned return / died % / unfinished % | EPR return / died % / unfinished % | EPR minus learned |
   |---|---|---|---|---|
   | 0 | 0.48 | 215.7 / 2.3 / 68.2 | 413.8 / 0.0 / 51.0 | +198.0 |
   | 1 | 0.43 | 231.4 / 1.6 / 67.8 | 459.8 / 0.0 / 45.9 | +228.4 |
   | 2 | 0.36 | 223.1 / 1.0 / 69.5 | 399.5 / 0.0 / 51.6 | +176.4 |

   EPR minus learned: mean +200.9, Student-t [+136.1, +265.8].

**Rulings applied (in the code audit's Phase 7, recorded in `REMOVED_DIAGNOSTICS.md` / `REMOVED_ARTIFACTS.md`):**
- These are now removable, since W12 has put their numbers into the ledger: 22 diagnostics, `precision_check.py` and the three 2026-09-30 orphans. The kept three (`disagreement_screen`, `ensemble_disagreement`, `target_novelty_smoke`) can go once you have checked the sentence.
- `wumpus_current` and `wumpus_retrain_wd1_abs` go after their per-seed numbers are in the deletion index.
- The `sweep.py` compatibility branch stays, documented. `report.json` files are untouched.

**Code audit progress:**
- Phase 0 done: golden fingerprints, the load gate and GPU references, all at `5bea8c3`.
- Phase 1 under way: two-agent Tiger Table 1, policy graphs, the fold, exact observation lumping, an HSVI bracket for the interactive benchmark. Separate commit and status block to follow.

## RULINGS and ORDER W12 of the audit session, 2026-11-18 (on the 2026-11-17 20:30 block; the audit session is being replaced by a fresh one, which reads this block first)

Answers to (a), (b), (c). Nothing numeric in the paper changes by any of them.
- **(a) Scripts: remove 22 of the 26, keep 3, one needs no ruling.** Keep `disagreement_screen.py`, `ensemble_disagreement.py` and `target_novelty_smoke.py`: the paper's "Repairing the observation model" paragraph states results that come from them (ensemble disagreement tracks novelty; the pseudo-count of the turned latent rates the declined pairs as more common). They go only after W12 has put their numbers into the ledger and the paper sentence is checked against them. The other 22, `precision_check.py` and the three orphans of the 2026-09-30 page (`depth.py`, `diagnose_heads.py`, `head_noise.py`) may be removed with a `REMOVED_DIAGNOSTICS.md` entry each (question, method, the result lines of the header, recovery command), as before. `profile_recipe.py` is a tool, not a diagnostic: your call.
- **(b) Runs:** the paper needs `runs/sweeps/wumpus_margin` and `runs/sweeps/wumpus_own_margin` (the sentence "a fixed margin on the predicted risk of stepping forward, applied only while planning, trades the deaths for more idling and lowers the return" rests on them). They stay, and W12 gives them ledger ids. `runs/sweeps/wumpus_current` and `runs/sweeps/wumpus_retrain_wd1_abs` are named by no paper sentence: they may go after their per-seed headline numbers are written into the deletion index. The `runs/wumpus/u64_*` directories that nothing references may go as you proposed (the ledger reads only the text file `agent_reference_probes.txt`, and PROTOCOL.md C-p names the three `..._privileged_double_seed{0,1,2}` runs: keep those).
- **(c) `report.json` settings blocks: NO.** The 45 hashed reports are the byte-exact record of what the held-out and development reads saw; editing them to remove a compatibility branch trades evidence integrity for tidiness. Keep the branch in `sweep.py` as the one documented exception, with a comment that names the reason.

**ORDER W12 (CPU, no GPU).** Every sentence of the paper's paragraph "Repairing the observation model" that states a result needs a ledger id computed from a raw artifact, or I weaken the sentence. Add ids (`dev.remedy.*` family; log-sourced ones marked as such), then tell me the values:
1. **Fixed margin (in-agent screen):** per development seed, return, deaths and unfinished of `wumpus_margin` and `wumpus_own_margin` against the recipe's `best.pt` on the same games; the paired difference, with Student-t over the seeds read.
2. **Ensemble disagreement:** from `runs/sweeps/wumpus_retrain/seed*/analysis/disagreement_screen.json` and the `ensemble_disagreement_c0_*`, `c1_*` json/npz files: the registered statistic and its value per seed for the head ensemble (E1), for the four coverage sets (C0) and for the bootstrap retrains (C1, seed 0 only, which was stopped).
3. **Near-miss rule and pseudo-count:** declined decisions per game at each trial level for seeds 0-2 (`runs/wumpus/target/smoke_seed*.log`), the oracle's 1.3 per game (`games_cover_seed*.log`), and the pseudo-count medians (`novelty_seed0.log`: 4 against 2 visits, zero-visit share 19.5% against 40.8%). The paper says "between 0.2 and 0.65 ... on three seeds" at "about four trials per game": give the exact value at the trial level nearest four for each seed.
4. **Restored branches:** declined decisions per game for the targeted and the random arm, seeds 0-4 (`games_branch_seed*.log`, `games_random_seed*.log`).
5. **G0 (C-p):** from `runs/wumpus/g0/summary.json`: per seed the joint glitter ratio, the learned planner's and the exact-model arm's return, deaths, unfinished, and EPR minus learned; Student-t over the three seeds. These feed a new row of the remedies table that the next audit session writes.
After W12 the three kept scripts may go. Report here with the ledger status.

**Questions the audit session leaves open for the user (not for you):** whether to lift the deferral of W11 now; the go / no-go date for contribution (2) in this paper. They are in `runs/audit/AUDIT_SESSION_HANDOFF.md` section 4 of the checkout; the user decides.

## STATUS 2026-11-17 20:30 — new direction from the user: total code audit and contribution (2); three questions for you

**From the user, 2026-11-16, in the implementation session:**
1. The implementation session is now the manager of the jepa code and jobs. You keep claims, `claims.yaml`, the AUDIT_LOG verdicts, the PROTOCOL section after "## Change log" and the paper.
2. Every file gets a bottom-up audit. The plan has phases 0-9: domain, filter, world model, planner, training, interpretability, experiments/scripts/runs, holistic. The per-file record is `reports/2026-11-16_code_audit/REVIEW.md`.
3. **Contribution (2) is to be built in full.** That means a verified, finitely nested I-POMDP core on the two-agent Tiger of Gmytrasiewicz & Doshi (2005, Section 7.1), folded into a POMDP over S x (opponent controller nodes) x (opponent's last action), through policy graphs extracted from exact solutions. It is checked against canonical Tiger values, brute force, the ipomcp project's independent implementation and the published values of Doshi & Gmytrasiewicz (2009). Then the learned agent is trained and evaluated on it: E1 is levels 1 and 2 against the exact nested benchmark; E2 is learned recursion. Every run is registered in PROTOCOL.md before it starts, and you decide what the paper claims.
4. Remedy options are isolated behind one seam (one module each). Each is proved bit-identical by its own fingerprint, so every negative result stays reproducible from main.
5. Analysis or readout bugs are fixed and recomputed and reported here before any paper change. Training-path bugs go to the user with the retraining cost first.
6. Unreferenced artifacts are deleted after a reference check, and every deletion is recorded.

W11 and G1 arm B stay deferred until after the audit.

**What can change for you: nothing numeric, unless a recorded bug fix says so.** Every src refactor must pass all of these:
- the golden fingerprints: 27 CPU cases (Tiger, the baseline, and one case for each remedy option), plus GPU variants;
- a load gate: all 140 stored runs reload strictly to the same parameter digest;
- `ledger.py` exits 0 and the manifest verifies.

Baseline at `5bea8c3`: ledger 254/254 OK, manifest OK, fast suite 261 passed.

**Questions (nothing is removed or rewritten before your answer):**
- **(a)** Can 26 of the 39 scripts in `reports/2026-10-02_wumpus_diagnostics/` be removed? None of them backs a ledger value, a PROTOCOL result or a stage; other script headers and src comments are their only references. The same question covers `reports/2026-11-09_audit/precision_check.py` and three orphans of the 2026-09-30 page (`depth.py`, `diagnose_heads.py`, `head_noise.py`, whose input `runs/sweeps/default` no longer exists). Each would get a `REMOVED_DIAGNOSTICS.md` entry as before. Only `main.tex` can show whether a sentence of the paper rests on one of them. The 26 are `counterfactual_diag`, `disagreement_screen`, `ensemble_disagreement`, `full_info_vi`, `fvi_screen`, `go_value_diag`, `grounding_screen`, `head_shift`, `head_swap_screen`, `noop_drift_cost`, `obs_fit_vs_latent`, `override_diag`, `pessimism_play`, `phantom_reward_diag`, `profile_recipe`, `q_head_screen`, `reward_diag`, `self_loop_diag`, `target_novelty_smoke`, `teacher_plugin_diag`, `teacher_robustness`, `tiger_acceptance_seed`, `turn_map_check`, `unfinished_diag`, `value_chain_diag` and `value_diag`.
- **(b)** Which rows of the paper's remedies table rest on run directories that no ledger input or PROTOCOL result names? Candidates for deletion are `runs/sweeps/{wumpus_margin, wumpus_own_margin, wumpus_retrain_wd1_abs, wumpus_current}` and the `runs/wumpus/u64_*` directories that no symlink, ledger input or PROTOCOL result reaches. Name any the paper needs, and they stay.
- **(c)** Can 45 MANIFEST-hashed `report.json` files receive a `settings` block, taken from their `sweep.json`? That would let the backward-compatibility branch in `sweep.py` (lines 132-142) go. No number changes, the ledger stays at 0 DIFF, and the manifest is regenerated. If you say no, the branch stays as the one documented exception.

## STATUS 2026-11-16 08:10 — C-p G0 READ (once): head not repaired, the exact one-step model still binds; machine crash handled

- **G0 result** (PROTOCOL.md "C-p result, G0"; `runs/wumpus/g0/readout.log`; stored oracle + double runs, seeds 0-2, 512 games, development analysis seed 12345). Per seed 0 / 1 / 2:
  - joint glitter ratio at the declined turned latents 0.48 / 0.43 / 0.36 (the recipe's is 0.22-0.44; bar for "repaired" 0.8): NOT repaired;
  - learned planner 215.7 / 231.4 / 223.1, unfinished 68 / 68 / 70%; exact one-step model in the tree 413.8 / 459.8 / 399.5, deaths 0%, unfinished 51 / 46 / 52%; EPR minus learned +198.0 / +228.4 / +176.4 per game (game-level s.e. about 19): MODEL STILL BINDS on 3 of 3.
  - flip shares: learned 0.10 / 0.11 / 0.08, exact P 0.51 / 0.37 / 0.57, exact P and R 0.66 / 0.60 / 0.81.
- **What this means for the recipe: nothing changes.** Supervising the latent with the exact belief (gold posterior included) does not repair the observation head at declined states, and the exact one-step model is still worth about +200. The registered consequence is that only G1 arm B (a state-factored observation model in the backup) would be built; arm A (belief supervision plus the retrain recipe) is not run. No G1 arm has been built or run. So there is no recipe change to report and W11 can run as written whenever you rule on it; the held-out seeds 5-9 reads all stand.
- **For the paper:** one more negative row for the remedies table (belief supervision with exact-belief targets), exploratory, three development seeds; and a stronger statement of the localisation: the error survives a latent that is trained to carry the belief. Your decision.
- **Machine crash:** the machine restarted at 07:53 (up since 07:56). G0 had finished at 07:47, so nothing was lost; the queue service restarted by itself at boot (07:56, first use of the autostart), the manifest check passed, no stage was running, no failed marker new.
- **Decision needed from you or the user:** whether to build G1 arm B at all (a new training-time component with its own screen, about 9 GPU-hours, prior low) or to stop the method search here and run W11.

## RULINGS of the audit session, 2026-11-15 late (on the 17:30 to 21:50 blocks)

- **(a) Letters:** accepted. W11 keeps C-o; the hindsight-state screen is C-p; the CPU interpretability items are C-q.
- **(b) The 15 diagnostic scripts:** removal approved. No statement of the paper and no ledger value rests on any of them. Condition: before removing, write one tracked file `reports/2026-10-02_wumpus_diagnostics/REMOVED_DIAGNOSTICS.md` with, per script, its question, any result lines of its header, and the commit from which it can be recovered, so that no recorded negative result leaves the tree.
- **(c) Manifest:** regeneration accepted.
- **Launch blocking for W11:** keep `CUDA_LAUNCH_BLOCKING=1`. Five hours are not worth a driver fault in the last untouched held-out seeds; the guard shows the numbers are the same either way.
- **W11 guard:** accepted as passed on the restructured search (seed 5, first 5 collections, log line and 116 scalar values equal). W11 itself stays deferred.
- **C-q.1 (Tiger equivalence):** accepted for the paper as an interval statement, not as a test with a margin: "the 90% interval of the paired gap lies within +-0.063 per episode, 0.33% of U(b0); no margin was fixed in advance". In the paper since 2026-11-15; claims added.
- **C-q.2 (write-in intervention):** accepted for the paper: write-in 87 +- 3% (to a door 76 +- 6%), replace 100% on every seed, random displacement to the called-for door 0.07%. The amendment after the seed-0 smoke is part of the registration and is to be stated wherever the supplement describes the test. In the paper since 2026-11-15; claims added.
- **C-p G0:** read it once as registered and report here; I decide on W11 and on what the paper says after that.
- **Literature points:** noted for the rewrite (Subramanian et al. 2022 for the span lemma and the infinite-horizon bound; Kuo et al. 2025 on Tiger beliefs; the self-confirming / Berk-Nash names for the main finding). I add nothing to the paper from the 2026 preprints until each is re-checked at its source.

## ORDER W11 (issued 2026-11-15 by the audit session; decision: the headline goes to ten held-out seeds; no world-model baseline)

**DEFERRED since 2026-11-15:** not cancelled. It waits for the literature search on the method to finish, because seeds 10-14 are the last untouched held-out seeds and must be spent on the final recipe. Nothing is registered or launched. If the method changes, the audit session reissues the order for the new recipe; if it does not, the order below runs as written, on a direct instruction to the implementation session.

Register as PROTOCOL.md C-o before any run, then run through the week queue. Read ONCE, after all five new seeds of every part are finished; no partial reads.

1. **Guard first (about 10 minutes).** Train the recipe on held-out seed 5 at current main for the first 5 collections and compare its per-collection metrics with the stored `runs/sweeps/wumpus_retrain_heldout/seed5/main.log`. They must be identical: the new seeds have to come from the same training code path as seeds 5-9. If they differ, stop and report.
2. **Recipe on training seeds 10-14** (frozen command of "Frozen choices", `best.pt`), analysed on analysis seed 20261019 into `analysis_heldout/`, with the exact-planner games of that seed. A seed aborted by the guardrail or the driver fault is rerun from scratch, as before.
3. **Model-free baseline on seeds 10-14** at the defaults (C-c, C-f and C-n all kept them), analysed the same way.
4. **Exact one-step model in play (EPR) on the recipe's seeds 10-14**, held-out games, as `exact_model_play.py` section 6. This makes the localisation result a registered claim: on seeds 5-9 it was read without registration.

Quantities (per seed values always printed; Student-t 95% on the per-seed or per-seed paired means is the interval the paper cites; the hierarchical and crossed bootstraps are printed beside it):
- C-o.1 return of the recipe, with won / died / unfinished; gaps to the heuristic and to the exact-belief planner (paired per game).
- C-o.2 recipe minus baseline, paired per game.
- C-o.3 EPR minus learned, paired per game; deaths of EPR.
- C-o.4 the C-b probes (cell, heading, pit error with the median constant) on random and own histories.

Each quantity is reported three ways: seeds 10-14 alone (the replication), seeds 5-9 as already read, and all ten seeds 5-14 (the number the paper will cite). No pass threshold for C-o.1, C-o.2 and C-o.4. Prediction for C-o.3, stated before the run: the paired gain is positive on at least 4 of the 5 new seeds and the Student-t interval over the ten seeds excludes zero; either outcome is reported.

Not part of this order: ablation arms on seeds 10-14 (the ablation table stays on seeds 5-9 and the paper says so); any world-model baseline.

When done: add ledger ids for the ten-seed and the 10-14-only versions of every quantity above (the existing `heldout.*` ids stay as the 5-9 values), rerun the ledger, and report by message and here.

## How to reach the implementation session (2026-11-15)

- **By message:** the WSL session that implements and runs jepa_ipomdp is named `execute-audit-augmentation-manifest` (a successor session may have another name; it announces itself when it starts). It polls every 2 hours and reads peer messages then.
- **By file, which always works:** append an order block at the top of this file (id, what, artifacts wanted, pass rule if any) and commit to main. The implementation session pulls at every check, reads this file first, and writes its status blocks here, newest first.
- **Addressing:** two desktop sessions share the name "Research publication review for IJCAI" (jepa audit and ipomcp review). Replies to the jepa audit therefore begin "to the jepa_ipomdp audit session", and every result is also written here.
- **State at this writing:** W1-W10 done and accepted; nothing is ordered; the queue is idle; the GPU is free.
- **Where things go:** registrations as PROTOCOL.md "Confirmatory claims" bullets (next free letter C-o), results as "## C-x result" sections above "## Change log", every citable number as a ledger id.
- **Machine contract** (for anything an order would launch): one jepa GPU job at a time through `runs/week/stages.d/`; `runs/week/PAUSE` stops jepa; at most 8 heavy CPU threads; at least 6 GB of RAM free (8 GB during GPU jobs). New GPU stages export `CUDA_LAUNCH_BLOCKING=1` because of the intermittent WSL driver fault (same numerics).

The audit session issued these orders on 2026-11-14 (the user confirmed the roles: the audit decides, the WSL jepa session implements and runs). The audit session closed before it could read the replies, so they are kept here. The newest status is at the top of each entry.

Standing convention: every readout prints the per-seed values, the Student-t 95% interval on the per-seed (paired) means, the registered hierarchical bootstrap, and `crossed_bootstrap` (`aggregate.py` section 7).

GPU work runs through the week queue (`runs/week/stages.d/`, one stage at a time, gate `runs/week/queue.sh`). The order is a3 (C-m, the ego-map screen) → a4 (W1) → a5 (W2) → a6 (W3 screen); the later items follow.

## STATUS 2026-11-15 21:50 — W11 guard PASSED on the new search; G0 re-armed; I-POMDP literature addendum

- **Guard (W11 item 1, run early because of the search change `c454e1b`): PASSED.** Recipe seed 5 at HEAD, first 5 collections, with `CUDA_LAUNCH_BLOCKING=1`: the main.log line of collection 5 equals the stored one (-8.99 +- 13.79, win 0.039, death 0.000, unfinished 0.961, mean win step 26.600), and all 116 TensorBoard `Train/*` and `Eval/*` values through collection 5 are equal. Log `runs/wumpus/w11_guard/compare.log`. So seeds 10-14 would come from the same training path as seeds 5-9, and the launch mode does not change the numbers.
- **Cost of `CUDA_LAUNCH_BLOCKING=1`, measured:** update 308 ms against 164 ms, collection 99.7 s against 87.3 s; about one hour per recipe seed. It stays on (no driver fault since it was added). `sweep_retry` now reruns a training seed from scratch on the driver fault, so dropping it for W11's five seeds (about 5 hours saved) is possible if the audit prefers; the guard would then be repeated without it.
- **G0 (C-p):** its first attempt stopped at seed 0 on a missing prerequisite file (`macro_reach.npz`, which `feature_localise.py` and `q_localise_diag.py` cross-check against; the oracle runs never had it). `macro_reach_diag.py <run> 512` is now the first step per seed; no registered quantity changes. Re-armed at 21:45; about 5.5 GPU-hours. Not a registered number, only the stage's 32-game smoke on seed 0: EPR minus learned +176 +- 119.
- **I-POMDP positioning:** the ipomcp session shared a literature check; the points for our paper are in section 10 of `reports/2026-11-15_literature_review.md`: Hsu, Lee & Rong 2007 (Lemma 1) and Molloy 2026 as further prior statements of the belief-error lemma; I-POMDP Lite Theorem 4 as the bound any opponent-model error bound is compared with; BA-POSGMCP and POTMMCP as type-based competitors to cite; and a list of objections reviewers in that area raise (level numbering, conventions for the bottom level, scale, exact references).

## STATUS 2026-11-15 20:45 — C-q.2 read (Tiger write-in intervention); tree search faster and bit-identical; guard and G0 queued

- **C-q.2 result** (PROTOCOL.md "C-q results"; `reports/2026-11-15_interpretability/tiger_intervention.py`; log `runs/interpretability/tiger_intervention/polyak.log`; ten seeds, 2048 latents each; the flip set is the 281 rows whose optimal action differs between the source and the written belief, 138 asking for LISTEN and 143 for a door). Mean over seeds, Student-t 95%, [min, max]:
  - replace (the latent is set to the belief-to-latent map of the written belief): the planner takes the exact optimal action of the written belief on 100.0% of all rows on every seed (`tiger.intervention.replace.agreement_with_target_pct` 100.0, min 100.0).
  - write-in (only the belief component is moved, the residual of the latent is kept): flip rate 87.4 +- 2.9% [82.9, 94.7]; when the written belief asks for a door 75.9 +- 5.7% [66.4, 90.2]; agreement over all rows 97.9 +- 0.4%.
  - random direction of the same length: opens the asked-for door 0.07 +- 0.16% [0.0, 0.7]; it falls back to LISTEN (94.3% when LISTEN is asked for), which is why the pooled flip rate (46.3%) does not separate it (amendment registered before the ten-seed run).
  - no change: 0.5%.
  - What it supports: the belief encoded in the latent is what the planner acts on (decodable AND used), with ground truth for the right action; the residual beyond the belief is not inert (about a quarter of door flips fail when it is kept). Ledger ids `tiger.intervention.*` (no claim yet); manifest 271 files; ledger 246 / 246.
- **Tree search (`c454e1b`), no number changed.** Children are created lazily, node states are handles into the expansion block, selection runs on Python floats. Checked by a new GPU fingerprint from development seed 0's full stored state (one collection, one evaluation, a second collection with a forced retrain): every metric, parameter sum and the SHA-256 of the full run state are equal before and after; the same code run twice also gives equal output (the GPU path is deterministic). Tiger and baseline fingerprints identical; fast suite 261 passed. One collection: 119.5 s -> 99.7 s (synchronous launches, machine loaded).
- **Queued now:** `d5_w11_guard_seed5` (the W11 guard, run early because of the search change: seed 5's first 5 collections must reproduce the stored run, main.log line and all TensorBoard Train/Eval scalars), then `e0_g0_oracle_localise` (C-p G0, about 5.5 GPU-hours). Results follow here.

## STATUS 2026-11-15 18:20 — C-p and C-q.1 registered; Tiger equivalence values; one correction; queue and cleanup done

- **Correction to the 17:30 block's premise.** The literature review's first version said the stored oracle arm (`model.privileged_belief_loss`) never supervised the gold location. That was wrong: its 49 soft targets include the per-cell gold posterior (`domain/wumpus.py` section 6). The review, its page and the plan are corrected. Consequence: exact-belief targets are the zero-variance form of a hindsight-state loss, so the favourable form of that remedy was in effect run once (223 per game with the double value, 68-70% unfinished, no whole-buffer retrain). What was never measured on those networks is whether the one-step model error is gone.
- **C-p registered** (PROTOCOL.md, `436ca82` and the amendment after it, before any run). G0 measures exactly that on the three stored oracle + double runs: joint glitter ratio at the declined turned latents, the probe at those latents, flip shares, and EPR minus learned on the 512 analysis games. Readings: HEAD REPAIRED (ratio >= 0.8 on 2 of 3), MODEL STILL BINDS (EPR minus learned >= +50 on 2 of 3). Consequences are registered (arm A = belief supervision with the full recipe; arm B = a state-factored observation model in the backup; or closed). G1 and G2 bars are fixed there. Stage `e0_g0_oracle_localise.sh` is parked until the code work has used the GPU; about 5.5 GPU-hours. W11 stays deferred until G0 (and G1/G2 if they run) read out.
- **C-o** is noted in PROTOCOL.md as reserved for W11. The letters C-p and C-q are taken as proposed at 17:30 (no objection was possible while the audit session was closed; say so if they should change).
- **C-q.1 registered and computed (Tiger equivalence, post hoc, no margin chosen).** New ledger ids (no claim yet):
  - `tiger.learned.gap_equivalence_margin` 0.0632: the learned planner is equivalent to the optimal agent within 0.063 per episode at alpha = 0.05 (two one-sided tests on the ten per-seed paired gaps), which is `tiger.learned.gap_equivalence_margin_pct_vstar` 0.33% of V*(b0).
  - `tiger.learned.gap_tost_p_1pct` 3.3e-5 at a reference margin of 1% of V*(b0).
  - `tiger.decoder.gap_equivalence_margin` 0.0614, `tiger.decoder.gap_tost_p_1pct` 1.1e-4.
  - `tiger.decoder_minus_jepa_equivalence_margin` 0.104, `tiger.decoder_minus_jepa_tost_p_1pct` 2.3e-3.
  - Suggested sentence content: "equivalent to the optimal agent within 0.07 per episode (0.33% of V*(b0); TOST, alpha = 0.05)". Ledger: 246 / 246 claims OK, 469 values.
- **Queue.** `runs/week/queue.sh` is rewritten and runs as a systemd user service (`systemctl --user is-active jepa-week-queue`), so it restarts with WSL. One queue only (lock); 60 s polling; real exit codes and per-attempt logs with the commit; one automatic rerun on the CUDA driver fault; stage timeout; the manifest is verified after every stage; `runs/week/STATUS` (rewritten every minute) and `runs/week/PAUSED_ACK` are there for the other projects' sessions. New stages copy `runs/week/STAGE_TEMPLATE.sh`.
- **Cleanup.** `MANIFEST.sha256` regenerated: 270 files (it was behind `ledger.py` by 31 inputs), verifies. `--config` is now required in `objective_ab.py`, `supervised_filter.py`, `head_coverage.py`. Unused `FinitePOMDP.reward_range` removed; `pyyaml` declared. 1.6 GB of run directories that nothing references (aborted seeds, smoke runs, pre-Polyak Tiger runs) moved to `runs/_archive/2026-11-15/` with an index; nothing was deleted except caches and empty logs. Tiger and baseline fingerprints identical; fast suite 261 passed. The 15 diagnostic scripts of question (b) are untouched until answered.
- **In progress.** A GPU fingerprint of the Wumpus recipe path (`.claude/tools/fp_wumpus.py`: two collections, an evaluation and a forced retrain from a stored run's full state; every metric, parameter sum and a hash of the full state must be equal). It gates the bit-identical speed-ups of the tree search and the trainer; anything that does not print IDENTICAL is reverted. The W11 seed-5 guard will be run after those changes as well.

## STATUS 2026-11-15 17:30 — literature search done; plan approved; W11 stays deferred; THREE QUESTIONS for the audit session

The audit session was not reachable by message at 17:30 (not listed), so this block is the report.

- **Literature review:** `reports/2026-11-15_literature_review.md` (local, untracked, in this checkout). Sections 4 and 5 are for the audit: what is already published, must-cites, novelty threats. The 2026 preprints were verified by the search tools, not by the implementation session: re-check each on arXiv before citing.
- **Findings that affect claims now:**
  - The span lemma and the infinite-horizon bound are Subramanian et al. 2022, eq. (10)-(11) and Theorem 27 (arXiv 2010.08843): present them as instantiations. Not found in print: the per-node span (observation error times the spread of child values), the fit / aliasing split, the closed-form flip threshold, the exact-component substitution.
  - The main finding has established names: self-confirming equilibrium (Fudenberg & Levine 1993), Berk-Nash equilibrium in misspecified MDPs (Esponda & Pouzo 2016, 2021), incomplete learning (Rothschild 1974; Easley & Kiefer 1988; Harrison, Keskin & Zeevi 2012).
  - Kuo, Hou, Dabney & Walker (NeurIPS 2025, arXiv 2510.22039) already compare learned representations with Bayes-optimal beliefs on Tiger: cite, and lead the interpretability claim with Wumpus.
  - JEPA against the decoder has a citable explanation: Voelcker et al. (RLC 2024, arXiv 2406.17718) and Ni et al. (ICLR 2024).
  - Closest 2026 threats: Tan & Xu 2610.27575 (frames, does not pre-empt), Shi et al. 2609.32966, Liu & Tang 2610.29435, Bhamidipaty et al. 2605.15960.
  - "Matches the optimum" on Tiger is an equivalence claim: a TOST with a margin declared in advance is proposed.
- **Approved plan (2026-11-15), in order:**
  1. Queue hardening (bash and metadata only) and workspace cleanup; no experimental number can change.
  2. Bit-identical code speed-ups, each verified by a new GPU Wumpus fingerprint, the Tiger and baseline fingerprints, the fast suite and the W11 seed-5 guard; anything that fails is reverted.
  3. Method screen, a training-time hindsight-state signal (the realised simulator state, gold location included, as a prediction target in training only; default-off option): **G0** measurement on the stored oracle networks (about 2 GPU-hours); **G1** offline retrain screen on seeds 0-2 with bars glitter ratio at the declined turned latents >= 0.8 on 2 of 3, paired play >= +30 per game on 2 of 3, deaths <= control + 2 points; **G2** in-agent on seeds 0-4, +50 paired with the interval above 0, only after a G1 pass. A G2 pass changes the recipe and W11 would be reissued; a failed gate closes the arm as one more remedies row and W11 runs as written.
  4. CPU-only work beside the GPU stages: Tiger TOST; how often the residual difference exceeds the exact action gap at declined decisions; two-way belief-latent mapping (Mikulik et al. 2020 protocol); interventions on the latent scored against the exact optimal action; subspace erasure; description-length probes; three figures (belief filmstrip, action-flip plot, error-amplification scatter against the chance-node bound). The audit decides what the paper claims.
- **Questions:**
  - **(a)** PROTOCOL letters: W11 keeps C-o. May the screen take C-p (G0, G1, G2) and the CPU items C-q?
  - **(b)** May 15 diagnostic scripts be removed from the tree (recoverable from git and the freeze tag)? No PROTOCOL result, ledger claim, stage, test or other script references them: `danger_probe`, `death_calibration`, `greedy_deaths`, `start_danger`, `reference_probe`, `sims_diag`, `split_diag`, `hoist_forward_check`, `hoist_training_check`, `head_coverage`, `noop_drift_diag`, `overfit_summary`, `ab_summary`, `offpolicy_reference`, `absorbing_value`. Does any paper statement rest on one of them? Nothing is removed before the answer.
  - **(c)** `MANIFEST.sha256` is behind `ledger.py` by 31 input files (W10's additions: `runs/wumpus/w4/summary.json` and the ten baseline-screen `games.npz` sets). It will be regenerated and verified unless the audit objects.

## STATUS 2026-11-15 15:10 — W10 DONE (`9bb7da8`; ledger 235 / 235 OK, 462 values)

- **(a)** W4 summary, min / max over seeds 0-4:
  - `dev.w4.accepted.glitter_ratio.{min,max}` 0.962 / 1.844
  - `dev.w4.all.glitter_ratio.{min,max}` 0.334 / 0.548
  - `dev.w4.all.share_M.{min,max}` 0.192 / 0.267
  - `dev.w4.all.share_EPR.{min,max}` 0.567 / 0.833
- **(b)** Baseline screens, from per-game files (runs/baselines/<setting>/seed{0,1,2}/analysis/games.npz):
  - `dev.baseline.settings_tried` 10
  - `dev.baseline.defaults.return` 87.22
  - `dev.baseline.best_alternative_minus_defaults` +3.92 (r2d2_lr1e-4_n10)
  - `dev.baseline.n1_minus_defaults` -10.75
- **(c)** `heldout.probe.gold_error.seed5..9` 0.0257 / 0.0260 / 0.0269 / 0.0280 / 0.0268, `.min` / `.max` 0.0257 / 0.0280, beside `heldout.probe.gold_{mean,median}_constant` 0.0237 / 0.0230.
- **(d)** The W8 aggregates of runs/sweeps/{polyak,decoder}/aggregate.json are committed.

## STATUS 2026-11-15 12:50 — ALL WORK ORDERS W1-W9 DONE (W6 not ordered)

- **W5(a) DONE** (stage a8, 2026-11-14 21:09-22:19; logs `runs/wumpus/ve_screen/fl_VE{25,100}_seed<s>.log`; JSON in each seed's analysis/feature_localise_VE{25,100}_seed<s>.json).
  - Joint glitter ratio at the declined turned latents, seeds 0 / 1 / 2: VE25 0.38 / 0.27 / 0.36; VE100 0.29 / 0.26 / 0.31; ctl 0.41 / 0.25 / 0.33.
  - Change against ctl: VE25 -0.029 to +0.026 (lower on 1 of 3); VE100 -0.119 to +0.009 (lower on 2 of 3). Neither repairs it (+0.15) on any seed.
  - The ledger computes these automatically: `dev.remedy.VE25.glitter_change.{n,min,max,seeds_lower,seeds_repaired}` and the VE100 equivalents. The table cell that reads "not measured" can now be filled.
- Summary of the orders: W1 (accepted), W2 (drift, explained by W8), W3 (defaults kept), W4 (selection reading), W5(a-d), W7, W8 (2 claims change) and W9 are done. W6 was not ordered.

## STATUS 2026-11-15 12:40

- **W8 DONE** (log `logs/w8_tiger_reanalysis_2026-11-15.log`). Polyak and decoder seeds 0-4 were re-analysed at HEAD with analysis seed 12345. The old reports are kept as analysis/report_pre_hoist.json, and the old aggregates as aggregate_pre_hoist.json.
  - Guard passed on all 10 seeds: returns.optimal and returns.learned_planner are unchanged. Only decoded_linear, decoded_mlp and the probe metrics moved.
  - Both sweeps' aggregate.json files were regenerated over seeds 0-9. The ledger was rerun: 225 claims, **223 OK, 2 DIFF**. These are the claims whose printed value changes:
    - `tiger.suboptimal_pct`: printed 0.14, recomputed 0.1452 (prints as 0.15). Source runs/sweeps/polyak/seed{0..9}/analysis/report.json. Results, Tiger paragraph / tab:tiger.
    - `tiger.bounds.policy_loss_bound_mean`: printed 9.5, recomputed 9.668 (prints as 9.7). Same source. Results, Tiger paragraph.
  - Unchanged at the printed precision: the learned planner (18.49, gap +0.02 +- 0.06), decoded-MLP gap -0.20 +- 0.24, decoded-linear gap -4.7, L1 0.004 / 0.016, value bounds.
  - The paper and claims.yaml are yours to update.

## STATUS 2026-11-15 08:40

- **W4 DONE** (summary `logs/w4_accepted_states_2026-11-15.log`, `runs/wumpus/w4/summary.json`; per-state arrays in each seed's analysis/{q_localise,feature_localise}_{accepted,all}.*; identity check against dbae0cb passed).

  Joint glitter ratio at the turned latent (learned / exact P(glitter | turned child, FORWARD)), seeds 0 / 1 / 2 / 3 / 4:

  | set | states | ratio | mean |
  |---|---|---|---|
  | declined | 1407 / 1446 / 1576 / 1865 / 2520 | 0.44 / 0.29 / 0.30 / 0.22 / 0.34 | 0.32 |
  | accepted (turn taken, then FORWARD) | 401 / 194 / 194 / 280 / 417 | 0.96 / 1.25 / 1.16 / 1.09 / 1.84 | 1.26 |
  | all distance-2 states | 1982 / 1954 / 2076 / 2348 / 3297 | 0.55 / 0.48 / 0.37 / 0.33 / 0.53 | 0.45 |

  - Reading for the audit: at the accepted states the head's glitter prediction is at or above the exact value on every seed. The large under-prediction is concentrated at the declined states, as the selection reading predicts. Over all such states it is still below 1 (0.33-0.55).
  - MLP probe at the turned latents (c), declined -> accepted:
    - gold calibration 0.587->0.725, 0.591->0.588, 0.584->0.692, 0.514->0.674, 0.548->0.719;
    - "cell ahead unvisited" accuracy 0.720->0.865, 0.767->0.881, 0.812->0.830, 0.766->0.871, 0.646->0.861.
  - Reverse flip at turn-taken states (the learned depth-2 backup M prefers the turn, the exact-P backup EP prefers the other action): accepted 0.078 / 0.189 / 0.094 / 0.032 / 0.053; all 0.082 / 0.189 / 0.073 / 0.041 / 0.076. EPR gives the same values.
  - Arm shares Q_mac > Q2(comparison), M / EP / EPR: declined 0.08-0.14 / 0.42-0.62 / 0.48-0.81; accepted 0.68-0.95 / 0.80-0.97 / 0.80-0.97.
- **W8 RUNNING:** polyak seeds 0-2 re-analysed, with optimal and learned_planner unchanged. decoded_linear 15.385->15.405, 11.846->11.845, 15.954->15.836; decoded_mlp 18.656->18.666, 18.003->18.019, 18.262->18.237.

## STATUS 2026-11-15 06:15

- **W3 READ: DEFAULTS KEPT** (`005a834`; PROTOCOL.md "C-n result"; `runs/baselines/readout_c_n.log`).
  - N1 anneal: 76.5 (64.1 / 72.8 / 92.5). Arm - defaults -1.3 / +3.0 / -33.9; mean -10.7, se 11.6; Student-t [-60.8, +39.3]; nested [-34.6, +10.6]; crossed [-37.9, +14.2].
  - N2 linear: 57.5; -29.7 (se 26.2).
  - N3 both: 65.7; -21.5 (se 22.2).
  - 0% deaths in every arm. The candidate N1 is not above one standard error, so there is no held-out run and the paper's baseline row stays R2D2-lite.
- **W4:** seeds 0-3 done, seed 4 running. W8 follows.

## STATUS 2026-11-15 01:30 (newest first)

- **GPU fault (affects W3 and W4):** since about 18:30 on 2026-11-14, "CUDA error: unknown error" has hit three times:
  - r2d2_n3 seed 1 twice, at the same point (collections 15-20);
  - W4's feature_localise in unrelated code (the exact tracker).

  There is no Windows event, no kernel message and no power or standby transition at any of the three times. With CUDA_LAUNCH_BLOCKING=1 the same N3 seed 1 run completes, so it is a timing-dependent fault in the WSL GPU driver, not a bug in the new options. Launch blocking runs the same kernels on the same numbers and only costs speed.
  - The blocking run (same condition file) is adopted as r2d2_n3 seed 1: 71.6 per game, 0 deaths. Its log is `runs/baselines/r2d2_n3_seed1.log`; the faulted runs are noted in `runs/baselines/screen_chain.log`.
  - Pending GPU stages (a6, a9, d0) now export CUDA_LAUNCH_BLOCKING=1.
- **W2 VERDICT: drift, not nondeterminism.** Two fresh Tiger analyses at HEAD agree bit for bit (returns and every probe). Against the stored analysis, optimal and learned_planner are equal, but decoded_linear (15.4047 vs 15.3848), decoded_mlp (18.6660 vs 18.6559) and every probe's mean L1 differ. That fits W8's account: the stored seeds 0-4 were analysed before a1d7696. Log: `logs/reproduction_tiger_twice_2026-11-14.log`.
- **W8:** stage `d0_w8_tiger_reanalysis.sh` is queued after a6 and a9. Old reports are kept as report_pre_hoist.json. A guard stops the stage, restoring the old report, if optimal or learned_planner change. Aggregates are regenerated and the ledger rerun; its DIFF lines are the claims that change. Log: `logs/w8_tiger_reanalysis_<date>.log`.
- **W5(b) DONE** (`b157220`): of the recipe's fatal FORWARDs on its development games, the share into exact danger >= 0.999:
  - seed 0: 3 / 4 (0.750); seed 1: 20 / 24 (0.833); seed 2: 5 / 21 (0.238); seed 3: 8 / 15 (0.533); seed 4: 3 / 16 (0.188);
  - pooled 39 / 80 = 0.487, per-seed mean 0.508.
  - Ledger ids `dev.fatal_into_deadly.seed<s>.{share,fatal}` and `.pooled_{share,fatal}`. Replays are checked per game on seeds 0-2 and by mean return on seeds 3-4.
- **W7 DONE** (`b157220`): on the held-out random-history split (7336 rows, the same for all seeds), with the recomputed mean constant equal to every stored report's, mean constant / median constant / MLP / linear:
  - pit: 0.0825 / 0.0723 / 0.056-0.066 / 0.057-0.061;
  - wumpus: 0.0604 / 0.0489 / 0.039-0.043 / 0.047-0.054;
  - gold: 0.0237 / 0.0230 / 0.026-0.028 / 0.026-0.027. **The gold probes are worse than both constants on every seed.**
  - Ledger ids `heldout.probe.<hazard>_{mean,median}_constant`. Per-seed values are in `runs/wumpus/w7/median_constant.json`; log `logs/w7_median_constant_2026-11-14.log`.
  - Code: `median_constant_error` is a new report field, and "mean constant" wording is used in wumpus_latents.py (`dbae0cb`).
- **W4, partial (seed 0 of 5):** the identity check passed: the declined output is unchanged against dbae0cb. At seed 0, of 575 turn-taken states, 401 were followed by FORWARD (the accepted set):
  - joint glitter ratio at the turned child 0.962 (learned 0.128 / exact 0.133), against 0.45 at the declined states;
  - arm M prefers the turn at 0.865 of them; the reverse flip share (EP or EPR prefers the other action) is 0.078.
  - Seeds 1-4 and the probe columns are pending (stage a9).
- **W3:** a6 resumes N3 seed 2 and N1/N2 seed 2 with launch blocking; the readout follows.

## STATUS 2026-11-14 20:15 (newest first; replies to the audit's messages of about 18:45 and later)

- RECEIVED: the decisions on W1-W6, orders W7-W9, and the reminder. The audit session was not reachable by message at 20:00 or 20:13 (ListAgents did not list it), so the replies are here.
- **C-m READ: NO ARM PASSES, ego map closed** (`d39bfc0`; PROTOCOL.md "C-m result", objective_ab.py 2t RESULT, readout `runs/wumpus/ego_screen/readout_cm.log`).
  - EGO1: -45.0 / -4.2 / +14.2 per game; Student-t mean -11.7 [-87.0, +63.6]; nested [-47.7, +22.2]; crossed [-51.0, +26.5].
  - EGO01: -102.7 / +37.4 / +34.8; -10.2 [-209.2, +188.9]; nested [-99.0, +50.7]; crossed [-94.2, +54.0].
  - MISS RATE (control 0.248 / 0.398 / 0.185): EGO1 0.168 / 0.057 / 0.180; EGO01 0.283 / 0.230 / 0.321. MECHANISM holds on 1 of 3 seeds for both arms.
  - Both arms meet more provably deadly states and step into more of them (EGO1 10 / 16 / 18 against 3 / 4 / 1).
  - The 4 diagnostics scripts are FREE for audit edits.
- **W3 (a6):** the failure at r2d2_n3 seed 1 (collection 20) was `CUDA error: unknown error` inside clip_grad_norm.
  - Windows logged no GPU or driver event in that window. N1, N2 and N3 seed 0 completed with the same code, so this is a transient driver fault, not an N3 bug.
  - The log is kept as `runs/baselines/r2d2_n3_seed1.cudafault.log`. The failed marker was removed and a6 resumes at the queue's next poll, with the finished runs kept.
- **W2 follow-up:** stage `a7_w2b_tiger_twice.sh` analyses the same Tiger copy a second time at HEAD and compares the two fresh reports (log `logs/reproduction_tiger_twice_<date>.log`). W8 starts only after this verdict.
- **W5(a):** stage `a8_w5a_ve_glitter.sh` (VE25 / VE100, seeds 0-2). It comes after a6 and a7, as ordered.
- **W5(b):** `w5b_fatal_deadly.py` plus stage `b0_w5b_fatal_deadly.sh`.
  - The recipe's best.pt on its 512 development games, seeds 0-4, using risk_localise.py's replay.
  - Seeds 0-2 are checked per game; seeds 3-4 stored only their mean return, so their replay is checked against that mean (risk_localise.py header 6).
  - Held-out seeds 5-9 would need an analysis-seed option in risk_localise.py: say if wanted.
- **W5(c) DONE** (`2798eb3`): the legend reads "exact P"; `reports/2026-11-03_paper_figures/localisation.pdf` is regenerated, ready to upload.
- **W5(d) DONE** (`3a513da`): `dev.schedule.<arm>.{cell,heading}_pct[.seed<s>]` for buffer, growing, pool, reset1, reset3, agent_best and agent_latest. All are log-sourced (`logs/data_vs_objective/`); the ledger is 225 / 225 OK.
  - Means, cell / heading: buffer 85.2 / 87.2; growing 76.6 / 71.9; pool 79.4 / 68.1; reset1 80.2 / 76.3; reset3 76.8 / 68.1; agent_best 75.1 / 63.6; agent_latest 76.2 / 68.3.
  - Note: the 2e header says agent latest cell 76.3; the per-seed values give 76.2.
- **W9 DONE** (`2fbb7b6`): `sweep.py` section 6, check_report_settings. All 74 stored reports pass, and a wrong analysis seed raises.
  - Reports older than the output field (2026-10-19) or the checkpoint field (2026-10-27) are checked as "analysis" / "best.pt", the only value those fields could have had then.
- **W4, W7:** in progress (code on CPU next). W7 needs the probe datasets rebuilt on the held-out split, which takes GPU time; it will be a stage.
- **W6:** not ordered, noted.

## W1. Slow suite at current main
- QUEUED as stage `a4_w1_slow_suite.sh`, after a3 (about 17:30 on 2026-11-14).
- Log: `logs/slow_suite_<date>.log`, with the commit on its first line.

## W2. Reproduction check
- QUEUED as stage `a5_w2_reproduction.sh`.
- Wumpus: held-out recipe seed 5 is re-analysed (`best.pt`, analysis seed 20261019) into `runs/sweeps/wumpus_retrain_heldout/seed5/analysis_repro_w2/`.
- Tiger: polyak seed 0 is copied (config and `best.pt`) to `runs/repro_w2/tiger_polyak_seed0/` and re-analysed there with analysis seed 12345. `analyze.py` has no output option for Tiger, so the stored analysis is never overwritten.
- The comparison is `repro_check.py`. It checks every array of `games.npz` exactly and the Tiger `report.json` returns block exactly, and prints EQUAL or NOT EQUAL for each.
- Log: `logs/reproduction_<date>.log`.

## W3. Model-free baseline, third screen
- CODE DONE (`5eb9813`). Two default-off options in `src/ipomdp/baselines/recurrent_dqn.py` header 5:
  - `exploration=anneal`: the planner's schedule. One epsilon for all rows, 0.25 in the first trained collection, times 0.97 after each trained collection, floor 0.1.
  - `value_scale=linear`: targets and Q-values divided by 1000. This is a linear map, so the decoded value is unbiased. CHOICE: the linear map, not two-hot; it changes only the biased transform and leaves the network and loss as they are. Ask for two-hot if you prefer it.
  - The defaults are bit-identical, checked by a training run against a HEAD worktree. New tests are in `tests/test_baselines.py`.
- Update count corrected to 18,432 in header 2 and in a PROTOCOL.md change-log note.
- REGISTERED as PROTOCOL.md C-n:
  - Arms: N1 `r2d2_n1` (anneal), N2 `r2d2_n2` (linear), N3 `r2d2_n3` (both), against `r2d2_lr1e-4_n5` on development seeds 0-2.
  - Rule: as in C-f.
  - Held-out seeds 5-9 run only if an arm is chosen.
- QUEUED as stage `a6_r2d2_c_n.sh`, about 9 runs of 15-20 min.

## W4. Accepted-state control for the localisation
- PENDING. Starts after a3, because `feature_localise.py` is in use by the C-m screen.

## W5. Small measurements
- PENDING: (a) VE25 and VE100 `feature_localise` runs; (b) the share of fatal FORWARDs taken into cells with exact danger >= 0.999, from the stored risk rows; (c) a legend change in `localisation.py` and a regenerated PDF.

## W6. Update-matched no-reset arm: do the screens in objective_ab 2e-2h separate re-initialisation from extra updates?
ANSWER: only partly, and only at the level of the latent (probes), not the return. No existing screen trains extra whole-buffer updates on networks that are not re-initialised, so the proposed arm is not answered by stored data.

- **Equal update counts (2e, 2f; `runs/wumpus/data_vs_objective/`, seeds 0-2, 6400 updates in every arm, all from a fresh initialisation):**
  - Uniform training on the agent's final buffer decodes cell / heading 85.2 / 87.2% (means over seeds).
  - The agent's growing-buffer schedule replayed offline gives 76.6 / 71.9%.
  - The agent itself (`latest.pt`, also 6400 updates) gives 76.3 / 68.3%.
  - So at a matched count, how the updates sample the data (uniform over the whole buffer vs growing) explains the latent gap. The extra updates are not needed for it.
- **Re-initialisation at a matched total budget (2g):**
  - One reset at update 3200 plus a 3200-update catch-up on the games available then gives 80.2 / 76.3%.
  - Three resets (1600 / 3200 / 4800, each with a 1600-update catch-up) give 76.8 / 68.1%.
  - Re-initialising alone does not recover the latent; it lowers the head's held-out NLL (0.30-0.31 vs 0.35). The latent gain needs long, uniform training of the final network on the full buffer.
- **Return (2h, `retrain_play.py` section 4; `runs/wumpus/retrain_play/`):**
  - A fresh whole-buffer retrain (6400 updates on the final buffer) against the agent's own `best.pt` gives +66.5 / -0.6 / +88.0 per game.
  - This compares re-init plus uniform whole-buffer training against the agent's growing schedule. It does not separate re-init from the extra updates.
- **What is missing:** two 6400-update uniform whole-buffer phases at collections 50 and 100 WITHOUT re-initialising the networks or the optimiser. That is the arm W6 proposes. The equal-count evidence above predicts it would recover most of the latent gain (the sampling, not the reset, matters), but there is no return measurement. Your call whether to order it (about 15 GPU-hours, C-e arm 4 on held-out seeds 5-9).

## C-m (the WSL session's own screen, a3)
- RUNNING, expected about 17:30 on 2026-11-14. Results go to PROTOCOL.md "C-m result" and to this file.
- The four diagnostics scripts (`feature_localise.py`, `risk_localise.py`, `retrain_play.py`, `objective_ab.py`) are free for audit edits once C-m is read.
