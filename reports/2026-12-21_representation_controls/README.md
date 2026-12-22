# Two representation controls (PROTOCOL C-ae and C-af)

Ordered by the ruling of 2026-12-21, after a check of the recent literature. Both are registered and prepared, and neither has run. The registrations hold the quantities, the readings, the checks and what was adapted; this page says what is where and how to run it.

| Item | Question | New arm | GPU |
|---|---|---|---|
| C-ae | Does training the belief filter raise the return at all? | the agent on a GRU that keeps its random initial weights, on Tiger and on Interactive Tiger level 1 | 5.9 h |
| C-af | Is the loss of agent j's node special to the EMA recipe? | self-prediction without a stop-gradient (Slow SVReg, arXiv 2611.35007), on Interactive Tiger level 1 | 5.2 h |

The trained arms are C-u's and are not rerun. The new ones start from the same initial filters and are analysed on the same episodes.

## Files

| File | What it does |
|---|---|
| `runs/week/drafts/representation_controls.patch` | the two options, `model.frozen_filter` and `model.slow_svreg_weight`, both off by default, with their tests |
| `runs/week/drafts/n4_frozen_filter.sh`, `n5_slow_svreg.sh` | the two GPU stages, for slots agreed with the ipomcp project |
| `runs/week/controls_arm.sh`, `train_seed.sh` | what the stages share: the code guard, and one training with its analysis |
| `controls_checks.py` | the patched code reproduces a stored run bit for bit; the frozen filters never moved |
| `slow_svreg_choice.py` | the registered rule that chooses lambda on development seeds |
| `controls_regret_sum.py` | the CPU plays for the return, with the estimators of C-w's A2 and C-aa |
| `controls_readout.py` | the four reads |

## Checked so far, without the code

- The patch applies to the working tree and compiles. **Its tests have not run:** `src/` is frozen for three earlier stages, and this project runs nothing heavy before 2027-01-11.
- The floor and the slowness term agree with direct computations in numpy.
- Both stages ran through in a scratch repository with a stand-in for the interpreter: every refusal of the guard, a driver fault, a failed training, a slot closed during a training, a diverged value of lambda and a diverged seed.
- The readout ran on synthetic arms made from stored files. It reproduces the recorded numbers of the trained arms, and it stops without printing in each of ten broken cases.
- An analysis in a process of its own gives the same untrained-filter values, bit for bit, as one inside a sweep (20 stored reports of C-u.5). The registered checks rely on this.

## To run

After C-v.6, C-ac and C-ad have run, inside a slot (step 2 already runs the training code):

1. Apply the patch: `git apply runs/week/drafts/representation_controls.patch`.
2. Record the golden files of the two new options, on the CPU, less than a minute each:
   `CUDA_VISIBLE_DEVICES= .venv/bin/python tools/fingerprint/fingerprint.py --case frozen_filter --out tests/golden/fingerprints`, and the same with `--case slow_svreg_weight`. No other golden file may change.
3. Commit the code and the golden files, and remove the patch in the same commit.
4. `git rev-parse HEAD > runs/week/controls_commit`, move the two stages to `runs/week/stages.d/`, commit.
5. Open a slot. `n4_frozen_filter` tests the patched code first; `n5_slow_svreg` waits for it.
6. Read the reports once: `controls_readout.py frozen reports`, `controls_readout.py slow-svreg reports`.

Step 1 adds two keys to the configuration. The stages load no older run, but everything else that does (`analyze.py` on an old run, the load gate, `ledger.py`) then needs `frozen_filter: false` and `slow_svreg_weight: 0.0` under `model` in every stored `.hydra/config.yaml`. That scan of `runs/` waits until 2027-01-11.

After 2027-01-11, each through `runs/week/cpu_job.sh --resumable`:

1. The paired plays of the two level-1 arms (0.9 h): `reports/2026-10-19_eval_protocol/paired_episodes.py play runs/sweeps/<arm> --seeds 0,1,2,3,4,5,6,7,8,9 --benchmark runs/benchmarks/rust/itiger_level1.pt`.
2. The regret sums (about 6 h): `controls_regret_sum.py tiger_frozen`, `itiger_frozen` and `itiger_slow_svreg`, each with `--seeds 0,1,2,3,4,5,6,7,8,9`.
3. Read once: `controls_readout.py frozen returns`, `controls_readout.py slow-svreg returns`.
