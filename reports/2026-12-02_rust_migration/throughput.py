# ABSOLUTE PATH: reports/2026-12-02_rust_migration/throughput.py
# ==============================================================================
# HOW MANY TRAINING SEEDS SHOULD SHARE THE GPU? SECONDS PER COLLECTION AT 1, 2 AND 4 CONCURRENT PROCESSES
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question (migration phase 6):
#    - Before the migration the tree search was one Python thread and took 75-80% of a seed, so the GPU idled most
#      of the time and one seed ran at a time. With the tree in Rust a seed is mostly network calls and updates.
#      Does the GPU still have room for several seeds at once, and what do they cost in GPU memory, host memory
#      and cores? The answer decides whether sweep.py gets concurrent seeds.
#    - The same run, at one process, is the GPU timing of a full collection that phase 1 left open, and with
#      JEPA_LAUNCH_BLOCKING=0 it measures what CUDA_LAUNCH_BLOCKING=1 costs (the queue exports it since an
#      intermittent WSL driver fault of 2026-11-14).
# 2. What One Worker Measures:
#    - It rebuilds a stored DEVELOPMENT run from its own config (the case table below), loads that run's trained
#      networks from latest.pt, and then calls the training loop's own methods: TrainingRun.collect_and_train and,
#      every eval_every collections, TrainingRun.evaluate, as main.py does. Trained networks give the search the
#      trees of a late collection (peaked observation distributions, so the prune of the Wumpus recipe drops most
#      branches); an untrained model would give wider and shallower trees.
#    - The worker starts past the warm-up (collection = warmup_episodes / env_batch_size), so the exploring planner
#      plays, at the temperature and epsilon floors a late collection has. Its buffer starts empty and fills with
#      the measured collections; an update's cost does not depend on the buffer's fill (16 episodes per step).
#    - No whole-buffer retrain falls into the measured collections (it is 6,400 more updates, projected from the
#      measured seconds per update).
#    - Seconds per update are measured inside the loop by timing WorldModelTrainer.train_step (each step ends in a
#      host read of its metrics, so the GPU work of the step is inside the interval). A collection's play time is
#      its total less its updates.
#    - It prints timings only. No return is read, so no evaluation rule is touched.
# 3. Concurrency Without Edge Effects:
#    - The launcher starts k workers at once. Each warms up (one collection, one evaluation), writes a ready file
#      and waits until all k are ready; each keeps collecting after its measured collections until all k are done.
#      Every measured second is therefore spent with k processes on the GPU.
#    - The launcher samples nvidia-smi (memory in use, utilisation) and MemAvailable once per second while the
#      workers measure. On WSL nvidia-smi does not attribute memory to processes, so the GPU figure is the total;
#      each worker also reports its own torch peaks.
#    - `threads` as the last argument runs the k workers as threads of ONE process instead. They then share one
#      CUDA context, so the GPU does not switch between contexts, but they also share the interpreter lock: only
#      the time spent inside torch's kernels, the driver and the Rust tree can overlap. This mode is a timing
#      experiment only: the threads share torch's global random generator, so a run's numbers are not those of
#      its seed alone. Its torch and RSS peaks are the process's, repeated on every row.
# 4. The Projection of a Whole Seed:
#    - seed = C (play + updates) + (C / eval_every) evaluation + retrains x retrain_updates x seconds per update,
#      with C, eval_every and the retrain schedule read from the stored config. Checkpoints, figures and the
#      analysis are left out (the analysis is CPU work with its own timings in this folder's README).
#    - Throughput at k processes is k seeds per projected seed time.
# 5. Usage (GPU; through the queue contract, which writes runs/week/GPU_BUSY):
#      bash tools/fingerprint/gpu_run.sh "throughput wumpus k=2" .venv/bin/python \
#          reports/2026-12-02_rust_migration/throughput.py wumpus 2 [collections [threads]]
#      JEPA_LAUNCH_BLOCKING=0 bash tools/fingerprint/gpu_run.sh ... (asynchronous kernel launches)
# ==============================================================================

import json, os, resource, statistics, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CASES = {"tiger": "runs/sweeps/polyak/seed0",                    # the default config, JEPA representation
         "wumpus": "runs/sweeps/wumpus_retrain/seed0",            # the Wumpus recipe (decoder, double value, retrain)
         "itiger": "runs/sweeps/itiger_l1_decoder/seed0"}         # Interactive Tiger, level 1, decoder
SCRATCH = REPO / "runs" / "profile" / "throughput"


def worker(case: str, index: int, k: int, collections: int, scratch: Path, threaded: bool = False) -> None:
    """One training run: warm up, wait for the others, measure `collections` collections, keep the load up."""
    import torch
    from omegaconf import OmegaConf

    from ipomdp.experiments import build_training_run
    from ipomdp.training import load_checkpoint

    torch.set_float32_matmul_precision("high")                     # as main.py
    run_dir = REPO / CASES[case]
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    cfg.seed = 1000 + index                                        # a stream of its own per worker; nothing is read
    _, run = build_training_run(cfg, torch.device("cuda"))
    networks = load_checkpoint(run_dir / "checkpoints" / "latest.pt")["networks"]
    for name, net in run.networks.items():
        net.load_state_dict(networks[name])
    t = cfg.training
    start_collection = t.warmup_episodes // t.env_batch_size       # section 2: the exploring planner plays
    if t.retrain_every > 0 and start_collection + collections + 2 >= t.retrain_every:
        raise ValueError("a whole-buffer retrain would fall into the measured collections")
    run.collection = start_collection
    run.train_agent.temperature, run.train_agent.epsilon = cfg.agent.temperature_min, cfg.agent.epsilon_min

    update_seconds = [0.0]
    train_step = run.trainer.train_step

    def timed_train_step(batch):
        begin = time.perf_counter()
        metrics = train_step(batch)
        update_seconds[0] += time.perf_counter() - begin
        return metrics

    run.trainer.train_step = timed_train_step
    run.collect_and_train(); run.evaluate()                        # warm the kernels, the allocator and the buffer
    (scratch / f"ready_{index}").touch()
    while not all((scratch / f"ready_{i}").exists() for i in range(k)):
        time.sleep(0.05)

    torch.cuda.reset_peak_memory_stats()
    rows, evaluations = [], []
    cpu_clock = time.thread_time if threaded else time.process_time
    wall_start, cpu_start = time.time(), cpu_clock()
    for c in range(collections):
        update_seconds[0] = 0.0
        begin = time.perf_counter()
        run.collect_and_train()
        torch.cuda.synchronize()
        total = time.perf_counter() - begin
        rows.append({"play": total - update_seconds[0], "updates": update_seconds[0]})
        if (c + 1) % t.eval_every == 0:
            begin = time.perf_counter()
            run.evaluate()
            torch.cuda.synchronize()
            evaluations.append(time.perf_counter() - begin)
    wall_end, cpu_end = time.time(), cpu_clock()
    result = {"index": index, "rows": rows, "evaluations": evaluations, "wall_start": wall_start, "wall_end": wall_end,
              "cores": (cpu_end - cpu_start) / (wall_end - wall_start),
              "gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "rss_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "updates_per_collection": t.updates_per_collection, "eval_every": t.eval_every,
              "total_collections": t.total_episodes // t.env_batch_size, "retrain_every": t.retrain_every,
              "retrain_updates": t.retrain_updates}
    (scratch / f"result_{index}.json").write_text(json.dumps(result))
    (scratch / f"done_{index}").touch()
    while not all((scratch / f"done_{i}").exists() for i in range(k)):     # section 3: keep the load up
        run.collection = start_collection
        run.collect_and_train()


def sample(stop: threading.Event, samples: list) -> None:
    """Appends (time, GPU MiB in use, GPU utilisation %, MemAvailable MiB) once per second until `stop`."""
    while not stop.wait(1.0):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split(",")
        available = next(int(line.split()[1]) // 1024 for line in open("/proc/meminfo") if line.startswith("MemAvailable"))
        samples.append((time.time(), int(out[0]), int(out[1]), available))


def threads(case: str, k: int, collections: int, scratch: Path) -> None:
    """Section 3: the k workers as threads of this process; the first failure ends the process."""
    def guarded(index: int) -> None:
        try:
            worker(case, index, k, collections, scratch, threaded=True)
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)

    pool = [threading.Thread(target=guarded, args=(i,)) for i in range(k)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()


def launcher(case: str, k: int, collections: int, threaded: bool) -> None:
    blocking = os.environ.get("CUDA_LAUNCH_BLOCKING", "0")
    scratch = SCRATCH / f"{case}_k{k}_blocking{blocking}{'_threads' if threaded else ''}"
    scratch.mkdir(parents=True, exist_ok=True)
    for stale in scratch.iterdir():
        stale.unlink()
    commit = subprocess.run(["git", "log", "-1", "--format=%h"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    print(f"===== {case}: {k} {'thread(s) of one process' if threaded else 'process(es)'}, {collections} collections "
          f"each, CUDA_LAUNCH_BLOCKING={blocking}, "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}, commit {commit}, "
          f"{time.strftime('%Y-%m-%d %H:%M')} =====", flush=True)
    stop, samples = threading.Event(), []
    sampler = threading.Thread(target=sample, args=(stop, samples), daemon=True)
    sampler.start()
    if threaded:
        commands = [[sys.executable, __file__, "--threads", case, str(k), str(collections), str(scratch)]]
    else:
        commands = [[sys.executable, __file__, "--worker", case, str(i), str(k), str(collections), str(scratch)]
                    for i in range(k)]
    logs = [open(scratch / f"worker_{i}.log", "w") for i in range(len(commands))]
    workers = [subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
               for command, log in zip(commands, logs)]
    while any(w.poll() is None for w in workers):
        if any(w.poll() not in (None, 0) for w in workers):
            for w in workers:
                w.kill()
            raise SystemExit(f"a worker failed; see {scratch}/worker_*.log")
        time.sleep(0.5)
    stop.set(); sampler.join()
    if any(w.returncode != 0 for w in workers):
        raise SystemExit(f"a worker failed; see {scratch}/worker_*.log")
    results = [json.loads((scratch / f"result_{i}.json").read_text()) for i in range(k)]
    begin, end = max(r["wall_start"] for r in results), min(r["wall_end"] for r in results)
    window = [s for s in samples if begin <= s[0] <= end]
    if not window:
        raise SystemExit("the workers' measured intervals do not overlap")

    first = results[0]
    plays, updates, evals, seeds = [], [], [], []
    print("worker | play s | updates s | ms per update | evaluation s | cores | torch MiB allocated / reserved | RSS MiB")
    for r in results:
        play = statistics.median(row["play"] for row in r["rows"])
        update = statistics.median(row["updates"] for row in r["rows"])
        evaluation = statistics.mean(r["evaluations"])
        plays.append(play); updates.append(update); evals.append(evaluation)
        per_update = update / r["updates_per_collection"]
        retrains = r["total_collections"] // r["retrain_every"] if r["retrain_every"] > 0 else 0
        seeds.append(r["total_collections"] * (play + update) + r["total_collections"] / r["eval_every"] * evaluation
                     + retrains * r["retrain_updates"] * per_update)
        print(f"{r['index']:6d} | {play:6.2f} | {update:9.2f} | {1000 * per_update:13.1f} | {evaluation:12.2f} | "
              f"{r['cores']:5.2f} | {r['gpu_allocated_mib']:8.0f} / {r['gpu_reserved_mib']:.0f} | {r['rss_peak_mib']:.0f}")
    seed = statistics.mean(seeds)
    print(f"mean over workers: play {statistics.mean(plays):.2f} s, updates {statistics.mean(updates):.2f} s, "
          f"evaluation {statistics.mean(evals):.2f} s (medians over {collections} collections; "
          f"{len(first['evaluations'])} evaluations)")
    print(f"projected seed ({first['total_collections']} collections, evaluation every {first['eval_every']}, "
          f"retrain every {first['retrain_every']} with {first['retrain_updates']} updates): {seed / 60:.1f} min; "
          f"throughput {k * 3600 / seed:.2f} seeds per hour")
    print(f"machine while measuring ({len(window)} samples): GPU memory peak {max(s[1] for s in window)} MiB, "
          f"GPU utilisation mean {statistics.mean(s[2] for s in window):.0f}%, "
          f"MemAvailable lowest {min(s[3] for s in window)} MiB", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6]))
    elif sys.argv[1] == "--threads":
        threads(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
    else:
        if len(sys.argv) > 4 and sys.argv[4] != "threads":
            raise SystemExit(f"unknown argument {sys.argv[4]!r}")
        launcher(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 10, len(sys.argv) > 4)
