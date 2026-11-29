# ABSOLUTE PATH: reports/2026-10-19_eval_protocol/wumpus_probe_refit.py
# ==============================================================================
# C-t: THE HELD-OUT WUMPUS PROBES UNDER THE SELECTED-ITERATE MLP FIT
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. Question:
#    - The Wumpus MLP probe (interpretability/wumpus_latents.py, fit_mlp_wumpus_probe) is 3,000 full-batch Adam steps
#      at a constant rate and returns its LAST iterate. On Tiger the same recipe lands on a late rise of the loss about
#      once in 25 to 50 fits, and the iterate with the lowest TRAINING loss of the last 1,000 steps removes those
#      rises (interpretability/belief_probe.py, section 5; PROTOCOL.md C-q.5 and C-q.6). Whether a Wumpus fit has such
#      rises has not been measured. This script measures it on the ten held-out runs and reports the C-o.4 probe
#      numbers under both rules, on the same data.
#
# 2. One Fit, Two Iterates:
#    - `traced_fit` runs the statements of fit_mlp_wumpus_probe in their order and reads the loss of every iterate.
#      Reading a loss and copying parameters touch neither the generator nor the optimizer, so the update sequence is
#      the stored analysis's. From that one trajectory it returns the last iterate theta_steps and the selected one:
#      the lowest training loss among theta_{steps-1000} .. theta_steps, the earliest on a tie, the last iterate only
#      with a strictly lower loss. That is belief_probe.py's rule, statement for statement.
#    - The two probes therefore differ by the rule alone: same data, same initialisation, same trajectory.
#    - The choice uses the fit half only. No held-out history enters it.
#
# 3. Faithfulness (every failure raises; nothing is written for a run that fails):
#    - The games are replayed as analyze_wumpus_run plays them (experiments/wumpus.py: the greedy learned planner and
#      the uniform agent on the analysis seed's simulator stream, on CUDA). Their per-game returns must EQUAL the
#      run's stored games.npz, element for element.
#    - The linear probe's report and the LAST iterate's report must equal the stored report.json's `linear_<source>`
#      and `mlp_<source>` on every stored field. (A re-analysis of held-out seed 5 on 2026-11-14 equalled the stored
#      one bit for bit, so equality is the bar and no tolerance is given.) This proves that the data and the traced
#      trajectory are the stored analysis's.
#    - The library's own fit_mlp_wumpus_probe is run on the same data, and its parameters must be bit-identical to the
#      last OR to the selected iterate; which one is recorded. Before the library is changed it must say "last"; after
#      the change `verify` must say "selected" on the stored data sets (CPU), which proves that the library's new fit
#      is the instrument this script reported.
#
# 4. What Is Not Read Here:
#    - `play` prints no probe number and no return: it prints the faithfulness verdicts and writes
#      <out>/seed<k>.json and the four data sets <out>/seed<k>_<source>_<fit|held>.pt. The numbers are read ONCE, by
#      `readout`, after all ten runs.
#    - Returns do not depend on the probe, so C-o.1 to C-o.3 are untouched; the replayed returns are only compared.
#
# 5. Readout (descriptive; no pass rule; Student-t 95% over the ten training seeds, per-seed values printed):
#    - Per source (random histories, the agent's own) and rule (last, selected): cell, heading, arrow and wumpus-life
#      accuracy and the three hazard errors; the paired difference selected minus last.
#    - Per fit (20 of them): the training loss of the last iterate over the lowest loss of the tail, and the selected
#      step. A fit whose selected iterate is the last one is unchanged by the rule.
#    - Seeds 5-9 and 10-14 are also shown apart, as C-o shows them.
#
# 6. Usage (from the repository root):
#      .venv/bin/python <this> play <run dir> <out dir>          # GPU, one run; through the week queue
#      .venv/bin/python <this> verify <out dir> <seed>           # CPU; after the library's fit is changed
#      .venv/bin/python <this> readout <out dir> > <out dir>/readout.log     # CPU; once
# ==============================================================================

import json
import math
import sys
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ipomdp.agents import PlanningAgent, UniformRandomAgent
from ipomdp.domain import WumpusSimulator, WumpusWorld
from ipomdp.experiments import seed_statistic
from ipomdp.experiments.runs import load_trained_run
from ipomdp.experiments.wumpus import WumpusAnalysisSettings
from ipomdp.interpretability import (WumpusLatentDataset, build_wumpus_dataset, evaluate_wumpus_probe,
                                     fit_linear_wumpus_probe, fit_mlp_wumpus_probe)
from ipomdp.interpretability.wumpus_latents import WumpusProbe, _loss, _standardisation
from ipomdp.planning import BeliefTreeSearch
from ipomdp.training import EpisodeBatch, discounted_returns, play_episodes, stream_seed

ANALYSIS_SEED, OUTPUT = 20261019, "analysis_heldout"
SEEDS = tuple(range(5, 15))
SELECTION_STEPS = 1000                      # belief_probe.MLP_SELECTION_STEPS (section 2)
SOURCES = ("random", "agent")
METRICS = ("cell_accuracy", "heading_accuracy", "arrow_accuracy", "alive_accuracy")
HAZARDS = ("pit", "wumpus", "gold")


def halves(episodes: EpisodeBatch) -> tuple[EpisodeBatch, EpisodeBatch]:
    """The fit / held-out split of experiments/wumpus.py (_halves)."""
    half = episodes.actions.shape[0] // 2
    pick = lambda rows: EpisodeBatch(episodes.actions[rows], episodes.observations[rows],  # noqa: E731
                                     episodes.rewards[rows], episodes.initial_observations[rows])
    return pick(slice(0, half)), pick(slice(half, None))


def traced_fit(data: WumpusLatentDataset, steps: int, hidden: int = 256, seed: int = 0) -> dict:
    """
    fit_mlp_wumpus_probe's statements in their order, with the loss of every iterate read (section 2).

    Returns the last and the selected iterate's parameters, the loss trace (steps + 1 values: the loss of theta_0 ..
    theta_steps) and the selected step.
    """
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(data.latents.shape[1], hidden), nn.ELU(), nn.Linear(hidden, WumpusProbe.OUTPUTS))
    probe = WumpusProbe(network, *_standardisation(data.latents)).to(data.latents.device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=3e-3)
    first_candidate = max(0, steps - SELECTION_STEPS)
    best_loss, best_state, best_step, trace = math.inf, None, -1, []
    for step in range(steps):
        optimizer.zero_grad()
        loss = _loss(probe, data)                                 # the loss of theta_step, before this update
        value = float(loss.detach())
        trace.append(value)
        if step >= first_candidate and value < best_loss:
            best_loss, best_step = value, step
            best_state = {name: tensor.detach().clone() for name, tensor in probe.state_dict().items()}
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        last_loss = float(_loss(probe, data))                     # the loss of theta_steps, the last iterate
    trace.append(last_loss)
    if not math.isfinite(last_loss):
        raise FloatingPointError(f"the MLP probe's training loss is {last_loss} after {steps} steps.")
    last_state = {name: tensor.detach().clone() for name, tensor in probe.state_dict().items()}
    if best_state is None or last_loss < best_loss:
        best_loss, best_step, best_state = last_loss, steps, last_state
    return {"probe": probe, "last": last_state, "selected": best_state, "selected_step": best_step,
            "last_loss": last_loss, "selected_loss": best_loss, "trace": trace}


def same_state(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def library_returns(data: WumpusLatentDataset, steps: int, fit: dict) -> str:
    """Which iterate the library's own fit returns: 'last', 'selected' or 'both' (section 3); anything else raises."""
    state = fit_mlp_wumpus_probe(data, steps=steps).state_dict()
    is_last, is_selected = same_state(state, fit["last"]), same_state(state, fit["selected"])
    if not (is_last or is_selected):
        raise RuntimeError("fit_mlp_wumpus_probe returns neither the traced last nor the traced selected iterate: "
                           "the traced loop is not the library's fit.")
    return "both" if is_last and is_selected else "last" if is_last else "selected"


def reports(data_fit: WumpusLatentDataset, data_held: WumpusLatentDataset, steps: int) -> dict:
    """The linear probe's report and the MLP probe's under both rules, with the fit's diagnostics."""
    # The order is the analysis's: the MLP fit seeds the global generator and draws its initial weights, and the linear
    # probe's initial weights are drawn next from that generator. The library's fit is run after both.
    fit = traced_fit(data_fit, steps)
    probe = fit["probe"]
    out = {"linear": asdict(evaluate_wumpus_probe(fit_linear_wumpus_probe(data_fit), data_fit, data_held))}
    for rule in ("last", "selected"):
        probe.load_state_dict(fit[rule])
        out[f"mlp_{rule}"] = asdict(evaluate_wumpus_probe(probe, data_fit, data_held))
    tail = fit["trace"][max(0, steps - SELECTION_STEPS):]
    out["fit"] = {"selected_step": fit["selected_step"], "last_loss": fit["last_loss"],
                  "selected_loss": fit["selected_loss"], "tail_max_loss": max(tail),
                  "tail_median_loss": float(np.median(tail)), "trace": fit["trace"],
                  "library_returns": library_returns(data_fit, steps, fit)}
    return out


def require_equal(label: str, new: dict, stored: dict) -> None:
    """Every stored field must equal the new one exactly (section 3)."""
    bad = [key for key in stored if new[key] != stored[key]]
    if bad:
        raise RuntimeError(f"{label}: the replayed report differs from the stored one in {bad}.")
    print(f"  {label}: equals the stored report on {len(stored)} fields", flush=True)


def dataset_file(out: Path, seed: int, source: str, part: str) -> Path:
    return out / f"seed{seed}_{source}_{part}.pt"


def replay(run_dir: Path, settings: WumpusAnalysisSettings, device: torch.device):
    """The two plays of analyze_wumpus_run, statement for statement (experiments/wumpus.py), and the loaded run."""
    trained = load_trained_run(run_dir, device, settings.checkpoint)
    world, run, cfg = trained.setup.domain, trained.run, trained.cfg
    if not isinstance(world, WumpusWorld):
        raise TypeError(f"{run_dir} is not a Wumpus World run.")
    n, length = settings.episodes, cfg.env.max_steps
    simulator = lambda: WumpusSimulator(world, n, length, stream_seed(settings.seed, 1), device)  # noqa: E731
    model = run.eval_agent.model
    planner = PlanningAgent(
        model, BeliefTreeSearch(model, cfg.mcts.num_simulations, cfg.mcts.c_puct, cfg.mcts.dirichlet_alpha,
                                dirichlet_epsilon=0.0, seed=stream_seed(settings.seed, 2),
                                observation_prune=cfg.mcts.observation_prune),
        n, temperature=0.0, seed=stream_seed(settings.seed, 3), device=device)
    agent_episodes, _ = play_episodes(simulator(), planner)
    random_episodes, _ = play_episodes(simulator(), UniformRandomAgent(world.num_actions, n,
                                                                       stream_seed(settings.seed, 4), device))
    return world, run, int(cfg.seed), agent_episodes, random_episodes


def play(run_dir: Path, out: Path) -> None:
    """Replays one run's analysis games on CUDA and writes its probe reports under both rules (sections 2-4)."""
    settings = WumpusAnalysisSettings(seed=ANALYSIS_SEED, output=OUTPUT)
    stored = json.loads((run_dir / OUTPUT / "report.json").read_text())
    for key in ("episodes", "mlp_probe_steps", "seed"):
        if stored["settings"][key] != getattr(settings, key):
            raise RuntimeError(f"{run_dir}: the stored analysis used {key} = {stored['settings'][key]}.")
    # Reports written before the checkpoint became a setting read best.pt and carry no such field.
    if stored.get("checkpoint", "best.pt") != settings.checkpoint:
        raise RuntimeError(f"{run_dir}: the stored analysis read {stored['checkpoint']}.")
    world, run, seed, agent_episodes, random_episodes = replay(run_dir, settings, torch.device("cuda"))
    n = settings.episodes
    games = np.load(run_dir / OUTPUT / "games.npz")
    print(f"== seed {seed} ({run_dir})", flush=True)
    for name, episodes in (("learned_planner", agent_episodes), ("random", random_episodes)):
        replayed = discounted_returns(episodes.rewards, world.discount).cpu().numpy()
        if not np.array_equal(replayed, games[f"{name}.return"]):
            raise RuntimeError(f"{run_dir}: the replayed {name} games differ from the stored games.npz.")
        print(f"  {name}: {n} replayed games equal the stored ones", flush=True)

    result = {"seed": seed, "run": str(run_dir), "steps": settings.mlp_probe_steps, "sources": {}}
    out.mkdir(parents=True, exist_ok=True)
    for source, episodes in (("random", random_episodes), ("agent", agent_episodes)):
        fit_episodes, held_episodes = halves(episodes)
        data_fit = build_wumpus_dataset(world, run.acting_filter, fit_episodes)
        data_held = build_wumpus_dataset(world, run.acting_filter, held_episodes)
        row = reports(data_fit, data_held, settings.mlp_probe_steps)
        require_equal(f"linear_{source}", row["linear"], stored["probes"][f"linear_{source}"])
        require_equal(f"mlp_{source}, last iterate", row["mlp_last"], stored["probes"][f"mlp_{source}"])
        print(f"  mlp_{source}: the library's fit returns the {row['fit']['library_returns']} iterate", flush=True)
        result["sources"][source] = row
        for part, data in (("fit", data_fit), ("held", data_held)):
            tensors = {field.name: getattr(data, field.name).cpu() for field in fields(data)}
            temporary = dataset_file(out, seed, source, part).with_suffix(".tmp")
            torch.save(tensors, temporary)
            temporary.replace(dataset_file(out, seed, source, part))
    temporary = out / f"seed{seed}.tmp"
    temporary.write_text(json.dumps(result))
    temporary.replace(out / f"seed{seed}.json")
    print(f"  written: {out}/seed{seed}.json (not read before the readout)", flush=True)


def verify(out: Path, seed: int) -> None:
    """
    On the stored data sets (CPU): the library's fit must return the traced SELECTED iterate, bit for bit, and the
    traced last iterate must not be what it returns unless the two coincide (section 3). Prints no probe number.
    """
    for source in SOURCES:
        load = lambda part: WumpusLatentDataset(**torch.load(dataset_file(out, seed, source, part)))  # noqa: E731
        data_fit = load("fit")
        steps = json.loads((out / f"seed{seed}.json").read_text())["steps"]
        which = library_returns(data_fit, steps, traced_fit(data_fit, steps))
        print(f"seed {seed} {source}: the library's fit returns the {which} iterate", flush=True)
        if which == "last":
            raise SystemExit("the library's fit still returns the last iterate")


def interval(values: list[float]) -> str:
    student = seed_statistic(values)
    return f"{student.mean:.4f} [{student.mean - student.ci95:.4f}, {student.mean + student.ci95:.4f}]"


def readout(out: Path) -> None:
    """Section 5. Refuses to print anything unless all ten runs are present."""
    missing = [seed for seed in SEEDS if not (out / f"seed{seed}.json").exists()]
    if missing:
        print(f"missing runs: {missing}; nothing is read", file=sys.stderr)
        raise SystemExit(2)
    runs = {seed: json.loads((out / f"seed{seed}.json").read_text()) for seed in SEEDS}
    summary: dict = {}
    print("C-t: the held-out Wumpus probes under the last and the selected iterate of the MLP fit")
    print("analysis seed 20261019, training seeds 5-14, 3,000 steps, selection among the last 1,000 steps\n")
    print("Fits (training loss; a selected step of 3000 is the last iterate, i.e. the rule changes nothing):")
    changed = 0
    for seed in SEEDS:
        for source in SOURCES:
            fit = runs[seed]["sources"][source]["fit"]
            ratio = fit["last_loss"] / fit["selected_loss"]
            changed += fit["selected_step"] != runs[seed]["steps"]
            print(f"  seed {seed:2d} {source:6s} selected step {fit['selected_step']:4d}  last/selected loss {ratio:.4f}"
                  f"  tail max/median {fit['tail_max_loss'] / fit['tail_median_loss']:.4f}"
                  f"  library returns {fit['library_returns']}")
            summary[f"fit.seed{seed}.{source}"] = {"selected_step": fit["selected_step"], "loss_ratio": ratio}
    print(f"  the selected iterate differs from the last one in {changed} of {2 * len(SEEDS)} fits\n")
    summary["fits_changed"] = changed

    def value(seed: int, source: str, rule: str, metric: str) -> float:
        row = runs[seed]["sources"][source][rule]
        return row["hazard_error"][metric] if metric in HAZARDS else row[metric]

    for label, seeds in (("seeds 5-14", SEEDS), ("seeds 5-9", SEEDS[:5]), ("seeds 10-14", SEEDS[5:])):
        print(f"== {label}: mean [Student-t 95% over the training seeds]")
        for source in SOURCES:
            for metric in (*METRICS, *HAZARDS):
                name = f"{metric} error" if metric in HAZARDS else metric
                last = [value(seed, source, "mlp_last", metric) for seed in seeds]
                selected = [value(seed, source, "mlp_selected", metric) for seed in seeds]
                linear = [value(seed, source, "linear", metric) for seed in seeds]
                difference = [s - l for s, l in zip(selected, last)]
                print(f"  {source:6s} {name:18s} last {interval(last)}  selected {interval(selected)}"
                      f"  selected - last {interval(difference)}  linear {interval(linear)}")
                if seeds == SEEDS:
                    print("         per seed, last:     " + " ".join(f"{v:.4f}" for v in last))
                    print("         per seed, selected: " + " ".join(f"{v:.4f}" for v in selected))
                summary[f"{label}.{source}.{metric}"] = {"last": last, "selected": selected, "linear": linear}
        print()
    (out / "readout.json").write_text(json.dumps(summary, indent=1))


def main() -> None:
    mode = sys.argv[1]
    if mode == "play":
        play(Path(sys.argv[2]), Path(sys.argv[3]))
    elif mode == "verify":
        verify(Path(sys.argv[2]), int(sys.argv[3]))
    elif mode == "readout":
        readout(Path(sys.argv[2]))
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
