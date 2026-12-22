# ABSOLUTE PATH: reports/2026-12-21_representation_controls/controls_checks.py
# ==============================================================================
# C-ae: THE CHECKS THAT NEED THE NETWORKS (CPU STEPS OF THE STAGE n4_frozen_filter)
# ==============================================================================
#
# DESIGN DECISIONS & THEORETICAL FOUNDATIONS:
# 1. `reproduction <run> <stored run>` (before any run of a new arm):
#    - The patch adds two options that are off by default, so a run that sets neither must be the old run. Compared bit
#      for bit: the complete final state (latest.pt: networks, optimiser, buffer, simulators, agents, every generator),
#      the selected networks (best.pt) and the analysis report. If they are equal, the trained arms of C-u need no
#      rerun on the patched code.
#    - The first differences are named, so a failure says where the two runs part.
# 2. `frozen <sweep> ...` (after the frozen arm's runs):
#    - The control is the claim that the filter never changed. Every seed's initial filter is built again from the run's
#      own configuration and seed, on the CPU as in training, and the online and the acting filter in best.pt and in
#      latest.pt must equal it bit for bit.
#    - The result goes to frozen_filters.json with the SHA-256 of each best.pt that was checked. The readout
#      (controls_readout.py) reads no run whose best.pt is another file. The domain is built once per sweep.
# 3. No quantity is printed: the stage's logs may be read before the readout.
#
# Use (the stage does it, the GPU hidden):
#   D=reports/2026-12-21_representation_controls
#   .venv/bin/python $D/controls_checks.py reproduction runs/sweeps/rust_tiger_jepa_patched/seed0 runs/sweeps/rust_tiger_jepa/seed0
#   .venv/bin/python $D/controls_checks.py frozen rust_tiger_frozen rust_itiger_l1_frozen
# ==============================================================================

import argparse
import hashlib
import itertools
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from ipomdp.experiments.runs import DOMAIN_BUILDERS, build_run_config
from ipomdp.training import TrainingRun, load_checkpoint

CPU = torch.device("cpu")
SEEDS = tuple(range(10))
SWEEPS = Path("runs/sweeps")
OUT = Path("runs/interpretability/representation_controls/frozen_filters.json")


def differences(a, b, path: str = "") -> Iterator[str]:
    """Names every place at which two nested states differ in structure, type, shape or any bit of a value."""
    if type(a) is not type(b):
        yield f"{path}: {type(a).__name__} against {type(b).__name__}"
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            yield f"{path}: keys {sorted(map(str, a.keys() ^ b.keys()))} are in one state only"
        for key in a.keys() & b.keys():
            yield from differences(a[key], b[key], f"{path}/{key}")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            yield f"{path}: length {len(a)} against {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, f"{path}/{i}")
    elif isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            yield f"{path}: tensor"
    elif isinstance(a, np.ndarray):
        if a.dtype != b.dtype or not np.array_equal(a, b):
            yield f"{path}: array"
    elif a != b:
        yield f"{path}: value"


def require_equal(a, b, what: str) -> None:
    first = list(itertools.islice(differences(a, b), 5))
    if first:
        raise RuntimeError(f"{what} differ, first at: " + "; ".join(first))


def reproduction(run: Path, stored: Path) -> None:
    """Section 1."""
    for name in ("latest.pt", "best.pt"):
        require_equal(load_checkpoint(run / "checkpoints" / name), load_checkpoint(stored / "checkpoints" / name),
                      f"{name} of {run} and {stored}")
    report = lambda folder: json.loads((folder / "analysis" / "report.json").read_text())  # noqa: E731
    require_equal(report(run), report(stored), f"the reports of {run} and {stored}")
    print(f"{run} equals {stored} bit for bit: final state, best.pt, report")


def frozen(sweeps: list[str]) -> None:
    """Section 2."""
    checked = {}
    for sweep in sweeps:
        setup = None
        for seed in SEEDS:
            run_dir = SWEEPS / sweep / f"seed{seed}"
            cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
            if not cfg.model.frozen_filter or cfg.seed != seed:
                raise ValueError(f"{run_dir} is not the frozen-filter run of seed {seed}.")
            if setup is None:
                setup = DOMAIN_BUILDERS[cfg.env.name](cfg.env, CPU)
            initial = dict(TrainingRun(setup, build_run_config(cfg), CPU).belief_filter.state_dict())
            for name in ("best.pt", "latest.pt"):
                networks = load_checkpoint(run_dir / "checkpoints" / name)["networks"]
                for copy in ("belief_filter", "acting_filter"):
                    require_equal(dict(networks[copy]), initial, f"{copy} in {run_dir}/{name} and the initial filter")
            checked[f"{sweep}/seed{seed}"] = hashlib.sha256((run_dir / "checkpoints" / "best.pt").read_bytes()).hexdigest()
            print(f"{run_dir}: both filters equal the initial one in best.pt and latest.pt", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(checked, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="C-ae: the checks that need the networks (module header).")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("reproduction")
    one.add_argument("run", type=Path)
    one.add_argument("stored", type=Path)
    two = sub.add_parser("frozen")
    two.add_argument("sweeps", nargs="+")
    args = parser.parse_args()
    if args.command == "reproduction":
        reproduction(args.run, args.stored)
    else:
        frozen(args.sweeps)


if __name__ == "__main__":
    main()
