# ABSOLUTE PATH: tests/test_experiments.py
"""Phase-7 checks for the experiments layer: config -> run, run-directory reload, seed aggregation."""

import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch

import numpy as np

from ipomdp.experiments import (ITIGER_GAPS, ITIGER_METRICS, TIGER_GAPS, TIGER_METRICS, WUMPUS_GAME_METRICS, WUMPUS_GAPS,
                                WUMPUS_METRICS, aggregate_games, aggregate_reports, build_run_config, build_training_run,
                                crossed_bootstrap, game_metric_rows, hierarchical_bootstrap, interquartile_mean,
                                load_trained_run, seed_statistic)
from ipomdp.experiments.interactive_analysis import InteractiveAnalysisSettings, InteractiveBenchmark
from ipomdp.training import save_checkpoint

CPU = torch.device("cpu")
CONF_DIR = str(Path(__file__).resolve().parents[1] / "conf")
TINY = ["training.env_batch_size=4", "training.warmup_episodes=4", "training.batch_size=4",
        "training.updates_per_collection=2", "training.eval_episodes=4", "env.max_steps=8", "model.latent_dim=8",
        "model.hidden_dim=16", "mcts.num_simulations=4"]


def _compose(overrides: list[str]):
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        return compose(config_name="config", overrides=overrides)


class TestRunConstruction:

    def test_default_config_maps_onto_run_config(self):
        cfg = _compose([])
        run_config = build_run_config(cfg)
        assert run_config.seed == cfg.seed and run_config.episode_length == cfg.env.max_steps
        assert run_config.updates_per_collection == cfg.training.updates_per_collection
        assert run_config.num_simulations == cfg.mcts.num_simulations
        assert run_config.trainer.value_target_momentum == cfg.trainer.value_target_momentum

    def test_every_option_of_the_config_reaches_the_run(self):
        """
        A key of conf/config.yaml that nothing reads would turn an override into a silent no-op. build_run_config reads
        every leaf of the model, agent, mcts and trainer groups; the leaves it leaves to others are exactly the ones
        named here: the training loop's schedule, the guardrail limits and `resume` (all read in main.py) and the
        domain's name (build_training_run). A new option that is not wired fails this test.
        """
        plain, read = OmegaConf.to_container(_compose([]), resolve=True), set()

        class Recorder:
            """Attribute, item and ** access on a nested dict that records every leaf it hands out."""

            def __init__(self, node: dict, path: tuple[str, ...]):
                self._node, self._path = node, path

            def __getattr__(self, key: str):
                return self[key]

            def __getitem__(self, key: str):
                value = self._node[key]
                if isinstance(value, dict):
                    return Recorder(value, self._path + (key,))
                read.add(self._path + (key,))
                return value

            def keys(self):
                return self._node.keys()

        def leaves(node: dict, path: tuple[str, ...] = ()):
            for key, value in node.items():
                yield from leaves(value, path + (key,)) if isinstance(value, dict) else [path + (key,)]

        build_run_config(Recorder(plain, ()))
        assert set(leaves(plain)) - read == {
            ("resume",), ("env", "name"),
            *{("training", key) for key in ("total_episodes", "eval_every", "save_every", "viz_every", "checkpoint_selection")},
            *{("guardrail", key) for key in ("thermal_trip_c", "thermal_recovery_c", "vram_trip_mb", "rss_trip_mb")}}
        main = (Path(__file__).resolve().parents[1] / "main.py").read_text()
        for reader in ("cfg.resume", "t.total_episodes", "t.eval_every", "t.save_every", "t.viz_every",
                       "t.checkpoint_selection", "cfg.guardrail.thermal_trip_c", "cfg.guardrail.thermal_recovery_c",
                       "cfg.guardrail.vram_trip_mb", "cfg.guardrail.rss_trip_mb"):
            assert reader in main, reader

    def test_run_directory_reloads_best_networks(self, tmp_path: Path):
        cfg = _compose(TINY)
        _, run = build_training_run(cfg, CPU)
        run.collect_and_train()
        (tmp_path / ".hydra").mkdir()
        OmegaConf.save(cfg, tmp_path / ".hydra" / "config.yaml")
        save_checkpoint(tmp_path / "checkpoints" / "best.pt", {
            "collection": 1, "eval_return": 3.5,
            "networks": {name: net.state_dict() for name, net in run.networks.items()}})

        trained = load_trained_run(tmp_path, CPU)
        assert trained.checkpoint_collection == 1 and trained.checkpoint_eval_return == 3.5
        assert not trained.run.belief_filter.training
        for name, net in run.networks.items():
            for key, value in net.state_dict().items():
                assert torch.equal(trained.run.networks[name].state_dict()[key], value), f"{name}.{key}"

        save_checkpoint(tmp_path / "checkpoints" / "best_eval.pt", {        # main.py section 5: a second selection
            "collection": 0, "eval_return": 9.0, "networks": {name: net.state_dict() for name, net in run.networks.items()}})
        assert load_trained_run(tmp_path, CPU, "best_eval.pt").checkpoint_eval_return == 9.0
        with pytest.raises(FileNotFoundError):
            load_trained_run(tmp_path, CPU, "latest_selected.pt")


def _report(optimal: float, planner: float, decoded: float) -> dict:
    report: dict = {}
    for path in TIGER_METRICS.values():
        node = report
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = 0.0
    report["returns"]["optimal"]["mean"] = optimal
    report["returns"]["learned_planner"]["mean"] = planner
    report["returns"]["decoded_mlp"]["mean"] = decoded
    return report


class TestSeedAggregation:

    def test_student_t_interval(self):
        stat = seed_statistic([1.0, 2.0, 3.0, 4.0, 5.0])
        assert stat.n == 5 and stat.mean == 3.0 and stat.std == pytest.approx(2.5 ** 0.5)
        assert stat.ci95 == pytest.approx(2.7764451 * 2.5 ** 0.5 / 5 ** 0.5, rel=1e-6)   # t_{0.975,4}

    def test_single_seed_has_no_interval(self):
        with pytest.raises(ValueError):
            seed_statistic([1.0])

    def test_gaps_are_paired_within_seeds(self):
        # The returns vary a lot between seeds but the planner is always exactly 1 below the optimum.
        statistics = aggregate_reports([_report(10.0, 9.0, 10.0), _report(20.0, 19.0, 20.0), _report(30.0, 29.0, 30.0)],
                                       "tiger")
        assert set(TIGER_GAPS) <= statistics.keys()
        gap = statistics["gap/learned_planner - optimal"]
        assert gap.mean == pytest.approx(-1.0) and gap.std == pytest.approx(0.0)
        assert statistics["return/learned_planner"].std == pytest.approx(10.0)

    def test_wumpus_gaps_are_paired_against_the_reference(self):
        def report(planner: float) -> dict:
            out: dict = {}
            for path in WUMPUS_METRICS.values():
                node = out
                for key in path[:-1]:
                    node = node.setdefault(key, {})
                node[path[-1]] = 0.0
            out["returns"]["learned_planner"]["discounted_return"] = planner
            out["returns"]["reference_risk0.4"]["discounted_return"] = 573.0
            return out
        statistics = aggregate_reports([report(100.0), report(200.0), report(300.0)], "wumpus")
        assert set(WUMPUS_GAPS) <= statistics.keys()
        assert statistics["gap/learned_planner - reference_risk0.4"].mean == pytest.approx(-373.0)

    def test_itiger_gaps_are_to_the_reference_agent_and_gains_to_the_untrained_filter(self):
        """
        aggregate.py, section 8: the report's "optimal" row is the reference agent of the benchmark file; a gain is the
        trained probe's divergence minus the untrained filter's on the same histories, paired within the seed.
        """
        def report(planner: float, trained_kl: float, untrained_kl: float) -> dict:
            out: dict = {}
            for path in ITIGER_METRICS.values():
                node = out
                for key in path[:-1]:
                    node = node.setdefault(key, {})
                node[path[-1]] = 0.0
            out["reference"]["returns"]["optimal"]["mean"] = 16.3
            out["reference"]["returns"]["learned_planner"]["mean"] = planner
            out["marginals"]["mlp/agent"]["other_node"]["kl_mean"] = trained_kl
            out["untrained"]["marginals"]["mlp/agent"]["other_node"]["kl_mean"] = untrained_kl
            return out
        statistics = aggregate_reports([report(15.3, 0.1, 0.6), report(14.3, 0.2, 0.7), report(16.3, 0.3, 0.8)], "itiger")
        assert set(ITIGER_GAPS) <= statistics.keys() and set(ITIGER_METRICS) <= statistics.keys()
        assert statistics["return/reference"].std == pytest.approx(0.0)
        gap = statistics["gap/learned_planner - reference"]
        assert gap.mean == pytest.approx(-1.0) and gap.values == pytest.approx([-1.0, -2.0, 0.0])
        gain = statistics["gain/other_node_kl/mlp_agent"]
        assert gain.mean == pytest.approx(-0.5) and gain.std == pytest.approx(0.0, abs=1e-12)
        # The control has no interactive-state probe on the agent's histories, so no such gain is defined.
        assert "gain/probe_kl/mlp_random" in statistics and "gain/probe_kl/mlp_agent" not in statistics
        # The history-free control (section 8): KL and L1 of the state and of both marginals, per history source.
        assert {name for name in statistics if name.startswith("history_free/")} == {
            f"history_free/{variable}_{divergence}/{source}" for variable in ("state", "physical", "other_node")
            for divergence in ("kl", "l1") for source in ("random", "agent")}


class TestRobustStatistics:
    """aggregate.py, section 6: IQM over seeds and the hierarchical bootstrap over seeds and games."""

    def test_interquartile_mean_cuts_a_quarter_from_each_end(self):
        assert float(interquartile_mean(np.array([-1000.0, 1.0, 2.0, 3.0, 1000.0]))) == pytest.approx(2.0)
        assert float(interquartile_mean(np.arange(8.0))) == pytest.approx(3.5)        # mean of 2..5

    def test_iqm_interval_contains_the_iqm_and_ignores_an_outlier_seed(self):
        stat = seed_statistic([200.0, 190.0, 210.0, 205.0, -800.0])
        assert stat.iqm == pytest.approx(198.333333, rel=1e-6)
        assert stat.iqm_ci95[0] <= stat.iqm <= stat.iqm_ci95[1]
        # The outlier drags the mean to 1 but not the IQM. At n = 5 a resample can hold it twice, so
        # the IQM interval still reaches down; it must stay narrower than the Student-t interval.
        assert stat.mean == pytest.approx(1.0)
        assert stat.iqm_ci95[1] - stat.iqm_ci95[0] < 2.0 * stat.ci95

    def test_hierarchical_interval_covers_the_true_mean(self):
        # 5 seeds with a seed effect (sd 30) and game noise (sd 400, 512 games): the 95% interval
        # must cover the true mean in about 95% of 40 independent replications.
        rng = np.random.default_rng(0)
        covered = 0
        for _ in range(40):
            seeds = 100.0 + 30.0 * rng.standard_normal((5, 1))
            stat = hierarchical_bootstrap(seeds + 400.0 * rng.standard_normal((5, 512)), chunk=1000)
            covered += stat.ci95[0] <= 100.0 <= stat.ci95[1]
        # Binomial(40, 0.95) has sd 1.4; the percentile bootstrap at 5 seeds under-covers a little.
        assert covered >= 40 * 0.95 - 5 * 1.4 * 1.5

    def test_a_row_shared_by_every_seed_gets_the_game_level_interval(self):
        # aggregate.py, section 7: an agent played once per analysis seed has the same row for every
        # seed. Its uncertainty is that of 512 games, 2 * 1.96 * sd / sqrt(512) wide; the nested
        # bootstrap averages 5 independent redraws of those games and is sqrt(5) too narrow.
        rng = np.random.default_rng(3)
        row = rng.choice([999.0, -40.0, -1001.0], size=512, p=[0.6, 0.38, 0.02])
        table = np.tile(row, (5, 1))
        game_level = 2 * 1.96 * row.std(ddof=1) / np.sqrt(row.size)
        crossed, nested = crossed_bootstrap(table), hierarchical_bootstrap(table)
        assert crossed.mean == nested.mean == pytest.approx(row.mean())
        assert crossed.ci95[1] - crossed.ci95[0] == pytest.approx(game_level, rel=0.05)
        assert nested.ci95[1] - nested.ci95[0] == pytest.approx(game_level / np.sqrt(5), rel=0.05)

    def test_crossed_interval_covers_when_the_seeds_share_their_games(self):
        # Seed effect sd 30, a game effect sd 300 SHARED by the 5 seeds, interaction sd 300: the
        # grand mean has sd sqrt(30^2 / 5 + 300^2 / 512 + 300^2 / 2560) = 19.8. The crossed bootstrap
        # must cover the true mean about as often as its nominal level allows at 5 seeds, and more
        # often than the nested one, which misses most of the shared game effect.
        rng = np.random.default_rng(4)
        covered = {"crossed": 0, "nested": 0}
        for _ in range(60):
            table = (100.0 + 30.0 * rng.standard_normal((5, 1)) + 300.0 * rng.standard_normal((1, 512))
                     + 300.0 * rng.standard_normal((5, 512)))
            for name, bootstrap in (("crossed", crossed_bootstrap), ("nested", hierarchical_bootstrap)):
                low, high = bootstrap(table, chunk=1000).ci95
                covered[name] += low <= 100.0 <= high
        assert covered["crossed"] >= 60 * 0.95 - 5 * 1.7          # Binomial(60, 0.95) has sd 1.7
        assert covered["crossed"] > covered["nested"]

    def test_game_metric_rows_are_the_tables_behind_aggregate_games(self):
        rng = np.random.default_rng(5)
        games = []
        for _ in range(3):
            row = {}
            for agent in ("learned_planner", "random", "reference_risk0.4"):
                returns = rng.choice([999.0, -40.0, -1001.0], size=16)
                row.update({f"{agent}.return": returns, f"{agent}.won": returns > 0, f"{agent}.died": returns < -500})
            games.append(row)
        rows, statistics = game_metric_rows(games), aggregate_games(games)
        assert rows.keys() == statistics.keys()
        for name, table in rows.items():
            assert table.shape == (3, 16)
            assert hierarchical_bootstrap(table) == statistics[name]
        np.testing.assert_array_equal(rows["gap/learned_planner - random"][1],
                                      games[1]["learned_planner.return"] - games[1]["random.return"])

    def test_identical_agents_have_a_zero_paired_gap(self):
        rng = np.random.default_rng(1)
        games = []
        for _ in range(3):
            returns = rng.choice([999.0, -40.0, -1001.0], size=64)
            won, died = returns > 0, returns < -500
            row = {}
            for agent in ("learned_planner", "random", "reference_risk0.4"):
                row.update({f"{agent}.return": returns, f"{agent}.won": won, f"{agent}.died": died})
            games.append(row)
        statistics = aggregate_games(games)
        assert set(WUMPUS_GAME_METRICS) == statistics.keys()
        gap = statistics["gap/learned_planner - reference_risk0.4"]
        assert gap.mean == 0.0 and gap.ci95 == (0.0, 0.0)
        rates = [statistics[f"{k}_rate/learned_planner"].mean for k in ("win", "death", "unfinished")]
        assert sum(rates) == pytest.approx(1.0)

    def test_unequal_game_counts_raise(self):
        row = lambda n: {"learned_planner.return": np.zeros(n)}  # noqa: E731
        with pytest.raises(ValueError):
            aggregate_games([row(4), row(5)])

    def test_exact_planner_rows_are_paired_and_checked(self):
        rng = np.random.default_rng(2)
        heuristic = rng.choice([999.0, -40.0, -1001.0], size=32)
        games = []
        for _ in range(3):
            learned = rng.choice([999.0, -40.0, -1001.0], size=32)
            row = {"reference_risk0.4.return": heuristic, "reference_risk0.4.won": heuristic > 0,
                   "reference_risk0.4.died": heuristic < -500}
            for agent in ("learned_planner", "random"):
                row.update({f"{agent}.return": learned, f"{agent}.won": learned > 0, f"{agent}.died": learned < -500})
            games.append(row)
        exact = {"exact_planner.return": heuristic + 1.0, "exact_planner.won": heuristic > 0,
                 "exact_planner.died": heuristic < -500, "reference_risk0.4.return": heuristic.copy(),
                 "analysis_seed": np.int64(0)}
        statistics = aggregate_games(games, exact)
        gap = statistics["gap/exact_planner - reference_risk0.4"]
        assert gap.mean == pytest.approx(1.0) and gap.ci95 == pytest.approx((1.0, 1.0))
        assert statistics["gap/learned_planner - exact_planner"].mean == pytest.approx(
            np.mean([g["learned_planner.return"] for g in games]) - heuristic.mean() - 1.0)
        exact["reference_risk0.4.return"] = heuristic[::-1].copy()
        with pytest.raises(ValueError):
            aggregate_games(games, exact)
        baseline = [{"recurrent_dqn.return": g["learned_planner.return"] - 2.0, "recurrent_dqn.won": g["learned_planner.won"],
                     "recurrent_dqn.died": g["learned_planner.died"], "reference_risk0.4.return": heuristic}
                    for g in games]
        gap = aggregate_games(games, baseline=baseline)["gap/learned_planner - recurrent_dqn"]
        assert gap.mean == pytest.approx(2.0) and gap.ci95 == pytest.approx((2.0, 2.0))
        with pytest.raises(ValueError):
            aggregate_games(games, baseline=baseline[:2])


class TestSweepCondition:
    """sweep.py, sections 3-4: a sweep directory is one condition; continuing must not raise."""

    @staticmethod
    def _sweep():
        import importlib.util
        spec = importlib.util.spec_from_file_location("sweep", Path(__file__).resolve().parents[1] / "sweep.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_wumpus_condition_survives_the_json_round_trip(self, tmp_path):
        from ipomdp.experiments import WumpusAnalysisSettings
        sweep = self._sweep()
        sweep.record_condition(tmp_path / "s", ["env=wumpus"], WumpusAnalysisSettings())
        sweep.record_condition(tmp_path / "s", ["env=wumpus"], WumpusAnalysisSettings())     # continuing: no error
        with pytest.raises(ValueError):
            sweep.record_condition(tmp_path / "s", ["env=wumpus", "seed_x=1"], WumpusAnalysisSettings())
        assert sweep.domain_of([]) == "tiger" and sweep.domain_of(["env=wumpus"]) == "wumpus"

    def test_concurrent_training_runs_k_at_a_time_and_starts_none_after_a_failure(self, tmp_path, monkeypatch):
        """
        sweep.py, section 8, with a stand-in for main.py: a process that creates its seed directory, records how many
        stand-ins are alive, waits and exits (the failing seed at once, with status 3).
        """
        import sys
        sweep = self._sweep()
        monkeypatch.setattr(sweep, "POLL_SECONDS", 0.02)
        script = ("import pathlib, sys, time\n"
                  "seed_dir, seed, fail = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]\n"
                  "seed_dir.mkdir()\n"
                  "alive = seed_dir.parent / 'alive'\n"
                  "(alive / seed).touch()\n"
                  "(seed_dir / 'alive_at_start').write_text(str(len(list(alive.iterdir()))))\n"
                  "print('stand-in for seed', seed)\n"
                  "time.sleep(0.0 if seed == fail else 0.5)\n"
                  "(alive / seed).unlink()\n"
                  "sys.exit(3 if seed == fail else 0)\n")

        def stand_in(fail):
            return lambda seed_dir, seed, overrides: [sys.executable, "-c", script, str(seed_dir), str(seed), str(fail)]

        good = tmp_path / "good"
        (good / "alive").mkdir(parents=True)
        monkeypatch.setattr(sweep, "training_command", stand_in(-1))
        sweep.train_concurrently(good, [0, 1, 2, 3, 4], [], 2)
        alive = [int((good / f"seed{k}" / "alive_at_start").read_text()) for k in range(5)]
        assert max(alive) == 2                                     # two at a time, never three
        assert all((good / f"seed{k}" / sweep.TRAINED_MARKER).exists() for k in range(5))
        assert (good / "seed3.train.log").read_text() == "stand-in for seed 3\n"

        bad = tmp_path / "bad"
        (bad / "alive").mkdir(parents=True)
        monkeypatch.setattr(sweep, "training_command", stand_in(1))
        with pytest.raises(RuntimeError, match=r"seed 1 \(exit status 3\)"):
            sweep.train_concurrently(bad, [0, 1, 2, 3], [], 2)
        assert (bad / "seed0" / sweep.TRAINED_MARKER).exists()     # the run beside the failure finished and is valid
        assert not (bad / "seed1" / sweep.TRAINED_MARKER).exists()
        assert not (bad / "seed2").exists() and not (bad / "seed3").exists()
        with pytest.raises(RuntimeError, match="interrupted"):     # section 3: the failed seed's directory
            sweep.check_not_interrupted(bad / "seed1", "analysis")
        sweep.check_not_interrupted(bad / "seed0", "analysis")
        sweep.check_not_interrupted(bad / "seed2", "analysis")

    def test_itiger_condition_holds_the_benchmark_and_a_report_of_another_benchmark_is_refused(self, tmp_path):
        """sweep.py, section 7: the benchmark's bounds and fold digest are part of the condition and of every report."""
        sweep = self._sweep()
        vectors, actions = torch.zeros(1, 3, dtype=torch.float64), torch.zeros(1, dtype=torch.int64)
        benchmark = InteractiveBenchmark(1.0, 2.0, vectors, actions, "digest-a", "test")
        settings = InteractiveAnalysisSettings(episodes=4, mlp_probe_steps=10, seed=1)
        assert sweep.domain_of(["env=itiger", "env.level=2"]) == "itiger"
        sweep.record_condition(tmp_path / "s", ["env=itiger"], settings, benchmark)
        sweep.record_condition(tmp_path / "s", ["env=itiger"], settings, benchmark)             # continuing: no error
        recorded = json.loads((tmp_path / "s" / "sweep.json").read_text())
        assert recorded["benchmark"] == {"lower": 1.0, "upper": 2.0, "digest": "digest-a"}
        for other in (InteractiveBenchmark(1.5, 2.0, vectors, actions, "digest-a", "test"),
                      InteractiveBenchmark(1.0, 2.0, vectors, actions, "digest-b", "test")):
            with pytest.raises(ValueError):
                sweep.record_condition(tmp_path / "s", ["env=itiger"], settings, other)
            with pytest.raises(ValueError):
                sweep.check_report_benchmark({"bracket": sweep.benchmark_identity(other)}, benchmark, tmp_path / "r.json")
        report = {"bracket": {"lower": 1.0, "upper": 2.0, "width": 1.0, "source": "copied file", "digest": "digest-a"},
                  "settings": {"episodes": 4, "mlp_probe_steps": 10, "seed": 1}}
        sweep.check_report_benchmark(report, benchmark, tmp_path / "r.json")
        sweep.check_report_settings(report, settings, tmp_path / "r.json")
        # A Tiger or Wumpus condition records no benchmark: their sweep.json is what it always was.
        from ipomdp.experiments import AnalysisSettings
        sweep.record_condition(tmp_path / "t", [], AnalysisSettings())
        assert set(json.loads((tmp_path / "t" / "sweep.json").read_text())) == {"overrides", "analysis"}
