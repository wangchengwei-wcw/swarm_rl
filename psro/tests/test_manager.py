from __future__ import annotations

import stat
from pathlib import Path

import numpy as np
import pytest

from psro.orchestration.psro_manager import VanillaPSROManager


class FakeEvaluator:
    def __init__(self, success_rate: float = 0.5) -> None:
        self.calls: list[tuple[str, str]] = []
        self.success_rate = success_rate

    def evaluate(self, pursuer, evader):
        self.calls.append((pursuer.strategy_id, evader.strategy_id))
        pursuer_round = int(pursuer.round)
        evader_round = int(evader.round)
        payoff = float(0.2 + 0.1 * pursuer_round - 0.05 * evader_round)
        return {
            "payoff": payoff,
            "u_evader": -payoff,
            "success_rate": self.success_rate,
            "target_interception_rate": 0.5,
            "breach_rate": 0.0,
            "average_interception_time": 1.0,
            "collision_rate": 0.0,
            "num_episodes": 4,
            "seeds": [1001],
        }


class FakeOracle:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], list[float]]] = []
        self.configs: list[dict] = []
        self.evader_configs: list[dict] = []

    def train_pursuer_best_response(
        self,
        opponent_pool,
        opponent_meta_strategy,
        parent_checkpoint,
        output_dir,
        config,
    ) -> str:
        self.configs.append(dict(config))
        self.calls.append(
            (
                "pursuer",
                opponent_pool.get_strategy_ids(),
                list(opponent_meta_strategy),
            )
        )
        output_dir = Path(output_dir)
        checkpoint = output_dir / "checkpoints" / "best_agent.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"new-pursuer")
        params = output_dir / "params"
        params.mkdir(exist_ok=True)
        (params / "agent.yaml").write_text("agent: fake\n", encoding="utf-8")
        return str(checkpoint)

    def train_evader_best_response(
        self,
        opponent_pool,
        opponent_meta_strategy,
        parent_checkpoint,
        output_dir,
        config,
    ) -> str:
        self.evader_configs.append(dict(config))
        self.calls.append(
            (
                "evader",
                opponent_pool.get_strategy_ids(),
                list(opponent_meta_strategy),
            )
        )
        checkpoint = Path(output_dir) / "checkpoints" / "best_agent.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"new-evader")
        return str(checkpoint)


def make_config(tmp_path: Path) -> dict:
    initial_checkpoint = tmp_path / "initial.pt"
    initial_checkpoint.write_bytes(b"original-pursuer")
    initial_config = tmp_path / "agent.yaml"
    initial_config.write_text("agent: original\n", encoding="utf-8")
    seed_file = tmp_path / "eval_seeds.yaml"
    seed_file.write_text("evaluation:\n  seeds: [1001]\n", encoding="utf-8")
    source_config = tmp_path / "source.yaml"
    source_config.write_text("source: test\n", encoding="utf-8")
    return {
        "_config_path": str(source_config),
        "psro": {
            "num_rounds": 2,
            "zero_sum": True,
            "meta_solver": "nash_lp",
            "solver_tolerance": 1e-8,
            "seed": 725,
        },
        "initial_policies": {
            "pursuer_checkpoint": str(initial_checkpoint),
            "pursuer_config": str(initial_config),
            "evader_type": "apf",
            "evader_controller_config": {},
        },
        "payoff": {
            "definition": "breach_override_capture_fraction",
            "episodes_per_pair": 4,
            "deterministic": True,
            "fixed_seed_file": str(seed_file),
        },
        "oracle": {
            "warm_start_mode": "latest",
            "pursuer": {"num_envs": 2, "training_steps": 4},
            "evader": {"num_envs": 2, "training_steps": 4},
        },
        "environment": {"task": "Swarm-Interception"},
        "runtime": {"python_executable": None},
    }


def test_manager_grows_incrementally_and_resumes(tmp_path):
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    manager = VanillaPSROManager(config, run_dir)
    evaluator = FakeEvaluator()
    manager.evaluator = evaluator
    oracle = FakeOracle()
    manager.oracle = oracle

    manager.initialize()
    manager.run_round(0)

    assert manager.payoff_matrix.shape == (2, 2)
    assert manager.payoff_matrix.is_complete()
    assert evaluator.calls.count(("pursuer_000", "evader_000_apf")) == 1
    assert len(evaluator.calls) == 4
    assert manager.state.current_round == 1
    assert manager.state.phase == "payoffs_complete"
    assert len(manager.pursuer_pool) == 2
    assert len(manager.evader_pool) == 2
    assert [call[0] for call in oracle.calls] == ["evader", "pursuer"]
    assert oracle.calls[0][1] == ["pursuer_000"]
    assert oracle.calls[0][2] == [1.0]
    assert oracle.calls[1][1] == ["evader_000_apf", "evader_001"]
    assert len(oracle.calls[1][2]) == 2
    assert (tmp_path / "initial.pt").read_bytes() == b"original-pursuer"
    assert (run_dir / "vanilla_psro.yaml").is_file()
    assert (
        run_dir / "source_snapshot" / "envs" / "swarm_interception.py"
    ).is_file()
    assert (run_dir / "source_snapshot" / "envs" / "offline_terrain.py").is_file()
    assert (
        run_dir
        / "source_snapshot"
        / "psro"
        / "envs"
        / "psro_swarm_interception.py"
    ).is_file()
    assert manager.state.config_path == str(run_dir / "vanilla_psro.yaml")
    formal_checkpoint = run_dir / "policies" / "pursuer_000" / "checkpoint.pt"
    assert formal_checkpoint.stat().st_mode & (
        stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    ) == 0

    resumed = VanillaPSROManager.resume(run_dir, manager.config)
    assert resumed.state.current_round == 1
    assert resumed.payoff_matrix.shape == (2, 2)
    np.testing.assert_allclose(resumed.payoff_matrix.values, manager.payoff_matrix.values)
    assert resumed.pursuer_pool.get_strategy_ids() == [
        "pursuer_000",
        "pursuer_001",
    ]
    assert resumed.evader_pool.get_strategy_ids() == [
        "evader_000_apf",
        "evader_001",
    ]

    second_evaluator = FakeEvaluator()
    resumed.evaluator = second_evaluator
    second_oracle = FakeOracle()
    resumed.oracle = second_oracle
    resumed.run_round(1)

    assert resumed.payoff_matrix.shape == (3, 3)
    assert resumed.payoff_matrix.is_complete()
    assert len(second_evaluator.calls) == 5
    assert ("pursuer_000", "evader_000_apf") not in second_evaluator.calls
    assert resumed.state.current_round == 2
    assert resumed.pursuer_pool.get_strategy_ids()[-1] == "pursuer_002"
    assert resumed.evader_pool.get_strategy_ids()[-1] == "evader_002"
    assert [call[0] for call in second_oracle.calls] == ["evader", "pursuer"]
    assert second_oracle.calls[0][1] == ["pursuer_000", "pursuer_001"]
    assert second_oracle.calls[1][1] == [
        "evader_000_apf",
        "evader_001",
        "evader_002",
    ]


def test_amspbh_uses_parent_win_rates_and_previous_generation_pool(tmp_path):
    config = make_config(tmp_path)
    config["opponent_sampling"] = {
        "mode": "amspbh",
        "amspbh": {"gamma_h": 0.7, "eta_h": 2.0},
    }
    manager = VanillaPSROManager(config, tmp_path / "amspbh_run")
    manager.evaluator = FakeEvaluator(success_rate=0.6)
    oracle = FakeOracle()
    manager.oracle = oracle

    manager.initialize()
    manager.run_round(0)

    assert oracle.calls[0][0:2] == ("evader", ["pursuer_000"])
    assert oracle.calls[1][0:2] == ("pursuer", ["evader_000_apf"])
    assert oracle.evader_configs[0]["amspbh_win_rates"] == {
        "pursuer_000": pytest.approx(0.4)
    }
    assert oracle.configs[0]["amspbh_win_rates"] == {
        "evader_000_apf": pytest.approx(0.6)
    }


def test_amsdrl_pursuer_uses_same_round_latest_evader(tmp_path):
    config = make_config(tmp_path)
    config["opponent_sampling"] = {"mode": "amsdrl"}
    manager = VanillaPSROManager(config, tmp_path / "amsdrl_run")
    manager.evaluator = FakeEvaluator()
    oracle = FakeOracle()
    manager.oracle = oracle

    manager.initialize()
    manager.run_round(0)

    assert oracle.calls[0][0:2] == ("evader", ["pursuer_000"])
    assert oracle.calls[1][0:2] == (
        "pursuer",
        ["evader_000_apf", "evader_001"],
    )
    assert "amspbh_win_rates" not in oracle.evader_configs[0]
    assert "amspbh_win_rates" not in oracle.configs[0]


def test_resume_after_evader_registration_trains_only_pursuer_next(tmp_path):
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    manager = VanillaPSROManager(config, run_dir)
    manager.evaluator = FakeEvaluator()
    first_oracle = FakeOracle()
    manager.oracle = first_oracle
    manager.initialize()
    manager.evaluate_missing_payoffs()
    manager.solve_meta_game()
    manager.train_evader_oracle()
    manager.register_new_evader()

    assert manager.state.phase == "evader_registered"
    assert [call[0] for call in first_oracle.calls] == ["evader"]

    resumed = VanillaPSROManager.resume(run_dir, manager.config)
    resumed.evaluator = FakeEvaluator()
    resumed_oracle = FakeOracle()
    resumed.oracle = resumed_oracle
    resumed.run_round(0)

    assert [call[0] for call in resumed_oracle.calls] == ["pursuer"]
    assert resumed_oracle.calls[0][1] == ["evader_000_apf", "evader_001"]
    assert resumed.state.current_round == 1


def test_resume_archives_legacy_pursuer_oracle(tmp_path):
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    manager = VanillaPSROManager(config, run_dir)
    manager.evaluator = FakeEvaluator()
    manager.initialize()
    manager.evaluate_missing_payoffs()
    manager.solve_meta_game()

    old_dir = run_dir / "rounds" / "round_000" / "pursuer_oracle"
    checkpoint = old_dir / "checkpoints" / "best_agent.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"legacy-pursuer")
    pending = manager.state.pending_round
    pending["pursuer_ids"] = pending.pop("pursuer_ids_before_evader")
    pending["evader_ids"] = pending.pop("evader_ids_before_evader")
    pending["sigma_p_snapshot"] = pending.pop("sigma_p_before_evader")
    pending["sigma_e_snapshot"] = pending.pop("sigma_e_before_evader")
    pending["new_pursuer_checkpoint"] = str(checkpoint)
    manager.save_state()

    resumed = VanillaPSROManager.resume(run_dir, manager.config)
    archive = (
        run_dir
        / "rounds"
        / "round_000"
        / "pursuer_oracle_legacy_pre_evader"
    )
    assert archive.is_dir()
    assert not old_dir.exists()
    assert "new_pursuer_checkpoint" not in resumed.state.pending_round
    assert resumed.state.pending_round["sigma_p_before_evader"] == [1.0]
    assert Path(
        resumed.state.pending_round[
            "legacy_pre_evader_pursuer_checkpoint"
        ]
    ).is_file()


def enable_bootstrap(config: dict, min_success_rate: float = 0.8) -> None:
    config["bootstrap_pursuer"] = {
        "enabled": True,
        "num_envs": 2,
        "training_steps": 4,
        "checkpoint_interval": 2,
        "min_success_rate": min_success_rate,
    }
    config["environment"] = {
        "task": "PSRO-Swarm-Interception",
        "payoff_overrides": {"baseline_apf_kinematic_dynamics": False},
    }


def test_bootstrap_adapts_before_registering_p0_and_resumes(tmp_path):
    config = make_config(tmp_path)
    enable_bootstrap(config)
    run_dir = tmp_path / "run"
    manager = VanillaPSROManager(config, run_dir)
    manager.evaluator = FakeEvaluator(success_rate=0.9)
    first_oracle = FakeOracle()
    manager.oracle = first_oracle
    manager.initialize()

    assert manager.state.phase == "bootstrap_pending"
    assert manager.pursuer_pool.get_strategy_ids() == []
    assert (run_dir / "bootstrap" / "seed_checkpoint.pt").is_file()

    manager.train_bootstrap_pursuer()
    assert manager.state.phase == "bootstrap_trained"
    assert [call[0] for call in first_oracle.calls] == ["pursuer"]

    resumed = VanillaPSROManager.resume(run_dir, manager.config)
    resumed.evaluator = FakeEvaluator(success_rate=0.9)
    resumed_oracle = FakeOracle()
    resumed.oracle = resumed_oracle
    resumed.run_round(0)

    assert resumed.pursuer_pool.get_strategy("pursuer_000").extra[
        "physical_apf_adapted"
    ] is True
    assert resumed.state.current_round == 1
    assert [call[0] for call in resumed_oracle.calls] == ["evader", "pursuer"]
    assert (run_dir / "bootstrap" / "source_snapshot").is_dir()


def test_bootstrap_can_reuse_shared_checkpoint_without_retraining(tmp_path):
    config = make_config(tmp_path)
    enable_bootstrap(config)
    shared_checkpoint = tmp_path / "shared_bootstrap.pt"
    shared_checkpoint.write_bytes(b"shared-pursuer")
    shared_config = tmp_path / "shared_agent.yaml"
    shared_config.write_text("agent: shared\n", encoding="utf-8")
    config["bootstrap_pursuer"].update(
        {
            "reuse_checkpoint": str(shared_checkpoint),
            "reuse_config": str(shared_config),
        }
    )
    manager = VanillaPSROManager(config, tmp_path / "reuse_run")
    manager.evaluator = FakeEvaluator(success_rate=0.9)
    oracle = FakeOracle()
    manager.oracle = oracle

    manager.initialize()

    assert manager.state.phase == "bootstrap_trained"
    assert manager.state.pending_round["bootstrap_reused"] is True
    manager.run_round(0)
    assert [call[0] for call in oracle.calls] == ["evader", "pursuer"]
    registered = manager.pursuer_pool.get_strategy("pursuer_000")
    assert Path(registered.checkpoint_path).read_bytes() == b"shared-pursuer"
    assert Path(registered.config_path).read_text(encoding="utf-8") == (
        "agent: shared\n"
    )


def test_bootstrap_quality_gate_stops_before_evader_training(tmp_path):
    config = make_config(tmp_path)
    enable_bootstrap(config, min_success_rate=0.8)
    manager = VanillaPSROManager(config, tmp_path / "run")
    manager.evaluator = FakeEvaluator(success_rate=0.7)
    oracle = FakeOracle()
    manager.oracle = oracle
    manager.initialize()

    with pytest.raises(RuntimeError, match="quality gate"):
        manager.run_round(0)

    assert manager.state.phase == "bootstrap_evaluated"
    assert manager.pursuer_pool.get_strategy_ids() == []
    diagnostics = (
        manager.run_dir / "bootstrap" / "physical_apf_evaluation.json"
    )
    assert diagnostics.is_file()
    assert '"passed": false' in diagnostics.read_text(encoding="utf-8")
    assert [call[0] for call in oracle.calls] == ["pursuer"]
    assert manager.evader_pool.get_strategy_ids() == ["evader_000_apf"]


def test_failed_bootstrap_resume_finishes_remaining_budget(tmp_path):
    config = make_config(tmp_path)
    enable_bootstrap(config, min_success_rate=0.8)
    run_dir = tmp_path / "run"
    manager = VanillaPSROManager(config, run_dir)
    manager.evaluator = FakeEvaluator(success_rate=0.7)
    manager.oracle = FakeOracle()
    manager.initialize()

    with pytest.raises(RuntimeError, match="quality gate"):
        manager.run_round(0)

    adaptation = run_dir / "bootstrap" / "pursuer_adaptation"
    (adaptation / "checkpoints" / "agent_2.pt").write_bytes(b"partial")
    (adaptation / "success_rate_early_stop.json").write_text(
        '{"reached": true, "training_steps": 2}\n', encoding="utf-8"
    )

    resumed = VanillaPSROManager.resume(run_dir, config)

    assert resumed.state.phase == "bootstrap_pending"
    assert resumed.state.pending_round["bootstrap_retry_force_full_budget"] is True
    assert not (run_dir / "bootstrap" / "physical_apf_evaluation.json").exists()
    assert (
        run_dir
        / "bootstrap"
        / "physical_apf_evaluation.rejected_step_2.json"
    ).is_file()
    assert (
        adaptation / "success_rate_early_stop.rejected_step_2.json"
    ).is_file()

    retry_oracle = FakeOracle()
    resumed.oracle = retry_oracle
    resumed.train_bootstrap_pursuer()

    assert retry_oracle.configs[0]["success_rate_early_stop"] == {
        "enabled": False
    }
    assert retry_oracle.configs[0]["prefer_latest_checkpoint"] is True
