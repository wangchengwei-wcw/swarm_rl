from pathlib import Path
import json

import torch

from psro.core.policy_pool import PolicyPool
from psro.core.policy_registry import StrategyMetadata
from psro.training.oracle_trainer import (
    OracleTrainer,
    _find_latest_numbered_checkpoint,
    _find_latest_resume_checkpoint,
)


def test_latest_resume_checkpoint_uses_checkpoint_training_step(tmp_path: Path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for name in ("agent_9000.pt", "agent_10000.pt", "agent_invalid.pt"):
        (checkpoint_dir / name).write_bytes(b"checkpoint")
    best = checkpoint_dir / "best_agent.pt"
    torch.save({"extra": {"training_steps": 10250}}, best)

    assert _find_latest_resume_checkpoint(tmp_path) == best


def test_latest_numbered_checkpoint_returns_global_step(tmp_path: Path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for name in ("agent_9000.pt", "agent_10000.pt", "agent_invalid.pt"):
        (checkpoint_dir / name).write_bytes(b"checkpoint")
    (checkpoint_dir / "best_agent.pt").write_bytes(b"best")

    checkpoint, step = _find_latest_numbered_checkpoint(tmp_path)

    assert checkpoint == checkpoint_dir / "agent_10000.pt"
    assert step == 10000


def test_hybrid_pursuer_oracle_trains_in_global_budget_segments(
    tmp_path: Path, monkeypatch
):
    config_path = tmp_path / "vanilla_psro.yaml"
    config_path.write_text("test: true\n")
    config = {
        "_config_path": str(config_path),
        "environment": {
            "task": "PSRO-Swarm-Interception",
            "payoff_overrides": {},
            "enable_aeg_during_oracle_training": False,
        },
        "payoff": {
            "episodes_per_pair": 10,
            "fixed_seed_file": str(tmp_path / "seeds.yaml"),
        },
        "opponent_sampling": {
            "mode": "hybrid",
            "competence": {
                "sr_weight": 0.7,
                "target_competence": 0.8,
                "ema_beta": 0.85,
                "forgetting_window": 3,
                "forgetting_weight": 0.5,
                "temperature": 0.3,
                "uniform_epsilon": 0.1,
            },
            "hybrid": {
                "rho_schedule": "constant",
                "rho_initial": 1.0,
                "rho_final": 1.0,
            },
            "apf_retention": {"enabled": False},
            "evaluation": {
                "interval_steps": 20,
                "episodes_per_opponent": 10,
                "fixed_seed_file": str(tmp_path / "seeds.yaml"),
            },
        },
        "runtime": {"python_executable": "python3"},
    }
    pool = PolicyPool("evader")
    for strategy_id in ("e0", "e1"):
        pool.add_strategy(
            StrategyMetadata(
                strategy_id=strategy_id,
                player="evader",
                strategy_type="rule_based",
                controller="apf",
                round=0,
            )
        )
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    parent_config = tmp_path / "agent.yaml"
    parent_config.write_text("seed: 1\n")
    output_dir = tmp_path / "oracle"
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        stop = int(command[command.index("--stop_timestep") + 1])
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / f"agent_{stop}.pt").write_bytes(b"checkpoint")
        params = output_dir / "params"
        params.mkdir(exist_ok=True)
        (params / "agent.yaml").write_text("seed: 1\n")
        probabilities = json.loads(
            command[command.index("--psro_evader_probs") + 1]
        )
        (output_dir / "psro_sampling.json").write_text(
            json.dumps({"observed": dict(zip(["e0", "e1"], probabilities))})
        )

    def fake_evaluate(_self, _candidate, _opponents, _step):
        return {
            "e0": {"success_rate": 1.0, "target_interception_rate": 1.0},
            "e1": {"success_rate": 0.0, "target_interception_rate": 0.0},
        }

    monkeypatch.setattr("psro.training.oracle_trainer.subprocess.run", fake_run)
    monkeypatch.setattr(
        "psro.training.oracle_trainer.CompetenceEvaluator.evaluate_pursuer",
        fake_evaluate,
    )
    trainer = OracleTrainer(config, tmp_path)
    result = trainer.train_pursuer_best_response(
        opponent_pool=pool,
        opponent_meta_strategy=[0.5, 0.5],
        parent_checkpoint=str(parent),
        output_dir=output_dir,
        config={
            "num_envs": 8,
            "seed": 725,
            "training_steps": 40,
            "checkpoint_interval": 10,
            "parent_config": str(parent_config),
            "prefer_latest_checkpoint": True,
        },
    )

    assert Path(result).name == "agent_40.pt"
    assert len(commands) == 2
    assert commands[0][commands[0].index("--timesteps") + 1] == "40"
    assert commands[0][commands[0].index("--stop_timestep") + 1] == "20"
    assert commands[1][commands[1].index("--stop_timestep") + 1] == "40"
    second_probs = json.loads(
        commands[1][commands[1].index("--psro_evader_probs") + 1]
    )
    assert second_probs[1] > second_probs[0]
