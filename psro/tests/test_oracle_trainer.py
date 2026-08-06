from pathlib import Path

import torch

from psro.training.oracle_trainer import (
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
