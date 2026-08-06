from __future__ import annotations

import json
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import torch

from ..core.policy_pool import PolicyPool
from ..core.policy_registry import StrategyMetadata


def _make_read_only(path: Path) -> None:
    path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _find_best_checkpoint(output_dir: Path) -> Path:
    preferred = output_dir / "checkpoints" / "best_agent.pt"
    if preferred.exists():
        return preferred
    candidates = sorted(
        (output_dir / "checkpoints").glob("agent_*.pt"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise RuntimeError(f"Oracle produced no checkpoint in {output_dir}")
    return candidates[-1]


def _find_latest_numbered_checkpoint(
    output_dir: Path,
) -> tuple[Path | None, int]:
    candidates: list[tuple[int, Path]] = []
    for path in (output_dir / "checkpoints").glob("agent_*.pt"):
        try:
            step = int(path.stem.removeprefix("agent_"))
        except ValueError:
            continue
        candidates.append((step, path))
    step, path = max(candidates, default=(0, None), key=lambda item: item[0])
    return path, step


def _find_latest_resume_checkpoint(output_dir: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for path in (output_dir / "checkpoints").glob("agent_*.pt"):
        try:
            step = int(path.stem.removeprefix("agent_"))
        except ValueError:
            continue
        candidates.append((step, path))
    best_path = output_dir / "checkpoints" / "best_agent.pt"
    if best_path.is_file():
        try:
            checkpoint = torch.load(
                best_path, map_location="cpu", weights_only=False
            )
            best_step = int(
                checkpoint.get("extra", {}).get("training_steps", 0)
            )
            candidates.append((best_step, best_path))
        except (OSError, RuntimeError, TypeError, ValueError):
            pass
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


class OracleTrainer:
    def __init__(self, config: dict, run_dir: str | Path) -> None:
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.project_root = Path(__file__).resolve().parents[2]
        self.python = str(
            config.get("runtime", {}).get("python_executable") or sys.executable
        )

    @staticmethod
    def _snapshot_pool(pool: PolicyPool, output_path: Path) -> None:
        if output_path.exists():
            return
        pool.save(output_path)
        _make_read_only(output_path)

    def train_pursuer_best_response(
        self,
        opponent_pool: PolicyPool,
        opponent_meta_strategy: Sequence[float],
        parent_checkpoint: str,
        output_dir: str | Path,
        config: dict,
    ) -> str:
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        pool_path = output_dir / "frozen_evader_pool.json"
        self._snapshot_pool(opponent_pool, pool_path)
        parent_copy = output_dir / "parent_checkpoint.pt"
        if not parent_copy.exists():
            shutil.copy2(parent_checkpoint, parent_copy)
            _make_read_only(parent_copy)

        command = [
            self.python,
            "-u",
            str(self.project_root / "reinforcement_learning" / "skrl" / "train.py"),
            "--task",
            str(self.config["environment"]["task"]),
            "--algorithm",
            "IPPO",
            "--num_envs",
            str(config["num_envs"]),
            "--seed",
            str(config["seed"]),
            "--checkpoint",
            str(parent_copy),
            "--timesteps",
            str(config["training_steps"]),
            "--save_interval",
            str(
                int(
                    config.get(
                        "checkpoint_interval",
                        min(10000, int(config["training_steps"])),
                    )
                )
            ),
            "--experiment_dir",
            str(output_dir.parent),
            "--experiment_name",
            output_dir.name,
            "--psro_evader_pool",
            str(pool_path),
            "--psro_evader_ids",
            json.dumps(opponent_pool.get_strategy_ids()),
            "--psro_evader_probs",
            json.dumps(list(opponent_meta_strategy)),
            "--psro_env_overrides",
            json.dumps(
                self.config["environment"].get(
                    "oracle_overrides",
                    self.config["environment"].get("payoff_overrides", {}),
                )
            ),
            "--psro_target_aeg_enable",
            str(
                int(
                    bool(
                        self.config["environment"].get(
                            "enable_aeg_during_oracle_training", False
                        )
                    )
                )
            ),
            "--headless",
        ]
        parent_config = config.get("parent_config")
        if parent_config:
            command[command.index("--headless"):command.index("--headless")] = [
                "--agent_config",
                str(parent_config),
            ]
        early_stop_cfg = dict(config.get("success_rate_early_stop", {}))
        early_stop_status = output_dir / "success_rate_early_stop.json"
        if bool(early_stop_cfg.get("enabled", False)):
            command[command.index("--headless"):command.index("--headless")] = [
                "--early_stop_success_rate",
                str(early_stop_cfg["threshold"]),
                "--early_stop_min_timesteps",
                str(early_stop_cfg.get("min_training_steps", 0)),
                "--early_stop_status_file",
                str(early_stop_status),
            ]
        resume_checkpoint, resume_step = _find_latest_numbered_checkpoint(
            output_dir
        )
        if parent_config and resume_checkpoint is None:
            # Runner construction can fail before the first checkpoint while
            # leaving a read-only snapshot made from an incompatible default
            # config. Let train.py recreate it from the actual parent config.
            stale_snapshot = output_dir / "params" / "agent.yaml"
            if stale_snapshot.is_file():
                stale_snapshot.chmod(
                    stale_snapshot.stat().st_mode | stat.S_IWUSR
                )
                stale_snapshot.unlink()
        total_steps = int(config["training_steps"])
        if early_stop_status.is_file():
            with early_stop_status.open("r", encoding="utf-8") as file:
                saved_early_stop = json.load(file)
            if bool(saved_early_stop.get("reached", False)):
                if resume_checkpoint is None:
                    raise RuntimeError(
                        "Saved success-rate stop has no numbered checkpoint"
                    )
                print(
                    f"[PSRO][Pursuer Oracle] reusing success-rate checkpoint "
                    f"agent_{resume_step}.pt",
                    flush=True,
                )
                return str(resume_checkpoint)
        if resume_checkpoint is not None and resume_step >= total_steps:
            print(
                f"[PSRO][Pursuer Oracle] adaptation already reached "
                f"{resume_step}/{total_steps} steps; reusing {resume_checkpoint}",
                flush=True,
            )
            return str(_find_best_checkpoint(output_dir))
        if resume_checkpoint is not None:
            checkpoint_index = command.index("--checkpoint") + 1
            command[checkpoint_index] = str(resume_checkpoint)
            command[command.index("--timesteps"):command.index("--timesteps")] = [
                "--initial_timestep",
                str(resume_step),
            ]
        print(
            f"[PSRO][Pursuer Oracle] launching IPPO: envs={config['num_envs']}, "
            f"steps={resume_step}->{config['training_steps']}, "
            f"seed={config['seed']}, "
            f"output={output_dir}",
            flush=True,
        )
        if resume_checkpoint is not None:
            print(
                f"[PSRO][Pursuer Oracle] resuming model and optimizer from "
                f"{resume_checkpoint}",
                flush=True,
            )
        started_at = time.monotonic()
        subprocess.run(command, cwd=self.project_root, check=True)
        if early_stop_status.is_file():
            with early_stop_status.open("r", encoding="utf-8") as file:
                early_stop_result = json.load(file)
            if bool(early_stop_result.get("reached", False)):
                checkpoint, checkpoint_step = _find_latest_numbered_checkpoint(
                    output_dir
                )
                if checkpoint is None:
                    raise RuntimeError(
                        "Success-rate early stopping produced no checkpoint"
                    )
                print(
                    f"[PSRO][Pursuer Oracle] success-rate stop selected "
                    f"agent_{checkpoint_step}.pt",
                    flush=True,
                )
                return str(checkpoint)
        if bool(config.get("prefer_latest_checkpoint", False)):
            checkpoint, _ = _find_latest_numbered_checkpoint(output_dir)
            if checkpoint is None:
                raise RuntimeError(
                    f"Oracle produced no numbered checkpoint in {output_dir}"
                )
        else:
            checkpoint = _find_best_checkpoint(output_dir)
        print(
            f"[PSRO][Pursuer Oracle] finished in "
            f"{time.monotonic() - started_at:.1f}s: {checkpoint}",
            flush=True,
        )
        return str(checkpoint)

    def train_evader_best_response(
        self,
        opponent_pool: PolicyPool,
        opponent_meta_strategy: Sequence[float],
        parent_checkpoint: str | None,
        output_dir: str | Path,
        config: dict,
    ) -> str:
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        num_evaders = int(
            config.get(
                "num_evaders",
                self.config["environment"]
                .get("oracle_overrides", {})
                .get(
                    "enemy_size",
                    self.config["environment"]
                    .get("payoff_overrides", {})
                    .get("enemy_size", 1),
                ),
            )
        )
        pool_path = output_dir / "frozen_pursuer_pool.json"
        self._snapshot_pool(opponent_pool, pool_path)
        command = [
            self.python,
            "-u",
            str(
                self.project_root
                / "psro"
                / "training"
                / "train_evader_oracle.py"
            ),
            "--config",
            str(self.config["_config_path"]),
            "--opponent-pool",
            str(pool_path),
            "--opponent-ids",
            json.dumps(opponent_pool.get_strategy_ids()),
            "--opponent-probs",
            json.dumps(list(opponent_meta_strategy)),
            "--output-dir",
            str(output_dir),
            "--seed",
            str(config["seed"]),
            "--num-evaders",
            str(num_evaders),
        ]
        if parent_checkpoint:
            parent_copy = output_dir / "parent_checkpoint.pt"
            if not parent_copy.exists():
                shutil.copy2(parent_checkpoint, parent_copy)
                _make_read_only(parent_copy)
            command.extend(["--parent-checkpoint", str(parent_copy)])
        resume_checkpoint = _find_latest_resume_checkpoint(output_dir)
        if resume_checkpoint is not None:
            command.extend(["--resume-checkpoint", str(resume_checkpoint)])
        command.append("--headless")
        print(
            f"[PSRO][Evader Oracle] launching parameter-sharing PPO: "
            f"envs={config['num_envs']}, evaders={num_evaders}, "
            f"steps={config['training_steps']}, "
            f"seed={config['seed']}, output={output_dir}",
            flush=True,
        )
        if resume_checkpoint is not None:
            print(
                f"[PSRO][Evader Oracle] resuming optimizer state from "
                f"{resume_checkpoint}",
                flush=True,
            )
        started_at = time.monotonic()
        subprocess.run(command, cwd=self.project_root, check=True)
        checkpoint = _find_best_checkpoint(output_dir)
        print(
            f"[PSRO][Evader Oracle] finished in "
            f"{time.monotonic() - started_at:.1f}s: {checkpoint}",
            flush=True,
        )
        return str(checkpoint)
