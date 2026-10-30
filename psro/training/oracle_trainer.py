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
from ..evaluation.competence_evaluator import CompetenceEvaluator
from ..sampling import OpponentSamplingManager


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


def _checkpoint_training_step(path: Path | None) -> int:
    if path is None:
        return 0
    try:
        return int(path.stem.removeprefix("agent_"))
    except ValueError:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return int(checkpoint.get("extra", {}).get("training_steps", 0))


def _load_empirical_frequencies(output_dir: Path) -> dict[str, float]:
    for filename in ("psro_sampling_segment.json", "psro_sampling.json"):
        path = output_dir / filename
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        observed = payload.get("observed", payload.get("sampling_observed", {}))
        if isinstance(observed, dict):
            return {str(key): float(value) for key, value in observed.items()}
    return {}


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
            existing = PolicyPool.load(output_path)
            if existing.get_strategy_ids() == pool.get_strategy_ids():
                return
            output_path.chmod(output_path.stat().st_mode | stat.S_IWUSR)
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
        parent_config = config.get("parent_config")
        early_stop_cfg = dict(config.get("success_rate_early_stop", {}))
        early_stop_status = output_dir / "success_rate_early_stop.json"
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
        sampling_config = (
            self.config.get("opponent_sampling", {"mode": "nash"})
            if bool(config.get("opponent_sampling_enabled", True))
            else {"mode": "nash"}
        )
        sampling = OpponentSamplingManager(
            sampling_config,
            player="pursuer",
            opponent_ids=opponent_pool.get_strategy_ids(),
            nash_probabilities=opponent_meta_strategy,
            total_steps=total_steps,
            output_dir=output_dir,
            seed=int(config["seed"]),
            initial_win_rates=config.get("amspbh_win_rates"),
        )
        evaluator = CompetenceEvaluator(self.config, output_dir)

        def evaluate_sampling_checkpoint(checkpoint: Path, step: int) -> None:
            config_path = output_dir / "params" / "agent.yaml"
            if not config_path.is_file():
                if not parent_config:
                    raise FileNotFoundError(
                        "Pursuer competence evaluation requires agent.yaml"
                    )
                config_path = Path(parent_config)
            candidate = StrategyMetadata(
                strategy_id=f"pursuer_oracle_step_{step}",
                player="pursuer",
                strategy_type="checkpoint",
                checkpoint_path=str(checkpoint),
                config_path=str(config_path),
                round=0,
                algorithm="ADTD-IPPO",
            )
            stats = evaluator.evaluate_pursuer(
                candidate, opponent_pool.list_strategies(), step
            )
            record = sampling.record_evaluation(
                step,
                stats,
                empirical_frequencies=_load_empirical_frequencies(output_dir),
            )
            print(
                f"[PSRO][Pursuer Oracle] competence update: "
                f"{json.dumps(record, ensure_ascii=False)}",
                flush=True,
            )

        if sampling.needs_evaluation(resume_step):
            evaluation_checkpoint = resume_checkpoint or parent_copy
            evaluate_sampling_checkpoint(evaluation_checkpoint, resume_step)
        else:
            sampling.record_current_distribution(resume_step)
        if resume_checkpoint is not None and resume_step >= total_steps:
            print(
                f"[PSRO][Pursuer Oracle] adaptation already reached "
                f"{resume_step}/{total_steps} steps; reusing {resume_checkpoint}",
                flush=True,
            )
            return str(resume_checkpoint if config.get("prefer_latest_checkpoint", False)
                       else _find_best_checkpoint(output_dir))
        started_at = time.monotonic()
        while resume_step < total_steps:
            sampling.update_distribution(resume_step)
            sampling.save()
            segment_end = sampling.next_boundary(resume_step)
            probabilities = sampling.current_probabilities()
            checkpoint_source = resume_checkpoint or parent_copy
            command = [
                self.python,
                "-u",
                str(
                    self.project_root
                    / "reinforcement_learning"
                    / "skrl"
                    / "train.py"
                ),
                "--task",
                str(self.config["environment"]["task"]),
                "--algorithm",
                "IPPO",
                "--num_envs",
                str(config["num_envs"]),
                "--seed",
                str(config["seed"]),
                "--checkpoint",
                str(checkpoint_source),
                "--timesteps",
                str(total_steps),
                "--stop_timestep",
                str(segment_end),
                "--save_interval",
                str(
                    int(
                        config.get(
                            "checkpoint_interval", min(10000, total_steps)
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
                json.dumps(probabilities),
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
                "--psro_sampling_state",
                str(sampling.state_path),
                "--opponent_sampling_seed",
                str(int(config["seed"]) + resume_step),
                "--headless",
            ]
            if parent_config:
                command[command.index("--headless"):command.index("--headless")] = [
                    "--agent_config",
                    str(parent_config),
                ]
            if resume_step:
                command[command.index("--headless"):command.index("--headless")] = [
                    "--initial_timestep",
                    str(resume_step),
                ]
            if bool(early_stop_cfg.get("enabled", False)):
                command[command.index("--headless"):command.index("--headless")] = [
                    "--early_stop_success_rate",
                    str(early_stop_cfg["threshold"]),
                    "--early_stop_min_timesteps",
                    str(early_stop_cfg.get("min_training_steps", 0)),
                    "--early_stop_status_file",
                    str(early_stop_status),
                ]
            print(
                f"[PSRO][Pursuer Oracle] segment={resume_step}->{segment_end}/"
                f"{total_steps} mode={sampling.mode} rho={sampling.sampler.rho:.3f} "
                f"probabilities={dict(zip(sampling.opponent_ids, probabilities))}",
                flush=True,
            )
            subprocess.run(command, cwd=self.project_root, check=True)
            resume_checkpoint, reached_step = _find_latest_numbered_checkpoint(
                output_dir
            )
            if resume_checkpoint is None or reached_step < segment_end:
                raise RuntimeError(
                    f"Pursuer Oracle segment ended without checkpoint at {segment_end}"
                )
            resume_step = reached_step
            if early_stop_status.is_file():
                with early_stop_status.open("r", encoding="utf-8") as file:
                    early_stop_result = json.load(file)
                if bool(early_stop_result.get("reached", False)):
                    return str(resume_checkpoint)
            if sampling.needs_evaluation(resume_step):
                evaluate_sampling_checkpoint(resume_checkpoint, resume_step)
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
        parent_copy = None
        if parent_checkpoint:
            parent_copy = output_dir / "parent_checkpoint.pt"
            if not parent_copy.exists():
                shutil.copy2(parent_checkpoint, parent_copy)
                _make_read_only(parent_copy)
        resume_checkpoint = _find_latest_resume_checkpoint(output_dir)
        completed_steps = _checkpoint_training_step(resume_checkpoint)
        total_steps = int(config["training_steps"])
        sampling = OpponentSamplingManager(
            self.config.get("opponent_sampling", {"mode": "nash"}),
            player="evader",
            opponent_ids=opponent_pool.get_strategy_ids(),
            nash_probabilities=opponent_meta_strategy,
            total_steps=total_steps,
            output_dir=output_dir,
            seed=int(config["seed"]),
            initial_win_rates=config.get("amspbh_win_rates"),
        )
        evaluator = CompetenceEvaluator(self.config, output_dir)

        def evaluate_sampling_checkpoint(checkpoint: Path, step: int) -> None:
            candidate = StrategyMetadata(
                strategy_id=f"evader_oracle_step_{step}",
                player="evader",
                strategy_type="checkpoint",
                checkpoint_path=str(checkpoint),
                round=0,
                algorithm="parameter_sharing_ppo",
            )
            stats = evaluator.evaluate_evader(
                candidate, opponent_pool.list_strategies(), step
            )
            record = sampling.record_evaluation(
                step,
                stats,
                empirical_frequencies=_load_empirical_frequencies(output_dir),
            )
            print(
                f"[PSRO][Evader Oracle] competence update: "
                f"{json.dumps(record, ensure_ascii=False)}",
                flush=True,
            )

        if sampling.needs_evaluation(completed_steps):
            evaluation_checkpoint = resume_checkpoint or parent_copy
            if evaluation_checkpoint is None:
                if sampling.initial_evaluation_only:
                    raise ValueError(
                        "interval_steps: null requires a parent evader checkpoint "
                        "for the initial evaluation; a cold-start evader needs "
                        "a positive evaluation interval"
                    )
                print(
                    "[PSRO][Evader Oracle] no parent checkpoint; skipping "
                    "step 0 competence evaluation for the first learned evader. "
                    "Evaluation will begin after the first training segment.",
                    flush=True,
                )
                sampling.record_current_distribution(completed_steps)
            else:
                evaluate_sampling_checkpoint(evaluation_checkpoint, completed_steps)
        else:
            sampling.record_current_distribution(completed_steps)
        if completed_steps >= total_steps:
            return str(_find_best_checkpoint(output_dir))
        started_at = time.monotonic()
        while completed_steps < total_steps:
            sampling.update_distribution(completed_steps)
            sampling.save()
            segment_end = sampling.next_boundary(completed_steps)
            probabilities = sampling.current_probabilities()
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
                json.dumps(probabilities),
                "--output-dir",
                str(output_dir),
                "--seed",
                str(config["seed"]),
                "--num-evaders",
                str(num_evaders),
                "--stop-step",
                str(segment_end),
                "--opponent-sampling-state",
                str(sampling.state_path),
                "--opponent-sampling-seed",
                str(int(config["seed"]) + completed_steps),
            ]
            if parent_copy is not None:
                command.extend(["--parent-checkpoint", str(parent_copy)])
            if resume_checkpoint is not None:
                command.extend(["--resume-checkpoint", str(resume_checkpoint)])
            command.append("--headless")
            print(
                f"[PSRO][Evader Oracle] segment={completed_steps}->{segment_end}/"
                f"{total_steps} mode={sampling.mode} rho={sampling.sampler.rho:.3f} "
                f"probabilities={dict(zip(sampling.opponent_ids, probabilities))}",
                flush=True,
            )
            subprocess.run(command, cwd=self.project_root, check=True)
            resume_checkpoint = _find_latest_resume_checkpoint(output_dir)
            reached_step = _checkpoint_training_step(resume_checkpoint)
            if resume_checkpoint is None or reached_step < segment_end:
                raise RuntimeError(
                    f"Evader Oracle segment ended without checkpoint at {segment_end}"
                )
            completed_steps = reached_step
            if sampling.needs_evaluation(completed_steps):
                evaluate_sampling_checkpoint(resume_checkpoint, completed_steps)
        checkpoint = _find_best_checkpoint(output_dir)
        print(
            f"[PSRO][Evader Oracle] finished in "
            f"{time.monotonic() - started_at:.1f}s: {checkpoint}",
            flush=True,
        )
        return str(checkpoint)
