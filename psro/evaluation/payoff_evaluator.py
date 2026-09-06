from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..core.config import load_yaml, require
from ..core.policy_registry import StrategyMetadata


EVALUATION_SCHEMA_VERSION = 6


class PayoffEvaluator:
    def __init__(self, config: dict, run_dir: str | Path) -> None:
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.project_root = Path(__file__).resolve().parents[2]

    def _evaluation_seeds(self) -> list[int]:
        seed_file = Path(require(self.config, "payoff.fixed_seed_file"))
        if not seed_file.is_absolute():
            seed_file = Path(self.config["_config_path"]).parent / seed_file
        payload = load_yaml(seed_file)
        seeds = payload.get("evaluation", {}).get("seeds", [])
        if not seeds:
            raise ValueError(f"No evaluation seeds configured in {seed_file}")
        return [int(seed) for seed in seeds]

    def evaluate(
        self,
        pursuer: StrategyMetadata,
        evader: StrategyMetadata,
    ) -> dict[str, Any]:
        seeds = self._evaluation_seeds()
        total_episodes = int(require(self.config, "payoff.episodes_per_pair"))
        episodes_per_seed = int(math.ceil(total_episodes / len(seeds)))
        output_dir = (
            self.run_dir
            / "evaluations"
            / f"{pursuer.strategy_id}_vs_{evader.strategy_id}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[PSRO][Payoff] evaluating {pursuer.strategy_id} vs "
            f"{evader.strategy_id}: episodes={total_episodes}, seeds={seeds}",
            flush=True,
        )
        partials = []
        remaining = total_episodes
        for seed in seeds:
            episodes = min(episodes_per_seed, remaining)
            if episodes <= 0:
                break
            output_path = output_dir / f"seed_{seed}.json"
            python_executable = (
                self.config.get("runtime", {}).get("python_executable")
                or sys.executable
            )
            command = [
                str(python_executable),
                "-u",
                str(
                    self.project_root
                    / "psro"
                    / "evaluation"
                    / "isaac_evaluate_pair.py"
                ),
                "--config",
                str(self.config["_config_path"]),
                "--pursuer-metadata",
                json.dumps(pursuer.to_dict()),
                "--evader-metadata",
                json.dumps(evader.to_dict()),
                "--seed",
                str(seed),
                "--episodes",
                str(episodes),
                "--output",
                str(output_path),
                "--headless",
            ]
            reuse_result = False
            if output_path.exists():
                with output_path.open("r", encoding="utf-8") as file:
                    existing = json.load(file)
                reuse_result = (
                    int(existing.get("evaluation_schema_version", -1))
                    == EVALUATION_SCHEMA_VERSION
                    and int(existing.get("seed", -1)) == seed
                    and int(existing.get("num_episodes", -1)) == episodes
                )
                if not reuse_result:
                    print(
                        f"[PSRO][Payoff] recomputing stale seed result: "
                        f"{output_path}",
                        flush=True,
                    )
            if not reuse_result:
                print(
                    f"[PSRO][Payoff] launching seed={seed}, episodes={episodes}",
                    flush=True,
                )
                started_at = time.monotonic()
                process = subprocess.run(
                    command, cwd=self.project_root, check=False
                )
                elapsed = time.monotonic() - started_at
                if process.returncode != 0:
                    raise RuntimeError(
                        f"Payoff evaluation failed for seed={seed} after "
                        f"{elapsed:.1f}s (exit code {process.returncode})"
                    )
                if not output_path.exists():
                    raise RuntimeError(
                        f"Payoff evaluation for seed={seed} exited successfully "
                        f"after {elapsed:.1f}s but did not create {output_path}"
                    )
                print(
                    f"[PSRO][Payoff] seed={seed} finished in "
                    f"{elapsed:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[PSRO][Payoff] reusing saved seed result: {output_path}",
                    flush=True,
                )
            with output_path.open("r", encoding="utf-8") as file:
                result = json.load(file)
            if (
                int(result.get("evaluation_schema_version", -1))
                != EVALUATION_SCHEMA_VERSION
                or int(result.get("seed", -1)) != seed
                or int(result.get("num_episodes", -1)) != episodes
            ):
                raise ValueError(
                    f"Invalid payoff result at {output_path}"
                )
            partials.append(result)
            remaining -= episodes
        merged = self._merge(partials)
        print(
            f"[PSRO][Payoff] completed {pursuer.strategy_id} vs "
            f"{evader.strategy_id}: payoff={merged['payoff']:.5f}, "
            f"success={merged['success_rate']:.3f}, "
            f"interception={merged['target_interception_rate']:.3f}, "
            f"breach={merged['breach_rate']:.3f}",
            flush=True,
        )
        return merged

    @staticmethod
    def _merge(partials: list[dict[str, Any]]) -> dict[str, Any]:
        if not partials:
            raise RuntimeError("No payoff evaluation results were produced")
        total = sum(int(part["num_episodes"]) for part in partials)
        if total <= 0:
            raise RuntimeError("Payoff evaluation completed zero episodes")
        weighted = {}
        for key in (
            "payoff",
            "success_rate",
            "target_interception_rate",
            "breach_rate",
            "average_interception_time",
            "collision_rate",
        ):
            weighted[key] = sum(
                float(part[key]) * int(part["num_episodes"]) for part in partials
            ) / total
        weighted["num_episodes"] = total
        weighted["seeds"] = [int(part["seed"]) for part in partials]
        weighted["initial_state_sha256"] = [
            str(part.get("initial_state_sha256", "")) for part in partials
        ]
        weighted["evaluation_schema_version"] = EVALUATION_SCHEMA_VERSION
        weighted["termination_rates"] = {}
        termination_names = {
            name
            for part in partials
            for name in part.get("termination_rates", {})
        }
        for name in sorted(termination_names):
            weighted["termination_rates"][name] = sum(
                float(part.get("termination_rates", {}).get(name, 0.0))
                * int(part["num_episodes"])
                for part in partials
            ) / total
        weighted["target_dynamics_failure_rate"] = sum(
            float(part.get("target_dynamics_failure_rate", 0.0))
            * int(part["num_episodes"])
            for part in partials
        ) / total
        weighted["u_evader"] = -weighted["payoff"]
        return weighted
