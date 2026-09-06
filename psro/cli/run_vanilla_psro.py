from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import yaml

from psro.core.config import load_yaml, resolve_path
from psro.core.psro_state import PSROState
from psro.orchestration.psro_manager import VanillaPSROManager


def dated_run_name(name: str, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    return f"{timestamp}_{name}"


def prepare_config(config: dict) -> dict:
    project_root = Path(__file__).resolve().parents[2]
    config_dir = Path(config["_config_path"]).parent
    initial = config["initial_policies"]
    initial["pursuer_checkpoint"] = resolve_path(
        initial["pursuer_checkpoint"], project_root
    )
    initial["pursuer_config"] = resolve_path(
        initial["pursuer_config"], project_root
    )
    bootstrap = config.get("bootstrap_pursuer", {})
    for key in ("reuse_checkpoint", "reuse_config"):
        if bootstrap.get(key):
            bootstrap[key] = resolve_path(bootstrap[key], project_root)
    config["payoff"]["fixed_seed_file"] = resolve_path(
        config["payoff"]["fixed_seed_file"], config_dir
    )
    sampling_evaluation = config.get("opponent_sampling", {}).get(
        "evaluation", {}
    )
    if sampling_evaluation.get("fixed_seed_file"):
        sampling_evaluation["fixed_seed_file"] = resolve_path(
            sampling_evaluation["fixed_seed_file"], config_dir
        )
    return config


RESUME_OVERRIDE_PATHS = (
    (("bootstrap_pursuer", "training_steps"), int),
    (("bootstrap_pursuer", "min_success_rate"), float),
    (("oracle", "pursuer", "training_steps"), int),
    (("oracle", "evader", "training_steps"), int),
)


def apply_resume_budget_overrides(
    saved_config: dict, override_config: dict
) -> tuple[dict, list[tuple[str, int | float, int | float]]]:
    """Apply the small set of settings allowed to change on resume."""
    merged = copy.deepcopy(saved_config)
    changes: list[tuple[str, int | float, int | float]] = []
    for path, caster in RESUME_OVERRIDE_PATHS:
        saved_cursor = merged
        override_cursor = override_config
        for key in path[:-1]:
            if key not in saved_cursor or key not in override_cursor:
                break
            saved_cursor = saved_cursor[key]
            override_cursor = override_cursor[key]
        else:
            leaf = path[-1]
            if leaf not in saved_cursor or leaf not in override_cursor:
                continue
            old_value = caster(saved_cursor[leaf])
            new_value = caster(override_cursor[leaf])
            if path[-1] == "training_steps" and new_value <= 0:
                raise ValueError(f"{'.'.join(path)} must be positive")
            if path[-1] == "min_success_rate" and not 0.0 <= new_value <= 1.0:
                raise ValueError(f"{'.'.join(path)} must be in [0, 1]")
            saved_cursor[leaf] = new_value
            if old_value != new_value:
                changes.append((".".join(path), old_value, new_value))
    return merged, changes


def save_resume_config(config: dict, run_dir: Path) -> Path:
    output_path = run_dir / "resume_effective_config.yaml"
    payload = {
        key: value for key, value in config.items() if not key.startswith("_")
    }
    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, sort_keys=False, allow_unicode=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vanilla PSRO.")
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Config for a new run. With --resume, explicitly adopts updated "
            "training-step budgets and bootstrap quality gate, then persists "
            "them in the run directory."
        ),
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--run_root", default="psro/runs")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    if args.resume:
        run_dir = Path(args.resume).expanduser().resolve()
        print(f"[PSRO][CLI] resuming run from {run_dir}", flush=True)
        state = PSROState.load(run_dir / "state.json")
        config = prepare_config(load_yaml(state.config_path))
        resume_config_path = None
        if args.config:
            override_config = prepare_config(load_yaml(args.config))
            config, changes = apply_resume_budget_overrides(
                config, override_config
            )
            resume_config_path = save_resume_config(config, run_dir)
            config["_config_path"] = str(resume_config_path)
            if changes:
                for key, old_value, new_value in changes:
                    print(
                        f"[PSRO][CLI] resume override: {key} "
                        f"{old_value} -> {new_value}",
                        flush=True,
                    )
            else:
                print(
                    "[PSRO][CLI] resume config supplied; supported resume "
                    "settings are unchanged",
                    flush=True,
                )
        manager = VanillaPSROManager.resume(run_dir, config)
        if resume_config_path is not None:
            manager.state.config_path = str(resume_config_path)
            manager.save_state()
    else:
        if not args.run_name:
            parser.error("--run_name is required for a new run")
        config_path = args.config or "psro/configs/vanilla_psro.yaml"
        config = prepare_config(load_yaml(config_path))
        effective_run_name = dated_run_name(args.run_name)
        run_dir = (
            Path(args.run_root).expanduser().resolve() / effective_run_name
        )
        print(
            f"[PSRO][CLI] creating run {effective_run_name} at {run_dir}",
            flush=True,
        )
        manager = VanillaPSROManager(config, run_dir)
        manager.initialize()

    num_rounds = int(config["psro"]["num_rounds"])
    print(
        f"[PSRO][CLI] state: round={manager.state.current_round}/{num_rounds}, "
        f"phase={manager.state.phase}",
        flush=True,
    )
    for round_idx in range(manager.state.current_round, num_rounds):
        manager.run_round(round_idx)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "completed_rounds": manager.state.current_round,
                "pursuer_pool_size": len(manager.pursuer_pool),
                "evader_pool_size": len(manager.evader_pool),
                "game_value": manager.state.game_value,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
