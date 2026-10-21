from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import yaml

from psro.core.config import load_yaml, resolve_path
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


def save_resume_config(config: dict, run_dir: Path) -> Path:
    output_path = run_dir / "vanilla_psro.yaml"
    if output_path.exists():
        backup = run_dir / f"vanilla_psro.before_resume_{datetime.now():%Y%m%d_%H%M%S_%f}.yaml"
        shutil.copy2(output_path, backup)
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
            "Config for a new run. With --resume, replaces the entire saved "
            "config and persists it in the run directory. Defaults to the current "
            "psro/configs/vanilla_psro.yaml, including on resume."
        ),
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--run_root", default="psro/runs")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    if args.resume:
        run_dir = Path(args.resume).expanduser().resolve()
        print(f"[PSRO][CLI] resuming run from {run_dir}", flush=True)
        config_source = args.config or "psro/configs/vanilla_psro.yaml"
        config = prepare_config(load_yaml(config_source))
        resume_config_path = save_resume_config(config, run_dir)
        config["_config_path"] = str(resume_config_path)
        print(
            f"[PSRO][CLI] replacing full resume config from {config_source}; "
            f"saved to {resume_config_path}; "
            f"training_steps="
            f"{ {p: config.get('oracle', {}).get(p, {}).get('training_steps') for p in ('pursuer', 'evader')} }",
            flush=True,
        )
        manager = VanillaPSROManager.resume(run_dir, config)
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
