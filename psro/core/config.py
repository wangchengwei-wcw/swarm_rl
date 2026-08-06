from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    payload["_config_path"] = str(path)
    return payload


def resolve_path(value: str | None, base: str | Path) -> str | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(base) / path
    return str(path.resolve())


def require(config: dict, dotted_key: str):
    current: Any = config
    for key in dotted_key.split("."):
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing required config key: {dotted_key}")
        current = current[key]
    return current


def validate_vanilla_psro_config(config: dict) -> None:
    if require(config, "psro.meta_solver") != "nash_lp":
        raise ValueError("Vanilla PSRO requires psro.meta_solver: nash_lp")
    if not bool(require(config, "psro.zero_sum")):
        raise ValueError("Vanilla PSRO requires psro.zero_sum: true")
    payoff_definition = require(config, "payoff.definition")
    if payoff_definition not in {
        "breach_override_capture_fraction",
        # Compatibility alias used by existing run snapshots. Runtime payoff
        # semantics are defined by the current environment implementation.
        "captured_minus_breached",
    }:
        raise ValueError(
            "payoff.definition must be breach_override_capture_fraction"
        )
    if int(require(config, "payoff.episodes_per_pair")) <= 0:
        raise ValueError("payoff.episodes_per_pair must be positive")
    if int(require(config, "psro.num_rounds")) < 0:
        raise ValueError("psro.num_rounds must be non-negative")
    if int(config.get("oracle", {}).get("evader", {}).get("num_evaders", 1)) <= 0:
        raise ValueError("oracle.evader.num_evaders must be positive")
    bootstrap = config.get("bootstrap_pursuer", {})
    if bool(bootstrap.get("enabled", False)):
        for key in ("num_envs", "training_steps", "checkpoint_interval"):
            if int(require(config, f"bootstrap_pursuer.{key}")) <= 0:
                raise ValueError(f"bootstrap_pursuer.{key} must be positive")
        threshold = float(require(config, "bootstrap_pursuer.min_success_rate"))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "bootstrap_pursuer.min_success_rate must be in [0, 1]"
            )
        early_stop = bootstrap.get("success_rate_early_stop", {})
        if bool(early_stop.get("enabled", False)):
            success_threshold = float(
                require(
                    config,
                    "bootstrap_pursuer.success_rate_early_stop.threshold",
                )
            )
            if not 0.0 <= success_threshold <= 1.0:
                raise ValueError(
                    "bootstrap success-rate threshold must be in [0, 1]"
                )
            if int(early_stop.get("min_training_steps", 0)) < 0:
                raise ValueError(
                    "bootstrap success-rate min_training_steps must be "
                    "non-negative"
                )
        overrides = require(config, "environment.payoff_overrides")
        if bool(overrides.get("baseline_apf_kinematic_dynamics", True)):
            raise ValueError(
                "Physical pursuer bootstrap requires "
                "environment.payoff_overrides."
                "baseline_apf_kinematic_dynamics: false"
            )
