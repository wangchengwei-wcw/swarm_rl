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
    sampling = config.get("opponent_sampling", {"mode": "nash"})
    mode = str(sampling.get("mode", "nash")).lower()
    if mode not in {
        "latest",
        "uniform",
        "nash",
        "competence",
        "hybrid",
        "amspbh",
        "amsdrl",
    }:
        raise ValueError(
            "opponent_sampling.mode must be latest, uniform, nash, "
            "competence, hybrid, amspbh or amsdrl"
        )
    competence = sampling.get("competence", {})
    for key in ("sr_weight", "evader_goal_weight", "target_competence", "ema_beta", "uniform_epsilon"):
        if key in competence and not 0.0 <= float(competence[key]) <= 1.0:
            raise ValueError(f"opponent_sampling.competence.{key} must be in [0, 1]")
    if float(competence.get("temperature", 0.3)) <= 0.0:
        raise ValueError("opponent_sampling.competence.temperature must be positive")
    max_distribution_kl = competence.get("max_distribution_kl", 0.05)
    if (
        mode in {"competence", "hybrid"}
        and max_distribution_kl is not None
        and float(max_distribution_kl) <= 0.0
    ):
        raise ValueError(
            "opponent_sampling.competence.max_distribution_kl must be "
            "positive or null"
        )
    if int(competence.get("forgetting_window", 3)) <= 0:
        raise ValueError(
            "opponent_sampling.competence.forgetting_window must be positive"
        )
    if float(competence.get("forgetting_weight", 0.5)) < 0.0:
        raise ValueError(
            "opponent_sampling.competence.forgetting_weight must be non-negative"
        )
    hybrid = sampling.get("hybrid", {})
    if str(hybrid.get("rho_schedule", "linear")).lower() not in {
        "constant", "linear", "cosine"
    }:
        raise ValueError(
            "opponent_sampling.hybrid.rho_schedule must be constant, linear or cosine"
        )
    for key in ("rho_initial", "rho_final"):
        if not 0.0 <= float(hybrid.get(key, 0.0)) <= 1.0:
            raise ValueError(f"opponent_sampling.hybrid.{key} must be in [0, 1]")
    if mode == "amspbh":
        amspbh = sampling.get("amspbh", {})
        if not 0.0 <= float(amspbh.get("gamma_h", 0.7)) <= 1.0:
            raise ValueError("opponent_sampling.amspbh.gamma_h must be in [0, 1]")
        if float(amspbh.get("eta_h", 2.0)) < 0.0:
            raise ValueError("opponent_sampling.amspbh.eta_h must be non-negative")
    retention = sampling.get("apf_retention", {})
    if not 0.0 <= float(retention.get("min_probability", 0.1)) <= 1.0:
        raise ValueError(
            "opponent_sampling.apf_retention.min_probability must be in [0, 1]"
        )
    evaluation = sampling.get("evaluation", {})
    if mode in {"competence", "hybrid"}:
        for key in ("interval_steps", "episodes_per_opponent"):
            if int(evaluation.get(key, 0)) <= 0:
                raise ValueError(
                    f"opponent_sampling.evaluation.{key} must be positive"
                )
        if not evaluation.get("fixed_seed_file"):
            raise ValueError(
                "opponent_sampling.evaluation.fixed_seed_file is required"
            )
    bootstrap = config.get("bootstrap_pursuer", {})
    if bool(bootstrap.get("enabled", False)):
        reuse_checkpoint = bootstrap.get("reuse_checkpoint")
        reuse_config = bootstrap.get("reuse_config")
        if bool(reuse_checkpoint) != bool(reuse_config):
            raise ValueError(
                "bootstrap_pursuer.reuse_checkpoint and reuse_config must "
                "be set together"
            )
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
