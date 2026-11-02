from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


def load_environment_defaults() -> dict[str, Any]:
    """Read literal defaults without importing the Isaac-dependent module.

    Policy routing and training role are owned by each process entry point,
    not by the common train/evaluation overrides.
    """
    source = Path(__file__).resolve().parents[1] / "envs" / "psro_swarm_interception.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    result = {"task": "PSRO-Swarm-Interception"}
    cfg = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "PSROSwarmInterceptionCfg")
    runtime_fields = {
        "psro_training_role", "enemy_policy_mode", "enemy_policy_pool_path",
        "enemy_policy_strategy_ids", "enemy_policy_probabilities", "enemy_policy_seed",
        "enemy_policy_deterministic",  # playback CLI may explicitly request stochastic actions
    }
    result["payoff_overrides"] = {
        node.target.id: ast.literal_eval(node.value)
        for node in cfg.body if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name) and node.target.id not in runtime_fields
    }
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    # Legacy/saved configurations keep their explicit environment unchanged.
    # Seed-list YAMLs and other non-PSRO files must not gain environment fields.
    if "psro" in payload and "environment" not in payload:
        payload["environment"] = load_environment_defaults()
    if "psro" in payload:
        # Adapt user-facing phase settings to the internal environment mapping.
        # Explicit new keys win; old snapshots retain their saved values.
        environment = payload["environment"]
        for section, key, legacy_key in (
            ("payoff", "num_envs", "num_envs_eval"),
            ("payoff", "disable_aeg", "disable_aeg_during_payoff_eval"),
            ("oracle", "enable_aeg", "enable_aeg_during_oracle_training"),
        ):
            if key in payload.get(section, {}):
                environment[legacy_key] = payload[section][key]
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


def opponent_evaluation_interval(sampling: Mapping) -> int | None:
    """A null interval freezes the distribution from the initial evaluation."""
    evaluation = sampling.get("evaluation", {})
    interval = evaluation.get("interval_steps", 20000)
    if interval is not None and (type(interval) is not int or interval <= 0):
        raise ValueError(
            "opponent_sampling.evaluation.interval_steps must be a positive integer or null"
        )
    if interval is None and str(sampling.get("mode", "nash")).lower() == "pfsp":
        raise ValueError("PFSP requires a positive interval_steps for periodic win-rate evaluation")
    if (interval is None and str(sampling.get("mode", "nash")).lower()
            in {"competence", "hybrid"} and not evaluation.get("evaluate_at_start", False)):
        raise ValueError(
            "interval_steps: null requires opponent_sampling.evaluation.evaluate_at_start: true"
        )
    return interval


def pursuer_training_steps(config: dict, opponent_count: int) -> int:
    """Resolve a pursuer budget from the full evader pool, before mode filtering."""
    budget = config.get("training_budget", {})
    if not budget.get("enabled", False):
        return int(config["training_steps"])
    values = {}
    for key in (
        "base_training_steps", "base_opponent_count",
        "steps_per_added_opponent", "max_training_steps",
    ):
        value = budget.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"oracle.pursuer.training_budget.{key} must be an integer")
        minimum = 0 if key == "steps_per_added_opponent" else 1
        if value < minimum:
            raise ValueError(f"oracle.pursuer.training_budget.{key} must be >= {minimum}")
        values[key] = value
    if values["max_training_steps"] < values["base_training_steps"]:
        raise ValueError("max_training_steps must be >= base_training_steps")
    if opponent_count < 1:
        raise ValueError("opponent_count must be positive")
    return min(
        values["max_training_steps"],
        values["base_training_steps"] + values["steps_per_added_opponent"]
        * max(0, opponent_count - values["base_opponent_count"]),
    )


def validate_vanilla_psro_config(config: dict) -> None:
    pursuer = config.get("oracle", {}).get("pursuer", {})
    if pursuer.get("training_budget", {}).get("enabled", False):
        pursuer_training_steps(pursuer, 1)
    if config["psro"].get("meta_solver", "nash_lp") != "nash_lp":
        raise ValueError("Vanilla PSRO requires psro.meta_solver: nash_lp")
    if not bool(config["psro"].get("zero_sum", True)):
        raise ValueError("Vanilla PSRO requires psro.zero_sum: true")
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
        "pfsp",
        "amspbh",
        "amsdrl",
    }:
        raise ValueError(
            "opponent_sampling.mode must be latest, uniform, nash, "
            "competence, hybrid, pfsp, amspbh or amsdrl"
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
    trend_window = competence.get(
        "trend_window", competence.get("forgetting_window", 3)
    )
    if int(trend_window) <= 0:
        raise ValueError(
            "opponent_sampling.competence.trend_window must be positive"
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
    if mode == "pfsp":
        pfsp = sampling.get("pfsp", {})
        if str(pfsp.get("variant", "hard")).lower() not in {"hard", "var"}:
            raise ValueError("opponent_sampling.pfsp.variant must be hard or var")
        power = float(pfsp.get("hard_power", 2.0))
        if not math.isfinite(power) or power <= 0.0:
            raise ValueError("opponent_sampling.pfsp.hard_power must be finite and positive")
        epsilon = float(pfsp.get("uniform_epsilon", 0.0))
        if not math.isfinite(epsilon) or not 0.0 <= epsilon <= 1.0:
            raise ValueError("opponent_sampling.pfsp.uniform_epsilon must be in [0, 1]")
        limit = pfsp.get("max_distribution_kl")
        if limit is not None and (not math.isfinite(float(limit)) or float(limit) <= 0.0):
            raise ValueError("opponent_sampling.pfsp.max_distribution_kl must be positive or null")
    retention = sampling.get("apf_retention", {})
    if not 0.0 <= float(retention.get("min_probability", 0.1)) <= 1.0:
        raise ValueError(
            "opponent_sampling.apf_retention.min_probability must be in [0, 1]"
        )
    evaluation = sampling.get("evaluation", {})
    if mode in {"competence", "hybrid", "pfsp"}:
        opponent_evaluation_interval(sampling)
        if int(evaluation.get("episodes_per_opponent", 0)) <= 0:
            raise ValueError(
                "opponent_sampling.evaluation.episodes_per_opponent must be positive"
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
