from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
import random
import sys
import time
import traceback

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate one PSRO policy pair.")
parser.add_argument("--config", required=True)
parser.add_argument("--pursuer-metadata", required=True)
parser.add_argument("--evader-metadata", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--episodes", type=int, required=True)
parser.add_argument("--output", required=True)
parser.add_argument(
    "--progress-interval-seconds",
    type=float,
    default=10.0,
    help="Maximum wall-clock interval between evaluation progress messages.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import gymnasium as gym
import numpy as np
import torch
import yaml

from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg

from psro.envs import psro_swarm_interception  # noqa: F401
from psro.core.config import load_yaml
from psro.core.policy_registry import StrategyMetadata
from psro.policies.frozen_pursuer import FrozenPursuerPopulation


EVALUATION_SCHEMA_VERSION = 6
TERMINATION_NAMES = (
    "timeout",
    "nan_or_inf",
    "out_of_bounds_xy",
    "out_of_bounds_z",
    "attitude_bad",
    "friend_too_close",
    "enemy_too_close",
    "enemy_goal",
    "success_all_enemies",
    "other",
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def initial_state_fingerprint(target_env) -> str:
    origins = target_env.terrain.env_origins
    friend_local = target_env.fr_pos - origins[:, None, :]
    enemy_local = target_env.enemy_pos - origins[:, None, :]
    payload = torch.cat(
        (
            friend_local.reshape(target_env.num_envs, -1),
            enemy_local.reshape(target_env.num_envs, -1),
            target_env.friend_enabled.to(friend_local.dtype),
            target_env._enemy_exists_mask.to(friend_local.dtype),
        ),
        dim=1,
    )
    values = payload.detach().to(device="cpu", dtype=torch.float32).numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def set_nested_attr(obj, dotted_key: str, value) -> None:
    parts = dotted_key.split(".")
    current = obj
    for part in parts[:-1]:
        current = getattr(current, part)
    setattr(current, parts[-1], value)


def main() -> None:
    faulthandler.enable()
    faulthandler.dump_traceback_later(30.0, repeat=True)
    config = load_yaml(args.config)
    pursuer = StrategyMetadata.from_dict(json.loads(args.pursuer_metadata))
    evader = StrategyMetadata.from_dict(json.loads(args.evader_metadata))
    environment_cfg = config["environment"]
    num_envs = int(environment_cfg.get("num_envs_eval", 256))
    set_global_seed(args.seed)
    env_cfg = parse_env_cfg(
        environment_cfg["task"],
        device=args.device,
        num_envs=num_envs,
        use_fabric=not getattr(args, "disable_fabric", False),
    )
    env_cfg.seed = args.seed
    env_cfg.target_aeg_enable = not bool(
        environment_cfg.get("disable_aeg_during_payoff_eval", True)
    )
    env_cfg.enemy_policy_mode = "apf"
    for key, value in environment_cfg.get("payoff_overrides", {}).items():
        set_nested_attr(env_cfg, key, value)
    env_cfg.psro_training_role = "evaluation"
    print(
        f"[PSRO][Eval config] pursuer={pursuer.strategy_id} "
        f"checkpoint={pursuer.checkpoint_path} agent_config={pursuer.config_path}\n"
        f"[PSRO][Eval config] evader={evader.strategy_id} "
        f"checkpoint={evader.checkpoint_path} controller={evader.controller}\n"
        f"[PSRO][Eval config] AEG={env_cfg.target_aeg_enable} "
        f"friendly_model={env_cfg.friendly_model} "
        f"enemy_speed={env_cfg.enemy_speed} "
        f"repulsion_weight={env_cfg.enemy_pursuer_repulsion_weight} "
        f"repulsion_max={env_cfg.enemy_pursuer_repulsion_max} "
        f"hit_radius={env_cfg.hit_radius}",
        flush=True,
    )
    for key in (
        "debug_vis",
        "debug_vis_enemy",
        "gimbal_vis_enable",
        "gimbal_axis_vis_enable",
        "bearing_vis_enable",
        "traj_vis_enable",
    ):
        if hasattr(env_cfg, key):
            setattr(env_cfg, key, False)

    print(
        f"[PSRO][Eval setup] creating environment: task={environment_cfg['task']}, "
        f"envs={num_envs}, device={args.device}",
        flush=True,
    )
    raw_env = gym.make(environment_cfg["task"], cfg=env_cfg)
    print("[PSRO][Eval setup] environment created", flush=True)
    target_env = raw_env.unwrapped
    target_env._evader_policy_router.configure([evader], [1.0])
    target_env.cfg.enemy_policy_mode = (
        "apf" if evader.strategy_type == "rule_based" else "pool"
    )
    print(
        f"[PSRO][Eval setup] configured evader={evader.strategy_id}",
        flush=True,
    )
    env = SkrlVecEnvWrapper(raw_env, ml_framework="torch")
    print("[PSRO][Eval setup] SKRL environment wrapper ready", flush=True)
    print(
        f"[PSRO][Eval setup] loading pursuer={pursuer.strategy_id} "
        f"from {pursuer.checkpoint_path}",
        flush=True,
    )
    pursuers = FrozenPursuerPopulation(
        env,
        target_env,
        [pursuer],
        [1.0],
        seed=args.seed,
        deterministic=bool(config["payoff"].get("deterministic", True)),
    )
    print("[PSRO][Eval setup] pursuer checkpoint loaded", flush=True)

    # SKRL Runner initializes itself from agent.yaml and resets the process-wide
    # RNG (the archived pursuer currently uses seed=42). Restore the evaluation
    # seed after Runner construction so environment reset/randomization really
    # uses the requested payoff seed.
    set_global_seed(args.seed)
    if hasattr(target_env, "seed"):
        target_env.seed(args.seed)
    print("[PSRO][Eval setup] resetting vector environment", flush=True)
    observations, _ = env.reset()
    print("[PSRO][Eval setup] vector environment reset complete", flush=True)
    state_fingerprint = initial_state_fingerprint(target_env)
    print(
        f"[PSRO][Eval setup] seed={args.seed} "
        f"initial_state_sha256={state_fingerprint[:16]}",
        flush=True,
    )
    pursuers.reset_assignments()
    faulthandler.cancel_dump_traceback_later()
    print(
        f"[PSRO][Eval] started pair={pursuer.strategy_id}_vs_{evader.strategy_id} "
        f"seed={args.seed} episodes={args.episodes} envs={num_envs}",
        flush=True,
    )

    totals = {
        "payoff": 0.0,
        "success": 0.0,
        "captured": 0.0,
        "breached": 0.0,
        "targets": 0.0,
        "success_time": 0.0,
        "success_time_count": 0,
        "collision": 0.0,
        "dynamics_failure": 0.0,
    }
    termination_counts = {name: 0.0 for name in TERMINATION_NAMES}
    dynamics_sums = {
        "speed": 0.0,
        "height": 0.0,
        "tilt_deg": 0.0,
        "tracking_error": 0.0,
    }
    dynamics_max = {name: float("-inf") for name in dynamics_sums}
    dynamics_samples = 0
    oob_z_height_sum = {"friend_min_height": 0.0, "friend_max_height": 0.0}
    oob_z_episodes = 0
    completed = 0
    simulation_steps = 0
    started_at = time.monotonic()
    last_progress_at = started_at
    last_reported_completed = 0
    while simulation_app.is_running() and completed < args.episodes:
        actions = pursuers.act(observations)
        observations, _, _, _, _ = env.step(actions)
        simulation_steps += 1
        dynamics = target_env.get_evader_dynamics_metrics()
        for name in dynamics_sums:
            value = float(dynamics[name].item())
            dynamics_sums[name] += value
            dynamics_max[name] = max(dynamics_max[name], value)
        dynamics_samples += 1
        outcome = target_env.get_psro_last_outcomes()
        ended_ids = torch.nonzero(
            outcome["ended_mask"], as_tuple=False
        ).squeeze(-1)
        if ended_ids.numel() > 0:
            take = ended_ids[: args.episodes - completed]
            totals["payoff"] += float(outcome["payoff"][take].sum().item())
            totals["success"] += float(outcome["success"][take].sum().item())
            totals["captured"] += float(outcome["captured_count"][take].sum().item())
            totals["breached"] += float(outcome["breached_count"][take].sum().item())
            totals["targets"] += float(outcome["target_count"][take].sum().item())
            totals["collision"] += float(outcome["collision"][take].sum().item())
            totals["dynamics_failure"] += float(
                outcome["dynamics_failure_count"][take].sum().item()
            )
            for name in TERMINATION_NAMES:
                key = f"termination_{name}"
                if key in outcome:
                    termination_counts[name] += float(
                        outcome[key][take].sum().item()
                    )
            oob_z_take = take[outcome["termination_out_of_bounds_z"][take]]
            if oob_z_take.numel():
                for name in oob_z_height_sum:
                    oob_z_height_sum[name] += float(
                        outcome[name][oob_z_take].sum().item()
                    )
                oob_z_episodes += int(oob_z_take.numel())
            success_take = take[outcome["success"][take]]
            if success_take.numel():
                totals["success_time"] += float(
                    outcome["episode_time"][success_take].sum().item()
                )
                totals["success_time_count"] += int(success_take.numel())
            completed += int(take.numel())
            pursuers.reset_assignments(ended_ids)

        now = time.monotonic()
        episode_progress = completed > last_reported_completed
        heartbeat_due = (
            now - last_progress_at
            >= max(float(args.progress_interval_seconds), 1.0)
        )
        if episode_progress or heartbeat_due or completed == args.episodes:
            elapsed = max(now - started_at, 1e-9)
            rate = completed / elapsed
            remaining = args.episodes - completed
            eta = remaining / rate if rate > 0 else float("inf")
            eta_text = f"{eta:.1f}s" if np.isfinite(eta) else "pending"
            payoff_mean = totals["payoff"] / completed if completed else 0.0
            print(
                f"[PSRO][Eval] pair={pursuer.strategy_id}_vs_{evader.strategy_id} "
                f"seed={args.seed} episodes={completed}/{args.episodes} "
                f"sim_steps={simulation_steps} elapsed={elapsed:.1f}s "
                f"rate={rate:.2f} ep/s eta={eta_text} "
                f"payoff_mean={payoff_mean:.4f}",
                flush=True,
            )
            last_progress_at = now
            last_reported_completed = completed

    env.close()
    if completed != args.episodes:
        raise RuntimeError(
            f"Evaluation stopped after {completed}/{args.episodes} episodes"
        )
    result = {
        "payoff": totals["payoff"] / completed,
        "u_evader": -totals["payoff"] / completed,
        "success_rate": totals["success"] / completed,
        "target_interception_rate": totals["captured"] / max(totals["targets"], 1.0),
        "breach_rate": totals["breached"] / max(totals["targets"], 1.0),
        "average_interception_time": totals["success_time"]
        / max(totals["success_time_count"], 1),
        "collision_rate": totals["collision"] / completed,
        "target_dynamics_failure_rate": totals["dynamics_failure"]
        / max(totals["targets"], 1.0),
        "termination_rates": {
            name: count / completed
            for name, count in termination_counts.items()
        },
        "evader_dynamics_mean": {
            name: value / max(dynamics_samples, 1)
            for name, value in dynamics_sums.items()
        },
        "evader_dynamics_max": dynamics_max,
        "out_of_bounds_z_heights": {
            name: value / max(oob_z_episodes, 1)
            for name, value in oob_z_height_sum.items()
        },
        "num_episodes": completed,
        "seed": args.seed,
        "initial_state_sha256": state_fingerprint,
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
    }
    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    raise SystemExit(exit_code)
