from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from collections import deque

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Train a parameter-sharing evader PPO oracle.")
parser.add_argument("--config", required=True)
parser.add_argument("--opponent-pool", required=True)
parser.add_argument("--opponent-ids", required=True)
parser.add_argument("--opponent-probs", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--parent-checkpoint", default=None)
parser.add_argument("--resume-checkpoint", default=None)
parser.add_argument(
    "--stop-step",
    type=int,
    default=None,
    help="Optional segment boundary while preserving the configured global budget.",
)
parser.add_argument("--opponent-sampling-state", default=None)
parser.add_argument("--opponent-sampling-seed", type=int, default=None)
parser.add_argument(
    "--num-evaders",
    type=int,
    default=None,
    help="Override the number of evaders used by this learned-evader Oracle.",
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
from torch.utils.tensorboard import SummaryWriter

from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg

from psro.envs import psro_swarm_interception  # noqa: F401
from psro.core.config import load_yaml
from psro.core.policy_pool import PolicyPool
from psro.policies.frozen_pursuer import FrozenPursuerPopulation
from psro.training.evader_ppo import (
    PPOConfig,
    ParameterSharingEvaderPPO,
    blend_apf_and_policy_actions,
    curriculum_network_fraction,
    episode_breakthrough_mask,
    restore_best_mean_episode_return,
    resumed_curriculum_network_fraction,
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    config = load_yaml(args.config)
    oracle_cfg = config["oracle"]["evader"]
    environment_cfg = config["environment"]
    opponent_ids = list(json.loads(args.opponent_ids))
    opponent_probs = [float(value) for value in json.loads(args.opponent_probs)]

    set_global_seed(args.seed)

    env_cfg = parse_env_cfg(
        environment_cfg["task"],
        device=args.device,
        num_envs=int(oracle_cfg["num_envs"]),
        use_fabric=not getattr(args, "disable_fabric", False),
    )
    env_cfg.seed = args.seed
    env_cfg.enemy_policy_mode = "external"
    env_cfg.target_aeg_enable = bool(
        environment_cfg.get("enable_aeg_during_oracle_training", False)
    )
    env_overrides = environment_cfg.get(
        "oracle_overrides", environment_cfg.get("payoff_overrides", {})
    )
    for key, value in env_overrides.items():
        if "." in key:
            raise ValueError(f"Nested environment override is not supported: {key}")
        if not hasattr(env_cfg, key):
            raise AttributeError(f"Unknown environment override: {key}")
        setattr(env_cfg, key, value)
    # This process optimizes the evader against frozen pursuer policies.
    env_cfg.psro_training_role = "evader"
    num_evaders = int(
        args.num_evaders
        if args.num_evaders is not None
        else oracle_cfg.get("num_evaders", env_cfg.enemy_size)
    )
    if num_evaders <= 0:
        raise ValueError("Learned-evader Oracle requires --num-evaders > 0")
    env_cfg.enemy_size = num_evaders
    env_cfg.enemy_min_num = num_evaders
    env_cfg.enemy_max_num = num_evaders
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

    raw_env = gym.make(environment_cfg["task"], cfg=env_cfg)
    target_env = raw_env.unwrapped
    env = SkrlVecEnvWrapper(raw_env, ml_framework="torch")
    pool = PolicyPool.load(args.opponent_pool)
    strategies = [pool.get_strategy(strategy_id) for strategy_id in opponent_ids]
    pursuers = FrozenPursuerPopulation(
        env,
        target_env,
        strategies,
        opponent_probs,
        seed=(
            args.opponent_sampling_seed
            if args.opponent_sampling_seed is not None
            else args.seed
        ),
        deterministic=bool(oracle_cfg.get("deterministic_opponents", False)),
    )
    # Frozen SKRL runners load the archived pursuer seed. Restore the Oracle
    # seed before initializing the evader network and resetting the environment.
    set_global_seed(args.seed)
    if hasattr(target_env, "seed"):
        target_env.seed(args.seed)

    first_learned_policy = args.parent_checkpoint is None
    curriculum_cfg = dict(oracle_cfg.get("apf_residual_curriculum", {}))
    curriculum_enabled = first_learned_policy and bool(
        curriculum_cfg.get("enabled_for_first_learned_policy", False)
    )
    initial_network_fraction = float(
        curriculum_cfg.get("initial_network_fraction", 0.1)
    )
    anneal_fraction = float(curriculum_cfg.get("anneal_fraction", 0.5))
    ppo_cfg = PPOConfig.from_mapping(oracle_cfg["ppo"])
    learner = ParameterSharingEvaderPPO(
        observation_dim=target_env.get_evader_observation_dim(),
        device=target_env.device,
        cfg=ppo_cfg,
        parent_checkpoint=(
            None if args.resume_checkpoint else args.parent_checkpoint
        ),
        initialize_first_policy=(
            first_learned_policy and args.resume_checkpoint is None
        ),
        initial_log_std=float(oracle_cfg.get("initial_log_std", 0.0)),
    )
    observations_p, _ = env.reset()
    pursuers.reset_assignments()
    total_steps = int(oracle_cfg["training_steps"])
    stop_step = total_steps if args.stop_step is None else int(args.stop_step)
    if not 0 < stop_step <= total_steps:
        raise ValueError(
            f"--stop-step must be in (0, {total_steps}], got {stop_step}"
        )
    completed_steps = 0
    best_checkpoint_path = os.path.join(
        os.path.abspath(args.output_dir), "checkpoints", "best_agent.pt"
    )
    best_return = restore_best_mean_episode_return({}, best_checkpoint_path)
    evader_breakthrough_rate = 0.0
    curriculum_anchor_step = 0
    curriculum_anchor_fraction = None
    if args.resume_checkpoint:
        checkpoint = learner.load(
            args.resume_checkpoint, load_optimizer=True
        )
        extra = checkpoint.get("extra", {})
        if "curriculum_enabled" not in extra:
            raise ValueError(
                "The evader resume checkpoint predates the APF residual "
                "curriculum metadata. Start a new PSRO run."
            )
        if bool(extra["curriculum_enabled"]) != curriculum_enabled:
            raise ValueError(
                "Evader curriculum mode does not match the resume checkpoint"
            )
        completed_steps = int(extra.get("training_steps", 0))
        best_return = restore_best_mean_episode_return(
            extra, best_checkpoint_path
        )
        evader_breakthrough_rate = float(
            extra.get("evader_breakthrough_rate", 0.0)
        )
        if curriculum_enabled:
            curriculum_anchor_step = completed_steps
            curriculum_anchor_fraction = float(
                extra.get(
                    "network_fraction",
                    curriculum_network_fraction(
                        completed_steps,
                        total_steps,
                        initial_network_fraction,
                        anneal_fraction,
                    ),
                )
            )
        if completed_steps < 0 or completed_steps > total_steps:
            raise ValueError(
                f"Invalid resumed training_steps={completed_steps}; "
                f"configured total is {total_steps}"
            )
        if completed_steps >= stop_step:
            raise ValueError(
                f"Resume checkpoint step {completed_steps} already reached "
                f"requested stop step {stop_step}"
            )
        print(
            f"[PSRO][Evader PPO] resumed from {args.resume_checkpoint}: "
            f"step={completed_steps}, update={learner.update_count}",
            flush=True,
        )
    episode_returns = torch.zeros(
        target_env.num_envs, device=target_env.device
    )
    recent_returns: deque[float] = deque(maxlen=2000)
    reward_component_names = tuple(
        target_env.get_evader_reward_components().keys()
    )
    episode_component_returns = {
        name: torch.zeros(target_env.num_envs, device=target_env.device)
        for name in reward_component_names
    }
    recent_component_returns = {
        name: deque(maxlen=2000) for name in reward_component_names
    }
    output_dir = os.path.abspath(args.output_dir)
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    tensorboard_dir = os.path.join(output_dir, "tensorboard")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_interval = max(
        int(oracle_cfg.get("checkpoint_interval_updates", 10)), 1
    )
    writer = SummaryWriter(
        log_dir=tensorboard_dir,
        purge_step=completed_steps if completed_steps > 0 else None,
        flush_secs=30,
    )
    training_started_at = time.monotonic()
    print(
        f"[PSRO][Evader PPO] initialized: envs={target_env.num_envs}, "
        f"targets={target_env.E}, configured_evaders={num_evaders}, "
        f"total_steps={total_steps}, "
        f"rollout_steps={ppo_cfg.rollout_steps}, device={target_env.device}, "
        f"checkpoint_every={checkpoint_interval} updates "
        f"(about {checkpoint_interval * ppo_cfg.rollout_steps} steps)",
        flush=True,
    )
    print(
        f"[PSRO][Evader PPO] APF residual curriculum: "
        f"enabled={curriculum_enabled}, first_learned={first_learned_policy}, "
        f"initial_network_fraction={initial_network_fraction:.3f}, "
        f"anneal_fraction={anneal_fraction:.3f}",
        flush=True,
    )
    print(
        f"[PSRO][Evader PPO] TensorBoard logs: {tensorboard_dir}",
        flush=True,
    )

    while simulation_app.is_running() and completed_steps < stop_step:
        update_started_at = time.monotonic()
        update_start_step = completed_steps
        network_fraction = (
            resumed_curriculum_network_fraction(
                completed_steps,
                total_steps,
                initial_network_fraction,
                anneal_fraction,
                curriculum_anchor_step,
                curriculum_anchor_fraction,
            )
            if curriculum_enabled
            else 1.0
        )
        update_active_targets = torch.zeros(
            (), device=target_env.device, dtype=torch.float32
        )
        update_component_sums = {
            name: torch.zeros(
                (), device=target_env.device, dtype=torch.float32
            )
            for name in reward_component_names
        }
        policy_action_sum = torch.zeros(3, device=target_env.device)
        executed_action_sum = torch.zeros(3, device=target_env.device)
        termination_names = (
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
        termination_counts = {
            name: torch.zeros((), device=target_env.device)
            for name in termination_names
        }
        ended_episode_count = torch.zeros((), device=target_env.device)
        breached_episode_count = torch.zeros((), device=target_env.device)
        pursuer_height_hover_episode_count = torch.zeros(
            (), device=target_env.device
        )
        ended_target_count = torch.zeros((), device=target_env.device)
        breached_target_count = torch.zeros((), device=target_env.device)
        rollout = {
            key: []
            for key in (
                "observations",
                "actions",
                "log_probs",
                "values",
                "rewards",
                "dones",
                "active",
            )
        }
        rollout_length = min(ppo_cfg.rollout_steps, stop_step - completed_steps)
        for _ in range(rollout_length):
            observations_e = target_env.get_evader_observations().clone()
            active = target_env.get_evader_active_mask().clone()
            with torch.no_grad():
                policy_actions, log_probs, values = learner.sample_action(
                    observations_e
                )
                if curriculum_enabled:
                    apf_actions = target_env.get_apf_normalized_evader_actions(
                        sync_state=False
                    )
                    executed_actions = blend_apf_and_policy_actions(
                        apf_actions,
                        policy_actions,
                        network_fraction,
                        active,
                    )
                else:
                    executed_actions = policy_actions * active.unsqueeze(-1)
            target_env.set_external_evader_actions(executed_actions)
            actions_p = pursuers.act(observations_p)
            observations_p, _, _, _, _ = env.step(actions_p)
            rewards = target_env.get_evader_rewards().clone()
            reward_components = target_env.get_evader_reward_components()
            outcome = target_env.get_psro_last_outcomes()
            done_env = outcome["ended_mask"].clone()
            dones = done_env.unsqueeze(-1).expand_as(rewards)

            rollout["observations"].append(observations_e)
            # PPO likelihoods correspond to the latent policy action. The
            # environment receives the deterministic curriculum transform.
            rollout["actions"].append(policy_actions)
            rollout["log_probs"].append(log_probs)
            rollout["values"].append(values)
            rollout["rewards"].append(rewards)
            rollout["dones"].append(dones)
            rollout["active"].append(active)

            episode_returns += rewards.sum(dim=1)
            update_active_targets += active.sum()
            active_float = active.unsqueeze(-1).to(policy_actions.dtype)
            policy_action_sum += (policy_actions * active_float).sum(dim=(0, 1))
            executed_action_sum += (
                executed_actions * active_float
            ).sum(dim=(0, 1))
            for name in reward_component_names:
                component = reward_components[name]
                update_component_sums[name] += component.sum()
                episode_component_returns[name] += component.sum(dim=1)
            ended_ids = torch.nonzero(done_env, as_tuple=False).squeeze(-1)
            if ended_ids.numel():
                ended_episode_count += ended_ids.numel()
                ended_target_count += outcome["target_count"][ended_ids].sum()
                breached_target_count += outcome["breached_count"][
                    ended_ids
                ].sum()
                episode_breakthrough = episode_breakthrough_mask(
                    outcome["breached_count"][ended_ids]
                )
                breached_episode_count += episode_breakthrough.sum()
                height_hover = outcome.get("pursuer_height_hover")
                if height_hover is not None:
                    pursuer_height_hover_episode_count += height_hover[
                        ended_ids
                    ].any(dim=1).sum()
                for name in termination_names:
                    key = f"termination_{name}"
                    if key in outcome:
                        termination_counts[name] += outcome[key][ended_ids].sum()
                recent_returns.extend(
                    episode_returns[ended_ids].detach().cpu().tolist()
                )
                episode_returns[ended_ids] = 0.0
                for name in reward_component_names:
                    recent_component_returns[name].extend(
                        episode_component_returns[name][ended_ids]
                        .detach()
                        .cpu()
                        .tolist()
                    )
                    episode_component_returns[name][ended_ids] = 0.0
                pursuers.reset_assignments(ended_ids)
            completed_steps += 1

        stacked = {
            key: torch.stack(value, dim=0) for key, value in rollout.items()
        }
        with torch.no_grad():
            stacked["last_value"] = learner.value(
                target_env.get_evader_observations()
            )
        metrics = learner.update(stacked)
        dynamics_metrics = target_env.get_evader_dynamics_metrics()
        update_elapsed = max(time.monotonic() - update_started_at, 1e-9)
        update_steps = completed_steps - update_start_step
        elapsed = max(time.monotonic() - training_started_at, 1e-9)
        vector_step_rate = completed_steps / elapsed
        transition_rate = (
            update_steps * target_env.num_envs * target_env.E / update_elapsed
        )
        remaining_steps = total_steps - completed_steps
        eta = remaining_steps / vector_step_rate if vector_step_rate > 0 else float("inf")
        mean_return = (
            float(np.mean(recent_returns)) if recent_returns else float("-inf")
        )
        active_denominator = update_active_targets.clamp_min(1.0)
        step_reward_components = {
            name: float((value / active_denominator).detach())
            for name, value in update_component_sums.items()
        }
        episode_reward_components = {
            name: float(np.mean(values))
            for name, values in recent_component_returns.items()
            if values
        }
        action_denominator = active_denominator
        policy_action_means = policy_action_sum / action_denominator
        executed_action_means = executed_action_sum / action_denominator
        termination_rates = {
            name: float((count / ended_episode_count.clamp_min(1.0)).detach())
            for name, count in termination_counts.items()
        }
        evader_breakthrough_rate = float(
            (
                breached_episode_count
                / ended_episode_count.clamp_min(1.0)
            ).detach()
        )
        evader_target_breach_rate = float(
            (
                breached_target_count
                / ended_target_count.clamp_min(1.0)
            ).detach()
        )
        pursuer_height_hover_rate = float(
            (
                pursuer_height_hover_episode_count
                / ended_episode_count.clamp_min(1.0)
            ).detach()
        )
        extra = {
            "training_steps": completed_steps,
            "mean_episode_return": mean_return,
            "opponent_ids": opponent_ids,
            "opponent_probabilities": opponent_probs,
            "sampling_observed": pursuers.observed_probabilities().tolist(),
            "metrics": metrics,
            "step_reward_components": step_reward_components,
            "episode_reward_components": episode_reward_components,
            "curriculum_enabled": curriculum_enabled,
            "network_fraction": network_fraction,
            "apf_fraction": 1.0 - network_fraction,
            "parent_type": (
                "rule_based_apf" if first_learned_policy else "learned_checkpoint"
            ),
            "curriculum_config": curriculum_cfg,
            "policy_action_mean": policy_action_means.detach().cpu().tolist(),
            "executed_action_mean": executed_action_means.detach().cpu().tolist(),
            "opponent_termination_rates": termination_rates,
            "evader_breakthrough_rate": evader_breakthrough_rate,
            "evader_target_breach_rate": evader_target_breach_rate,
            "pursuer_height_hover_rate": pursuer_height_hover_rate,
        }
        if args.opponent_sampling_state and os.path.isfile(
            args.opponent_sampling_state
        ):
            with open(
                args.opponent_sampling_state, "r", encoding="utf-8"
            ) as file:
                extra["opponent_sampling_state"] = json.load(file)
        if np.isfinite(mean_return):
            writer.add_scalar(
                "Train/MeanEpisodeReturn", mean_return, completed_steps
            )
            writer.add_scalar(
                "Train/BestMeanEpisodeReturn",
                max(best_return, mean_return),
                completed_steps,
            )
        writer.add_scalar(
            "Loss/Policy", metrics["policy_loss"], completed_steps
        )
        writer.add_scalar(
            "Loss/Value", metrics["value_loss"], completed_steps
        )
        writer.add_scalar(
            "Policy/Entropy", metrics["entropy"], completed_steps
        )
        writer.add_scalar(
            "Learning / Standard deviation",
            float(learner.actor.effective_log_std().exp().mean().detach()),
            completed_steps,
        )
        writer.add_scalar(
            "Curriculum/NetworkFraction", network_fraction, completed_steps
        )
        writer.add_scalar(
            "Curriculum/APFFraction", 1.0 - network_fraction, completed_steps
        )
        for axis, policy_value, executed_value in zip(
            ("vx", "vy", "vz"),
            policy_action_means,
            executed_action_means,
        ):
            writer.add_scalar(
                f"Actions/Policy/{axis}", float(policy_value), completed_steps
            )
            writer.add_scalar(
                f"Actions/Executed/{axis}",
                float(executed_value),
                completed_steps,
            )
        for name, value in termination_rates.items():
            writer.add_scalar(
                f"OpponentTermination/{name}", value, completed_steps
            )
        writer.add_scalar(
            "Opponent/PursuerSuccessRate",
            termination_rates["success_all_enemies"],
            completed_steps,
        )
        writer.add_scalar(
            "Opponent/OutOfBoundsRate",
            termination_rates["out_of_bounds_xy"]
            + termination_rates["out_of_bounds_z"],
            completed_steps,
        )
        writer.add_scalar(
            "Opponent/PursuerHeightHoverRate",
            pursuer_height_hover_rate,
            completed_steps,
        )
        writer.add_scalar(
            "Opponent/FriendTooCloseRate",
            termination_rates["friend_too_close"],
            completed_steps,
        )
        writer.add_scalar(
            "Task/EvaderBreakthroughRate",
            evader_breakthrough_rate,
            completed_steps,
        )
        writer.add_scalar(
            "Task/EvaderTargetBreachRate",
            evader_target_breach_rate,
            completed_steps,
        )
        for name, value in step_reward_components.items():
            writer.add_scalar(
                f"EvaderReward/StepMean/{name}", value, completed_steps
            )
        for name, value in episode_reward_components.items():
            writer.add_scalar(
                f"EvaderReward/EpisodeSum/{name}", value, completed_steps
            )
        for name, value in dynamics_metrics.items():
            writer.add_scalar(
                f"EvaderDynamics/{name}",
                float(value.detach()),
                completed_steps,
            )
        # writer.add_scalar(
        #     "Performance/UpdateTimeSeconds", update_elapsed, completed_steps
        # )
        # writer.add_scalar(
        #     "Performance/TransitionsPerSecond", transition_rate, completed_steps
        # )
        # writer.add_scalar("Progress/ETASeconds", eta, completed_steps)
        if (
            learner.update_count % checkpoint_interval == 0
            or completed_steps == stop_step
        ):
            checkpoint_path = os.path.join(
                checkpoint_dir, f"agent_{completed_steps}.pt"
            )
            learner.save(checkpoint_path, extra)
            writer.flush()
            print(
                f"[PSRO][Evader PPO] checkpoint saved: "
                f"step={completed_steps}, update={learner.update_count}, "
                f"path={checkpoint_path}",
                flush=True,
            )
        if mean_return > best_return or not np.isfinite(best_return):
            best_return = mean_return
            learner.save(os.path.join(checkpoint_dir, "best_agent.pt"), extra)
        print(
            f"[PSRO][Evader PPO] update={learner.update_count} "
            f"step={completed_steps}/{total_steps} "
            f"update_time={update_elapsed:.2f}s elapsed={elapsed:.1f}s "
            f"eta={eta:.1f}s transitions/s={transition_rate:.0f} "
            f"return={mean_return:.5f} "
            f"breakthrough_rate={evader_breakthrough_rate:.3f}",
            flush=True,
        )

    writer.close()
    env.close()
    if completed_steps != stop_step:
        raise RuntimeError(
            f"Evader oracle stopped at {completed_steps}/{stop_step} segment steps"
        )
    with open(
        os.path.join(output_dir, "psro_sampling_segment.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "expected": dict(zip(opponent_ids, opponent_probs)),
                "observed": dict(
                    zip(opponent_ids, pursuers.observed_probabilities().tolist())
                ),
                "step": completed_steps,
            },
            file,
            indent=2,
        )
        file.write("\n")
    with open(
        os.path.join(output_dir, "oracle_metrics.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "training_return": best_return if np.isfinite(best_return) else None,
                "sampling_expected": dict(zip(opponent_ids, opponent_probs)),
                "sampling_observed": dict(
                    zip(opponent_ids, pursuers.observed_probabilities().tolist())
                ),
                "training_steps": completed_steps,
                "evader_breakthrough_rate": evader_breakthrough_rate,
                "evader_target_breach_rate": evader_target_breach_rate,
                "pursuer_height_hover_rate": pursuer_height_hover_rate,
                "curriculum_enabled": curriculum_enabled,
                "final_network_fraction": (
                    resumed_curriculum_network_fraction(
                        completed_steps,
                        total_steps,
                        initial_network_fraction,
                        anneal_fraction,
                        curriculum_anchor_step,
                        curriculum_anchor_fraction,
                    )
                    if curriculum_enabled
                    else 1.0
                ),
            },
            file,
            indent=2,
        )
        file.write("\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
