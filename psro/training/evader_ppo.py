from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..policies.evader_policy import SharedEvaderActor, SharedEvaderCritic


def restore_best_mean_episode_return(
    resume_extra: dict[str, Any], best_checkpoint_path: str | Path
) -> float:
    """Restore the global best return across segmented Oracle processes."""
    candidates = [
        float(resume_extra.get("mean_episode_return", float("-inf")))
    ]
    best_checkpoint_path = Path(best_checkpoint_path)
    if best_checkpoint_path.is_file():
        checkpoint = torch.load(
            best_checkpoint_path, map_location="cpu", weights_only=False
        )
        candidates.append(
            float(
                checkpoint.get("extra", {}).get(
                    "mean_episode_return", float("-inf")
                )
            )
        )
    finite = [value for value in candidates if math.isfinite(value)]
    return max(finite, default=float("-inf"))


def episode_breakthrough_mask(breached_count: torch.Tensor) -> torch.Tensor:
    """An episode is an evader breakthrough when any target reaches the goal."""
    return breached_count > 0


def curriculum_network_fraction(
    completed_steps: int,
    total_steps: int,
    initial_fraction: float,
    anneal_fraction: float,
) -> float:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0.0 <= initial_fraction <= 1.0:
        raise ValueError("initial_fraction must be in [0, 1]")
    if not 0.0 < anneal_fraction <= 1.0:
        raise ValueError("anneal_fraction must be in (0, 1]")
    anneal_steps = max(int(total_steps * anneal_fraction), 1)
    progress = min(max(int(completed_steps), 0) / anneal_steps, 1.0)
    return float(initial_fraction + (1.0 - initial_fraction) * progress)


def resumed_curriculum_network_fraction(
    completed_steps: int,
    total_steps: int,
    initial_fraction: float,
    anneal_fraction: float,
    anchor_step: int = 0,
    anchor_fraction: float | None = None,
) -> float:
    """Continue an extended curriculum without decreasing its saved fraction."""
    if anchor_fraction is None or int(completed_steps) <= int(anchor_step):
        if anchor_fraction is not None and int(completed_steps) == int(anchor_step):
            return float(anchor_fraction)
        return curriculum_network_fraction(
            completed_steps, total_steps, initial_fraction, anneal_fraction
        )
    if not 0.0 <= float(anchor_fraction) <= 1.0:
        raise ValueError("anchor_fraction must be in [0, 1]")
    anneal_end = max(int(total_steps * anneal_fraction), 1)
    if int(anchor_step) >= anneal_end or float(anchor_fraction) >= 1.0:
        return 1.0
    progress = min(
        max(
            (int(completed_steps) - int(anchor_step))
            / (anneal_end - int(anchor_step)),
            0.0,
        ),
        1.0,
    )
    return float(anchor_fraction + (1.0 - anchor_fraction) * progress)


def blend_apf_and_policy_actions(
    apf_actions: torch.Tensor,
    policy_actions: torch.Tensor,
    network_fraction: float,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    if apf_actions.shape != policy_actions.shape:
        raise ValueError(
            f"Action shapes must match, got {apf_actions.shape} and "
            f"{policy_actions.shape}"
        )
    if not 0.0 <= float(network_fraction) <= 1.0:
        raise ValueError("network_fraction must be in [0, 1]")
    executed = (
        (1.0 - float(network_fraction)) * apf_actions
        + float(network_fraction) * policy_actions
    ).clamp(-1.0, 1.0)
    if active is not None:
        if active.shape != executed.shape[:-1]:
            raise ValueError(
                f"Active mask shape {active.shape} does not match "
                f"actions {executed.shape[:-1]}"
            )
        executed = executed * active.unsqueeze(-1).to(executed.dtype)
    return executed


@dataclass
class PPOConfig:
    initial_log_std: float = 0.0
    rollout_steps: int = 256
    learning_epochs: int = 5
    mini_batches: int = 16
    learning_rate: float = 3e-4
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    ratio_clip: float = 0.2
    value_loss_scale: float = 0.5
    entropy_loss_scale: float = 0.01
    grad_norm_clip: float = 1.0
    hidden_dims: tuple[int, ...] = (256, 128, 64)
    clip_log_std: bool = True
    min_log_std: float = -1.2
    max_log_std: float = 0.18

    def __post_init__(self) -> None:
        if float(self.min_log_std) > float(self.max_log_std):
            raise ValueError("min_log_std must not exceed max_log_std")

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "PPOConfig":
        payload = dict(data)
        if "hidden_dims" in payload:
            payload["hidden_dims"] = tuple(payload["hidden_dims"])
        return cls(**payload)


class ParameterSharingEvaderPPO:
    """Compact parameter-sharing IPPO-style optimizer for target oracles."""

    def __init__(
        self,
        observation_dim: int,
        device: torch.device | str,
        cfg: PPOConfig,
        parent_checkpoint: str | Path | None = None,
        initialize_first_policy: bool = False,
        initial_log_std: float | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.cfg = cfg
        self.actor = SharedEvaderActor(
            observation_dim,
            cfg.hidden_dims,
            action_dim=3,
            clip_log_std=cfg.clip_log_std,
            min_log_std=cfg.min_log_std,
            max_log_std=cfg.max_log_std,
        ).to(self.device)
        self.critic = SharedEvaderCritic(
            observation_dim, cfg.hidden_dims
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=cfg.learning_rate,
        )
        self.update_count = 0
        if parent_checkpoint:
            self.load(parent_checkpoint, load_optimizer=False)
        elif initialize_first_policy:
            output_layer = self.actor.network[-1]
            if not isinstance(output_layer, torch.nn.Linear):
                raise TypeError("Evader actor output layer must be Linear")
            torch.nn.init.zeros_(output_layer.weight)
            torch.nn.init.zeros_(output_layer.bias)
            with torch.no_grad():
                self.actor.log_std.fill_(float(
                    cfg.initial_log_std if initial_log_std is None else initial_log_std
                ))

    def sample_action(
        self, observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = observations.reshape(-1, observations.shape[-1])
        distribution = self.actor.distribution(flat)
        raw_action = distribution.rsample()
        action = torch.tanh(raw_action)
        log_prob = (
            distribution.log_prob(raw_action)
            - torch.log(1.0 - action.square() + 1e-6)
        ).sum(dim=-1)
        value = self.critic(flat).squeeze(-1)
        prefix = observations.shape[:-1]
        return (
            action.reshape(*prefix, self.actor.action_dim),
            log_prob.reshape(prefix),
            value.reshape(prefix),
        )

    @torch.inference_mode()
    def value(self, observations: torch.Tensor) -> torch.Tensor:
        flat = observations.reshape(-1, observations.shape[-1])
        return self.critic(flat).squeeze(-1).reshape(observations.shape[:-1])

    def update(self, rollout: dict[str, torch.Tensor]) -> dict[str, float]:
        observations = rollout["observations"]
        actions = rollout["actions"]
        old_log_probs = rollout["log_probs"]
        old_values = rollout["values"]
        rewards = rollout["rewards"]
        dones = rollout["dones"]
        active = rollout["active"].to(rewards.dtype)
        last_value = rollout["last_value"]

        advantages = torch.zeros_like(rewards)
        gae = torch.zeros_like(last_value)
        next_value = last_value
        for step in reversed(range(rewards.shape[0])):
            not_done = 1.0 - dones[step].to(rewards.dtype)
            delta = (
                rewards[step]
                + self.cfg.discount_factor * next_value * not_done
                - old_values[step]
            )
            gae = (
                delta
                + self.cfg.discount_factor
                * self.cfg.gae_lambda
                * not_done
                * gae
            )
            advantages[step] = gae
            next_value = old_values[step]
        returns = advantages + old_values

        valid = active.reshape(-1) > 0
        if not valid.any():
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        obs_flat = observations.reshape(-1, observations.shape[-1])[valid]
        actions_flat = actions.reshape(-1, actions.shape[-1])[valid]
        old_log_flat = old_log_probs.reshape(-1)[valid]
        returns_flat = returns.reshape(-1)[valid]
        advantages_flat = advantages.reshape(-1)[valid]
        advantages_flat = (
            advantages_flat - advantages_flat.mean()
        ) / (advantages_flat.std(unbiased=False) + 1e-8)

        sample_count = obs_flat.shape[0]
        mini_batch_size = max(sample_count // self.cfg.mini_batches, 1)
        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        metric_updates = 0

        for _ in range(self.cfg.learning_epochs):
            permutation = torch.randperm(sample_count, device=self.device)
            for start in range(0, sample_count, mini_batch_size):
                indices = permutation[start : start + mini_batch_size]
                batch_obs = obs_flat[indices]
                batch_action = actions_flat[indices].clamp(-0.999999, 0.999999)
                raw_action = torch.atanh(batch_action)
                distribution = self.actor.distribution(batch_obs)
                log_prob = (
                    distribution.log_prob(raw_action)
                    - torch.log(1.0 - batch_action.square() + 1e-6)
                ).sum(dim=-1)
                ratio = torch.exp(log_prob - old_log_flat[indices])
                surrogate_1 = ratio * advantages_flat[indices]
                surrogate_2 = ratio.clamp(
                    1.0 - self.cfg.ratio_clip, 1.0 + self.cfg.ratio_clip
                ) * advantages_flat[indices]
                policy_loss = -torch.minimum(surrogate_1, surrogate_2).mean()
                values = self.critic(batch_obs).squeeze(-1)
                value_loss = F.mse_loss(values, returns_flat[indices])
                entropy = distribution.entropy().sum(dim=-1).mean()
                loss = (
                    policy_loss
                    + self.cfg.value_loss_scale * value_loss
                    - self.cfg.entropy_loss_scale * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.cfg.grad_norm_clip,
                )
                self.optimizer.step()
                metrics["policy_loss"] += float(policy_loss.detach())
                metrics["value_loss"] += float(value_loss.detach())
                metrics["entropy"] += float(entropy.detach())
                metric_updates += 1

        self.update_count += 1
        return {
            key: value / max(metric_updates, 1) for key, value in metrics.items()
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "update_count": self.update_count,
                "model_config": {
                    "observation_dim": self.actor.observation_dim,
                    "hidden_dims": list(self.actor.hidden_dims),
                    "action_dim": self.actor.action_dim,
                    "clip_log_std": self.actor.clip_log_std,
                    "min_log_std": self.actor.min_log_std,
                    "max_log_std": self.actor.max_log_std,
                },
                "ppo_config": self.cfg.__dict__,
                "extra": dict(extra or {}),
            },
            path,
        )

    def load(
        self, path: str | Path, *, load_optimizer: bool
    ) -> dict[str, Any]:
        checkpoint = torch.load(
            str(path), map_location=self.device, weights_only=False
        )
        model_cfg = checkpoint.get("model_config", {})
        action_dim = int(model_cfg.get("action_dim", 0))
        if action_dim != 3:
            raise ValueError(
                f"Evader checkpoint {path} has action_dim={action_dim}; "
                "velocity-controlled PhysX evader training requires "
                "action_dim=3 [vx, vy, vz]. Start a new PSRO run."
            )
        checkpoint_observation_dim = int(
            model_cfg.get("observation_dim", 0)
        )
        if checkpoint_observation_dim != self.actor.observation_dim:
            raise ValueError(
                f"Evader checkpoint {path} has observation_dim="
                f"{checkpoint_observation_dim}, but the current environment "
                f"requires {self.actor.observation_dim}. The yaw and time-progress "
                "features were removed; start a new evader run."
            )
        self.actor.load_state_dict(checkpoint["actor"])
        if "critic" in checkpoint:
            self.critic.load_state_dict(checkpoint["critic"])
        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.update_count = int(checkpoint.get("update_count", 0))
        return checkpoint
