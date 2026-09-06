from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn


@dataclass
class EvaderAction:
    """Policy output.

    ``velocity`` is a physical velocity in m/s (APF).
    ``normalized_velocity`` is a network action in [-1, 1] (PPO/external).
    """

    mode: str
    command: torch.Tensor


class EvaderPolicyInterface(ABC):
    strategy_id: str

    @abstractmethod
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    @abstractmethod
    def act(self, observations: Mapping[str, Any]) -> EvaderAction:
        pass

    @abstractmethod
    def load(self, checkpoint_path: str | Path) -> None:
        pass

    @abstractmethod
    def eval(self) -> None:
        pass


class APFEvaderPolicy(EvaderPolicyInterface):
    """Adapter that keeps the environment's established APF implementation intact."""

    def __init__(
        self,
        strategy_id: str,
        velocity_fn: Callable[[Mapping[str, Any]], torch.Tensor],
        controller_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.strategy_id = strategy_id
        self.velocity_fn = velocity_fn
        self.controller_config = dict(controller_config or {})

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        return None

    def act(self, observations: Mapping[str, Any]) -> EvaderAction:
        return EvaderAction(mode="velocity", command=self.velocity_fn(observations))

    def load(self, checkpoint_path: str | Path) -> None:
        raise TypeError("APF policies do not load neural-network checkpoints")

    def eval(self) -> None:
        return None


class SharedEvaderActor(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
        action_dim: int = 3,
        clip_log_std: bool = True,
        min_log_std: float = -1.2,
        max_log_std: float = 0.18,
    ) -> None:
        super().__init__()
        if float(min_log_std) > float(max_log_std):
            raise ValueError("min_log_std must not exceed max_log_std")
        layers: list[nn.Module] = []
        previous_dim = int(observation_dim)
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(previous_dim, int(hidden_dim)), nn.ELU()))
            previous_dim = int(hidden_dim)
        layers.append(nn.Linear(previous_dim, int(action_dim)))
        self.network = nn.Sequential(*layers)
        self.log_std = nn.Parameter(torch.full((int(action_dim),), -0.5))
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(value) for value in hidden_dims)
        self.clip_log_std = bool(clip_log_std)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)

    def effective_log_std(self) -> torch.Tensor:
        if self.clip_log_std:
            return self.log_std.clamp(self.min_log_std, self.max_log_std)
        return self.log_std

    def distribution(self, observations: torch.Tensor) -> torch.distributions.Normal:
        mean = self.forward(observations)
        std = self.effective_log_std().exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)


class SharedEvaderCritic(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous_dim = int(observation_dim)
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(previous_dim, int(hidden_dim)), nn.ELU()))
            previous_dim = int(hidden_dim)
        layers.append(nn.Linear(previous_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)


class LearnedEvaderPolicy(EvaderPolicyInterface):
    def __init__(
        self,
        strategy_id: str,
        device: torch.device | str,
        checkpoint_path: str | Path | None = None,
        deterministic: bool = True,
    ) -> None:
        self.strategy_id = strategy_id
        self.device = torch.device(device)
        self.deterministic = bool(deterministic)
        self.model: SharedEvaderActor | None = None
        self.observation_mean: torch.Tensor | None = None
        self.observation_var: torch.Tensor | None = None
        if checkpoint_path is not None:
            self.load(checkpoint_path)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        return None

    def _normalize(self, observations: torch.Tensor) -> torch.Tensor:
        if self.observation_mean is None or self.observation_var is None:
            return observations
        return (observations - self.observation_mean) / torch.sqrt(
            self.observation_var + 1e-6
        )

    @torch.inference_mode()
    def act(self, observations: Mapping[str, Any]) -> EvaderAction:
        if self.model is None:
            raise RuntimeError(f"Learned evader {self.strategy_id} is not loaded")
        states = observations["policy_observations"].to(self.device)
        if states.shape[-1] != self.model.observation_dim:
            raise ValueError(
                f"Evader {self.strategy_id} expects observation_dim="
                f"{self.model.observation_dim}, but the current environment "
                f"provides {states.shape[-1]}. The yaw and time-progress "
                "features were removed; use a checkpoint trained with the "
                "current observation layout."
            )
        original_shape = states.shape[:-1]
        states = self._normalize(states.reshape(-1, states.shape[-1]))
        if self.deterministic:
            command = torch.tanh(self.model(states))
        else:
            command = torch.tanh(self.model.distribution(states).sample())
        command = command.reshape(*original_shape, self.model.action_dim)
        return EvaderAction(mode="normalized_velocity", command=command)

    def load(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(
            str(checkpoint_path), map_location=self.device, weights_only=False
        )
        model_cfg = checkpoint.get("model_config")
        if not isinstance(model_cfg, Mapping):
            raise ValueError(
                f"Evader checkpoint {checkpoint_path} has no model_config mapping"
            )
        action_dim = int(model_cfg.get("action_dim", 0))
        if action_dim != 3:
            raise ValueError(
                f"Evader checkpoint {checkpoint_path} has action_dim="
                f"{action_dim}; velocity-controlled PhysX evaders require "
                "action_dim=3 [vx, vy, vz]. Start a new PSRO run."
            )
        self.model = SharedEvaderActor(
            observation_dim=int(model_cfg["observation_dim"]),
            hidden_dims=tuple(model_cfg.get("hidden_dims", (256, 128, 64))),
            action_dim=action_dim,
            clip_log_std=bool(model_cfg.get("clip_log_std", True)),
            min_log_std=float(model_cfg.get("min_log_std", -1.2)),
            max_log_std=float(model_cfg.get("max_log_std", 0.18)),
        ).to(self.device)
        state = checkpoint.get("actor", checkpoint.get("model"))
        if state is None:
            raise ValueError(f"Evader checkpoint {checkpoint_path} has no actor state")
        self.model.load_state_dict(state)
        normalizer = checkpoint.get("observation_normalizer", {})
        if "mean" in normalizer and "var" in normalizer:
            self.observation_mean = torch.as_tensor(
                normalizer["mean"], device=self.device, dtype=torch.float32
            )
            self.observation_var = torch.as_tensor(
                normalizer["var"], device=self.device, dtype=torch.float32
            )
        self.eval()

    def eval(self) -> None:
        if self.model is not None:
            self.model.eval()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)


class ExternalEvaderPolicy(EvaderPolicyInterface):
    def __init__(
        self,
        strategy_id: str,
        action_getter: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        self.strategy_id = strategy_id
        self.action_getter = action_getter

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        return None

    def act(self, observations: Mapping[str, Any]) -> EvaderAction:
        env_ids = observations["env_ids"]
        return EvaderAction(
            mode="normalized_velocity", command=self.action_getter(env_ids)
        )

    def load(self, checkpoint_path: str | Path) -> None:
        raise TypeError("External policies receive actions from the oracle trainer")

    def eval(self) -> None:
        return None
