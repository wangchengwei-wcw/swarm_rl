from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch

from .evader_policy import (
    APFEvaderPolicy,
    EvaderPolicyInterface,
    ExternalEvaderPolicy,
    LearnedEvaderPolicy,
)
from ..core.opponent_sampler import OpponentSampler
from ..core.policy_pool import PolicyPool
from ..core.policy_registry import StrategyMetadata


class EvaderPolicyRouter:
    """Assign one frozen evader strategy per vector environment and episode."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        apf_velocity_fn: Callable,
        external_action_getter: Callable,
        seed: int = 0,
        deterministic: bool = True,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.apf_velocity_fn = apf_velocity_fn
        self.external_action_getter = external_action_getter
        self.deterministic = bool(deterministic)
        self.sampler = OpponentSampler(seed=seed)
        self.policies: dict[str, EvaderPolicyInterface] = {}
        self.strategy_ids: list[str] = []
        self.probabilities = np.empty(0, dtype=np.float64)
        self._strategy_index = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )

    def _make_policy(self, metadata: StrategyMetadata) -> EvaderPolicyInterface:
        if metadata.strategy_type == "rule_based":
            if metadata.controller != "apf":
                raise ValueError(
                    f"Unsupported rule-based evader controller: {metadata.controller}"
                )
            return APFEvaderPolicy(
                strategy_id=metadata.strategy_id,
                velocity_fn=self.apf_velocity_fn,
                controller_config=metadata.controller_config,
            )
        return LearnedEvaderPolicy(
            strategy_id=metadata.strategy_id,
            device=self.device,
            checkpoint_path=metadata.checkpoint_path,
            deterministic=self.deterministic,
        )

    def configure(
        self,
        strategies: list[StrategyMetadata],
        probabilities: np.ndarray | list[float],
    ) -> None:
        if not strategies:
            raise ValueError("At least one evader strategy is required")
        if any(strategy.player != "evader" for strategy in strategies):
            raise ValueError("EvaderPolicyRouter only accepts evader strategies")
        strategy_ids = [strategy.strategy_id for strategy in strategies]
        probabilities = OpponentSampler.validate_probabilities(
            strategy_ids, probabilities
        )
        self.policies = {
            strategy.strategy_id: self._make_policy(strategy) for strategy in strategies
        }
        self.strategy_ids = strategy_ids
        self.probabilities = probabilities

    def configure_apf(self, controller_config: Mapping | None = None) -> None:
        strategy = StrategyMetadata(
            strategy_id="evader_default_apf",
            player="evader",
            strategy_type="rule_based",
            controller="apf",
            controller_config=dict(controller_config or {}),
            round=0,
        )
        self.configure([strategy], [1.0])

    def configure_external(self) -> None:
        strategy_id = "evader_external_oracle"
        self.policies = {
            strategy_id: ExternalEvaderPolicy(
                strategy_id=strategy_id,
                action_getter=self.external_action_getter,
            )
        }
        self.strategy_ids = [strategy_id]
        self.probabilities = np.asarray([1.0], dtype=np.float64)

    def configure_from_pool(
        self,
        pool_path: str | Path,
        strategy_ids: list[str],
        probabilities: np.ndarray | list[float],
    ) -> None:
        pool = PolicyPool.load(pool_path)
        if pool.player != "evader":
            raise ValueError(f"Expected evader pool, got {pool.player}")
        strategies = [pool.get_strategy(strategy_id) for strategy_id in strategy_ids]
        self.configure(strategies, probabilities)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        samples = self.sampler.sample(
            self.strategy_ids, self.probabilities, int(env_ids.numel())
        )
        sample_indices = torch.as_tensor(
            [self.strategy_ids.index(strategy_id) for strategy_id in samples],
            device=self.device,
            dtype=torch.long,
        )
        self._strategy_index[env_ids] = sample_indices
        for policy in self.policies.values():
            policy.reset(env_ids)

    def policy_groups(self) -> list[tuple[torch.Tensor, EvaderPolicyInterface]]:
        groups = []
        for index, strategy_id in enumerate(self.strategy_ids):
            env_ids = torch.nonzero(
                self._strategy_index == index, as_tuple=False
            ).squeeze(-1)
            if env_ids.numel():
                groups.append((env_ids, self.policies[strategy_id]))
        return groups

    def assigned_strategy_ids(self) -> list[str]:
        indices = self._strategy_index.detach().cpu().tolist()
        return [self.strategy_ids[int(index)] for index in indices]

    @property
    def opponent_policy_id(self) -> list[str]:
        """Strategy ID currently fixed to each vector environment's episode."""
        return self.assigned_strategy_ids()

    def observed_counts(self) -> dict[str, int]:
        return self.sampler.sampling_counts()

    def current_counts(self) -> dict[str, int]:
        return dict(Counter(self.assigned_strategy_ids()))
