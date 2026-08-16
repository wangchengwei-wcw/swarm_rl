from __future__ import annotations

import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import yaml

from ..core.opponent_sampler import OpponentSampler
from ..core.policy_registry import StrategyMetadata


class _FrozenSamplingState:
    """Accept training-only sampling metadata embedded in newer checkpoints."""

    def __init__(self) -> None:
        self.payload = {}

    def state_dict(self) -> dict:
        return self.payload

    def load_state_dict(self, state) -> None:
        self.payload = dict(state or {})


def _load_runner_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid SKRL runner config: {path}")
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("trainer", {})["close_environment_at_exit"] = False
    experiment = cfg.setdefault("agent", {}).setdefault("experiment", {})
    experiment["write_interval"] = 0
    experiment["checkpoint_interval"] = 0
    return cfg


class FrozenPursuerPopulation:
    """Inference-only ADTD/IPPO population sharing one vector environment."""

    def __init__(
        self,
        wrapped_env,
        target_env,
        strategies: Sequence[StrategyMetadata],
        probabilities: Sequence[float],
        seed: int,
        deterministic: bool = False,
    ) -> None:
        from skrl.utils.runner.torch import Runner

        self.env = wrapped_env
        self.target_env = target_env
        self.strategies = list(strategies)
        self.strategy_ids = [strategy.strategy_id for strategy in self.strategies]
        self.probabilities = OpponentSampler.validate_probabilities(
            self.strategy_ids, probabilities
        )
        self.sampler = OpponentSampler(seed=seed)
        self.deterministic = bool(deterministic)
        self.agents = {}
        self._assigned_index = torch.zeros(
            target_env.num_envs, device=target_env.device, dtype=torch.long
        )

        for strategy in self.strategies:
            if strategy.strategy_type != "checkpoint":
                raise ValueError("Pursuer strategies must be checkpoint strategies")
            if not strategy.config_path:
                raise ValueError(
                    f"Pursuer strategy {strategy.strategy_id} requires config_path"
                )
            print(
                f"[PSRO][Pursuer setup] reading config for "
                f"{strategy.strategy_id}: {strategy.config_path}",
                flush=True,
            )
            cfg = _load_runner_config(strategy.config_path)
            cfg.setdefault("memory", {})["memory_size"] = 1
            cfg.setdefault("agent", {})["rollouts"] = 1
            cfg["agent"]["mini_batches"] = 1
            print(
                f"[PSRO][Pursuer setup] constructing SKRL Runner for "
                f"{strategy.strategy_id}",
                flush=True,
            )
            # SKRL's Runner unconditionally prints the full generated model source.
            # Keep PSRO subprocess logs focused on setup milestones and rollout progress.
            with redirect_stdout(io.StringIO()):
                runner = Runner(wrapped_env, cfg)
            runner.agent.checkpoint_modules.setdefault(
                "opponent_sampling", _FrozenSamplingState()
            )
            print(
                f"[PSRO][Pursuer setup] loading checkpoint for "
                f"{strategy.strategy_id}",
                flush=True,
            )
            runner.agent.load(strategy.checkpoint_path)
            print(
                f"[PSRO][Pursuer setup] checkpoint loaded for "
                f"{strategy.strategy_id}",
                flush=True,
            )
            runner.agent.set_running_mode("eval")
            for modules in runner.agent.checkpoint_modules.values():
                if not isinstance(modules, Mapping):
                    continue
                for module in modules.values():
                    if hasattr(module, "eval"):
                        module.eval()
                    if hasattr(module, "parameters"):
                        for parameter in module.parameters():
                            parameter.requires_grad_(False)
            self.agents[strategy.strategy_id] = runner.agent
            print(
                f"[PSRO][Pursuer setup] frozen {strategy.strategy_id}",
                flush=True,
            )

    def reset_assignments(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(
                self.target_env.num_envs,
                device=self.target_env.device,
                dtype=torch.long,
            )
        env_ids = torch.as_tensor(
            env_ids, device=self.target_env.device, dtype=torch.long
        )
        samples = self.sampler.sample(
            self.strategy_ids, self.probabilities, int(env_ids.numel())
        )
        indices = torch.as_tensor(
            [self.strategy_ids.index(strategy_id) for strategy_id in samples],
            device=self.target_env.device,
            dtype=torch.long,
        )
        self._assigned_index[env_ids] = indices

    @torch.inference_mode()
    def act(self, observations: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hover_mask = self.target_env.get_pursuer_overshoot_hover_mask()
        merged_actions = {
            uid: torch.zeros(
                (self.target_env.num_envs, self.target_env.cfg.single_action_space),
                device=self.target_env.device,
                dtype=self.target_env.fr_pos.dtype,
            )
            for uid in self.target_env.possible_agents
        }
        merged_assignment = torch.zeros(
            self.target_env.num_envs,
            self.target_env.M,
            self.target_env.E,
            device=self.target_env.device,
            dtype=self.target_env.fr_pos.dtype,
        )
        has_assignment = False

        for index, strategy_id in enumerate(self.strategy_ids):
            env_ids = torch.nonzero(
                (self._assigned_index == index) & (~hover_mask),
                as_tuple=False,
            ).squeeze(-1)
            if env_ids.numel() == 0:
                continue
            agent = self.agents[strategy_id]
            active_observations = {
                uid: value[env_ids] for uid, value in observations.items()
            }
            outputs = agent.act(
                active_observations, timestep=0, timesteps=0
            )
            for uid in self.target_env.possible_agents:
                selected = outputs[0][uid]
                if self.deterministic:
                    selected = outputs[2][uid].get("mean_actions", selected)
                merged_actions[uid][env_ids] = selected
            assignment = getattr(agent, "_stacked_assignment_probs", None)
            if assignment is not None:
                merged_assignment[env_ids] = assignment
                has_assignment = True

        self.target_env._assignment_probs = (
            merged_assignment if has_assignment else None
        )
        return merged_actions

    def assigned_strategy_ids(self) -> list[str]:
        indices = self._assigned_index.detach().cpu().tolist()
        return [self.strategy_ids[int(index)] for index in indices]

    @property
    def opponent_policy_id(self) -> list[str]:
        """Strategy ID currently fixed to each vector environment's episode."""
        return self.assigned_strategy_ids()

    def observed_probabilities(self) -> np.ndarray:
        return self.sampler.observed_probabilities(self.strategy_ids)
