from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from psro.core.policy_registry import StrategyMetadata
from psro.policies.evader_policy import SharedEvaderActor
from psro.policies.evader_router import EvaderPolicyRouter


def apf_strategy(strategy_id: str) -> StrategyMetadata:
    return StrategyMetadata(
        strategy_id=strategy_id,
        player="evader",
        strategy_type="rule_based",
        controller="apf",
        round=0,
    )


def test_vector_env_assignment_is_fixed_until_that_env_resets():
    router = EvaderPolicyRouter(
        num_envs=64,
        device="cpu",
        apf_velocity_fn=lambda context: torch.zeros(
            context["env_ids"].numel(), 3, 3
        ),
        external_action_getter=lambda env_ids: torch.zeros(
            env_ids.numel(), 3, 3
        ),
        seed=725,
    )
    router.configure(
        [apf_strategy("e0"), apf_strategy("e1")],
        np.asarray([0.4, 0.6]),
    )
    router.reset()
    before = router.assigned_strategy_ids()
    assert router.opponent_policy_id == before
    assert len(set(before)) == 2

    reset_ids = torch.tensor([1, 3, 5, 7])
    router.reset(reset_ids)
    after = router.assigned_strategy_ids()
    for env_id in set(range(64)) - set(reset_ids.tolist()):
        assert after[env_id] == before[env_id]


def test_external_mode_keeps_one_strategy_per_episode():
    router = EvaderPolicyRouter(
        num_envs=8,
        device="cpu",
        apf_velocity_fn=lambda context: torch.empty(0),
        external_action_getter=lambda env_ids: torch.ones(
            env_ids.numel(), 3, 3
        ),
        seed=1,
    )
    router.configure_external()
    router.reset()
    assert router.assigned_strategy_ids() == ["evader_external_oracle"] * 8


def test_router_switches_from_apf_to_frozen_learned_checkpoint(tmp_path):
    model = SharedEvaderActor(observation_dim=7, hidden_dims=(8,), action_dim=3)
    checkpoint = tmp_path / "evader.pt"
    torch.save(
        {
            "actor": model.state_dict(),
            "model_config": {
                "observation_dim": 7,
                "hidden_dims": [8],
                "action_dim": 3,
            },
        },
        checkpoint,
    )
    learned = StrategyMetadata(
        strategy_id="e1",
        player="evader",
        strategy_type="checkpoint",
        checkpoint_path=str(checkpoint),
        round=1,
    )
    router = EvaderPolicyRouter(
        num_envs=4,
        device="cpu",
        apf_velocity_fn=lambda context: torch.zeros(
            context["env_ids"].numel(), 3, 3
        ),
        external_action_getter=lambda env_ids: torch.zeros(
            env_ids.numel(), 3, 3
        ),
        seed=725,
    )
    router.configure([apf_strategy("e0"), learned], [0.0, 1.0])
    router.reset()
    env_ids, policy = router.policy_groups()[0]
    action = policy.act(
        {
            "env_ids": env_ids,
            "policy_observations": torch.zeros(4, 3, 7),
        }
    )

    assert router.assigned_strategy_ids() == ["e1"] * 4
    assert action.mode == "normalized_velocity"
    assert action.command.shape == (4, 3, 3)
    assert torch.all(action.command.abs() <= 1.0)
    assert all(not parameter.requires_grad for parameter in policy.model.parameters())


@pytest.mark.parametrize("legacy_action_dim", [1, 4])
def test_legacy_checkpoint_is_rejected(tmp_path, legacy_action_dim):
    model = SharedEvaderActor(
        observation_dim=7, hidden_dims=(8,), action_dim=legacy_action_dim
    )
    checkpoint = tmp_path / "legacy_evader.pt"
    torch.save(
        {
            "actor": model.state_dict(),
            "model_config": {
                "observation_dim": 7,
                "hidden_dims": [8],
                "action_dim": legacy_action_dim,
            },
        },
        checkpoint,
    )
    learned = StrategyMetadata(
        strategy_id="legacy",
        player="evader",
        strategy_type="checkpoint",
        checkpoint_path=str(checkpoint),
        round=1,
    )
    router = EvaderPolicyRouter(
        num_envs=1,
        device="cpu",
        apf_velocity_fn=lambda context: torch.zeros(1, 3, 3),
        external_action_getter=lambda env_ids: torch.zeros(
            env_ids.numel(), 3, 3
        ),
        seed=1,
    )

    with pytest.raises(ValueError, match=f"action_dim={legacy_action_dim}"):
        router.configure([learned], [1.0])
