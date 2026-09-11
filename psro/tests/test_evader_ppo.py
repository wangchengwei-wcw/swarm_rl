from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from psro.training.evader_ppo import (
    PPOConfig,
    ParameterSharingEvaderPPO,
    blend_apf_and_policy_actions,
    curriculum_network_fraction,
    episode_breakthrough_mask,
    restore_best_mean_episode_return,
    resumed_curriculum_network_fraction,
)


def test_initial_log_std_from_ppo_config():
    cfg = PPOConfig.from_mapping({"initial_log_std": -0.4, "hidden_dims": [8]})
    learner = ParameterSharingEvaderPPO(
        observation_dim=6, device="cpu", cfg=cfg, initialize_first_policy=True,
    )
    torch.testing.assert_close(learner.actor.log_std,
                               torch.full_like(learner.actor.log_std, -0.4))


def test_episode_breakthrough_is_true_when_any_target_breaches():
    breached_count = torch.tensor([0, 1, 2, 0])

    mask = episode_breakthrough_mask(breached_count)

    assert mask.tolist() == [False, True, True, False]


def test_parameter_sharing_ppo_samples_three_dimensional_velocity_actions():
    learner = ParameterSharingEvaderPPO(
        observation_dim=16,
        device="cpu",
        cfg=PPOConfig(hidden_dims=(8,)),
    )
    observations = torch.zeros(2, 3, 16)

    actions, log_prob, value = learner.sample_action(observations)

    assert actions.shape == (2, 3, 3)
    assert log_prob.shape == (2, 3)
    assert value.shape == (2, 3)
    assert torch.all(actions.abs() <= 1.0)


def test_evader_log_std_uses_same_bounds_as_pursuer_ippo():
    learner = ParameterSharingEvaderPPO(
        observation_dim=4,
        device="cpu",
        cfg=PPOConfig(
            hidden_dims=(4,),
            clip_log_std=True,
            min_log_std=-1.2,
            max_log_std=0.18,
        ),
    )
    with torch.no_grad():
        learner.actor.log_std.copy_(torch.tensor([-10.0, 0.0, 10.0]))

    distribution = learner.actor.distribution(torch.zeros(2, 4))

    expected = torch.tensor([-1.2, 0.0, 0.18]).exp().expand(2, 3)
    torch.testing.assert_close(distribution.scale, expected)
    torch.testing.assert_close(
        learner.actor.effective_log_std().exp().mean(), expected[0].mean()
    )


def test_evader_log_std_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="min_log_std"):
        PPOConfig(min_log_std=0.2, max_log_std=-0.2)


def test_three_dimensional_checkpoint_roundtrip(tmp_path):
    checkpoint = tmp_path / "evader.pt"
    source = ParameterSharingEvaderPPO(
        observation_dim=16,
        device="cpu",
        cfg=PPOConfig(hidden_dims=(8,)),
    )
    source.save(checkpoint)
    restored = ParameterSharingEvaderPPO(
        observation_dim=16,
        device="cpu",
        cfg=PPOConfig(hidden_dims=(8,)),
    )

    restored.load(checkpoint, load_optimizer=True)

    assert restored.actor.action_dim == 3
    assert restored.actor.clip_log_std is True
    assert restored.actor.min_log_std == pytest.approx(-1.2)
    assert restored.actor.max_log_std == pytest.approx(0.18)
    for source_parameter, restored_parameter in zip(
        source.actor.parameters(), restored.actor.parameters()
    ):
        torch.testing.assert_close(source_parameter, restored_parameter)


def test_checkpoint_with_old_observation_layout_is_rejected(tmp_path):
    checkpoint = tmp_path / "old_observation.pt"
    old = ParameterSharingEvaderPPO(
        observation_dim=18,
        device="cpu",
        cfg=PPOConfig(hidden_dims=(8,)),
    )
    old.save(checkpoint)
    current = ParameterSharingEvaderPPO(
        observation_dim=15,
        device="cpu",
        cfg=PPOConfig(hidden_dims=(8,)),
    )

    with pytest.raises(ValueError, match="yaw and time-progress"):
        current.load(checkpoint, load_optimizer=True)


def test_first_learned_policy_starts_with_zero_mean_and_configured_std():
    learner = ParameterSharingEvaderPPO(
        observation_dim=8,
        device="cpu",
        cfg=PPOConfig(hidden_dims=(6,)),
        initialize_first_policy=True,
        initial_log_std=0.0,
    )

    mean = learner.actor(torch.randn(5, 8))

    torch.testing.assert_close(mean, torch.zeros_like(mean))
    torch.testing.assert_close(
        learner.actor.log_std,
        torch.zeros_like(learner.actor.log_std),
    )


def test_curriculum_reaches_pure_network_at_half_training():
    assert curriculum_network_fraction(0, 300000, 0.1, 0.5) == pytest.approx(0.1)
    assert curriculum_network_fraction(75000, 300000, 0.1, 0.5) == pytest.approx(0.55)
    assert curriculum_network_fraction(150000, 300000, 0.1, 0.5) == pytest.approx(1.0)
    assert curriculum_network_fraction(300000, 300000, 0.1, 0.5) == pytest.approx(1.0)


def test_extended_curriculum_never_moves_backwards_on_resume():
    anchor_fraction = 0.2185

    assert resumed_curriculum_network_fraction(
        20000, 500000, 0.1, 0.5, 20000, anchor_fraction
    ) == pytest.approx(anchor_fraction)
    assert resumed_curriculum_network_fraction(
        135000, 500000, 0.1, 0.5, 20000, anchor_fraction
    ) == pytest.approx((anchor_fraction + 1.0) / 2.0)
    assert resumed_curriculum_network_fraction(
        250000, 500000, 0.1, 0.5, 20000, anchor_fraction
    ) == pytest.approx(1.0)


def test_segment_resume_restores_return_from_global_best_checkpoint(tmp_path):
    best_checkpoint = tmp_path / "checkpoints" / "best_agent.pt"
    best_checkpoint.parent.mkdir()
    torch.save(
        {"extra": {"mean_episode_return": 12.5}}, best_checkpoint
    )

    restored = restore_best_mean_episode_return(
        {"mean_episode_return": 7.0}, best_checkpoint
    )

    assert restored == pytest.approx(12.5)


def test_segment_resume_keeps_higher_resume_return_when_best_is_older(tmp_path):
    best_checkpoint = tmp_path / "best_agent.pt"
    torch.save(
        {"extra": {"mean_episode_return": 7.0}}, best_checkpoint
    )

    restored = restore_best_mean_episode_return(
        {"mean_episode_return": 12.5}, best_checkpoint
    )

    assert restored == pytest.approx(12.5)


def test_apf_policy_blend_clamps_and_masks_inactive_targets():
    apf = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]])
    policy = torch.tensor([[[-1.0, 1.0, 0.5], [1.0, 1.0, 1.0]]])
    active = torch.tensor([[True, False]])

    executed = blend_apf_and_policy_actions(apf, policy, 0.25, active)

    torch.testing.assert_close(
        executed[0, 0], torch.tensor([0.5, 0.25, 0.125])
    )
    torch.testing.assert_close(executed[0, 1], torch.zeros(3))
