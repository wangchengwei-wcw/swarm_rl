from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from psro.sampling import (
    CompetenceTracker,
    HybridOpponentSampler,
    OpponentSamplingManager,
    rho_at_progress,
)


def make_sampler(**overrides) -> HybridOpponentSampler:
    config = {
        "mode": "hybrid",
        "temperature": 0.3,
        "uniform_epsilon": 0.1,
        "rho_schedule": "constant",
        "rho_initial": 0.4,
        "rho_final": 0.0,
        "apf_retention_enabled": False,
        "seed": 725,
    }
    config.update(overrides)
    return HybridOpponentSampler(**config)


def test_hybrid_distribution_is_correct_and_legal():
    sampler = make_sampler()
    ids = ["e0", "e1", "e2"]
    final = sampler.update_distribution(
        ids, [0.1, 0.2, 0.7], {"e0": 0.0, "e1": 0.2, "e2": 0.5}, 0.3
    )
    competence = sampler.competence_probabilities
    expected = 0.6 * np.asarray([0.1, 0.2, 0.7]) + 0.4 * competence
    np.testing.assert_allclose(list(final.values()), expected)
    assert sum(final.values()) == pytest.approx(1.0)
    assert min(final.values()) >= 0.0


@pytest.mark.parametrize("rho", [0.0, 1.0])
def test_rho_extremes(rho):
    sampler = make_sampler(rho_initial=rho)
    sampler.update_distribution(
        ["a", "b"], [0.8, 0.2], {"a": 0.0, "b": 1.0}, 0.5
    )
    expected = (
        sampler.nash_probabilities
        if rho == 0.0
        else sampler.competence_probabilities
    )
    np.testing.assert_allclose(sampler.final_probabilities, expected, atol=1e-12)


def test_nash_mode_is_exact_even_when_apf_retention_is_enabled():
    sampler = make_sampler(
        mode="nash",
        apf_retention_enabled=True,
        apf_opponent_id="e0",
        apf_min_probability=0.5,
    )
    sampler.update_distribution(["e0", "e1"], [0.01, 0.99], {}, 0.0)
    np.testing.assert_allclose(sampler.final_probabilities, [0.01, 0.99])


def test_amspbh_distribution_matches_hedge_equation():
    sampler = make_sampler(mode="amspbh", hedge_gamma=0.7, hedge_eta=2.0)
    ids = ["e0", "e1", "e2"]
    win_rates = {"e0": 1.0, "e1": 0.5, "e2": 0.0}
    sampler.update_distribution(
        ids,
        [0.8, 0.1, 0.1],
        {"e0": 100.0, "e1": 0.0, "e2": 0.0},
        0.5,
        win_rates=win_rates,
    )

    challenges = np.asarray([0.0, 0.5, 1.0]) ** 2
    expected = 0.7 * np.full(3, 1.0 / 3.0) + 0.3 * (
        challenges / challenges.sum()
    )
    np.testing.assert_allclose(sampler.amspbh_probabilities, expected)
    np.testing.assert_allclose(sampler.final_probabilities, expected)


def test_amspbh_all_wins_falls_back_to_uniform():
    sampler = make_sampler(mode="amspbh", hedge_gamma=0.2, hedge_eta=2.0)
    sampler.update_distribution(
        ["a", "b", "c"],
        [0.1, 0.2, 0.7],
        {},
        0.0,
        win_rates={"a": 1.0, "b": 1.0, "c": 1.0},
    )
    np.testing.assert_allclose(sampler.final_probabilities, [1.0 / 3.0] * 3)


def test_amsdrl_always_uses_latest_opponent():
    sampler = make_sampler(mode="amsdrl")
    sampler.update_distribution(
        ["e0", "e1", "e2"],
        [1.0, 0.0, 0.0],
        {"e0": 100.0},
        0.0,
    )
    np.testing.assert_array_equal(sampler.final_probabilities, [0.0, 0.0, 1.0])
    assert sampler.sample(20) == ["e2"] * 20


@pytest.mark.parametrize("mode", ["latest", "uniform", "nash"])
def test_kl_constraint_does_not_change_non_competence_modes(mode):
    sampler = make_sampler(mode=mode, max_distribution_kl=-1.0)
    ids = ["e0", "e1", "e2"]
    sampler.update_distribution(ids, [0.2, 0.3, 0.5], {}, 0.0)
    sampler.update_distribution(ids, [0.8, 0.1, 0.1], {"e2": 100.0}, 0.5)
    expected = {
        "latest": [0.0, 0.0, 1.0],
        "uniform": [1.0 / 3.0] * 3,
        "nash": [0.8, 0.1, 0.1],
    }[mode]
    np.testing.assert_allclose(sampler.final_probabilities, expected)
    assert sampler.kl_limited is False


@pytest.mark.parametrize("mode", ["competence", "hybrid"])
def test_kl_constraint_limits_adaptive_distribution_jump(mode):
    sampler = make_sampler(
        mode=mode,
        rho_initial=1.0,
        max_distribution_kl=0.05,
    )
    ids = ["e0", "e1"]
    sampler.update_distribution(ids, [0.5, 0.5], {"e0": 0.0, "e1": 0.0}, 0.0)
    initial = sampler.final_probabilities.copy()
    sampler.update_distribution(ids, [0.5, 0.5], {"e0": 0.0, "e1": 2.0}, 0.1)
    constrained = sampler.final_probabilities.copy()

    assert sampler.kl_limited is True
    assert sampler.candidate_distribution_kl > 0.05
    assert sampler.distribution_kl <= 0.05 + 1e-12
    assert initial[1] < constrained[1] < sampler.unconstrained_probabilities[1]

    # Repeating the same update must not advance through the trust region twice.
    sampler.update_distribution(ids, [0.5, 0.5], {"e0": 0.0, "e1": 2.0}, 0.1)
    np.testing.assert_allclose(sampler.final_probabilities, constrained)


def test_apf_probability_floor_redistributes_remaining_mass():
    sampler = make_sampler(
        apf_retention_enabled=True,
        apf_opponent_id="e0",
        apf_min_probability=0.2,
        rho_initial=0.0,
    )
    sampler.update_distribution(
        ["e0", "e1", "e2"],
        [0.0, 0.25, 0.75],
        {"e0": 0.0, "e1": 0.0, "e2": 0.0},
        0.0,
    )
    assert sampler.final_probabilities[0] == pytest.approx(0.2)
    assert sampler.final_probabilities[1] == pytest.approx(0.2)
    assert sampler.final_probabilities[2] == pytest.approx(0.6)


def test_competence_ema_and_forgetting():
    tracker = CompetenceTracker(
        target_competence=0.8,
        ema_beta=0.5,
        trend_window=2,
        forgetting_weight=0.5,
    )
    tracker.update(["e0"], {"e0": 1.0})
    assert tracker.get_details(["e0"])["e0"]["ema_competence"] == 1.0
    tracker.update(["e0"], {"e0": 0.6})
    tracker.update(["e0"], {"e0": 0.2})
    details = tracker.get_details(["e0"])["e0"]
    assert details["ema_competence"] == pytest.approx(0.5)
    assert details["forgetting"] == pytest.approx(0.5)
    assert details["deficit"] == pytest.approx(0.3)
    assert details["priority_score"] == pytest.approx(1.5)


def test_curriculum_prefers_progress_and_recovers_outside_region():
    tracker = CompetenceTracker(ema_beta=0.0, trend_window=1)
    ids = ["hard", "learning", "plateau", "forgotten"]
    tracker.update(ids, dict(zip(ids, [0.0, 0.45, 0.5, 0.5])))
    assert tracker.get_details(ids)["learning"]["learning_progress"] == 0.0
    tracker.update(ids, dict(zip(ids, [0.0, 0.5, 0.5, 0.0])))
    details = tracker.get_details(ids)
    assert details["learning"]["learning_progress_normalized"] == pytest.approx(0.5)
    assert details["learning"]["priority_score"] == pytest.approx(1.5)
    assert details["plateau"]["priority_score"] == pytest.approx(1.0)
    assert details["hard"]["priority_score"] < details["plateau"]["priority_score"]
    assert details["forgotten"]["forgetting_normalized"] == 1.0
    assert details["forgotten"]["priority_score"] == pytest.approx(
        details["hard"]["priority_score"] + 0.5
    )
    tracker.update(ids, dict(zip(ids, [0.0, 0.8, 0.5, 0.0])))
    assert tracker.get_details(ids)["learning"]["learning_progress_normalized"] == 1.0
    restored = CompetenceTracker(ema_beta=0.0, trend_window=1)
    restored.load_state_dict(tracker.state_dict())
    assert restored.get_details(ids) == tracker.get_details(ids)


@pytest.mark.parametrize("name", ["region_width", "progress_scale", "forgetting_scale"])
@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
def test_curriculum_rejects_invalid_scales(name, value):
    with pytest.raises(ValueError, match=name):
        CompetenceTracker(**{name: value})


def test_tracker_adds_new_pool_strategy_and_handles_invalid_value():
    tracker = CompetenceTracker(ema_beta=0.5)
    tracker.update(["p0"], {"p0": 0.6})
    with pytest.warns(RuntimeWarning, match="neutral"):
        tracker.update(["p0", "p1"], {"p0": float("nan")})
    details = tracker.get_details(["p0", "p1"])
    assert details["p0"]["raw_competence"] == pytest.approx(0.6)
    assert details["p1"]["raw_competence"] == pytest.approx(0.8)


def test_sampler_state_restores_rng_and_distribution():
    first = make_sampler()
    first.update_distribution(["a", "b"], [0.4, 0.6], {"a": 0.2, "b": 0.8}, 0.2)
    first.sample(17)
    state = first.state_dict()
    expected = first.sample(100)

    restored = make_sampler(seed=1)
    restored.load_state_dict(state)
    assert restored.sample(100) == expected
    np.testing.assert_allclose(
        restored.final_probabilities, first.final_probabilities
    )


def test_sampler_loads_state_created_before_kl_constraint():
    sampler = make_sampler(mode="competence")
    sampler.update_distribution(
        ["a", "b"], [0.5, 0.5], {"a": 0.2, "b": 0.8}, 0.2
    )
    old_state = sampler.state_dict()
    for key in (
        "unconstrained_probabilities",
        "candidate_distribution_kl",
        "distribution_kl",
        "kl_limited",
    ):
        old_state.pop(key)

    restored = make_sampler(mode="competence")
    restored.load_state_dict(old_state)
    np.testing.assert_allclose(
        restored.unconstrained_probabilities,
        restored.final_probabilities,
    )
    assert restored.distribution_kl == 0.0
    assert restored.kl_limited is False


def test_seeded_sampling_smoke_matches_theoretical_distribution():
    sampler = make_sampler()
    ids = ["e0", "e1", "e2"]
    sampler.update_distribution(
        ids,
        [0.1, 0.2, 0.7],
        {"e0": 0.0, "e1": 0.2, "e2": 0.5},
        0.0,
    )
    samples = sampler.sample(10000)
    empirical = np.asarray([samples.count(item) / len(samples) for item in ids])
    np.testing.assert_allclose(empirical, sampler.final_probabilities, atol=0.02)


def test_single_opponent_and_tiny_temperature_are_stable():
    single = make_sampler(temperature=1e-12)
    single.update_distribution(["only"], [1.0], {"only": 1e9}, 0.5)
    np.testing.assert_array_equal(single.final_probabilities, [1.0])
    assert single.sample(4) == ["only"] * 4


def test_rho_schedules():
    assert rho_at_progress(0.5, schedule="linear", initial=0.4, final=0.0) == pytest.approx(0.2)
    assert rho_at_progress(0.5, schedule="cosine", initial=0.4, final=0.0) == pytest.approx(0.2)
    assert rho_at_progress(0.9, schedule="constant", initial=0.4, final=0.0) == pytest.approx(0.4)


def test_training_manager_roundtrip_and_evader_competence(tmp_path):
    config = {
        "mode": "hybrid",
        "competence": {
            "sr_weight": 0.7,
            "evader_goal_weight": 0.7,
            "target_competence": 0.8,
            "region_center": 0.6,
            "region_width": 0.3,
            "progress_weight": 2.0,
            "progress_scale": 0.2,
            "forgetting_scale": 0.15,
        },
        "hybrid": {"rho_schedule": "linear", "rho_initial": 0.4, "rho_final": 0.0},
        "apf_retention": {"enabled": False},
        "evaluation": {"interval_steps": 20},
    }
    manager = OpponentSamplingManager(
        config,
        player="evader",
        opponent_ids=["p0"],
        nash_probabilities=[1.0],
        total_steps=100,
        output_dir=tmp_path,
        seed=7,
    )
    manager.record_evaluation(
        20,
        {
            "p0": {
                "target_interception_rate": 0.2,
                "breach_rate": 0.4,
                "termination_rates": {"enemy_goal": 0.5},
            }
        },
    )
    restored = OpponentSamplingManager(
        config,
        player="evader",
        opponent_ids=["p0"],
        nash_probabilities=[1.0],
        total_steps=100,
        output_dir=tmp_path,
        seed=999,
    )
    details = restored.tracker.get_details(["p0"])["p0"]
    for name in ("region_center", "region_width", "progress_weight",
                 "progress_scale", "forgetting_scale"):
        assert getattr(restored.tracker, name) == config["competence"][name]
        assert restored.tracker.state_dict()["config"][name] == config["competence"][name]
    assert details["raw_competence"] == pytest.approx(0.7 * 0.5 + 0.3 * 0.8)
    assert restored.last_evaluation_step == 20
    assert json.loads(restored.state_path.read_text())["version"] == 1


def test_amspbh_manager_uses_fixed_initial_win_rates_without_eval_segments(tmp_path):
    config = {
        "mode": "amspbh",
        "amspbh": {"gamma_h": 0.7, "eta_h": 2.0},
        "evaluation": {"interval_steps": 20},
    }
    manager = OpponentSamplingManager(
        config,
        player="pursuer",
        opponent_ids=["e0", "e1"],
        nash_probabilities=[0.99, 0.01],
        total_steps=100,
        output_dir=tmp_path,
        seed=7,
        initial_win_rates={"e0": 0.9, "e1": 0.1},
    )

    expected_challenges = np.asarray([0.1, 0.9]) ** 2
    expected = 0.7 * np.asarray([0.5, 0.5]) + 0.3 * (
        expected_challenges / expected_challenges.sum()
    )
    np.testing.assert_allclose(manager.current_probabilities(), expected)
    assert manager.requires_competence_evaluation is False
    assert manager.next_boundary(0) == 100
    assert manager.needs_evaluation(20) is False


def test_tensorboard_records_only_final_training_probabilities(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter
    from psro.sampling.training_manager import write_opponent_probabilities

    log_dir = tmp_path / 'tensorboard'
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        write_opponent_probabilities(writer, ['e0', 'e1'], [.5, .5], 0)
        write_opponent_probabilities(writer, ['e0', 'e1'], [.5, .5], 100)
    events = EventAccumulator(str(log_dir)).Reload()
    probability = events.Scalars('OpponentSampling/Probability/e0')
    assert [event.step for event in probability] == [0, 100]
    assert [event.value for event in probability] == pytest.approx([.5, .5])
    assert set(events.Tags()['scalars']) == {
        'OpponentSampling/Probability/e0', 'OpponentSampling/Probability/e1',
    }


def test_competence_can_require_parent_evaluation_at_step_zero(tmp_path):
    manager = OpponentSamplingManager(
        {
            'mode': 'competence',
            'evaluation': {'evaluate_at_start': True, 'interval_steps': 20},
        },
        player='pursuer', opponent_ids=['e0', 'e1'],
        nash_probabilities=[.5, .5], total_steps=100,
        output_dir=tmp_path, seed=7,
    )
    assert manager.needs_evaluation(0)
    manager.record_evaluation(0, {
        'e0': {'success_rate': 1., 'target_interception_rate': 1.},
        'e1': {'success_rate': .5, 'target_interception_rate': .5},
    })
    assert not manager.needs_evaluation(0)
    assert manager.last_evaluation_step == 0
    assert manager.current_probabilities()[1] > manager.current_probabilities()[0]
