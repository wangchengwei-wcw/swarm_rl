from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from psro.core.opponent_sampler import OpponentSampler
from psro.core.payoff_matrix import PayoffMatrix
from psro.core.policy_pool import PolicyPool
from psro.core.policy_registry import StrategyMetadata
from psro.core.psro_state import PSROState
from psro.core.zero_sum_solver import solve_zero_sum_nash


def checkpoint_strategy(strategy_id: str, player: str, path: Path, round_idx: int = 0):
    path.write_bytes(b"frozen")
    return StrategyMetadata(
        strategy_id=strategy_id,
        player=player,
        strategy_type="checkpoint",
        checkpoint_path=str(path),
        round=round_idx,
        algorithm="test",
    )


def test_matching_pennies_nash():
    matrix = np.asarray([[1.0, -1.0], [-1.0, 1.0]])
    pursuer, evader, value = solve_zero_sum_nash(matrix)
    np.testing.assert_allclose(pursuer, [0.5, 0.5], atol=1e-8)
    np.testing.assert_allclose(evader, [0.5, 0.5], atol=1e-8)
    assert value == pytest.approx(0.0, abs=1e-8)


def test_pure_strategy_nash():
    matrix = np.asarray([[1.0, 1.0], [0.0, 0.0]])
    pursuer, evader, value = solve_zero_sum_nash(matrix)
    np.testing.assert_allclose(pursuer, [1.0, 0.0], atol=1e-8)
    assert evader.sum() == pytest.approx(1.0)
    assert value == pytest.approx(1.0)


def test_policy_pool_roundtrip_preserves_frozen_parent(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "p0.pt"
    checkpoint.parent.mkdir()
    pool = PolicyPool("pursuer")
    pool.add_strategy(checkpoint_strategy("pursuer_000", "pursuer", checkpoint))
    pool_path = tmp_path / "pursuer_pool.json"
    pool.save(pool_path)

    loaded = PolicyPool.load(pool_path)
    strategy = loaded.get_strategy("pursuer_000")
    assert strategy.is_frozen
    assert Path(strategy.checkpoint_path) == checkpoint.resolve()
    with pytest.raises(ValueError, match="Duplicate"):
        loaded.add_strategy(strategy)


def test_payoff_matrix_incremental_alignment_and_roundtrip(tmp_path):
    matrix = PayoffMatrix(["p0"], ["e0"])
    assert matrix.missing_pairs() == [("p0", "e0")]
    matrix.set_result("p0", "e0", 0.25, {"num_episodes": 50})
    matrix.align(["p0", "p1"], ["e0", "e1"])
    assert matrix.shape == (2, 2)
    assert set(matrix.missing_pairs()) == {("p0", "e1"), ("p1", "e0"), ("p1", "e1")}
    matrix.set_result("p1", "e0", -0.1)
    matrix.set_result("p0", "e1", 0.4)
    matrix.set_result("p1", "e1", 0.0)
    assert matrix.is_complete()

    matrix_path = tmp_path / "payoff_matrix.json"
    stats_path = tmp_path / "payoff_stats.json"
    matrix.save(matrix_path, stats_path)
    loaded = PayoffMatrix.load(matrix_path, stats_path)
    np.testing.assert_allclose(loaded.values, matrix.values)
    assert loaded.pursuer_ids == ["p0", "p1"]
    assert loaded.evader_ids == ["e0", "e1"]


def test_payoff_sign_is_zero_sum():
    def payoff(captured: int, breached: int, targets: int) -> float:
        return -1.0 if breached > 0 else captured / targets

    assert payoff(0, 0, 3) == pytest.approx(0.0)
    assert payoff(1, 0, 3) == pytest.approx(1.0 / 3.0)
    assert payoff(2, 0, 3) == pytest.approx(2.0 / 3.0)
    assert payoff(3, 0, 3) == pytest.approx(1.0)
    assert payoff(2, 1, 3) == pytest.approx(-1.0)
    assert payoff(0, 1, 3) + -payoff(0, 1, 3) == pytest.approx(0.0)


def test_opponent_sampling_is_seeded_and_matches_distribution():
    ids = ["a", "b", "c"]
    probs = np.asarray([0.2, 0.3, 0.5])
    first = OpponentSampler(seed=725)
    second = OpponentSampler(seed=725)
    assert first.sample(ids, probs, 1000) == second.sample(ids, probs, 1000)
    first.sample(ids, probs, 99000)
    np.testing.assert_allclose(
        first.observed_probabilities(ids), probs, atol=0.005, rtol=0.0
    )


def test_opponent_sampling_rejects_invalid_probabilities():
    sampler = OpponentSampler(seed=1)
    with pytest.raises(ValueError, match="sum to 1"):
        sampler.sample(["a", "b"], [0.2, 0.2], 1)
    with pytest.raises(ValueError, match="non-negative"):
        sampler.sample(["a", "b"], [1.1, -0.1], 1)


def test_state_roundtrip(tmp_path):
    state = PSROState(
        run_name="test",
        current_round=1,
        phase="meta_solved",
        pursuer_meta_strategy=[0.6, 0.4],
        evader_meta_strategy=[0.5, 0.5],
        game_value=0.1,
        seed=725,
    )
    path = tmp_path / "state.json"
    state.save(path)
    loaded = PSROState.load(path)
    assert loaded == state
    assert json.loads(path.read_text())["version"] == 1
