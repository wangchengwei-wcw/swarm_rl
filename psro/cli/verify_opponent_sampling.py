from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from psro.core.opponent_sampler import OpponentSampler
from psro.core.policy_pool import PolicyPool
from psro.core.psro_state import PSROState


def verify(ids: list[str], probabilities: list[float], samples: int, seed: int):
    sampler = OpponentSampler(seed=seed)
    sampler.sample(ids, probabilities, samples)
    observed = sampler.observed_probabilities(ids)
    return {
        strategy_id: {
            "expected": float(expected),
            "observed": float(actual),
            "absolute_error": float(abs(expected - actual)),
        }
        for strategy_id, expected, actual in zip(ids, probabilities, observed)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PSRO Nash sampling.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=100000)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    state = PSROState.load(run_dir / "state.json")
    pursuer_pool = PolicyPool.load(run_dir / "pursuer_pool.json")
    evader_pool = PolicyPool.load(run_dir / "evader_pool.json")
    result = {
        "pursuer": verify(
            pursuer_pool.get_strategy_ids(),
            state.pursuer_meta_strategy,
            args.num_samples,
            state.seed,
        ),
        "evader": verify(
            evader_pool.get_strategy_ids(),
            state.evader_meta_strategy,
            args.num_samples,
            state.seed + 1,
        ),
    }
    print(json.dumps(result, indent=2))
    max_error = max(
        item["absolute_error"]
        for side in result.values()
        for item in side.values()
    )
    tolerance = max(0.01, 4.0 / np.sqrt(args.num_samples))
    if max_error > tolerance:
        raise SystemExit(
            f"Observed sampling error {max_error:.6f} exceeds tolerance {tolerance:.6f}"
        )


if __name__ == "__main__":
    main()
