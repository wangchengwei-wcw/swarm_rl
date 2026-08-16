from __future__ import annotations

import json

import numpy as np

from psro.sampling import CompetenceTracker, HybridOpponentSampler


def main() -> None:
    opponent_ids = ["E0_APF", "E1", "E2"]
    nash = [0.1, 0.2, 0.7]
    tracker = CompetenceTracker(
        target_competence=0.8,
        ema_beta=0.85,
        forgetting_window=3,
        forgetting_weight=0.5,
    )
    tracker.update(opponent_ids, dict(zip(opponent_ids, [0.9, 0.6, 0.3])))
    sampler = HybridOpponentSampler(
        mode="hybrid",
        temperature=0.3,
        uniform_epsilon=0.1,
        rho_schedule="constant",
        rho_initial=0.4,
        rho_final=0.0,
        apf_retention_enabled=True,
        apf_opponent_id="E0_APF",
        apf_min_probability=0.1,
        seed=725,
    )
    sampler.update_distribution(
        opponent_ids, nash, tracker.get_scores(opponent_ids), progress=0.0
    )
    samples = sampler.sample(10000)
    empirical = np.asarray(
        [samples.count(opponent_id) / len(samples) for opponent_id in opponent_ids]
    )
    result = {
        opponent_id: {
            "nash_probability": float(sampler.nash_probabilities[index]),
            "competence_probability": float(
                sampler.competence_probabilities[index]
            ),
            "final_probability": float(sampler.final_probabilities[index]),
            "empirical_frequency": float(empirical[index]),
        }
        for index, opponent_id in enumerate(opponent_ids)
    }
    print(json.dumps(result, indent=2))
    if np.max(np.abs(empirical - sampler.final_probabilities)) >= 0.02:
        raise SystemExit("Empirical frequency differs from theory by at least 0.02")


if __name__ == "__main__":
    main()
