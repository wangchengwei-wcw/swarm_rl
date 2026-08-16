from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

from ..core.policy_registry import StrategyMetadata
from .payoff_evaluator import PayoffEvaluator


class CompetenceEvaluator:
    """Evaluate a live Oracle checkpoint separately against every opponent."""

    def __init__(self, config: dict, output_dir: str | Path) -> None:
        sampling_cfg = config.get("opponent_sampling", {})
        evaluation_cfg = sampling_cfg.get("evaluation", {})
        evaluator_config = deepcopy(config)
        evaluator_config["payoff"]["episodes_per_pair"] = int(
            evaluation_cfg.get("episodes_per_opponent", 100)
        )
        fixed_seed_file = evaluation_cfg.get("fixed_seed_file")
        if fixed_seed_file:
            evaluator_config["payoff"]["fixed_seed_file"] = fixed_seed_file
        self.config = evaluator_config
        self.output_dir = Path(output_dir)

    def evaluate_pursuer(
        self,
        candidate: StrategyMetadata,
        opponents: Sequence[StrategyMetadata],
        step: int,
    ) -> dict[str, dict[str, Any]]:
        evaluator = PayoffEvaluator(
            self.config,
            self.output_dir / "opponent_sampling" / "competence_eval" / f"step_{step:09d}",
        )
        return {
            opponent.strategy_id: evaluator.evaluate(candidate, opponent)
            for opponent in opponents
        }

    def evaluate_evader(
        self,
        candidate: StrategyMetadata,
        opponents: Sequence[StrategyMetadata],
        step: int,
    ) -> dict[str, dict[str, Any]]:
        evaluator = PayoffEvaluator(
            self.config,
            self.output_dir / "opponent_sampling" / "competence_eval" / f"step_{step:09d}",
        )
        return {
            opponent.strategy_id: evaluator.evaluate(opponent, candidate)
            for opponent in opponents
        }
