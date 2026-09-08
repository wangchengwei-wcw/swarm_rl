from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from .competence_tracker import CompetenceTracker
from .opponent_sampler import HybridOpponentSampler


class OpponentSamplingManager:
    """Persistent competence state and opponent distribution for one Oracle."""

    VERSION = 1

    def __init__(
        self,
        config: Mapping,
        *,
        player: str,
        opponent_ids: Sequence[str],
        nash_probabilities: Sequence[float],
        total_steps: int,
        output_dir: str | Path,
        seed: int,
        initial_win_rates: Mapping[str, float] | None = None,
    ) -> None:
        if player not in {"pursuer", "evader"}:
            raise ValueError("player must be pursuer or evader")
        self.config = deepcopy(dict(config))
        self.player = player
        self.opponent_ids = list(opponent_ids)
        self.nash_probabilities = list(nash_probabilities)
        self.total_steps = int(total_steps)
        self.output_dir = Path(output_dir)
        self.storage_dir = self.output_dir / "opponent_sampling"
        self.state_path = self.storage_dir / "state.json"
        self.history_path = self.storage_dir / "updates.jsonl"
        competence_cfg = dict(self.config.get("competence", {}))
        hybrid_cfg = dict(self.config.get("hybrid", {}))
        amspbh_cfg = dict(self.config.get("amspbh", {}))
        retention_cfg = dict(self.config.get("apf_retention", {}))
        self.tracker = CompetenceTracker(
            target_competence=float(competence_cfg.get("target_competence", 0.8)),
            ema_beta=float(competence_cfg.get("ema_beta", 0.85)),
            forgetting_window=int(competence_cfg.get("forgetting_window", 3)),
            forgetting_weight=float(competence_cfg.get("forgetting_weight", 0.5)),
            neutral_competence=competence_cfg.get("neutral_competence"),
        )
        self.sampler = HybridOpponentSampler(
            mode=str(self.config.get("mode", "nash")),
            temperature=float(competence_cfg.get("temperature", 0.3)),
            uniform_epsilon=float(competence_cfg.get("uniform_epsilon", 0.1)),
            max_distribution_kl=competence_cfg.get(
                "max_distribution_kl", 0.05
            ),
            hedge_gamma=float(amspbh_cfg.get("gamma_h", 0.7)),
            hedge_eta=float(amspbh_cfg.get("eta_h", 2.0)),
            rho_schedule=str(hybrid_cfg.get("rho_schedule", "linear")),
            rho_initial=float(hybrid_cfg.get("rho_initial", 0.4)),
            rho_final=float(hybrid_cfg.get("rho_final", 0.0)),
            apf_retention_enabled=bool(retention_cfg.get("enabled", False)),
            apf_opponent_id=str(
                retention_cfg.get("opponent_id", "evader_000_apf")
            ),
            apf_min_probability=float(retention_cfg.get("min_probability", 0.1)),
            seed=seed,
        )
        evaluation_cfg = dict(self.config.get("evaluation", {}))
        self.eval_interval = int(evaluation_cfg.get("interval_steps", 20000))
        if self.eval_interval <= 0:
            raise ValueError("opponent_sampling.evaluation.interval_steps must be positive")
        self.last_evaluation_step: int | None = None
        self.last_logged_step: int | None = None
        self.latest_evaluation: dict[str, dict] = {}
        self.win_rates = {
            opponent_id: float((initial_win_rates or {}).get(opponent_id, 0.5))
            for opponent_id in self.opponent_ids
        }
        self.tracker.ensure_opponents(self.opponent_ids)
        if self.state_path.is_file():
            self.load()
        self.update_distribution(0 if self.last_evaluation_step is None else self.last_evaluation_step)

    @property
    def mode(self) -> str:
        return self.sampler.mode

    @property
    def requires_competence_evaluation(self) -> bool:
        return self.mode in {"competence", "hybrid"}

    def next_boundary(self, completed_steps: int) -> int:
        if not self.requires_competence_evaluation:
            return self.total_steps
        return min(
            ((int(completed_steps) // self.eval_interval) + 1) * self.eval_interval,
            self.total_steps,
        )

    def needs_evaluation(self, step: int) -> bool:
        return (
            self.requires_competence_evaluation
            and int(step) > 0
            and self.last_evaluation_step != int(step)
        )

    def update_distribution(self, step: int) -> dict[str, float]:
        progress = int(step) / max(self.total_steps, 1)
        return self.sampler.update_distribution(
            self.opponent_ids,
            self.nash_probabilities,
            self.tracker.get_scores(self.opponent_ids),
            progress,
            win_rates=self.win_rates,
        )

    def current_probabilities(self) -> list[float]:
        return self.sampler.final_probabilities.tolist()

    def _raw_competence(self, stats: Mapping[str, Mapping]) -> dict[str, float]:
        competence_cfg = dict(self.config.get("competence", {}))
        pursuer_weight = float(competence_cfg.get("sr_weight", 0.7))
        evader_weight = float(
            competence_cfg.get("evader_goal_weight", pursuer_weight)
        )
        raw = {}
        for opponent_id in self.opponent_ids:
            values = stats.get(opponent_id, {})
            interception = float(values.get("target_interception_rate", float("nan")))
            if self.player == "pursuer":
                success = float(values.get("success_rate", float("nan")))
                raw[opponent_id] = (
                    pursuer_weight * success
                    + (1.0 - pursuer_weight) * interception
                )
            else:
                goal_rate = float(
                    values.get("termination_rates", {}).get(
                        "enemy_goal", values.get("breach_rate", float("nan"))
                    )
                )
                raw[opponent_id] = (
                    evader_weight * goal_rate
                    + (1.0 - evader_weight) * (1.0 - interception)
                )
        return raw

    def record_evaluation(
        self,
        step: int,
        stats: Mapping[str, Mapping],
        *,
        empirical_frequencies: Mapping[str, float] | None = None,
        tensorboard_dir: str | Path | None = None,
    ) -> dict:
        raw = self._raw_competence(stats)
        self.tracker.update(self.opponent_ids, raw)
        self.latest_evaluation = deepcopy(dict(stats))
        self.last_evaluation_step = int(step)
        self.update_distribution(step)
        record = self.build_record(step, empirical_frequencies)
        self._append_record(record)
        self.last_logged_step = int(step)
        self.save()
        if tensorboard_dir is not None:
            self._write_tensorboard(record, tensorboard_dir)
        return record

    def record_current_distribution(
        self,
        step: int,
        *,
        tensorboard_dir: str | Path,
    ) -> None:
        if self.last_logged_step == int(step):
            return
        self.update_distribution(step)
        record = self.build_record(step)
        self._append_record(record)
        self.last_logged_step = int(step)
        self.save()
        self._write_tensorboard(record, tensorboard_dir)

    def build_record(
        self,
        step: int,
        empirical_frequencies: Mapping[str, float] | None = None,
    ) -> dict:
        details = self.tracker.get_details(self.opponent_ids)
        empirical_frequencies = dict(empirical_frequencies or {})
        opponents = {}
        for index, opponent_id in enumerate(self.opponent_ids):
            values = {
                "nash_probability": float(self.sampler.nash_probabilities[index]),
                "competence_probability": float(
                    self.sampler.competence_probabilities[index]
                ),
                "final_probability": float(self.sampler.final_probabilities[index]),
                **details[opponent_id],
                "empirical_frequency": float(
                    empirical_frequencies.get(opponent_id, 0.0)
                ),
            }
            if self.mode == "amspbh":
                values.update(
                    {
                        "amspbh_win_rate": float(self.win_rates[opponent_id]),
                        "amspbh_challenge": float(
                            1.0 - self.win_rates[opponent_id]
                        ),
                        "amspbh_probability": float(
                            self.sampler.amspbh_probabilities[index]
                        ),
                    }
                )
            opponents[opponent_id] = values
        return {
            "step": int(step),
            "player": self.player,
            "mode": self.mode,
            "rho": float(self.sampler.rho),
            "candidate_distribution_kl": float(
                self.sampler.candidate_distribution_kl
            ),
            "distribution_kl": float(self.sampler.distribution_kl),
            "kl_limited": bool(self.sampler.kl_limited),
            "opponents": opponents,
        }

    def _append_record(self, record: Mapping) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False))
            file.write("\n")
        snapshot_path = self.storage_dir / f"step_{int(record['step']):09d}.json"
        with snapshot_path.open("w", encoding="utf-8") as file:
            json.dump(record, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")

    @staticmethod
    def _write_tensorboard(record: Mapping, tensorboard_dir: str | Path) -> None:
        writer = SummaryWriter(log_dir=str(tensorboard_dir))
        step = int(record["step"])
        writer.add_scalar("opponent_sampling/rho", float(record["rho"]), step)
        writer.add_scalar(
            "opponent_sampling/candidate_distribution_kl",
            float(record["candidate_distribution_kl"]),
            step,
        )
        writer.add_scalar(
            "opponent_sampling/distribution_kl",
            float(record["distribution_kl"]),
            step,
        )
        writer.add_scalar(
            "opponent_sampling/kl_limited",
            float(record["kl_limited"]),
            step,
        )
        key_to_tag = {
            "nash_probability": "nash_probability",
            "competence_probability": "competence_probability",
            "amspbh_win_rate": "amspbh_win_rate",
            "amspbh_challenge": "amspbh_challenge",
            "amspbh_probability": "amspbh_probability",
            "final_probability": "final_probability",
            "raw_competence": "raw_competence",
            "ema_competence": "ema_competence",
            "deficit": "competence_deficit",
            "forgetting": "forgetting",
            "priority_score": "priority_score",
            "empirical_frequency": "empirical_frequency",
        }
        for opponent_id, values in record["opponents"].items():
            for key, tag in key_to_tag.items():
                if key not in values:
                    continue
                writer.add_scalar(
                    f"opponent_sampling/{tag}/{opponent_id}",
                    float(values[key]),
                    step,
                )
        writer.flush()
        writer.close()

    def state_dict(self) -> dict:
        return {
            "version": self.VERSION,
            "player": self.player,
            "opponent_ids": list(self.opponent_ids),
            "nash_probabilities": list(self.nash_probabilities),
            "total_steps": self.total_steps,
            "last_evaluation_step": self.last_evaluation_step,
            "last_logged_step": self.last_logged_step,
            "latest_evaluation": deepcopy(self.latest_evaluation),
            "win_rates": dict(self.win_rates),
            "tracker": self.tracker.state_dict(),
            "sampler": self.sampler.state_dict(),
        }

    def save(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=".state.", suffix=".tmp", dir=self.storage_dir
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(
                    self.state_dict(), file, indent=2, ensure_ascii=False, allow_nan=False
                )
                file.write("\n")
            os.replace(temporary, self.state_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load(self) -> None:
        with self.state_path.open("r", encoding="utf-8") as file:
            state = json.load(file)
        if int(state.get("version", -1)) != self.VERSION:
            raise ValueError(
                f"Unsupported opponent sampling state version: {state.get('version')}"
            )
        if state.get("player") != self.player:
            raise ValueError("Opponent sampling state belongs to the other player")
        pool_changed = list(state.get("opponent_ids", [])) != self.opponent_ids
        budget_changed = int(state.get("total_steps", self.total_steps)) != self.total_steps
        self.tracker.load_state_dict(state["tracker"])
        self.tracker.ensure_opponents(self.opponent_ids)
        self.last_evaluation_step = (
            None if pool_changed else state.get("last_evaluation_step")
        )
        self.last_logged_step = (
            None
            if pool_changed or budget_changed
            else state.get("last_logged_step")
        )
        self.latest_evaluation = deepcopy(state.get("latest_evaluation", {}))
        if not pool_changed:
            saved_win_rates = state.get("win_rates", self.win_rates)
            self.win_rates = {
                opponent_id: float(
                    saved_win_rates.get(opponent_id, self.win_rates[opponent_id])
                )
                for opponent_id in self.opponent_ids
            }
        # Preserve the random stream when possible. Distribution arrays are rebuilt
        # against the current pool and current Nash vector immediately afterwards.
        try:
            self.sampler.load_state_dict(state["sampler"])
        except ValueError:
            pass
