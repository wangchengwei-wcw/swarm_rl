from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..core.config import opponent_evaluation_interval
from .competence_tracker import CompetenceTracker
from .opponent_sampler import HybridOpponentSampler


def write_opponent_probabilities(
    writer,
    opponent_ids: Sequence[str],
    probabilities: Sequence[float],
    step: int,
) -> None:
    """Write the active opponent distribution through a trainer's writer."""
    if len(opponent_ids) != len(probabilities):
        raise ValueError("opponent_ids and probabilities must have equal length")
    for opponent_id, probability in zip(opponent_ids, probabilities):
        writer.add_scalar(
            f"OpponentSampling/Probability/{opponent_id}",
            float(probability),
            int(step),
        )
    writer.flush()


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
        pfsp_cfg = dict(self.config.get("pfsp", {}))
        retention_cfg = dict(self.config.get("apf_retention", {}))
        mode = str(self.config.get("mode", "nash")).lower()
        self.tracker = CompetenceTracker(
            target_competence=float(competence_cfg.get("target_competence", 0.8)),
            ema_beta=float(competence_cfg.get("ema_beta", 0.85)),
            trend_window=int(
                competence_cfg.get(
                    "trend_window",
                    # Compatibility with configurations frozen by older runs.
                    competence_cfg.get("forgetting_window", 3),
                )
            ),
            forgetting_weight=float(competence_cfg.get("forgetting_weight", 0.5)),
            neutral_competence=competence_cfg.get("neutral_competence"),
            **{
                name: competence_cfg[name]
                for name in (
                    "region_center", "region_width", "progress_weight",
                    "progress_scale", "forgetting_scale",
                )
                if name in competence_cfg
            },
        )
        self.sampler = HybridOpponentSampler(
            mode=mode,
            temperature=float(competence_cfg.get("temperature", 0.3)),
            uniform_epsilon=float(pfsp_cfg.get("uniform_epsilon", 0.0) if mode == "pfsp"
                                  else competence_cfg.get("uniform_epsilon", 0.1)),
            max_distribution_kl=(pfsp_cfg.get("max_distribution_kl") if mode == "pfsp"
                                 else competence_cfg.get("max_distribution_kl", 0.05)),
            hedge_gamma=float(amspbh_cfg.get("gamma_h", 0.7)),
            hedge_eta=float(amspbh_cfg.get("eta_h", 2.0)),
            pfsp_variant=str(pfsp_cfg.get("variant", "hard")),
            pfsp_power=float(pfsp_cfg.get("hard_power", 2.0)),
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
        self.evaluate_at_start = bool(evaluation_cfg.get("evaluate_at_start", False))
        self.eval_interval = opponent_evaluation_interval(self.config)
        self._initial_distribution_frozen = False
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
        return self.mode in {"competence", "hybrid", "pfsp"}

    @property
    def initial_evaluation_only(self) -> bool:
        return self.requires_competence_evaluation and self.eval_interval is None

    def next_boundary(self, completed_steps: int) -> int:
        if not self.requires_competence_evaluation or self.eval_interval is None:
            return self.total_steps
        return min(
            ((int(completed_steps) // self.eval_interval) + 1) * self.eval_interval,
            self.total_steps,
        )

    def needs_evaluation(self, step: int) -> bool:
        step = int(step)
        if self.initial_evaluation_only:
            return self.last_evaluation_step is None
        return (
            self.requires_competence_evaluation
            and (step > 0 or (step == 0 and self.evaluate_at_start))
            and self.last_evaluation_step != step
        )

    def update_distribution(self, step: int) -> dict[str, float]:
        if self._initial_distribution_frozen:
            return dict(zip(self.opponent_ids, self.current_probabilities()))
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
    ) -> dict:
        if self.initial_evaluation_only and (int(step) != 0 or self._initial_distribution_frozen):
            raise ValueError("interval_steps: null permits only the initial evaluation at step 0")
        if self.mode == "pfsp":
            rates = {}
            for opponent_id in self.opponent_ids:
                values = stats.get(opponent_id, {})
                value = (values.get("success_rate") if self.player == "pursuer"
                         else values.get("termination_rates", {}).get("enemy_goal"))
                if value is None or not np.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                    raise ValueError(f"Missing or invalid PFSP win rate for {opponent_id}")
                rates[opponent_id] = float(value)
            self.win_rates = rates
        raw = self._raw_competence(stats)
        self.tracker.update(self.opponent_ids, raw)
        self.latest_evaluation = deepcopy(dict(stats))
        self.last_evaluation_step = int(step)
        self.update_distribution(step)
        self._initial_distribution_frozen = self.initial_evaluation_only
        record = self.build_record(step, empirical_frequencies)
        self._append_record(record)
        self.last_logged_step = int(step)
        self.save()
        return record

    def record_current_distribution(
        self,
        step: int,
    ) -> None:
        if self.last_logged_step == int(step):
            return
        self.update_distribution(step)
        record = self.build_record(step)
        self._append_record(record)
        self.last_logged_step = int(step)
        self.save()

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
            elif self.mode == "pfsp":
                values.update({
                    "pfsp_win_rate": float(self.win_rates[opponent_id]),
                    "pfsp_probability": float(self.sampler.pfsp_probabilities[index]),
                })
            opponents[opponent_id] = values
        return {
            "step": int(step),
            "player": self.player,
            "mode": self.mode,
            **({"pfsp_variant": self.sampler.pfsp_variant} if self.mode == "pfsp" else {}),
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

    def state_dict(self) -> dict:
        return {
            "version": self.VERSION,
            "player": self.player,
            "opponent_ids": list(self.opponent_ids),
            "nash_probabilities": list(self.nash_probabilities),
            "total_steps": self.total_steps,
            "initial_distribution_frozen": self._initial_distribution_frozen,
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
        if (self.initial_evaluation_only and not pool_changed
                and state.get("last_evaluation_step") not in (None, 0)):
            raise ValueError(
                "interval_steps: null requires a new Oracle output directory; "
                "the saved state already contains later evaluations"
            )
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
            if self.initial_evaluation_only and not pool_changed:
                raise
        else:
            # Restore the actual probabilities, including the first KL-limited
            # update. Recomputing could change hybrid rho or apply another jump.
            self._initial_distribution_frozen = (
                self.initial_evaluation_only and not pool_changed
                and self.last_evaluation_step == 0
            )
