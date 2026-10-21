from __future__ import annotations

import json
import shutil
import stat
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..core.config import pursuer_training_steps, validate_vanilla_psro_config
from ..core.payoff_matrix import PayoffMatrix
from ..core.policy_pool import PolicyPool
from ..core.policy_registry import StrategyMetadata
from ..core.psro_state import PSROState
from ..core.zero_sum_solver import solve_zero_sum_nash
from ..evaluation.payoff_evaluator import PayoffEvaluator
from ..training.oracle_trainer import OracleTrainer


def _make_read_only(path: Path) -> None:
    path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


class VanillaPSROManager:
    def __init__(self, config: dict, run_dir: str | Path) -> None:
        validate_vanilla_psro_config(config)
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.state_path = self.run_dir / "state.json"
        self.pursuer_pool_path = self.run_dir / "pursuer_pool.json"
        self.evader_pool_path = self.run_dir / "evader_pool.json"
        self.matrix_path = self.run_dir / "payoff_matrix.npy"
        self.stats_path = self.run_dir / "payoff_stats.json"
        self.evaluator = PayoffEvaluator(config, self.run_dir)
        self.oracle = OracleTrainer(config, self.run_dir)
        self.pursuer_pool = PolicyPool("pursuer")
        self.evader_pool = PolicyPool("evader")
        self.payoff_matrix = PayoffMatrix()
        self.state = PSROState(
            run_name=self.run_dir.name,
            config_path=str(config["_config_path"]),
            seed=int(config["psro"]["seed"]),
        )

    def _save_source_snapshot(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        snapshot_root = self.run_dir / "source_snapshot"
        source_files = (
            Path("envs/offline_terrain.py"),
            Path("envs/swarm_interception.py"),
            Path("psro/envs/psro_swarm_interception.py"),
        )
        for relative_path in source_files:
            source_path = project_root / relative_path
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Training source snapshot file not found: {source_path}"
                )
            destination = snapshot_root / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            _make_read_only(destination)

    def _bootstrap_enabled(self) -> bool:
        return bool(self.config.get("bootstrap_pursuer", {}).get("enabled", False))

    def _register_initial_evader(self) -> None:
        initial = self.config["initial_policies"]
        self.evader_pool.add_strategy(
            StrategyMetadata(
                strategy_id="evader_000_apf",
                player="evader",
                strategy_type="rule_based",
                controller="apf",
                controller_config=dict(initial.get("evader_controller_config", {})),
                round=0,
                algorithm="APF-PhysX",
                extra={"physical_dynamics": True},
            )
        )

    def _register_initial_pursuer(
        self,
        checkpoint_source: str | Path,
        config_source: str | Path,
        *,
        bootstrap_adapted: bool,
    ) -> None:
        p0_dir = self.run_dir / "policies" / "pursuer_000"
        p0_dir.mkdir(parents=True, exist_ok=True)
        p0_checkpoint = p0_dir / "checkpoint.pt"
        p0_config = p0_dir / "agent.yaml"
        if not p0_checkpoint.exists():
            shutil.copy2(checkpoint_source, p0_checkpoint)
        if not p0_config.exists():
            shutil.copy2(config_source, p0_config)
        _make_read_only(p0_checkpoint)
        _make_read_only(p0_config)
        if "pursuer_000" not in self.pursuer_pool.get_strategy_ids():
            self.pursuer_pool.add_strategy(
                StrategyMetadata(
                    strategy_id="pursuer_000",
                    player="pursuer",
                    strategy_type="checkpoint",
                    checkpoint_path=str(p0_checkpoint),
                    config_path=str(p0_config),
                    round=0,
                    algorithm="ADTD-IPPO",
                    extra={
                        "physical_apf_adapted": bootstrap_adapted,
                        "bootstrap_parent_checkpoint": str(
                            self.config["initial_policies"]["pursuer_checkpoint"]
                        ),
                    },
                )
            )

    def _initialize_bootstrap(self, config_snapshot: Path) -> None:
        initial = self.config["initial_policies"]
        bootstrap_cfg = self.config["bootstrap_pursuer"]
        bootstrap_dir = self.run_dir / "bootstrap"
        bootstrap_dir.mkdir(parents=True, exist_ok=True)
        seed_checkpoint = bootstrap_dir / "seed_checkpoint.pt"
        seed_config = bootstrap_dir / "seed_agent.yaml"
        for source, destination in (
            (initial["pursuer_checkpoint"], seed_checkpoint),
            (initial["pursuer_config"], seed_config),
            (config_snapshot, bootstrap_dir / "vanilla_psro.yaml"),
        ):
            if not destination.exists():
                shutil.copy2(source, destination)
            _make_read_only(destination)
        bootstrap_sources = bootstrap_dir / "source_snapshot"
        if not bootstrap_sources.exists():
            shutil.copytree(self.run_dir / "source_snapshot", bootstrap_sources)
        for path in bootstrap_sources.rglob("*"):
            if path.is_file():
                _make_read_only(path)
        self.state.phase = "bootstrap_pending"
        self.state.pending_round = {
            "bootstrap_seed_checkpoint": str(seed_checkpoint),
            "bootstrap_seed_config": str(seed_config),
        }
        reuse_checkpoint = bootstrap_cfg.get("reuse_checkpoint")
        reuse_config = bootstrap_cfg.get("reuse_config")
        if reuse_checkpoint and reuse_config:
            reused_checkpoint = bootstrap_dir / "reused_checkpoint.pt"
            reused_config = bootstrap_dir / "reused_agent.yaml"
            for source, destination in (
                (reuse_checkpoint, reused_checkpoint),
                (reuse_config, reused_config),
            ):
                if not Path(source).is_file():
                    raise FileNotFoundError(
                        f"Reusable bootstrap file not found: {source}"
                    )
                shutil.copy2(source, destination)
                _make_read_only(destination)
            self.state.pending_round.update(
                {
                    "bootstrap_checkpoint": str(reused_checkpoint),
                    "bootstrap_checkpoint_config": str(reused_config),
                    "bootstrap_reused": True,
                }
            )
            self.state.phase = "bootstrap_trained"
            print(
                "[PSRO][Bootstrap] reusing the configured adapted pursuer; "
                "skipping bootstrap training",
                flush=True,
            )

    def initialize(self) -> None:
        if self.state_path.exists():
            raise FileExistsError(
                f"PSRO run already exists at {self.run_dir}; use --resume"
            )
        self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / "rounds").mkdir()
        (self.run_dir / "policies").mkdir()
        config_snapshot = self.run_dir / "vanilla_psro.yaml"
        effective_config = {
            key: value for key, value in self.config.items() if not key.startswith("_")
        }
        with config_snapshot.open("w", encoding="utf-8") as file:
            yaml.safe_dump(effective_config, file, sort_keys=False)
        self._save_source_snapshot()
        self.config["_config_path"] = str(config_snapshot)
        self.state.config_path = str(config_snapshot)

        initial = self.config["initial_policies"]
        for key in ("pursuer_checkpoint", "pursuer_config"):
            if not Path(initial[key]).is_file():
                raise FileNotFoundError(f"Initial policy {key} not found: {initial[key]}")
        self._register_initial_evader()
        if self._bootstrap_enabled():
            self._initialize_bootstrap(config_snapshot)
        else:
            self._register_initial_pursuer(
                initial["pursuer_checkpoint"],
                initial["pursuer_config"],
                bootstrap_adapted=False,
            )
        self.payoff_matrix.align(
            self.pursuer_pool.get_strategy_ids(),
            self.evader_pool.get_strategy_ids(),
        )
        self.save_state()

    def train_bootstrap_pursuer(self) -> str:
        if not self._bootstrap_enabled():
            raise RuntimeError("Pursuer bootstrap is disabled")
        pending = self.state.pending_round
        checkpoint = pending.get("bootstrap_checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            bootstrap_cfg = dict(self.config["bootstrap_pursuer"])
            bootstrap_cfg.pop("success_ema_early_stop", None)
            bootstrap_cfg.setdefault(
                "success_rate_early_stop",
                {
                    "enabled": True,
                    "threshold": float(bootstrap_cfg["min_success_rate"]),
                    "min_training_steps": 10000,
                },
            )
            bootstrap_cfg["seed"] = int(self.config["psro"]["seed"])
            bootstrap_cfg["opponent_sampling_enabled"] = False
            bootstrap_cfg["parent_config"] = pending["bootstrap_seed_config"]
            if bool(pending.get("bootstrap_retry_force_full_budget", False)):
                bootstrap_cfg["success_rate_early_stop"] = {"enabled": False}
                bootstrap_cfg["prefer_latest_checkpoint"] = True
                print(
                    "[PSRO][Bootstrap] retrying a rejected candidate to the "
                    "full configured training budget",
                    flush=True,
                )
            print(
                "[PSRO][Bootstrap] adapting the seed pursuer against "
                "the PhysX APF target",
                flush=True,
            )
            checkpoint = self.oracle.train_pursuer_best_response(
                opponent_pool=self.evader_pool,
                opponent_meta_strategy=[1.0],
                parent_checkpoint=pending["bootstrap_seed_checkpoint"],
                output_dir=self.run_dir / "bootstrap" / "pursuer_adaptation",
                config=bootstrap_cfg,
            )
            pending["bootstrap_checkpoint"] = checkpoint
            pending.pop("bootstrap_retry_force_full_budget", None)
            self.save_state()
        self.state.phase = "bootstrap_trained"
        self.save_state()
        return str(checkpoint)

    def register_bootstrap_pursuer(self) -> None:
        checkpoint = Path(self.state.pending_round["bootstrap_checkpoint"])
        trained_config = checkpoint.parent.parent / "params" / "agent.yaml"
        config_source = (
            Path(self.state.pending_round["bootstrap_checkpoint_config"])
            if self.state.pending_round.get("bootstrap_checkpoint_config")
            else trained_config
            if trained_config.is_file()
            else Path(self.state.pending_round["bootstrap_seed_config"])
        )
        self._register_initial_pursuer(
            checkpoint, config_source, bootstrap_adapted=True
        )
        self.payoff_matrix.align(
            self.pursuer_pool.get_strategy_ids(),
            self.evader_pool.get_strategy_ids(),
        )

    def evaluate_bootstrap_pursuer(self) -> None:
        pending = self.state.pending_round
        checkpoint = Path(pending["bootstrap_checkpoint"])
        trained_config = checkpoint.parent.parent / "params" / "agent.yaml"
        config_path = (
            Path(pending["bootstrap_checkpoint_config"])
            if pending.get("bootstrap_checkpoint_config")
            else trained_config
            if trained_config.is_file()
            else Path(pending["bootstrap_seed_config"])
        )
        candidate = StrategyMetadata(
            strategy_id="pursuer_000",
            player="pursuer",
            strategy_type="checkpoint",
            checkpoint_path=str(checkpoint),
            config_path=str(config_path),
            round=0,
            algorithm="ADTD-IPPO",
            extra={"physical_apf_adapted": True, "bootstrap_candidate": True},
        )
        result = self.evaluator.evaluate(
            candidate, self.evader_pool.get_strategy("evader_000_apf")
        )
        pending["bootstrap_evaluation"] = result
        pending["bootstrap_evaluated_checkpoint"] = str(checkpoint.resolve())
        self.state.phase = "bootstrap_evaluated"
        self.save_state()

    def validate_bootstrap_payoff(self) -> None:
        stats = dict(self.state.pending_round.get("bootstrap_evaluation", {}))
        if not stats:
            raise RuntimeError("Physical APF bootstrap evaluation is missing")
        success_rate = float(stats.get("success_rate", -1.0))
        threshold = float(self.config["bootstrap_pursuer"]["min_success_rate"])
        diagnostics = {
            "pursuer_id": "pursuer_000",
            "evader_id": "evader_000_apf",
            "physical_target_dynamics": True,
            "required_success_rate": threshold,
            "passed": success_rate >= threshold,
            "evaluation": stats,
        }
        diagnostics_path = (
            self.run_dir / "bootstrap" / "physical_apf_evaluation.json"
        )
        with diagnostics_path.open("w", encoding="utf-8") as file:
            json.dump(diagnostics, file, indent=2, ensure_ascii=False)
            file.write("\n")
        self.state.pending_round["bootstrap_success_rate"] = success_rate
        self.state.pending_round["bootstrap_min_success_rate"] = threshold
        self.save_state()
        if success_rate < threshold:
            raise RuntimeError(
                "Physical APF pursuer bootstrap did not pass the quality gate: "
                f"success_rate={success_rate:.4f} < required={threshold:.4f}. "
                f"Checkpoint and diagnostics are preserved in {self.run_dir / 'bootstrap'}"
            )
        print(
            f"[PSRO][Bootstrap] quality gate passed: success_rate="
            f"{success_rate:.4f} >= {threshold:.4f}",
            flush=True,
        )
        self.register_bootstrap_pursuer()
        self.payoff_matrix.set_result(
            "pursuer_000", "evader_000_apf", float(stats["payoff"]), stats
        )
        self.state.phase = "payoffs_complete"
        self.save_state()

    @classmethod
    def resume(cls, run_dir: str | Path, config: dict) -> "VanillaPSROManager":
        manager = cls(config, run_dir)
        manager.state = PSROState.load(manager.state_path)
        manager.pursuer_pool = PolicyPool.load(manager.pursuer_pool_path)
        manager.evader_pool = PolicyPool.load(manager.evader_pool_path)
        manager.payoff_matrix = PayoffMatrix.load(
            manager.matrix_path, manager.stats_path
        )
        manager.payoff_matrix.align(
            manager.pursuer_pool.get_strategy_ids(),
            manager.evader_pool.get_strategy_ids(),
        )
        manager._migrate_legacy_simultaneous_round()
        manager._invalidate_stale_bootstrap_evaluation()
        manager._prepare_failed_bootstrap_retry()
        return manager

    def _archive_bootstrap_evaluation_cache(self, label: str) -> None:
        evaluation_dir = (
            self.run_dir
            / "evaluations"
            / "pursuer_000_vs_evader_000_apf"
        )
        archived_dir = evaluation_dir.with_name(
            f"{evaluation_dir.name}.{label}"
        )
        if evaluation_dir.is_dir() and not archived_dir.exists():
            evaluation_dir.rename(archived_dir)
        diagnostics = self.run_dir / "bootstrap" / "physical_apf_evaluation.json"
        archived_diagnostics = diagnostics.with_name(
            f"physical_apf_evaluation.{label}.json"
        )
        if diagnostics.is_file() and not archived_diagnostics.exists():
            diagnostics.rename(archived_diagnostics)

    def _invalidate_stale_bootstrap_evaluation(self) -> None:
        """Discard cached seed files when the bootstrap checkpoint changed."""
        if self.state.phase != "bootstrap_evaluated":
            return
        pending = self.state.pending_round
        current = pending.get("bootstrap_checkpoint")
        evaluated = pending.get("bootstrap_evaluated_checkpoint")
        if evaluated is None:
            rejected = pending.get("bootstrap_rejected_evaluations", [])
            if rejected:
                evaluated = rejected[-1].get("checkpoint")
        if not current or not evaluated:
            return
        if Path(current).resolve() == Path(evaluated).resolve():
            return

        current_step = Path(current).stem.removeprefix("agent_")
        self._archive_bootstrap_evaluation_cache(
            f"stale_before_agent_{current_step}"
        )
        pending.pop("bootstrap_evaluation", None)
        pending.pop("bootstrap_evaluated_checkpoint", None)
        pending.pop("bootstrap_success_rate", None)
        pending.pop("bootstrap_min_success_rate", None)
        self.state.phase = "bootstrap_trained"
        self.save_state()
        print(
            "[PSRO][Bootstrap] cached payoff belongs to an older checkpoint; "
            f"reevaluating {Path(current).name}",
            flush=True,
        )

    def _prepare_failed_bootstrap_retry(self) -> None:
        """Resume a rejected early-stop candidate through the remaining budget."""
        if self.state.phase != "bootstrap_evaluated":
            return
        pending = self.state.pending_round
        evaluation = dict(pending.get("bootstrap_evaluation", {}))
        if not evaluation:
            return
        threshold = float(self.config["bootstrap_pursuer"]["min_success_rate"])
        if float(evaluation.get("success_rate", -1.0)) >= threshold:
            return

        adaptation_dir = self.run_dir / "bootstrap" / "pursuer_adaptation"
        numbered: list[tuple[int, Path]] = []
        for checkpoint in (adaptation_dir / "checkpoints").glob("agent_*.pt"):
            try:
                step = int(checkpoint.stem.removeprefix("agent_"))
            except ValueError:
                continue
            numbered.append((step, checkpoint))
        latest_step, latest_checkpoint = max(
            numbered, default=(0, None), key=lambda item: item[0]
        )
        total_steps = int(self.config["bootstrap_pursuer"]["training_steps"])
        if latest_checkpoint is None or latest_step >= total_steps:
            return

        rejected = pending.setdefault("bootstrap_rejected_evaluations", [])
        rejected.append(
            {
                "checkpoint": pending.get("bootstrap_checkpoint"),
                "training_step": latest_step,
                "evaluation": evaluation,
            }
        )
        self._archive_bootstrap_evaluation_cache(
            f"rejected_step_{latest_step}"
        )
        early_stop_status = adaptation_dir / "success_rate_early_stop.json"
        archived_status = early_stop_status.with_name(
            f"success_rate_early_stop.rejected_step_{latest_step}.json"
        )
        if early_stop_status.is_file() and not archived_status.exists():
            early_stop_status.rename(archived_status)

        pending.pop("bootstrap_checkpoint", None)
        pending.pop("bootstrap_evaluation", None)
        pending.pop("bootstrap_evaluated_checkpoint", None)
        pending.pop("bootstrap_success_rate", None)
        pending.pop("bootstrap_min_success_rate", None)
        pending["bootstrap_retry_force_full_budget"] = True
        self.state.phase = "bootstrap_pending"
        self.save_state()
        print(
            "[PSRO][Bootstrap] previous candidate failed the formal quality "
            f"gate; resuming agent_{latest_step}.pt to {total_steps} steps",
            flush=True,
        )

    def _migrate_legacy_simultaneous_round(self) -> None:
        """Archive a pursuer BR trained before the first learned evader existed."""
        pending = self.state.pending_round
        legacy_checkpoint = pending.get("new_pursuer_checkpoint")
        if (
            self.state.phase != "meta_solved"
            or not legacy_checkpoint
            or pending.get("new_evader_checkpoint")
        ):
            return
        round_idx = int(pending.get("round", self.state.current_round))
        round_dir = self.run_dir / "rounds" / f"round_{round_idx:03d}"
        old_dir = round_dir / "pursuer_oracle"
        archive_dir = round_dir / "pursuer_oracle_legacy_pre_evader"
        legacy_path = Path(legacy_checkpoint)
        if old_dir.exists() and not archive_dir.exists():
            old_dir.rename(archive_dir)
            try:
                legacy_path = archive_dir / legacy_path.relative_to(old_dir)
            except ValueError:
                pass
        pending["pursuer_ids_before_evader"] = pending.pop(
            "pursuer_ids", self.pursuer_pool.get_strategy_ids()
        )
        pending["evader_ids_before_evader"] = pending.pop(
            "evader_ids", self.evader_pool.get_strategy_ids()
        )
        pending["sigma_p_before_evader"] = pending.pop(
            "sigma_p_snapshot", self.state.pursuer_meta_strategy
        )
        pending["sigma_e_before_evader"] = pending.pop(
            "sigma_e_snapshot", self.state.evader_meta_strategy
        )
        pending.pop("new_pursuer_checkpoint", None)
        pending["legacy_pre_evader_pursuer_checkpoint"] = str(legacy_path)
        self.save_state()
        print(
            f"[PSRO][Migration] archived redundant pre-evader pursuer Oracle "
            f"at {archive_dir}",
            flush=True,
        )

    def evaluate_missing_payoffs(
        self, *, next_phase: str = "payoffs_complete"
    ) -> None:
        self.payoff_matrix.align(
            self.pursuer_pool.get_strategy_ids(),
            self.evader_pool.get_strategy_ids(),
        )
        missing_pairs = self.payoff_matrix.missing_pairs()
        print(
            f"[PSRO][Round {self.state.current_round}] payoff phase: "
            f"{len(missing_pairs)} missing cells in matrix "
            f"{self.payoff_matrix.shape}",
            flush=True,
        )
        for pair_index, (pursuer_id, evader_id) in enumerate(
            missing_pairs, start=1
        ):
            print(
                f"[PSRO][Payoff] cell {pair_index}/{len(missing_pairs)}: "
                f"{pursuer_id} vs {evader_id}",
                flush=True,
            )
            result = self.evaluator.evaluate(
                self.pursuer_pool.get_strategy(pursuer_id),
                self.evader_pool.get_strategy(evader_id),
            )
            self.payoff_matrix.set_result(
                pursuer_id, evader_id, result["payoff"], result
            )
            self.save_state()
        self.state.phase = next_phase
        self.save_state()

    def solve_meta_game(
        self,
        *,
        next_phase: str = "meta_solved",
        reset_pending: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if not self.payoff_matrix.is_complete():
            raise RuntimeError("Cannot solve an incomplete payoff matrix")
        print(
            f"[PSRO][Round {self.state.current_round}] solving zero-sum Nash "
            f"for matrix {self.payoff_matrix.shape}",
            flush=True,
        )
        sigma_p, sigma_e, value = solve_zero_sum_nash(
            self.payoff_matrix.values,
            tolerance=float(self.config["psro"].get("solver_tolerance", 1e-8)),
        )
        self.state.pursuer_meta_strategy = sigma_p.tolist()
        self.state.evader_meta_strategy = sigma_e.tolist()
        self.state.game_value = float(value)
        self.state.phase = next_phase
        if reset_pending:
            self.state.pending_round = {
                "round": self.state.current_round,
                "pursuer_ids_before_evader": self.pursuer_pool.get_strategy_ids(),
                "evader_ids_before_evader": self.evader_pool.get_strategy_ids(),
                "sigma_p_before_evader": sigma_p.tolist(),
                "sigma_e_before_evader": sigma_e.tolist(),
            }
        else:
            self.state.pending_round.update(
                {
                    "pursuer_ids_for_pursuer_oracle": (
                        self.pursuer_pool.get_strategy_ids()
                    ),
                    "evader_ids_for_pursuer_oracle": (
                        self.evader_pool.get_strategy_ids()
                    ),
                    "sigma_p_for_pursuer_oracle": sigma_p.tolist(),
                    "sigma_e_for_pursuer_oracle": sigma_e.tolist(),
                }
            )
        self.save_state()
        self._append_metrics()
        print(
            f"[PSRO][Round {self.state.current_round}] Nash solved: "
            f"value={value:.6f}, sigma_p={sigma_p.tolist()}, "
            f"sigma_e={sigma_e.tolist()}",
            flush=True,
        )
        return sigma_p, sigma_e, value

    def _latest_checkpoint(self, pool: PolicyPool) -> str | None:
        for strategy in reversed(pool.list_strategies()):
            if strategy.checkpoint_path:
                return strategy.checkpoint_path
        return None

    def _latest_checkpoint_strategy(
        self, pool: PolicyPool
    ) -> StrategyMetadata | None:
        for strategy in reversed(pool.list_strategies()):
            if strategy.checkpoint_path:
                return strategy
        return None

    def _amspbh_win_rates(
        self,
        *,
        player: str,
        strategy_id: str,
        opponent_ids: list[str],
    ) -> dict[str, float] | None:
        if (
            str(
                self.config.get("opponent_sampling", {}).get("mode", "nash")
            ).lower()
            != "amspbh"
        ):
            return None
        if player not in {"pursuer", "evader"}:
            raise ValueError("player must be pursuer or evader")

        win_rates: dict[str, float] = {}
        for opponent_id in opponent_ids:
            pursuer_id, evader_id = (
                (strategy_id, opponent_id)
                if player == "pursuer"
                else (opponent_id, strategy_id)
            )
            key = self.payoff_matrix.pair_key(pursuer_id, evader_id)
            stats = self.payoff_matrix.stats.get(key, {})
            if "success_rate" not in stats:
                raise RuntimeError(
                    f"AMSPBH requires success_rate for {key} before Oracle training"
                )
            pursuer_win_rate = float(stats["success_rate"])
            if not np.isfinite(pursuer_win_rate):
                raise RuntimeError(f"AMSPBH found non-finite success_rate for {key}")
            pursuer_win_rate = float(np.clip(pursuer_win_rate, 0.0, 1.0))
            win_rates[opponent_id] = (
                pursuer_win_rate if player == "pursuer" else 1.0 - pursuer_win_rate
            )
        return win_rates

    @staticmethod
    def _pool_subset(pool: PolicyPool, strategy_ids: list[str]) -> PolicyPool:
        return PolicyPool(
            pool.player,
            [pool.get_strategy(strategy_id) for strategy_id in strategy_ids],
        )

    def _oracle_configs(self, round_idx: int) -> tuple[dict, dict]:
        if self.config["oracle"].get("warm_start_mode", "latest") != "latest":
            raise ValueError("Vanilla baseline currently supports warm_start_mode: latest")
        pursuer_cfg = dict(self.config["oracle"]["pursuer"])
        evader_cfg = dict(self.config["oracle"]["evader"])
        base_seed = int(self.config["psro"]["seed"])
        pursuer_cfg["seed"] = base_seed + 2 * round_idx
        evader_cfg["seed"] = base_seed + 2 * round_idx + 1
        return pursuer_cfg, evader_cfg

    def train_evader_oracle(self) -> str:
        pending = self.state.pending_round
        if not pending:
            raise RuntimeError("Meta strategy snapshot is missing")
        round_idx = int(pending["round"])
        round_dir = self.run_dir / "rounds" / f"round_{round_idx:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        _, evader_cfg = self._oracle_configs(round_idx)
        parent_evader = self.evader_pool.list_strategies()[-1]
        amspbh_win_rates = self._amspbh_win_rates(
            player="evader",
            strategy_id=parent_evader.strategy_id,
            opponent_ids=self.pursuer_pool.get_strategy_ids(),
        )
        if amspbh_win_rates is not None:
            evader_cfg["amspbh_win_rates"] = amspbh_win_rates
        checkpoint = pending.get("new_evader_checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            print(
                f"[PSRO][Round {round_idx}] starting evader Oracle against "
                f"pursuer mixture {pending['sigma_p_before_evader']}",
                flush=True,
            )
            checkpoint = self.oracle.train_evader_best_response(
                opponent_pool=self.pursuer_pool,
                opponent_meta_strategy=pending["sigma_p_before_evader"],
                parent_checkpoint=self._latest_checkpoint(self.evader_pool),
                output_dir=round_dir / "evader_oracle",
                config=evader_cfg,
            )
            pending["new_evader_checkpoint"] = checkpoint
            self.save_state()
        else:
            print(
                f"[PSRO][Round {round_idx}] reusing completed evader Oracle: "
                f"{checkpoint}",
                flush=True,
            )
        self.state.phase = "evader_trained"
        self.save_state()
        return str(checkpoint)

    def register_new_evader(self) -> str:
        pending = self.state.pending_round
        strategy_round = int(pending["round"]) + 1
        strategy_id = f"evader_{strategy_round:03d}"
        policy_dir = self.run_dir / "policies" / strategy_id
        policy_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = policy_dir / "checkpoint.pt"
        if not checkpoint.exists():
            shutil.copy2(pending["new_evader_checkpoint"], checkpoint)
        _make_read_only(checkpoint)
        parent = next(
            (
                strategy
                for strategy in reversed(self.evader_pool.list_strategies())
                if strategy.checkpoint_path
            ),
            None,
        )
        if strategy_id not in self.evader_pool.get_strategy_ids():
            self.evader_pool.add_strategy(
                StrategyMetadata(
                    strategy_id=strategy_id,
                    player="evader",
                    strategy_type="checkpoint",
                    checkpoint_path=str(checkpoint),
                    round=strategy_round,
                    parent_strategy_id=parent.strategy_id if parent else None,
                    algorithm="ParameterSharing-PPO",
                    config_path=str(self.config["_config_path"]),
                )
            )
        self.payoff_matrix.align(
            self.pursuer_pool.get_strategy_ids(),
            self.evader_pool.get_strategy_ids(),
        )
        self.state.phase = "evader_registered"
        self.save_state()
        print(
            f"[PSRO][Round {pending['round']}] registered {strategy_id}; "
            "evaluating its payoff column before training the pursuer",
            flush=True,
        )
        return strategy_id

    def train_pursuer_oracle(self) -> str:
        pending = self.state.pending_round
        if not pending:
            raise RuntimeError("Post-evader meta strategy snapshot is missing")
        round_idx = int(pending["round"])
        round_dir = self.run_dir / "rounds" / f"round_{round_idx:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        pursuer_cfg, _ = self._oracle_configs(round_idx)
        parent_pursuer = self._latest_checkpoint_strategy(self.pursuer_pool)
        if parent_pursuer is None:
            raise RuntimeError("Pursuer Oracle requires a parent checkpoint")
        if not parent_pursuer.config_path:
            raise RuntimeError(
                f"Parent pursuer {parent_pursuer.strategy_id} has no agent config"
            )
        pursuer_cfg["parent_config"] = parent_pursuer.config_path
        # Use the full current pool so every sampling mode has the same budget,
        # including modes that train against a restricted subset of opponents.
        opponent_count = len(self.evader_pool)
        pursuer_cfg["training_steps"] = pursuer_training_steps(pursuer_cfg, opponent_count)
        print(
            f"[PSRO][Round {round_idx}] pursuer budget: "
            f"full_evader_pool={opponent_count} (including APF), "
            f"training_steps={pursuer_cfg['training_steps']}",
            flush=True,
        )
        sampling_mode = str(
            self.config.get("opponent_sampling", {}).get("mode", "nash")
        ).lower()
        if sampling_mode == "amspbh":
            opponent_ids = list(pending["evader_ids_before_evader"])
            opponent_pool = self._pool_subset(self.evader_pool, opponent_ids)
            opponent_meta_strategy = pending["sigma_e_before_evader"]
        else:
            opponent_pool = self.evader_pool
            opponent_ids = opponent_pool.get_strategy_ids()
            opponent_meta_strategy = pending["sigma_e_for_pursuer_oracle"]
        amspbh_win_rates = self._amspbh_win_rates(
            player="pursuer",
            strategy_id=parent_pursuer.strategy_id,
            opponent_ids=opponent_ids,
        )
        if amspbh_win_rates is not None:
            pursuer_cfg["amspbh_win_rates"] = amspbh_win_rates
        checkpoint = pending.get("new_pursuer_checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            print(
                f"[PSRO][Round {round_idx}] starting pursuer Oracle against "
                f"evader mixture {opponent_meta_strategy}",
                flush=True,
            )
            checkpoint = self.oracle.train_pursuer_best_response(
                opponent_pool=opponent_pool,
                opponent_meta_strategy=opponent_meta_strategy,
                parent_checkpoint=parent_pursuer.checkpoint_path,
                output_dir=round_dir / "pursuer_oracle",
                config=pursuer_cfg,
            )
            pending["new_pursuer_checkpoint"] = checkpoint
            self.save_state()
        else:
            print(
                f"[PSRO][Round {round_idx}] reusing completed pursuer Oracle: "
                f"{checkpoint}",
                flush=True,
            )
        self.state.phase = "pursuer_trained"
        self.save_state()
        return str(checkpoint)

    def register_new_pursuer(self) -> str:
        pending = self.state.pending_round
        strategy_round = int(pending["round"]) + 1
        pursuer_id = f"pursuer_{strategy_round:03d}"
        pursuer_dir = self.run_dir / "policies" / pursuer_id
        pursuer_dir.mkdir(parents=True, exist_ok=True)
        pursuer_checkpoint = pursuer_dir / "checkpoint.pt"
        if not pursuer_checkpoint.exists():
            shutil.copy2(pending["new_pursuer_checkpoint"], pursuer_checkpoint)
        parent_p = self.pursuer_pool.list_strategies()[-1]
        pursuer_config = pursuer_dir / "agent.yaml"
        trained_config = (
            Path(pending["new_pursuer_checkpoint"]).parent.parent
            / "params"
            / "agent.yaml"
        )
        if not pursuer_config.exists():
            shutil.copy2(
                trained_config if trained_config.exists() else parent_p.config_path,
                pursuer_config,
            )
        for path in (pursuer_checkpoint, pursuer_config):
            _make_read_only(path)

        if pursuer_id not in self.pursuer_pool.get_strategy_ids():
            self.pursuer_pool.add_strategy(
                StrategyMetadata(
                    strategy_id=pursuer_id,
                    player="pursuer",
                    strategy_type="checkpoint",
                    checkpoint_path=str(pursuer_checkpoint),
                    config_path=str(pursuer_config),
                    round=strategy_round,
                    parent_strategy_id=parent_p.strategy_id,
                    algorithm="ADTD-IPPO",
                )
            )
        self.payoff_matrix.align(
            self.pursuer_pool.get_strategy_ids(),
            self.evader_pool.get_strategy_ids(),
        )
        self.state.phase = "pursuer_registered"
        self.save_state()
        print(
            f"[PSRO][Round {pending['round']}] registered {pursuer_id}",
            flush=True,
        )
        return pursuer_id

    def run_round(self, round_idx: int) -> None:
        if self.state.current_round != round_idx:
            raise ValueError(
                f"State expects round {self.state.current_round}, got {round_idx}"
            )
        print(
            f"\n[PSRO] ===== round {round_idx} starting "
            f"(resume phase: {self.state.phase}) =====",
            flush=True,
        )
        if self.state.phase == "bootstrap_pending":
            self.train_bootstrap_pursuer()
        if self.state.phase == "bootstrap_trained":
            self.evaluate_bootstrap_pursuer()
        if self.state.phase == "bootstrap_evaluated":
            self.validate_bootstrap_payoff()
        if self.state.phase == "initialized":
            self.evaluate_missing_payoffs()
        if self.state.phase == "payoffs_complete":
            self.solve_meta_game()
        if self.state.phase == "meta_solved":
            self.train_evader_oracle()
        if self.state.phase == "evader_trained":
            self.register_new_evader()
        if self.state.phase == "evader_registered":
            self.evaluate_missing_payoffs(next_phase="evader_payoffs_complete")
        if self.state.phase == "evader_payoffs_complete":
            self.solve_meta_game(
                next_phase="evader_meta_solved", reset_pending=False
            )
        if self.state.phase == "evader_meta_solved":
            self.train_pursuer_oracle()
        if self.state.phase == "pursuer_trained":
            self.register_new_pursuer()
        if self.state.phase == "pursuer_registered":
            self.evaluate_missing_payoffs(next_phase="pursuer_payoffs_complete")
        if self.state.phase == "pursuer_payoffs_complete":
            snapshot = dict(self.state.pending_round)
            old_p_count = len(snapshot["pursuer_ids_before_evader"])
            new_evader_col = self.payoff_matrix.values[:old_p_count, -1]
            new_pursuer_row = self.payoff_matrix.values[
                -1, : len(snapshot["evader_ids_for_pursuer_oracle"])
            ]
            pursuer_br_payoff = float(
                new_pursuer_row
                @ np.asarray(
                    snapshot["sigma_e_for_pursuer_oracle"], dtype=np.float64
                )
            )
            evader_br_payoff = float(
                -np.asarray(
                    snapshot["sigma_p_before_evader"], dtype=np.float64
                )
                @ new_evader_col
            )
            self.state.pending_round["pursuer_br_payoff"] = pursuer_br_payoff
            self.state.pending_round["evader_br_payoff"] = evader_br_payoff
            self.save_state()
            self.solve_meta_game(
                next_phase="round_meta_solved", reset_pending=False
            )
        if self.state.phase == "round_meta_solved":
            snapshot = dict(self.state.pending_round)
            pursuer_br_payoff = float(snapshot["pursuer_br_payoff"])
            evader_br_payoff = float(snapshot["evader_br_payoff"])
            self._append_oracle_metrics(
                round_idx, pursuer_br_payoff, evader_br_payoff, snapshot
            )
            self.state.history.append(
                {
                    "round": round_idx,
                    "pursuer_ids": self.pursuer_pool.get_strategy_ids(),
                    "evader_ids": self.evader_pool.get_strategy_ids(),
                    "pursuer_meta_strategy": self.state.pursuer_meta_strategy,
                    "evader_meta_strategy": self.state.evader_meta_strategy,
                    "game_value": self.state.game_value,
                    "pursuer_br_payoff": pursuer_br_payoff,
                    "evader_br_payoff": evader_br_payoff,
                }
            )
            self.state.current_round = round_idx + 1
            self.state.phase = "payoffs_complete"
            self.state.pending_round = {}
            self.save_state()
        self.print_summary()

    def save_state(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.pursuer_pool.save(self.pursuer_pool_path)
        self.evader_pool.save(self.evader_pool_path)
        self.payoff_matrix.save(self.matrix_path, self.stats_path)
        self.state.save(self.state_path)

    def _append_metrics(self) -> None:
        if self.state.game_value is None:
            return
        record: dict[str, Any] = {
            "PSRO/Round": self.state.current_round,
            "PSRO/Num_Pursuer_Strategies": len(self.pursuer_pool),
            "PSRO/Num_Evader_Strategies": len(self.evader_pool),
            "PSRO/Game_Value": self.state.game_value,
        }
        for strategy_id, probability in zip(
            self.pursuer_pool.get_strategy_ids(),
            self.state.pursuer_meta_strategy,
        ):
            record[f"PSRO/Pursuer_Meta_Strategy/{strategy_id}"] = probability
        for strategy_id, probability in zip(
            self.evader_pool.get_strategy_ids(),
            self.state.evader_meta_strategy,
        ):
            record[f"PSRO/Evader_Meta_Strategy/{strategy_id}"] = probability
        for row, pursuer_id in enumerate(self.pursuer_pool.get_strategy_ids()):
            for col, evader_id in enumerate(self.evader_pool.get_strategy_ids()):
                record[
                    f"PSRO/Payoff_Matrix/{pursuer_id}_vs_{evader_id}"
                ] = float(self.payoff_matrix.values[row, col])
        with (self.run_dir / "psro_metrics.jsonl").open(
            "a", encoding="utf-8"
        ) as file:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _append_oracle_metrics(
        self,
        round_idx: int,
        pursuer_br_payoff: float,
        evader_br_payoff: float,
        snapshot: dict[str, Any],
    ) -> None:
        record: dict[str, Any] = {
            "PSRO/Round": round_idx,
            "PSRO/Oracle/Pursuer_BR_Payoff": pursuer_br_payoff,
            "PSRO/Oracle/Evader_BR_Payoff": evader_br_payoff,
            "PSRO/Oracle/Pursuer_Training_Return": pursuer_br_payoff,
            "PSRO/Oracle/Evader_Training_Return": evader_br_payoff,
        }
        round_dir = self.run_dir / "rounds" / f"round_{round_idx:03d}"
        pursuer_sampling_path = round_dir / "pursuer_oracle" / "psro_sampling.json"
        if pursuer_sampling_path.exists():
            with pursuer_sampling_path.open("r", encoding="utf-8") as file:
                pursuer_sampling = json.load(file)
            for strategy_id, probability in pursuer_sampling.get(
                "observed", {}
            ).items():
                record[
                    f"PSRO/Sampling/Observed/PursuerOracle/{strategy_id}"
                ] = float(probability)
        evader_metrics_path = round_dir / "evader_oracle" / "oracle_metrics.json"
        if evader_metrics_path.exists():
            with evader_metrics_path.open("r", encoding="utf-8") as file:
                evader_metrics = json.load(file)
            training_return = evader_metrics.get("training_return")
            if training_return is not None:
                record["PSRO/Oracle/Evader_Training_Return"] = float(
                    training_return
                )
            for strategy_id, probability in evader_metrics.get(
                "sampling_observed", {}
            ).items():
                record[
                    f"PSRO/Sampling/Observed/EvaderOracle/{strategy_id}"
                ] = float(probability)
        for strategy_id, probability in zip(
            snapshot["evader_ids_for_pursuer_oracle"],
            snapshot["sigma_e_for_pursuer_oracle"],
        ):
            record[f"PSRO/Sampling/Expected/PursuerOracle/{strategy_id}"] = probability
        for strategy_id, probability in zip(
            snapshot["pursuer_ids_before_evader"],
            snapshot["sigma_p_before_evader"],
        ):
            record[f"PSRO/Sampling/Expected/EvaderOracle/{strategy_id}"] = probability
        with (self.run_dir / "psro_metrics.jsonl").open(
            "a", encoding="utf-8"
        ) as file:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def print_summary(self) -> None:
        print(f"\nRound {self.state.current_round}")
        print("Pursuer pool:", ", ".join(self.pursuer_pool.get_strategy_ids()))
        print("Evader pool: ", ", ".join(self.evader_pool.get_strategy_ids()))
        print("\nPayoff matrix:")
        header = " " * 16 + " ".join(f"{uid:>14}" for uid in self.evader_pool.get_strategy_ids())
        print(header)
        for uid, row in zip(self.pursuer_pool.get_strategy_ids(), self.payoff_matrix.values):
            print(f"{uid:>14}  " + " ".join(f"{value:>14.5f}" for value in row))
        print("\nPursuer Nash:", self.state.pursuer_meta_strategy)
        print("Evader Nash: ", self.state.evader_meta_strategy)
        print("Game value:  ", self.state.game_value)
