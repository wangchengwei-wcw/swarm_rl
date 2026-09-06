from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

from psro.core.policy_pool import PolicyPool
from psro.core.policy_registry import StrategyMetadata


def _select_strategy(
    pool: PolicyPool,
    requested: str,
    *,
    learned_only: bool = False,
) -> StrategyMetadata:
    strategies = pool.list_strategies()
    if learned_only:
        strategies = [
            strategy
            for strategy in strategies
            if strategy.strategy_type == "checkpoint"
        ]
    if requested in {"latest", "latest_learned"}:
        if not strategies:
            qualifier = " learned" if learned_only else ""
            raise ValueError(f"No{qualifier} {pool.player} strategies are available")
        return max(strategies, key=lambda strategy: (strategy.round, strategy.strategy_id))
    return pool.get_strategy(requested)


def _latest_evader_oracle_checkpoint(
    run_dir: Path,
) -> StrategyMetadata | None:
    """Describe the newest unregistered periodic evader Oracle checkpoint."""
    candidates: list[tuple[int, int, Path]] = []
    pattern = "rounds/round_*/evader_oracle/checkpoints/agent_*.pt"
    for checkpoint in run_dir.glob(pattern):
        try:
            round_index = int(checkpoint.parents[2].name.rsplit("_", 1)[1])
            training_step = int(checkpoint.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((round_index, training_step, checkpoint.resolve()))

    if candidates:
        round_index, training_step, checkpoint = max(
            candidates, key=lambda item: (item[0], item[1])
        )
    else:
        best_candidates: list[tuple[int, int, Path]] = []
        pattern = "rounds/round_*/evader_oracle/checkpoints/best_agent.pt"
        for checkpoint in run_dir.glob(pattern):
            try:
                round_index = int(
                    checkpoint.parents[2].name.rsplit("_", 1)[1]
                )
            except (IndexError, ValueError):
                continue
            best_candidates.append(
                (round_index, checkpoint.stat().st_mtime_ns, checkpoint.resolve())
            )
        if not best_candidates:
            return None
        round_index, _, checkpoint = max(
            best_candidates, key=lambda item: (item[0], item[1])
        )
        training_step = -1

    step_label = str(training_step) if training_step >= 0 else "best"
    return StrategyMetadata(
        strategy_id=f"evader_oracle_r{round_index:03d}_step_{step_label}",
        player="evader",
        strategy_type="checkpoint",
        round=round_index + 1,
        checkpoint_path=str(checkpoint),
        algorithm="ParameterSharing-PPO",
        extra={
            "unregistered_oracle_checkpoint": True,
            "oracle_round": round_index,
            "training_step": training_step,
        },
    )


def _latest_pursuer_oracle_checkpoint(
    run_dir: Path,
) -> StrategyMetadata | None:
    """Describe the newest unregistered periodic pursuer Oracle checkpoint."""
    candidates: list[tuple[int, int, Path]] = []
    pattern = "rounds/round_*/pursuer_oracle/checkpoints/agent_*.pt"
    for checkpoint in run_dir.glob(pattern):
        try:
            round_index = int(checkpoint.parents[2].name.rsplit("_", 1)[1])
            training_step = int(checkpoint.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((round_index, training_step, checkpoint.resolve()))

    if candidates:
        round_index, training_step, checkpoint = max(
            candidates, key=lambda item: (item[0], item[1])
        )
    else:
        best_candidates: list[tuple[int, int, Path]] = []
        pattern = "rounds/round_*/pursuer_oracle/checkpoints/best_agent.pt"
        for checkpoint in run_dir.glob(pattern):
            try:
                round_index = int(
                    checkpoint.parents[2].name.rsplit("_", 1)[1]
                )
            except (IndexError, ValueError):
                continue
            best_candidates.append(
                (round_index, checkpoint.stat().st_mtime_ns, checkpoint.resolve())
            )
        if not best_candidates:
            return None
        round_index, _, checkpoint = max(
            best_candidates, key=lambda item: (item[0], item[1])
        )
        training_step = -1

    config_path = checkpoint.parent.parent / "params" / "agent.yaml"
    step_label = str(training_step) if training_step >= 0 else "best"
    return StrategyMetadata(
        strategy_id=f"pursuer_oracle_r{round_index:03d}_step_{step_label}",
        player="pursuer",
        strategy_type="checkpoint",
        round=round_index + 1,
        checkpoint_path=str(checkpoint),
        config_path=str(config_path.resolve()),
        algorithm="ADTD-IPPO",
        extra={
            "unregistered_oracle_checkpoint": True,
            "oracle_round": round_index,
            "training_step": training_step,
        },
    )


def _select_evader_strategy(
    pool: PolicyPool,
    requested: str,
    run_dir: Path,
) -> StrategyMetadata:
    if requested == "latest_oracle":
        oracle = _latest_evader_oracle_checkpoint(run_dir)
        if oracle is None:
            raise ValueError(
                f"No evader Oracle checkpoints are available under {run_dir}"
            )
        return oracle
    if requested != "latest_learned":
        return _select_strategy(pool, requested)

    registered = [
        strategy
        for strategy in pool.list_strategies()
        if strategy.strategy_type == "checkpoint"
    ]
    latest_registered = (
        max(registered, key=lambda strategy: (strategy.round, strategy.strategy_id))
        if registered
        else None
    )
    oracle = _latest_evader_oracle_checkpoint(run_dir)
    if oracle is not None and (
        latest_registered is None or oracle.round > latest_registered.round
    ):
        return oracle
    if latest_registered is not None:
        return latest_registered
    if oracle is not None:
        return oracle
    raise ValueError(
        "No learned evader is available: evader_pool.json has no registered "
        "checkpoint and no evader Oracle checkpoint was found"
    )


def _direct_pursuer(args: argparse.Namespace) -> StrategyMetadata | None:
    if not args.pursuer_checkpoint:
        return None
    if not args.pursuer_config:
        raise ValueError("--pursuer_config is required with --pursuer_checkpoint")
    return StrategyMetadata(
        strategy_id="pursuer_direct",
        player="pursuer",
        strategy_type="checkpoint",
        round=0,
        checkpoint_path=str(Path(args.pursuer_checkpoint).expanduser().resolve()),
        config_path=str(Path(args.pursuer_config).expanduser().resolve()),
        algorithm="ADTD-IPPO",
    )


def _direct_evader(args: argparse.Namespace) -> StrategyMetadata | None:
    if not args.evader_checkpoint:
        return None
    return StrategyMetadata(
        strategy_id="evader_direct",
        player="evader",
        strategy_type="checkpoint",
        round=0,
        checkpoint_path=str(Path(args.evader_checkpoint).expanduser().resolve()),
        algorithm="ParameterSharing-PPO",
    )


def _checkpoint_from_selector(value: str, player: str) -> Path | None:
    path = Path(value).expanduser()
    if not path.exists():
        return None
    path = path.resolve()
    if path.is_file():
        if path.suffix != ".pt":
            raise ValueError(f"Expected a .pt {player} checkpoint, got {path}")
        return path
    candidates = (
        path / "checkpoint.pt",
        path / "checkpoints" / "best_agent.pt",
    )
    numbered = sorted(
        (path / "checkpoints").glob("agent_*.pt"),
        key=lambda item: item.stat().st_mtime_ns,
        reverse=True,
    )
    for candidate in (*candidates, *numbered):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"No {player} checkpoint.pt, checkpoints/best_agent.pt, or "
        f"checkpoints/agent_*.pt found under {path}"
    )


def _pursuer_from_selector(
    args: argparse.Namespace, pool: PolicyPool, run_dir: Path
) -> StrategyMetadata:
    direct = _direct_pursuer(args)
    if direct is not None:
        return direct
    if args.pursuer == "latest_oracle":
        oracle = _latest_pursuer_oracle_checkpoint(run_dir)
        if oracle is None:
            raise ValueError(
                f"No pursuer Oracle checkpoints are available under {run_dir}"
            )
        return oracle
    checkpoint = _checkpoint_from_selector(args.pursuer, "pursuer")
    if checkpoint is None:
        return _select_strategy(pool, args.pursuer)
    config_candidates = (
        Path(args.pursuer_config).expanduser().resolve()
        if args.pursuer_config
        else None,
        checkpoint.parent / "agent.yaml",
        checkpoint.parent.parent / "params" / "agent.yaml",
    )
    config = next(
        (
            candidate
            for candidate in config_candidates
            if candidate is not None and candidate.is_file()
        ),
        None,
    )
    if config is None:
        raise FileNotFoundError(
            f"Cannot find agent.yaml paired with {checkpoint}; provide "
            "--pursuer_config explicitly"
        )
    return StrategyMetadata(
        strategy_id="pursuer_direct",
        player="pursuer",
        strategy_type="checkpoint",
        round=0,
        checkpoint_path=str(checkpoint),
        config_path=str(config),
        algorithm="ADTD-IPPO",
    )


def _evader_from_selector(
    args: argparse.Namespace, pool: PolicyPool, run_dir: Path
) -> StrategyMetadata:
    direct = _direct_evader(args)
    if direct is not None:
        return direct
    checkpoint = _checkpoint_from_selector(args.evader, "evader")
    if checkpoint is None:
        return _select_evader_strategy(pool, args.evader, run_dir)
    return StrategyMetadata(
        strategy_id="evader_direct",
        player="evader",
        strategy_type="checkpoint",
        round=0,
        checkpoint_path=str(checkpoint),
        algorithm="ParameterSharing-PPO",
    )


parser = argparse.ArgumentParser(
    description="Visualize one frozen PSRO pursuer/evader policy pair in Isaac Sim."
)
parser.add_argument("--run_dir", required=True, help="PSRO run directory.")
parser.add_argument(
    "--pursuer",
    default="latest",
    help=(
        "Pursuer strategy ID, 'latest' (default), 'latest_oracle', checkpoint "
        ".pt path, or strategy/experiment directory."
    ),
)
parser.add_argument(
    "--evader",
    default="latest_learned",
    help=(
        "Evader strategy ID, 'latest', 'latest_learned' (registered or "
        "in-progress), 'latest_oracle', checkpoint .pt path, or strategy "
        "directory."
    ),
)
parser.add_argument(
    "--pursuer_checkpoint",
    default=None,
    help="Optional direct pursuer checkpoint, bypassing pursuer_pool.json.",
)
parser.add_argument(
    "--pursuer_config",
    default=None,
    help="SKRL agent YAML paired with --pursuer_checkpoint.",
)
parser.add_argument(
    "--evader_checkpoint",
    default=None,
    help="Optional direct learned-evader checkpoint, bypassing evader_pool.json.",
)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--seed", type=int, default=725)
parser.add_argument(
    "--episodes",
    type=int,
    default=0,
    help="Stop after this many episodes; 0 runs until the window is closed.",
)
parser.add_argument(
    "--stochastic_pursuer",
    action="store_true",
    help="Sample pursuer actions instead of using Gaussian means.",
)
parser.add_argument(
    "--stochastic_evader",
    action="store_true",
    help="Sample learned-evader actions instead of using actor means.",
)
parser.add_argument(
    "--enable_aeg",
    action="store_true",
    help="Enable AEG task variation while playing.",
)
parser.add_argument(
    "--random_spawns",
    action="store_true",
    help="Use randomized spawn ranges instead of the fixed play layout.",
)
parser.add_argument(
    "--no_real_time",
    action="store_true",
    help="Run as fast as possible instead of pacing to environment step_dt.",
)
parser.add_argument(
    "--list_strategies",
    action="store_true",
    help="Print available strategy IDs and exit without launching Isaac Sim.",
)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument(
    "--camera_eye",
    type=float,
    nargs=3,
    metavar=("X", "Y", "Z"),
    default=(10.0, -10.0, 8.0),
    help="Camera position relative to environment 0.",
)
parser.add_argument(
    "--camera_lookat",
    type=float,
    nargs=3,
    metavar=("X", "Y", "Z"),
    default=(0.0, 0.0, 1.0),
    help="Camera target relative to environment 0.",
)
parser.add_argument(
    "--viewport_warmup_frames",
    type=int,
    default=8,
    help="Number of full-rendering frames used to initialize the viewport.",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable Fabric and use USD I/O.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

run_dir = Path(args.run_dir).expanduser().resolve()
pursuer_pool = PolicyPool.load(run_dir / "pursuer_pool.json")
evader_pool = PolicyPool.load(run_dir / "evader_pool.json")

if args.list_strategies:
    print("Pursuer strategies:")
    for item in pursuer_pool:
        print(
            f"  {item.strategy_id}: round={item.round}, "
            f"type={item.strategy_type}, checkpoint={item.checkpoint_path}"
        )
    print("Evader strategies:")
    for item in evader_pool:
        print(
            f"  {item.strategy_id}: round={item.round}, "
            f"type={item.strategy_type}, checkpoint={item.checkpoint_path}"
        )
    oracle = _latest_evader_oracle_checkpoint(run_dir)
    if oracle is not None:
        print(
            "Latest unregistered evader Oracle checkpoint:\n"
            f"  {oracle.strategy_id}: round={oracle.extra['oracle_round']}, "
            f"step={oracle.extra['training_step']}, "
            f"checkpoint={oracle.checkpoint_path}"
        )
    oracle = _latest_pursuer_oracle_checkpoint(run_dir)
    if oracle is not None:
        print(
            "Latest unregistered pursuer Oracle checkpoint:\n"
            f"  {oracle.strategy_id}: round={oracle.extra['oracle_round']}, "
            f"step={oracle.extra['training_step']}, "
            f"checkpoint={oracle.checkpoint_path}"
        )
    raise SystemExit(0)

pursuer = _pursuer_from_selector(args, pursuer_pool, run_dir)
evader = _evader_from_selector(args, evader_pool, run_dir)

for strategy in (pursuer, evader):
    if strategy.extra.get("unregistered_oracle_checkpoint"):
        print(
            f"[PSRO][Play] using unregistered {strategy.player} Oracle "
            f"checkpoint: round={strategy.extra['oracle_round']} "
            f"step={strategy.extra['training_step']} "
            f"path={strategy.checkpoint_path}",
            flush=True,
        )

if args.num_envs <= 0:
    raise ValueError("--num_envs must be positive")
if args.episodes < 0:
    raise ValueError("--episodes cannot be negative")
if args.viewport_warmup_frames < 0:
    raise ValueError("--viewport_warmup_frames cannot be negative")
for strategy in (pursuer, evader):
    if strategy.checkpoint_path and not Path(strategy.checkpoint_path).is_file():
        raise FileNotFoundError(strategy.checkpoint_path)
if not pursuer.config_path or not Path(pursuer.config_path).is_file():
    raise FileNotFoundError(
        f"Missing SKRL config for pursuer {pursuer.strategy_id}: "
        f"{pursuer.config_path}"
    )

if not args.headless:
    print(
        "[PSRO][Play] 正在启动 Isaac Sim。首次加载 RTX 着色器时窗口可能黑屏 "
        "1-2 分钟，请等待终端出现“画面已就绪”。",
        flush=True,
    )

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import gymnasium as gym
import torch

from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg

from psro.envs import psro_swarm_interception  # noqa: F401
from psro.core.config import load_yaml
from psro.policies.frozen_pursuer import FrozenPursuerPopulation


def _set_nested_attr(obj, dotted_key: str, value) -> None:
    parts = dotted_key.split(".")
    current = obj
    for part in parts[:-1]:
        current = getattr(current, part)
    setattr(current, parts[-1], value)


def main() -> None:
    config_path = run_dir / "vanilla_psro.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run configuration: {config_path}")
    config = load_yaml(config_path)
    environment_cfg = config["environment"]
    env_cfg = parse_env_cfg(
        environment_cfg["task"],
        device=args.device,
        num_envs=args.num_envs,
        use_fabric=not args.disable_fabric,
    )
    env_cfg.seed = args.seed
    env_cfg.target_aeg_enable = bool(args.enable_aeg)
    env_cfg.enemy_policy_mode = "apf"
    env_cfg.enemy_policy_deterministic = not args.stochastic_evader
    env_cfg.fix_range = not args.random_spawns
    env_cfg.debug_vis = True
    env_cfg.debug_vis_enemy = True
    if hasattr(env_cfg, "viewer") and env_cfg.viewer is not None:
        env_cfg.viewer.resolution = (args.width, args.height)
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = tuple(args.camera_eye)
        env_cfg.viewer.lookat = tuple(args.camera_lookat)
    overrides = environment_cfg.get(
        "oracle_overrides", environment_cfg.get("payoff_overrides", {})
    )
    for key, value in overrides.items():
        _set_nested_attr(env_cfg, key, value)
    env_cfg.psro_training_role = "evaluation"

    print(
        f"[PSRO][Play] pursuer={pursuer.strategy_id} "
        f"checkpoint={pursuer.checkpoint_path}",
        flush=True,
    )
    print(
        f"[PSRO][Play] evader={evader.strategy_id} "
        f"checkpoint={evader.checkpoint_path}",
        flush=True,
    )
    print(
        f"[PSRO][Play] task={environment_cfg['task']} envs={args.num_envs} "
        f"device={args.device} AEG={env_cfg.target_aeg_enable}",
        flush=True,
    )

    raw_env = gym.make(environment_cfg["task"], cfg=env_cfg)
    target_env = raw_env.unwrapped
    target_env._evader_policy_router.deterministic = not args.stochastic_evader
    target_env._evader_policy_router.configure([evader], [1.0])
    target_env.cfg.enemy_policy_mode = (
        "apf" if evader.strategy_type == "rule_based" else "pool"
    )
    env = SkrlVecEnvWrapper(raw_env, ml_framework="torch")
    pursuer_policy = FrozenPursuerPopulation(
        env,
        target_env,
        [pursuer],
        [1.0],
        seed=args.seed,
        deterministic=not args.stochastic_pursuer,
    )

    observations, _ = env.reset()
    pursuer_policy.reset_assignments()
    if not args.headless:
        print(
            f"[PSRO][Play] 正在初始化画面（预热 {args.viewport_warmup_frames} 帧）...",
            flush=True,
        )
        target_env.sim.set_render_mode(
            target_env.sim.RenderMode.FULL_RENDERING
        )
        if target_env.viewport_camera_controller is not None:
            target_env.viewport_camera_controller.set_view_env_index(0)
            target_env.viewport_camera_controller.update_view_location(
                eye=args.camera_eye,
                lookat=args.camera_lookat,
            )
        else:
            env_origin = (
                target_env.scene.env_origins[0].detach().cpu().tolist()
            )
            eye = [
                env_origin[index] + args.camera_eye[index]
                for index in range(3)
            ]
            lookat = [
                env_origin[index] + args.camera_lookat[index]
                for index in range(3)
            ]
            target_env.sim.set_camera_view(eye=eye, target=lookat)
        for _ in range(args.viewport_warmup_frames):
            target_env.sim.render()
        print(
            "[PSRO][Play] 画面已就绪。若 Viewport 仍是黑色，请确认右上角相机为 "
            "Perspective，并等待 RTX 编译结束。",
            flush=True,
        )
    completed_episodes = 0
    cumulative_breakthrough_episodes = 0
    cumulative_breached_targets = 0
    cumulative_target_count = 0
    step_dt = float(target_env.step_dt)
    print(
        "[PSRO][Play] simulation started; close the Isaac Sim window to stop",
        flush=True,
    )

    try:
        while simulation_app.is_running():
            started_at = time.monotonic()
            with torch.inference_mode():
                actions = pursuer_policy.act(observations)
                observations, _, _, _, _ = env.step(actions)
            outcome = target_env.get_psro_last_outcomes()
            ended_ids = torch.nonzero(
                outcome["ended_mask"], as_tuple=False
            ).squeeze(-1)
            if ended_ids.numel():
                for env_id in ended_ids.detach().cpu().tolist():
                    completed_episodes += 1
                    breached_count = int(outcome["breached_count"][env_id])
                    cumulative_breakthrough_episodes += int(breached_count > 0)
                    cumulative_breached_targets += breached_count
                    cumulative_target_count += int(
                        outcome["target_count"][env_id]
                    )
                    breakthrough_rate = (
                        cumulative_breakthrough_episodes
                        / max(completed_episodes, 1)
                    )
                    target_breach_rate = (
                        cumulative_breached_targets
                        / max(cumulative_target_count, 1)
                    )
                    dynamics_failure_count = outcome.get(
                        "dynamics_failure_count",
                        torch.zeros_like(outcome["captured_count"]),
                    )
                    print(
                        f"[PSRO][Play] episode={completed_episodes} env={env_id} "
                        f"payoff={float(outcome['payoff'][env_id]):.3f} "
                        f"captured={int(outcome['captured_count'][env_id])} "
                        f"dynamics_failed="
                        f"{int(dynamics_failure_count[env_id])} "
                        f"breached={breached_count} "
                        f"breakthrough_rate={breakthrough_rate:.1%} "
                        f"target_breach_rate={target_breach_rate:.1%} "
                        f"success={bool(outcome['success'][env_id])} "
                        f"time={float(outcome['episode_time'][env_id]):.2f}s",
                        flush=True,
                    )
                pursuer_policy.reset_assignments(ended_ids)
                if args.episodes and completed_episodes >= args.episodes:
                    break
            if not args.no_real_time:
                sleep_time = step_dt - (time.monotonic() - started_at)
                if sleep_time > 0:
                    time.sleep(sleep_time)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
