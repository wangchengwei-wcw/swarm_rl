#!/usr/bin/env python3
"""
Two-stage evaluator for IsaacLab/skrl swarm policy evaluation.

Purpose
-------
Run most episodes with parallel environments, then run the remaining episodes
in a separate Python process with num_envs=1. This avoids changing the env code
and avoids the "1001 episodes" problem caused by parallel envs finishing in the
same step.

Important
---------
This wrapper intentionally launches the worker script as two independent Python
processes. Do not create a second IsaacLab env in the same process.

Usage example
-------------
需要两个脚本一个twostage、一个workerjson
python3 eval_swarm_policy_two_stage.py \
  --task Swarm-Interception \
  --num_envs 100 \
  --episodes_per_case 1000 \
  --checkpoint /home/wcw/swarm_rl/outputs/skrl/Swarm-Interception/flowline/2026-06-06_12-42-48_ippo_torch,cbaa/checkpoints/best_agent.pt \
  --disable_default_cases \
  --case name=baseline \
  --seed 41 \
  --headless
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

METRIC_KEYS = [
    "Episode_Metric/Success_Rate",
    "Episode_Metric/Interception_Rate",
    "Episode_Metric/Avg_Interception_Time",
    "Episode_Metric/Collision_Rate",
    "Episode_Metric/Assignment_Conflict_Rate",
    "Episode_Metric/Target_Switch_Probability",
]

TERMINATION_KEYS = [
    "timeout",
    "nan_or_inf",
    "out_of_bounds_xy",
    "out_of_bounds_z",
    "attitude_bad",
    "friend_too_close",
    "enemy_goal",
    "success_all_enemies",
    "other",
]


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run evaluation in two independent processes: parallel stage + serial tail stage. "
            "Arguments not recognized by this wrapper are forwarded to the worker script."
        )
    )
    parser.add_argument("--num_envs", type=int, default=32, help="Parallel env count for stage 1.")
    parser.add_argument("--episodes_per_case", type=int, default=1000, help="Exact final episode count.")
    parser.add_argument(
        "--worker_script",
        type=str,
        default=None,
        help="Path to eval_swarm_policy_worker_json.py. Defaults to the file next to this wrapper.",
    )
    parser.add_argument(
        "--stage_dir",
        type=str,
        default="eval_two_stage_runs",
        help="Directory for intermediate and final JSON files.",
    )
    parser.add_argument("--final_json", type=str, default=None, help="Optional final merged JSON path.")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable used to launch worker.")
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Single case specification forwarded to the worker. Run this wrapper once per case.",
    )
    parser.add_argument(
        "--disable_default_cases",
        action="store_true",
        default=False,
        help="Forwarded to the worker. Required when using a single custom --case.",
    )
    args, unknown = parser.parse_known_args()
    return args, unknown


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_single_result(payload: dict[str, Any]) -> dict[str, Any]:
    results = payload.get("results", [])
    if len(results) != 1:
        raise RuntimeError(
            f"This two-stage wrapper expects exactly one case per run, but worker returned {len(results)} cases. "
            "Please run with --disable_default_cases --case name=... and run the wrapper once per case."
        )
    return results[0]


def run_worker(
    *,
    python_exe: str,
    worker_script: Path,
    forwarded_args: list[str],
    case_args: list[str],
    disable_default_cases: bool,
    num_envs: int,
    episodes: int,
    phase_label: str,
    output_json: Path,
) -> dict[str, Any]:
    if episodes <= 0:
        raise ValueError(f"episodes must be positive for {phase_label}, got {episodes}")

    cmd = [
        python_exe,
        str(worker_script),
        "--num_envs",
        str(int(num_envs)),
        "--episodes_per_case",
        str(int(episodes)),
        "--output_json",
        str(output_json),
        "--phase_label",
        phase_label,
    ]

    if disable_default_cases:
        cmd.append("--disable_default_cases")
    for case in case_args:
        cmd.extend(["--case", case])
    cmd.extend(forwarded_args)

    print("\n" + "=" * 88, flush=True)
    print(f"[two_stage] Launching {phase_label}: num_envs={num_envs}, target={episodes}", flush=True)
    print("[two_stage] Command:", " ".join(cmd), flush=True)
    print("=" * 88, flush=True)

    subprocess.run(cmd, check=True)

    if not output_json.is_file():
        raise RuntimeError(f"Worker finished but JSON was not created: {output_json}")
    return load_json(output_json)


def merge_results(parts: list[dict[str, Any]], requested_episodes: int) -> dict[str, Any]:
    if not parts:
        raise ValueError("No parts to merge")

    first = parts[0]
    case_name = first.get("case_name", "case")
    overrides = first.get("overrides", {})
    seed = first.get("seed")

    total_episodes = 0
    total_success = 0
    total_steps = 0
    termination_counts: dict[str, int] = defaultdict(int)
    metric_sums: dict[str, float] = defaultdict(float)
    metric_weights: dict[str, int] = defaultdict(int)

    for part in parts:
        if part.get("case_name") != case_name:
            raise RuntimeError("Cannot merge different cases in one result")
        if part.get("seed") != seed:
            raise RuntimeError("Cannot merge evaluation stages with different seeds")
        total_episodes += int(part.get("evaluated_episodes", 0))
        total_success += int(part.get("success_episodes", 0))
        total_steps += int(part.get("steps", 0))

        for key, value in (part.get("termination_counts", {}) or {}).items():
            termination_counts[key] += int(value)

        for key, value in (part.get("metric_sums", {}) or {}).items():
            metric_sums[key] += float(value)
        for key, value in (part.get("metric_weights", {}) or {}).items():
            metric_weights[key] += int(value)

    metrics: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        weight = metric_weights.get(key, 0)
        metrics[key] = metric_sums[key] / weight if weight > 0 else None

    return {
        "case_name": case_name,
        "overrides": overrides,
        "seed": seed,
        "requested_episodes": int(requested_episodes),
        "evaluated_episodes": int(total_episodes),
        "success_episodes": int(total_success),
        "success_rate": total_success / max(total_episodes, 1),
        "steps": int(total_steps),
        "termination_counts": dict(termination_counts),
        "metric_sums": dict(metric_sums),
        "metric_weights": dict(metric_weights),
        "metrics": metrics,
        "parts": parts,
    }


def print_summary(result: dict[str, Any]) -> None:
    metrics = result["metrics"]

    def fmt(x):
        return "-" if x is None else f"{float(x):.4f}"

    header = (
        f"{'case':<24} {'episodes':>10} {'success':>10} {'succ_rate':>10} "
        f"{'intercept':>10} {'avg_time':>10} {'collision':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    print(
        f"{result['case_name']:<24} "
        f"{result['evaluated_episodes']:>10d} "
        f"{result['success_episodes']:>10d} "
        f"{result['success_rate']:>10.4f} "
        f"{fmt(metrics.get('Episode_Metric/Interception_Rate')):>10} "
        f"{fmt(metrics.get('Episode_Metric/Avg_Interception_Time')):>10} "
        f"{fmt(metrics.get('Episode_Metric/Collision_Rate')):>10}"
    )


def main() -> None:
    args, forwarded_args = parse_args()

    if args.episodes_per_case <= 0:
        raise ValueError("--episodes_per_case must be positive")
    if args.num_envs <= 0:
        raise ValueError("--num_envs must be positive")
    if len(args.case) != 1:
        raise RuntimeError(
            "This wrapper intentionally supports exactly one --case per run. "
            "Use, for example: --disable_default_cases --case name=baseline. "
            "Run it once for each comparison case/method."
        )

    wrapper_path = Path(__file__).resolve()
    worker_script = Path(args.worker_script).resolve() if args.worker_script else wrapper_path.with_name("eval_swarm_policy_worker_json.py")
    if not worker_script.is_file():
        raise FileNotFoundError(f"Worker script not found: {worker_script}")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    safe_case = args.case[0].replace("=", "-").replace(",", "_").replace("/", "_")
    run_dir = Path(args.stage_dir).resolve() / f"{timestamp}_{safe_case}"
    run_dir.mkdir(parents=True, exist_ok=True)

    total_target = int(args.episodes_per_case)
    parallel_envs = int(args.num_envs)

    parts: list[dict[str, Any]] = []

    if parallel_envs <= 1:
        # Exact already. One worker run is enough.
        serial_json = run_dir / "serial_exact.json"
        payload = run_worker(
            python_exe=args.python,
            worker_script=worker_script,
            forwarded_args=forwarded_args,
            case_args=args.case,
            disable_default_cases=args.disable_default_cases,
            num_envs=1,
            episodes=total_target,
            phase_label="serial_exact",
            output_json=serial_json,
        )
        parts.append(get_single_result(payload))
    else:
        # Stage 1 target is deliberately below the final target. Since at most num_envs
        # episodes can complete in one parallel step, the raw parallel result should not
        # exceed total_target.
        parallel_target = max(total_target - parallel_envs, 1)
        parallel_json = run_dir / "parallel.json"
        parallel_payload = run_worker(
            python_exe=args.python,
            worker_script=worker_script,
            forwarded_args=forwarded_args,
            case_args=args.case,
            disable_default_cases=args.disable_default_cases,
            num_envs=parallel_envs,
            episodes=parallel_target,
            phase_label="parallel",
            output_json=parallel_json,
        )
        parallel_result = get_single_result(parallel_payload)
        parts.append(parallel_result)

        completed_parallel = int(parallel_result.get("evaluated_episodes", 0))
        remaining = total_target - completed_parallel
        print(
            f"\n[two_stage] Parallel completed {completed_parallel}; "
            f"remaining to exact {total_target}: {remaining}",
            flush=True,
        )

        if remaining < 0:
            raise RuntimeError(
                f"Parallel phase exceeded final target: completed={completed_parallel}, target={total_target}. "
                "Use a smaller first-stage target or reduce --num_envs."
            )
        if remaining > 0:
            serial_json = run_dir / "serial_tail.json"
            serial_payload = run_worker(
                python_exe=args.python,
                worker_script=worker_script,
                forwarded_args=forwarded_args,
                case_args=args.case,
                disable_default_cases=args.disable_default_cases,
                num_envs=1,
                episodes=remaining,
                phase_label="serial_tail",
                output_json=serial_json,
            )
            serial_result = get_single_result(serial_payload)
            parts.append(serial_result)

    merged = merge_results(parts, requested_episodes=total_target)
    if int(merged["evaluated_episodes"]) != total_target:
        raise RuntimeError(
            f"Merged episodes mismatch: got {merged['evaluated_episodes']}, expected {total_target}"
        )

    final_json = Path(args.final_json).resolve() if args.final_json else (run_dir / "merged_result.json")
    final_json.parent.mkdir(parents=True, exist_ok=True)
    with final_json.open("w", encoding="utf-8") as f:
        json.dump({"results": [merged]}, f, indent=2, ensure_ascii=False)

    print_summary(merged)
    print(f"\n[two_stage] Final merged JSON: {final_json}", flush=True)


if __name__ == "__main__":
    main()
