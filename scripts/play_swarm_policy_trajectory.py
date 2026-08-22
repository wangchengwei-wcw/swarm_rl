#!/usr/bin/env python3
"""Run one Isaac Lab/skrl environment forever and save every episode trajectory.

The environment auto-resets inside ``env.step``.  To avoid losing the terminal
state, this script installs an instance-local hook around ``_reset_idx`` and
copies the trajectory state immediately before Isaac Lab performs that reset.
No ROS/ROS2 components are used.

python3 scripts/play_swarm_policy_trajectory.py \
  --task Swarm-Interception \
  --checkpoint /home/wcw/swarm_rl/outputs/skrl/Swarm-Interception/flowline/消融实验/2026-07-20_08-47-02_ippo_torch,no_contribution_gate/checkpoints/agent_250000.pt \
  --output_dir /home/wcw/traj_vis/no \
  --font_size 18 \
  --dpi 500 \
  --uav_marker_size 300 \
  --marker_stride 20 \
  --headless
#   --plot_title "w/o Contribution Gate" \
#   --save_pdf \

python3 scripts/play_swarm_policy_trajectory.py \
  --task Swarm-Interception \
  --checkpoint /home/wcw/swarm_rl/outputs/skrl/Swarm-Interception/flowline/主对比实验/2026-07-15_09-44-13_ippo_torch，newest_aeg,ours/checkpoints/agent_250000.pt \
  --output_dir /home/wcw/traj_vis/all \
  --font_size 18 \
  --dpi 500 \
  --uav_marker_size 300 \
  --marker_stride 20 \
  --headless
#   --plot_title "w/o Contribution Gate" \
#   --save_pdf \

"""

from __future__ import annotations

import argparse
import random
import sys
import types
from copy import deepcopy
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Play a skrl policy and save per-episode XY trajectories.")
parser.add_argument("--task", type=str, default="Swarm-Interception", help="Registered Isaac Lab task name.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to the skrl checkpoint to load.")
parser.add_argument("--output_dir", type=str, default="trajectory_episodes", help="PNG/NPZ output directory.")
parser.add_argument("--num_envs", type=int, default=1, help="Must remain 1 for serial episode recording.")
parser.add_argument("--env_id", type=int, default=0, help="Environment index to record (only 0 is valid here).")
parser.add_argument("--algorithm", type=str, default="IPPO", choices=["PPO", "IPPO", "MAPPO"])
parser.add_argument("--ml_framework", type=str, default="torch", choices=["torch"], help="Policy framework.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--marker_stride", "--arrow_stride", dest="arrow_stride", type=int, default=20,
    help="Draw one oriented UAV triangle / target marker every N recorded steps.",
)
parser.add_argument("--uav_marker_size", type=float, default=120.0, help="Area of UAV triangle markers in pt^2.")
parser.add_argument("--plot_title", type=str, default="", help="Optional title shown at the top of every plot.")
parser.add_argument("--dpi", type=int, default=300, help="Saved PNG resolution.")
parser.add_argument("--font_size", type=float, default=13.0, help="Base font size used by axes, ticks, and legends.")
parser.add_argument("--save_pdf", action="store_true", help="Also save a vector PDF for paper figures.")
parser.add_argument("--width", type=int, default=1280, help="Isaac Sim viewport width.")
parser.add_argument("--height", type=int, default=720, help="Isaac Sim viewport height.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument(
    "--keep_env_visualization",
    action="store_true",
    help="Keep environment debug visualizers. They are disabled by default to reduce overhead.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.num_envs != 1:
    raise ValueError("This recorder requires --num_envs=1 so episodes are saved serially.")
if args_cli.env_id != 0:
    raise ValueError("With --num_envs=1, --env_id must be 0.")
if args_cli.arrow_stride < 1:
    raise ValueError("--marker_stride must be at least 1.")
if args_cli.uav_marker_size <= 0:
    raise ValueError("--uav_marker_size must be positive.")
if args_cli.font_size <= 0:
    raise ValueError("--font_size must be positive.")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


# Imports that depend on a running Isaac Sim application must stay below AppLauncher.
import gymnasium as gym
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerPatch

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SKRL_ROOT = PROJECT_ROOT / "reinforcement_learning" / "lib" / "skrl"
if SKRL_ROOT.is_dir() and str(SKRL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKRL_ROOT))

from skrl.utils.runner.torch import Runner

# Register the task used by this project. Add another registration import here
# if a different task exposing the same trajectory attributes is required.
from envs import swarm_interception


# Keep UAV and Target colors in separate, high-contrast families. The first
# three entries cover the project's usual 3-vs-3 setup without near-duplicates.
UAV_COLORS = ["#1F77B4", "#FF7F0E", "#2CA02C", "#7F7F7F", "#BCBD22"]
TARGET_COLORS = ["#9467BD", "#8C564B", "#17BECF", "#E377C2", "#D62728"]


class HandlerEllipse(HandlerPatch):
    """Preserve an ellipse (including its dashed edge) inside a legend."""

    def create_artists(self, legend, original_handle, xdescent, ydescent, width, height, fontsize, transform):
        ellipse = mpatches.Ellipse(
            (-xdescent + width * 0.5, -ydescent + height * 0.5),
            width=width,
            height=height * 0.82,
        )
        self.update_prop(ellipse, original_handle, legend)
        ellipse.set_transform(transform)
        return [ellipse]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_actions(env, outputs):
    """Use deterministic/mean actions for both multi-agent and single-agent policies."""
    if hasattr(env, "possible_agents"):
        return {agent: outputs[-1][agent].get("mean_actions", outputs[0][agent]) for agent in env.possible_agents}
    return outputs[-1].get("mean_actions", outputs[0])


def inject_assignment_probs_if_needed(env, runner) -> None:
    """Preserve the assignment-policy behavior used by the project's evaluator."""
    probs = getattr(runner.agent, "_stacked_assignment_probs", None)
    target_env = env._unwrapped if hasattr(env, "_unwrapped") else env
    if probs is None or not hasattr(target_env, "_assignment_probs"):
        return
    if not torch.isfinite(probs).all():
        probs = torch.ones_like(probs) / probs.shape[-1]
        print("[warning] Non-finite assignment probabilities replaced with uniform values.", flush=True)
    expected = (target_env.num_envs, target_env.M, target_env.E)
    target_env._assignment_probs = probs if tuple(probs.shape) == expected else None


def done_for_env(value, env_id: int) -> bool:
    """Read a terminated/truncated flag from either MARL dict or tensor output."""
    if isinstance(value, dict):
        value = value[next(iter(value))]
    return bool(torch.as_tensor(value).reshape(-1)[env_id].item())


class EpisodeRecorder:
    """In-memory buffer plus NPZ/PNG serialization for one serial environment."""

    def __init__(
        self,
        target_env,
        env_id: int,
        output_dir: Path,
        arrow_stride: int,
        uav_marker_size: float,
        plot_title: str,
        dpi: int,
        font_size: float,
        save_pdf: bool,
    ):
        self.env = target_env
        self.env_id = env_id
        self.output_dir = output_dir
        self.arrow_stride = arrow_stride
        self.uav_marker_size = uav_marker_size
        self.plot_title = plot_title
        self.dpi = dpi
        self.font_size = font_size
        self.save_pdf = save_pdf
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episode_number = self._next_episode_number()
        self.active = False
        self.pending_terminal = False
        self._clear()

    def _next_episode_number(self) -> int:
        numbers = []
        for path in self.output_dir.glob("episode_*.npz"):
            try:
                numbers.append(int(path.stem.rsplit("_", 1)[-1]))
            except ValueError:
                pass
        return max(numbers, default=0) + 1

    def _clear(self) -> None:
        self.uav_xy: list[np.ndarray] = []
        self.target_xy: list[np.ndarray] = []
        self.uav_yaw: list[np.ndarray] = []
        self.uav_intercepted: list[np.ndarray] = []
        self.selected_target_idx: list[np.ndarray] = []
        self.assignment_probs: list[np.ndarray] = []
        self.step: list[int] = []
        self.time_s: list[float] = []
        self.target_exists: list[np.ndarray] = []
        self.target_intercepted: list[np.ndarray] = []
        self.all_targets_intercepted: list[bool] = []

    def _snapshot(self) -> tuple[np.ndarray, ...]:
        i = self.env_id
        origin_xy = self.env.terrain.env_origins[i, :2]
        uav_xy = (self.env.fr_pos[i, ..., :2] - origin_xy).detach().cpu().numpy().copy()
        target_xy = (self.env.enemy_pos[i, ..., :2] - origin_xy).detach().cpu().numpy().copy()
        yaw = self.env.yaw[i].detach().cpu().numpy().copy()

        exists_tensor = getattr(self.env, "_enemy_exists_mask", torch.ones_like(self.env.enemy_frozen))
        exists = exists_tensor[i].detach().cpu().numpy().astype(bool, copy=True)
        intercepted = (self.env.enemy_frozen[i] & exists_tensor[i]).detach().cpu().numpy().astype(bool, copy=True)
        all_intercepted = bool(((~exists_tensor[i]) | self.env.enemy_frozen[i]).all().item())
        step = int(self.env.episode_length_buf[i].item())
        time_s = step * float(self.env.step_dt)
        friend_enabled = getattr(self.env, "friend_enabled", torch.ones_like(self.env.friend_frozen))
        uav_intercepted = (self.env.friend_frozen[i] & friend_enabled[i]).detach().cpu().numpy().astype(bool, copy=True)
        return uav_xy, target_xy, yaw, uav_intercepted, exists, intercepted, all_intercepted, step, time_s

    def append_current(self) -> None:
        uav_xy, target_xy, yaw, uav_intercepted, exists, intercepted, all_intercepted, step, time_s = self._snapshot()
        self.uav_xy.append(uav_xy)
        self.target_xy.append(target_xy)
        self.uav_yaw.append(yaw)
        self.uav_intercepted.append(uav_intercepted)
        # The policy decision for this state is filled by set_current_assignment()
        # immediately after runner.agent.act(). -1 means no valid target.
        self.selected_target_idx.append(np.full(self.env.M, -1, dtype=np.int64))
        self.assignment_probs.append(np.zeros((self.env.M, self.env.E), dtype=np.float32))
        self.target_exists.append(exists)
        self.target_intercepted.append(intercepted)
        self.all_targets_intercepted.append(all_intercepted)
        self.step.append(step)
        self.time_s.append(time_s)

    def set_current_assignment(self, runner) -> None:
        """Attach the latest policy assignment to the most recent state sample."""
        if not self.active or not self.selected_target_idx:
            return
        probs = getattr(runner.agent, "_stacked_assignment_probs", None)
        sorted_idx = getattr(self.env, "_sorted_enemy_idx", None)
        if probs is None or sorted_idx is None:
            return

        i = self.env_id
        k = min(probs.shape[-1], sorted_idx.shape[-1])
        if k == 0:
            return
        probs_sorted = probs[i, :, :k].detach()
        target_indices = sorted_idx[i, :, :k].detach().long()
        finite = torch.isfinite(probs_sorted).all(dim=-1)
        probs_sorted = torch.where(torch.isfinite(probs_sorted), probs_sorted, torch.zeros_like(probs_sorted))

        probs_global = torch.zeros(
            (self.env.M, self.env.E), device=probs_sorted.device, dtype=probs_sorted.dtype
        )
        probs_global.scatter_(1, target_indices, probs_sorted)
        selected_slot = probs_sorted.argmax(dim=-1)
        selected_target = target_indices.gather(1, selected_slot.unsqueeze(-1)).squeeze(-1)

        exists = self.env._enemy_exists_mask[i]
        target_active = exists & (~self.env.enemy_frozen[i])
        selection_active = target_active.gather(0, selected_target)
        has_assignment = finite & (probs_sorted.sum(dim=-1) > 1e-8) & selection_active
        selected_target = torch.where(
            has_assignment, selected_target, torch.full_like(selected_target, -1)
        )

        self.selected_target_idx[-1] = selected_target.cpu().numpy().astype(np.int64, copy=True)
        self.assignment_probs[-1] = probs_global.cpu().numpy().astype(np.float32, copy=True)

    def start_episode(self) -> None:
        self._clear()
        self.pending_terminal = False
        self.active = True
        self.append_current()  # initial state, step=0
        print(f"Episode {self.episode_number}: recording", flush=True)

    def capture_before_reset(self, env_ids) -> None:
        """Called by the reset hook while terminal state is still available."""
        if not self.active or env_ids is None:
            return
        ids = torch.as_tensor(env_ids).detach().cpu().reshape(-1).tolist()
        if self.env_id in ids:
            self.append_current()
            self.pending_terminal = True

    def finish_episode(self, terminated: bool, truncated: bool) -> None:
        if not self.pending_terminal:
            raise RuntimeError("Episode ended, but the pre-reset terminal snapshot was not captured.")

        uav_xy = np.stack(self.uav_xy)                            # [T, M, 2]
        uav_yaw = np.stack(self.uav_yaw)                          # [T, M]
        uav_intercepted = np.stack(self.uav_intercepted)          # [T, M]
        uav_valid = np.ones_like(uav_intercepted, dtype=bool)
        # Keep the hit frame as the endpoint, then stop that UAV's trajectory.
        for uav_index in range(uav_intercepted.shape[1]):
            hit_indices = np.flatnonzero(uav_intercepted[:, uav_index])
            if len(hit_indices):
                uav_valid[hit_indices[0] + 1 :, uav_index] = False
        uav_xy = np.where(uav_valid[..., None], uav_xy, np.nan)
        uav_yaw = np.where(uav_valid, uav_yaw, np.nan)
        selected_target_idx = np.stack(self.selected_target_idx)
        selected_target_idx = np.where(uav_valid, selected_target_idx, -1)
        assignment_probs = np.stack(self.assignment_probs)
        assignment_probs = np.where(uav_valid[..., None], assignment_probs, 0.0)

        assignment_conflict = np.zeros_like(selected_target_idx, dtype=bool)
        assignment_conflict_count = np.zeros(
            (selected_target_idx.shape[0], self.env.E), dtype=np.int64
        )
        for target_index in range(self.env.E):
            choosing = selected_target_idx == target_index
            counts = choosing.sum(axis=1)
            assignment_conflict_count[:, target_index] = counts
            assignment_conflict |= choosing & (counts[:, None] >= 2)

        data = {
            "uav_xy": uav_xy,                                   # [T, M, 2], NaN after each UAV hits
            "target_xy": np.stack(self.target_xy),              # [T, E, 2]
            "uav_yaw": uav_yaw,                                 # [T, M], NaN after each UAV hits
            "uav_valid": uav_valid,                             # [T, M]
            "uav_intercepted": uav_intercepted,                 # [T, M]
            "selected_target_idx": selected_target_idx,         # [T, M], global target ID; -1 means none
            "assignment_probs": assignment_probs,               # [T, M, E], mapped to global target IDs
            "assignment_conflict": assignment_conflict,         # [T, M]
            "assignment_conflict_count": assignment_conflict_count,  # [T, E]
            "step": np.asarray(self.step, dtype=np.int64),
            "time_s": np.asarray(self.time_s, dtype=np.float64),
            "target_exists": np.stack(self.target_exists),      # [T, E]
            "target_intercepted": np.stack(self.target_intercepted),
            "all_targets_intercepted": np.asarray(self.all_targets_intercepted, dtype=bool),
            "terminated": np.asarray(terminated, dtype=bool),
            "truncated": np.asarray(truncated, dtype=bool),
            "step_dt": np.asarray(float(self.env.step_dt), dtype=np.float64),
            "env_id": np.asarray(self.env_id, dtype=np.int64),
        }

        stem = f"episode_{self.episode_number:06d}"
        npz_path = self.output_dir / f"{stem}.npz"
        png_path = self.output_dir / f"{stem}.png"
        np.savez_compressed(npz_path, **data)
        self._plot(data, png_path)
        saved_names = f"{npz_path.name} + {png_path.name}"
        if self.save_pdf:
            pdf_path = self.output_dir / f"{stem}.pdf"
            self._plot(data, pdf_path)
            saved_names += f" + {pdf_path.name}"
        print(
            f"Episode {self.episode_number}: saved {saved_names} "
            f"({len(self.step)} samples, terminated={terminated}, truncated={truncated}, "
            f"intercepted={self.all_targets_intercepted[-1]})",
            flush=True,
        )
        self.episode_number += 1
        self.active = False

    def _plot(self, data: dict[str, np.ndarray], path: Path) -> None:
        uav_xy = data["uav_xy"]
        target_xy = data["target_xy"]
        yaw = data["uav_yaw"]
        exists = data["target_exists"].any(axis=0)

        fig, (ax, assignment_ax) = plt.subplots(
            2, 1, figsize=(10, 10), constrained_layout=True,
            gridspec_kw={"height_ratios": [4.0, 1.15]},
        )
        uav_colors = UAV_COLORS
        target_colors = TARGET_COLORS

        for index in range(uav_xy.shape[1]):
            valid = data["uav_valid"][:, index]
            xy = uav_xy[valid, index]
            yaw_i = yaw[valid, index]
            if len(xy) == 0:
                continue
            color = uav_colors[index % len(uav_colors)]
            ax.plot(xy[:, 0], xy[:, 1], "-", color=color, linewidth=1.8, label=f"UAV {index}")

            marker_idx = np.arange(0, len(xy), self.arrow_stride)
            if marker_idx[-1] != len(xy) - 1:
                marker_idx = np.append(marker_idx, len(xy) - 1)
            # Custom triangle points along local +X. Rotating it by yaw makes
            # the sharp tip an unambiguous vehicle-heading indicator.
            base_triangle = np.asarray([[1.0, 0.0], [-0.65, 0.62], [-0.65, -0.62], [1.0, 0.0]])
            for sample_index in marker_idx:
                heading = float(yaw_i[sample_index])
                rotation = np.asarray(
                    [[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]]
                )
                triangle = base_triangle @ rotation.T
                is_start = sample_index == 0
                is_end = sample_index == len(xy) - 1
                edge_color = "red" if is_end else ("black" if is_start else "white")
                edge_width = 1.4 if (is_start or is_end) else 0.7
                label = None
                if index == 0 and is_start:
                    label = "UAV start"
                elif index == 0 and is_end:
                    label = "UAV end"
                ax.scatter(
                    xy[sample_index, 0], xy[sample_index, 1],
                    marker=triangle, s=self.uav_marker_size, color=color,
                    edgecolors=edge_color, linewidths=edge_width, zorder=5, label=label,
                )

        for index in np.flatnonzero(exists):
            xy = target_xy[:, index]
            color = target_colors[index % len(target_colors)]
            ax.plot(xy[:, 0], xy[:, 1], "--", color=color, linewidth=1.6, label=f"Target {index}")
            marker_idx = np.arange(0, len(xy), self.arrow_stride)
            ax.scatter(
                xy[marker_idx, 0], xy[marker_idx, 1], color=color, marker="o", s=36,
                edgecolors="white", linewidths=0.6, zorder=4,
            )
            ax.scatter(
                *xy[0], color=color, marker="o", s=58, edgecolors="black", linewidths=1.2, zorder=5,
                label="Target start" if index == int(np.flatnonzero(exists)[0]) else None,
            )
            ax.scatter(
                *xy[-1], color=color, marker="o", s=72, edgecolors="red", linewidths=1.6, zorder=5,
                label="Target end" if index == int(np.flatnonzero(exists)[0]) else None,
            )

        self._highlight_conflict_trajectory_segments(ax, data)

        self._plot_assignment_timeline(assignment_ax, data, target_colors)
        if self.plot_title.strip():
            fig.suptitle(self.plot_title, fontsize=self.font_size + 3)
        ax.set_xlabel("X (m)", fontsize=self.font_size)
        ax.set_ylabel("Y (m)", fontsize=self.font_size)
        ax.tick_params(axis="both", labelsize=self.font_size - 1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
        self._set_ordered_xy_legend(ax)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)

    def _set_ordered_xy_legend(self, ax) -> None:
        """Build one compact three-column legend with explicit category columns."""
        handles, labels = ax.get_legend_handles_labels()
        unique = {}
        for handle, label in zip(handles, labels):
            unique.setdefault(label, handle)

        uav_labels = sorted(
            (label for label in unique if label.startswith("UAV ") and label[4:].isdigit()),
            key=lambda label: int(label[4:]),
        )
        target_labels = sorted(
            (label for label in unique if label.startswith("Target ") and label[7:].isdigit()),
            key=lambda label: int(label[7:]),
        )
        header = lambda: mlines.Line2D([], [], linestyle="None", marker=None, alpha=0.0)

        uav_column = [(header(), "UAV trajectories")]
        uav_column.extend((unique[label], label) for label in uav_labels)

        target_column = [(header(), "Target trajectories")]
        target_column.extend((unique[label], label) for label in target_labels)

        # Legend-only proxies keep start/end marker orientation identical. The
        # red edge, rather than triangle rotation, distinguishes an endpoint.
        triangle = np.asarray([[1.0, 0.0], [-0.65, 0.62], [-0.65, -0.62], [1.0, 0.0]])
        marker_size = max(float(np.sqrt(self.uav_marker_size)), 7.0)
        marker_column = [
            (header(), "Markers"),
            (
                mlines.Line2D(
                    [], [], linestyle="None", marker=triangle, markersize=marker_size,
                    markerfacecolor=UAV_COLORS[0], markeredgecolor="black", markeredgewidth=1.1,
                ),
                "UAV start",
            ),
            (
                mlines.Line2D(
                    [], [], linestyle="None", marker=triangle, markersize=marker_size,
                    markerfacecolor=UAV_COLORS[0], markeredgecolor="red", markeredgewidth=1.5,
                ),
                "UAV end",
            ),
            (
                mlines.Line2D(
                    [], [], linestyle="None", marker="o", markersize=7,
                    markerfacecolor=TARGET_COLORS[0], markeredgecolor="black", markeredgewidth=1.1,
                ),
                "Target start",
            ),
            (
                mlines.Line2D(
                    [], [], linestyle="None", marker="o", markersize=7,
                    markerfacecolor=TARGET_COLORS[0], markeredgecolor="red", markeredgewidth=1.5,
                ),
                "Target end",
            ),
        ]
        marker_column.append(
            (
                mpatches.Ellipse(
                    (0.0, 0.0), width=1.6, height=1.0,
                    fill=False, edgecolor="red", linestyle="--",
                    linewidth=max(1.15 * np.sqrt(self.uav_marker_size / 120.0), 0.8),
                ),
                "Redundant pursuit segment",
            )
        )

        spacer = lambda label: (
            mlines.Line2D([], [], linestyle="None", marker=None, alpha=0.0), label
        )
        entries = uav_column + [spacer(" ")] + target_column + [spacer("  ")] + marker_column
        legend_handles, legend_labels = zip(*entries)
        ax.legend(
            legend_handles, legend_labels,
            loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1,
            fontsize=max(self.font_size - 2, 8), handletextpad=0.5,
            borderaxespad=0.0, labelspacing=0.65,
            handler_map={mpatches.Ellipse: HandlerEllipse()},
        )

    def _highlight_conflict_trajectory_segments(self, ax, data: dict[str, np.ndarray]) -> None:
        """Highlight and encircle each continuous duplicate-pursuit UAV segment."""
        uav_xy = data["uav_xy"]
        conflict = data["assignment_conflict"] & data["uav_valid"]
        marker_scale = np.sqrt(self.uav_marker_size / 120.0)
        finite_points = uav_xy[np.isfinite(uav_xy).all(axis=-1)]
        if len(finite_points):
            plot_span = np.ptp(finite_points, axis=0)
            min_width = max(float(plot_span[0]) * 0.035, 0.18)
            min_height = max(float(plot_span[1]) * 0.035, 0.18)
        else:
            min_width = min_height = 0.18

        for uav_index in range(conflict.shape[1]):
            mask = conflict[:, uav_index]
            padded = np.concatenate(([False], mask, [False])).astype(np.int8)
            transitions = np.diff(padded)
            starts = np.flatnonzero(transitions == 1)
            ends = np.flatnonzero(transitions == -1)
            for start, end in zip(starts, ends):
                points = uav_xy[start:end, uav_index]
                points = points[np.isfinite(points).all(axis=-1)]
                if len(points) == 0:
                    continue
                ax.plot(
                    points[:, 0], points[:, 1], color="red", linewidth=5.0,
                    alpha=0.24, solid_capstyle="round", zorder=3,
                )
                low = points.min(axis=0)
                high = points.max(axis=0)
                center = 0.5 * (low + high)
                segment_width = float(high[0] - low[0])
                segment_height = float(high[1] - low[1])
                base_width = max(segment_width * 1.25, min_width)
                base_height = max(segment_height * 1.25, min_height)
                width = max(base_width * marker_scale, segment_width * 1.05)
                height = max(base_height * marker_scale, segment_height * 1.05)
                ellipse = mpatches.Ellipse(
                    center, width=width, height=height, fill=False,
                    edgecolor="red", linewidth=max(1.15 * marker_scale, 0.8),
                    linestyle="--", alpha=0.75, zorder=4,
                )
                ax.add_patch(ellipse)

    def _plot_assignment_timeline(self, ax, data: dict[str, np.ndarray], target_colors) -> None:
        selected = data["selected_target_idx"]
        time_s = data["time_s"]
        num_uavs = selected.shape[1]
        # -1 maps to the first (light gray) color; target j maps to color j+1.
        timeline = (selected.T + 1).astype(np.int64)
        colors = ["#eeeeee"] + [target_colors[i % len(target_colors)] for i in range(self.env.E)]
        cmap = matplotlib.colors.ListedColormap(colors)
        sample_dt = float(self.env.step_dt)
        # Treat each recorded policy choice as one exact [t, t + dt) cell.
        # pcolormesh consumes explicit cell edges, so conflict overlays cannot
        # spill into the adjacent "No valid target" cell at transitions.
        time_edges = np.concatenate((time_s, [float(time_s[-1] + sample_dt)]))
        uav_edges = np.arange(num_uavs + 1, dtype=np.float64) - 0.5
        norm = matplotlib.colors.BoundaryNorm(
            np.arange(-0.5, self.env.E + 1.5, 1.0), cmap.N
        )
        ax.pcolormesh(
            time_edges,
            uav_edges,
            timeline,
            cmap=cmap,
            norm=norm,
            shading="flat",
            rasterized=True,
        )
        right = float(time_edges[-1])
        ax.set_ylim(num_uavs - 0.5, -0.5)

        # Defensive mask: never draw redundant-pursuit hatching over the
        # categorical "No valid target" value (-1), including older NPZ files.
        conflict = data["assignment_conflict"] & (selected >= 0)
        marker_scale = np.sqrt(self.uav_marker_size / 120.0)
        has_conflict = bool(conflict.any())
        for uav_index in range(num_uavs):
            mask = conflict[:, uav_index]
            padded = np.concatenate(([False], mask, [False])).astype(np.int8)
            transitions = np.diff(padded)
            starts = np.flatnonzero(transitions == 1)
            ends = np.flatnonzero(transitions == -1)
            for start, end in zip(starts, ends):
                left = float(time_edges[start])
                right_edge = float(time_edges[end])
                duration = right_edge - left
                conflict_patch = mpatches.Rectangle(
                    (left, float(uav_index) - 0.47),
                    width=duration,
                    height=0.94,
                    fill=False,
                    edgecolor="red",
                    linewidth=max(1.1 * marker_scale, 0.8),
                    hatch="////",
                    alpha=0.9,
                    zorder=3,
                )
                ax.add_patch(conflict_patch)
        ax.set_yticks(np.arange(num_uavs), labels=[f"UAV {i}" for i in range(num_uavs)])
        ax.set_xlabel("Time (s)", fontsize=self.font_size)
        ax.tick_params(axis="both", labelsize=self.font_size - 1)
        ax.set_xlim(float(time_s[0]), right)
        ax.grid(False)
        legend_handles = [
            mpatches.Patch(facecolor="#eeeeee", edgecolor="#cccccc", label="No valid target")
        ]
        legend_handles.extend(
            mpatches.Patch(facecolor=target_colors[i % len(target_colors)], label=f"Target {i}")
            for i in np.flatnonzero(data["target_exists"].any(axis=0))
        )
        if has_conflict:
            legend_handles.append(
                mpatches.Patch(
                    facecolor="white", edgecolor="red", hatch="////",
                    linewidth=max(1.1 * marker_scale, 0.8),
                    label="Redundant pursuit",
                )
            )
        if legend_handles:
            ax.legend(
                handles=legend_handles, title="Selected Targets",
                loc="center left", bbox_to_anchor=(1.01, 0.5),
                ncol=1, fontsize=max(self.font_size - 2, 8),
                title_fontsize=max(self.font_size - 1, 9),
            )


def install_terminal_snapshot_hook(target_env, recorder: EpisodeRecorder) -> None:
    """Capture terminal state before DirectMARLEnv's automatic reset mutates it."""
    original_reset_idx = target_env._reset_idx

    def hooked_reset_idx(self, env_ids):
        recorder.capture_before_reset(env_ids)
        return original_reset_idx(env_ids)

    target_env._reset_idx = types.MethodType(hooked_reset_idx, target_env)


class NoOpVisualizationHelper:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, _name):
        return lambda *args, **kwargs: None


def disable_environment_visualization() -> None:
    """Skip the project's known headless ``set_debug_vis(False)`` stall path."""
    swarm_interception.VisualizationHelper = NoOpVisualizationHelper
    env_class = swarm_interception.SwarmInterceptionEnv
    original_set_debug_vis = env_class.set_debug_vis

    def patched_set_debug_vis(self, debug_vis, *args, **kwargs):
        visual_flags = (
            "debug_vis", "debug_vis_enemy", "gimbal_vis_enable", "gimbal_axis_vis_enable",
            "bearing_vis_enable", "traj_vis_enable",
        )
        any_visualization_enabled = any(bool(getattr(self.cfg, name, False)) for name in visual_flags)
        if not bool(debug_vis) and not any_visualization_enabled:
            return None
        return original_set_debug_vis(self, debug_vis, *args, **kwargs)

    env_class.set_debug_vis = patched_set_debug_vis
    print("[trajectory] Disabled environment debug-visualization initialization.", flush=True)


def main() -> None:
    set_global_seed(args_cli.seed)
    checkpoint_path = Path(args_cli.checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=1,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg.fix_range = True
    if hasattr(env_cfg, "seed"):
        env_cfg.seed = args_cli.seed
    if hasattr(env_cfg, "viewer") and env_cfg.viewer is not None:
        env_cfg.viewer.resolution = (args_cli.width, args_cli.height)

    if not args_cli.keep_env_visualization:
        for attr in (
            "debug_vis", "debug_vis_enemy", "gimbal_vis_enable", "gimbal_axis_vis_enable",
            "bearing_vis_enable", "traj_vis_enable", "per_train_data_print",
        ):
            if hasattr(env_cfg, attr):
                setattr(env_cfg, attr, False)
        # The helper only owns debug markers; replacing it avoids constructing
        # unnecessary marker objects during headless trajectory collection.
        disable_environment_visualization()

    algorithm = args_cli.algorithm.lower()
    try:
        experiment_cfg = load_cfg_from_registry(args_cli.task, f"skrl_{algorithm}_cfg_entry_point")
    except ValueError:
        experiment_cfg = load_cfg_from_registry(args_cli.task, "skrl_cfg_entry_point")
    experiment_cfg = deepcopy(experiment_cfg)
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    print(f"[trajectory] Creating environment for checkpoint: {checkpoint_path}", flush=True)
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    print("[trajectory] gym.make() returned.", flush=True)
    if isinstance(raw_env.unwrapped, DirectMARLEnv) and algorithm == "ppo":
        raw_env = multi_agent_to_single_agent(raw_env)
        print("[trajectory] Converted MARL environment for PPO.", flush=True)
    print("[trajectory] Creating skrl environment wrapper.", flush=True)
    env = SkrlVecEnvWrapper(raw_env, ml_framework="torch")
    print("[trajectory] skrl environment wrapper ready.", flush=True)
    target_env = env._unwrapped if hasattr(env, "_unwrapped") else env.unwrapped

    required = ("fr_pos", "enemy_pos", "yaw", "enemy_frozen", "terrain", "episode_length_buf", "step_dt")
    missing = [name for name in required if not hasattr(target_env, name)]
    if missing:
        env.close()
        raise AttributeError(f"Task {args_cli.task!r} does not expose required trajectory fields: {missing}")

    print("[trajectory] Creating policy runner.", flush=True)
    runner = Runner(env, experiment_cfg)
    print("[trajectory] Loading checkpoint.", flush=True)
    runner.agent.load(str(checkpoint_path))
    runner.agent.set_running_mode("eval")
    print("[trajectory] Checkpoint loaded; policy is in eval mode.", flush=True)

    recorder = EpisodeRecorder(
        target_env=target_env,
        env_id=0,
        output_dir=Path(args_cli.output_dir).expanduser().resolve(),
        arrow_stride=args_cli.arrow_stride,
        uav_marker_size=args_cli.uav_marker_size,
        plot_title=args_cli.plot_title,
        dpi=args_cli.dpi,
        font_size=args_cli.font_size,
        save_pdf=args_cli.save_pdf,
    )
    install_terminal_snapshot_hook(target_env, recorder)

    print("[trajectory] Resetting the first episode.", flush=True)
    obs, _ = env.reset()
    print("[trajectory] First reset returned; entering policy loop.", flush=True)
    recorder.start_episode()
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                outputs = runner.agent.act(obs, timestep=0, timesteps=0)
                actions = extract_actions(env, outputs)
                recorder.set_current_assignment(runner)
                inject_assignment_probs_if_needed(env, runner)
                obs, _, terminated, truncated, _ = env.step(actions)

            is_terminated = done_for_env(terminated, 0)
            is_truncated = done_for_env(truncated, 0)
            if is_terminated or is_truncated:
                recorder.finish_episode(is_terminated, is_truncated)
                # env.step() has already reset env 0; returned obs and these
                # internal fields belong to the next episode.
                recorder.start_episode()
            else:
                recorder.append_current()
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
