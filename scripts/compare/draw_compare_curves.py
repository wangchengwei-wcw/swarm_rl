#!/usr/bin/env python3
"""
Plot TensorBoard scalar curves from one or more event files in a paper-like style.

Fixes in this version:
1) No pandas dependency.
2) Supports --max-step while still using the built-in USER CONFIG.
   Example:
       python3 draw_compare_curves_fixed.py --max-step 600000
3) Use --no-max-step to ignore MAX_STEP and draw the full curve.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# ============================= USER CONFIG =============================
# Set this to True if you want to run the script with no CLI arguments,
# or only pass small override arguments such as --max-step / --output.
USE_BUILTIN_CONFIG = True

# Metric to plot
TAG = "Info / Episode_Metric/Success_Rate"

# Group name -> list of event file paths / glob patterns
GROUPS = {
    "baseline_direct_target": [
        "/home/wcw/swarm_rl/outputs/skrl/Swarm-Interception/flowline/2026-06-10_00-37-23_ippo_torch,ours/events.out.tfevents.1781023046.wp.1524118.0",
    ],
    "soft_attention_bug": [
        "/home/wcw/swarm_rl/outputs/skrl/Swarm-Interception/flowline/2026-06-12_23-29-27_ippo_torch/events.out.tfevents.1781278172.wp.459392.0",
    ],
    # "Global only": [
    #     "/home/wcw/compare/checkpoints/2026-04-07_13-51-48_ippo_torch,3v3最新全局教师完整训练/events.out.tfevents.1775569911.wp.1698263.0",
    # ],
}

# Plot style / aggregation
RECURSIVE = True                 # allow ** globs
AGGREGATE = "median"            # median / mean / max
BAND = "iqr"                    # none / iqr / std
SMOOTH = 9                       # causal rolling window
INTERPOLATE = True               # align different runs onto a shared x-grid before aggregation
GRID_POINTS: Optional[int] = None

# Only plot data with step <= MAX_STEP. Set to None to plot the full curve.
MAX_STEP: Optional[int] = 600_000

# Figure labels
XLABEL = "Timesteps"
YLABEL = "Success Rate"
TITLE = "Comparison of Success Rate"
X_IN_MILLIONS = True
LEGEND_LOC = "best"
FIGSIZE = (7.2, 4.8)
DPI = 180
OUTPUT = "/home/wcw/compare/outputs/Success_Rate11.png"
SHOW = False                     # True -> pop up window; False -> only save

# If you only want to inspect available tags in one file, put the file path here.
LIST_TAGS_FILE: Optional[str] = None
# ======================================================================


Run = Tuple[np.ndarray, np.ndarray]  # (step, value)


def infer_event_files(paths: Sequence[str], recursive: bool = False) -> List[str]:
    files: List[str] = []
    for p in paths:
        matches = glob.glob(p, recursive=recursive)
        if not matches:
            if os.path.isfile(p):
                matches = [p]
            elif os.path.isdir(p):
                pattern = os.path.join(p, "**" if recursive else "", "events.out.tfevents.*")
                matches = glob.glob(pattern, recursive=recursive)
        for m in matches:
            if os.path.isdir(m):
                pattern = os.path.join(m, "**" if recursive else "", "events.out.tfevents.*")
                files.extend(glob.glob(pattern, recursive=recursive))
            elif os.path.basename(m).startswith("events.out.tfevents"):
                files.append(m)
    seen = set()
    ordered: List[str] = []
    for f in files:
        if f not in seen:
            seen.add(f)
            ordered.append(f)
    return ordered


def method_name_from_path(path: str, level: int = 1) -> str:
    p = Path(path).resolve()
    parents = p.parents
    if level < len(parents):
        return parents[level - 1].name
    return p.parent.name or p.stem


def list_scalar_tags(event_file: str) -> List[str]:
    ea = EventAccumulator(event_file)
    ea.Reload()
    return list(ea.Tags().get("scalars", []))


def load_scalar(event_file: str, tag: str) -> Run:
    ea = EventAccumulator(event_file)
    ea.Reload()
    scalar_tags = ea.Tags().get("scalars", [])
    if tag not in scalar_tags:
        raise KeyError(f"Tag not found in {event_file}: {tag}")
    events = ea.Scalars(tag)
    steps = np.asarray([e.step for e in events], dtype=np.float64)
    values = np.asarray([e.value for e in events], dtype=np.float64)
    return steps, values


def apply_max_step(run: Run, max_step: Optional[int]) -> Run:
    steps, values = run
    if max_step is None:
        return steps, values
    mask = steps <= float(max_step)
    return steps[mask], values[mask]


def rolling_smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or y.size == 0:
        return y
    window = int(window)
    cumsum = np.concatenate([[0.0], np.cumsum(y, dtype=np.float64)])
    out = np.empty_like(y, dtype=np.float64)
    for i in range(y.size):
        start = max(0, i - window + 1)
        count = i - start + 1
        out[i] = (cumsum[i + 1] - cumsum[start]) / count
    return out


def build_shared_grid(runs: List[Run], num_points: Optional[int] = None) -> np.ndarray:
    nonempty = [(x, y) for x, y in runs if x.size > 0]
    if not nonempty:
        return np.asarray([], dtype=np.float64)
    min_step = max(float(x.min()) for x, _ in nonempty)
    max_step = min(float(x.max()) for x, _ in nonempty)
    if min_step >= max_step:
        return np.unique(np.concatenate([x for x, _ in nonempty]))
    if num_points is None:
        num_points = int(np.median([x.size for x, _ in nonempty]))
        num_points = max(num_points, 50)
    return np.linspace(min_step, max_step, int(num_points), dtype=np.float64)


def interpolate_to_grid(runs: List[Run], grid: np.ndarray) -> np.ndarray:
    values = []
    for steps, y in runs:
        if steps.size == 0:
            continue
        order = np.argsort(steps)
        x_sorted = steps[order]
        y_sorted = y[order]
        unique_x, unique_idx = np.unique(x_sorted, return_index=True)
        unique_y = y_sorted[unique_idx]
        if unique_x.size == 1:
            yi = np.full_like(grid, unique_y[0], dtype=np.float64)
        else:
            yi = np.interp(grid, unique_x, unique_y)
        values.append(yi)
    if not values:
        return np.empty((0, grid.size), dtype=np.float64)
    return np.vstack(values)


def aggregate_matrix(x: np.ndarray, mat: np.ndarray, aggregate: str) -> Dict[str, np.ndarray]:
    if mat.size == 0 or mat.shape[0] == 0:
        return empty_curve()
    if aggregate == "median":
        center = np.median(mat, axis=0)
    elif aggregate == "mean":
        center = np.mean(mat, axis=0)
    elif aggregate == "max":
        center = np.max(mat, axis=0)
    else:
        raise ValueError(f"Unsupported aggregate: {aggregate}")
    return {
        "step": x,
        "center": center,
        "q25": np.quantile(mat, 0.25, axis=0),
        "q75": np.quantile(mat, 0.75, axis=0),
        "std": np.std(mat, axis=0, ddof=0),
        "count": np.full(x.shape, mat.shape[0], dtype=np.float64),
    }


def aggregate_unaligned(runs: List[Run], aggregate: str) -> Dict[str, np.ndarray]:
    buckets: Dict[float, List[float]] = {}
    for steps, values in runs:
        for s, v in zip(steps, values):
            buckets.setdefault(float(s), []).append(float(v))
    if not buckets:
        return empty_curve()
    xs = np.asarray(sorted(buckets.keys()), dtype=np.float64)
    vals = [np.asarray(buckets[float(s)], dtype=np.float64) for s in xs]
    if aggregate == "median":
        center = np.asarray([np.median(v) for v in vals])
    elif aggregate == "mean":
        center = np.asarray([np.mean(v) for v in vals])
    elif aggregate == "max":
        center = np.asarray([np.max(v) for v in vals])
    else:
        raise ValueError(f"Unsupported aggregate: {aggregate}")
    return {
        "step": xs,
        "center": center,
        "q25": np.asarray([np.quantile(v, 0.25) for v in vals]),
        "q75": np.asarray([np.quantile(v, 0.75) for v in vals]),
        "std": np.asarray([np.std(v, ddof=0) for v in vals]),
        "count": np.asarray([v.size for v in vals], dtype=np.float64),
    }


def empty_curve() -> Dict[str, np.ndarray]:
    z = np.asarray([], dtype=np.float64)
    return {"step": z, "center": z, "q25": z, "q75": z, "std": z, "count": z}


def smooth_curve(curve: Dict[str, np.ndarray], smooth: int) -> Dict[str, np.ndarray]:
    out = dict(curve)
    out["center_s"] = rolling_smooth(curve["center"], smooth)
    out["q25_s"] = rolling_smooth(curve["q25"], smooth)
    out["q75_s"] = rolling_smooth(curve["q75"], smooth)
    out["std_s"] = rolling_smooth(curve["std"], smooth)
    return out


def fmt_million(x: float, _pos=None) -> str:
    if abs(x) >= 1_000_000:
        return f"{x/1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"{x/1_000:.0f}K"
    return f"{x:.0f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot TensorBoard scalar curves in a paper-like style")
    parser.add_argument("--tag", type=str, default=None, help="Scalar tag to plot")
    parser.add_argument("--inputs", nargs="*", default=None, help="Event files, directories, or glob patterns")
    parser.add_argument(
        "--group",
        nargs="+",
        action="append",
        default=None,
        metavar=("LABEL", "PATH"),
        help="Manually group runs under one method label. Example: --group method_a run1/events.* run2/events.*",
    )
    parser.add_argument("--recursive", action="store_true", default=None, help="Enable recursive glob expansion")
    parser.add_argument("--aggregate", choices=["median", "mean", "max"], default=None)
    parser.add_argument("--band", choices=["none", "iqr", "std"], default=None)
    parser.add_argument("--smooth", type=int, default=None, help="Rolling window for smoothing")
    parser.add_argument("--interpolate", action="store_true", default=None, help="Interpolate runs onto a shared grid")
    parser.add_argument("--no-interpolate", action="store_true", default=False, help="Disable interpolation when using built-in config")
    parser.add_argument("--grid-points", type=int, default=None)
    parser.add_argument("--max-step", type=int, default=None, help="Only plot scalar records with step <= this value")
    parser.add_argument("--no-max-step", action="store_true", default=False, help="Ignore MAX_STEP and plot the full curve")
    parser.add_argument("--xlabel", type=str, default=None)
    parser.add_argument("--ylabel", type=str, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--dpi", type=int, default=None)
    parser.add_argument("--figsize", nargs=2, type=float, default=None, metavar=("W", "H"))
    parser.add_argument("--no-show", action="store_true", default=None)
    parser.add_argument("--show", action="store_true", default=False)
    parser.add_argument("--x-in-millions", action="store_true", default=None)
    parser.add_argument("--plain-x", action="store_true", default=False, help="Disable K/M x-axis formatting")
    parser.add_argument("--legend-loc", type=str, default=None)
    parser.add_argument("--list-tags", type=str, default=None, help="Print scalar tags in one event file and exit")
    parser.add_argument("--label-level", type=int, default=None)
    return parser.parse_args()


def build_config_from_builtin() -> argparse.Namespace:
    groups_as_cli = []
    for label, paths in GROUPS.items():
        groups_as_cli.append([label, *paths])

    return argparse.Namespace(
        tag=TAG,
        inputs=[],
        group=groups_as_cli,
        recursive=RECURSIVE,
        aggregate=AGGREGATE,
        band=BAND,
        smooth=SMOOTH,
        interpolate=INTERPOLATE,
        grid_points=GRID_POINTS,
        max_step=MAX_STEP,
        xlabel=XLABEL,
        ylabel=YLABEL,
        title=TITLE,
        output=OUTPUT,
        dpi=DPI,
        figsize=list(FIGSIZE),
        no_show=(not SHOW),
        x_in_millions=X_IN_MILLIONS,
        legend_loc=LEGEND_LOC,
        list_tags=LIST_TAGS_FILE,
        label_level=1,
    )


def build_config_from_cli(cli: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        tag=cli.tag,
        inputs=cli.inputs or [],
        group=cli.group,
        recursive=bool(cli.recursive),
        aggregate=cli.aggregate or "median",
        band=cli.band or "none",
        smooth=cli.smooth if cli.smooth is not None else 1,
        interpolate=bool(cli.interpolate),
        grid_points=cli.grid_points,
        max_step=None if cli.no_max_step else cli.max_step,
        xlabel=cli.xlabel or "Timesteps",
        ylabel=cli.ylabel,
        title=cli.title,
        output=cli.output or "curve.png",
        dpi=cli.dpi or 180,
        figsize=cli.figsize or [7.2, 4.8],
        no_show=True if cli.no_show is None else bool(cli.no_show),
        x_in_millions=bool(cli.x_in_millions),
        legend_loc=cli.legend_loc or "best",
        list_tags=cli.list_tags,
        label_level=cli.label_level or 1,
    )


def override_builtin_with_cli(base: argparse.Namespace, cli: argparse.Namespace) -> argparse.Namespace:
    # Allow common command-line overrides while still using USER CONFIG.
    for name in ["tag", "aggregate", "band", "smooth", "grid_points", "xlabel", "ylabel", "title", "output", "dpi", "figsize", "legend_loc", "list_tags", "label_level"]:
        value = getattr(cli, name, None)
        if value is not None:
            setattr(base, name, value)
    if cli.recursive is not None:
        base.recursive = bool(cli.recursive)
    if cli.interpolate is not None:
        base.interpolate = bool(cli.interpolate)
    if cli.no_interpolate:
        base.interpolate = False
    if cli.no_max_step:
        base.max_step = None
    elif cli.max_step is not None:
        base.max_step = cli.max_step
    if cli.no_show is not None:
        base.no_show = bool(cli.no_show)
    if cli.show:
        base.no_show = False
    if cli.x_in_millions is not None and cli.x_in_millions:
        base.x_in_millions = True
    if cli.plain_x:
        base.x_in_millions = False
    return base


def run_plot(args: argparse.Namespace) -> None:
    if args.list_tags:
        tags = list_scalar_tags(args.list_tags)
        print("Scalar tags:")
        for t in tags:
            print(f" - {t}")
        return

    if not args.tag:
        raise SystemExit("Please provide --tag, or use --list-tags to inspect a file.")

    groups: Dict[str, List[str]] = {}

    if args.group:
        for group_spec in args.group:
            if len(group_spec) < 2:
                raise SystemExit("Each --group needs at least a LABEL and one PATH")
            label = group_spec[0]
            paths = group_spec[1:]
            files = infer_event_files(paths, recursive=args.recursive)
            if not files:
                print(f"[WARN] No event files found for group '{label}'")
                continue
            groups.setdefault(label, []).extend(files)

    if args.inputs:
        files = infer_event_files(args.inputs, recursive=args.recursive)
        for f in files:
            label = method_name_from_path(f, level=args.label_level)
            groups.setdefault(label, []).append(f)

    if not groups:
        raise SystemExit("No event files found. Check paths in USER CONFIG or CLI arguments.")

    method_curves: Dict[str, Dict[str, np.ndarray]] = {}

    for label, files in groups.items():
        run_dfs: List[Run] = []
        for f in files:
            try:
                run = load_scalar(f, args.tag)
                run = apply_max_step(run, args.max_step)
                if run[0].size > 0:
                    run_dfs.append(run)
            except Exception as e:
                print(f"[WARN] Skip {f}: {e}")

        if not run_dfs:
            print(f"[WARN] No valid runs for label '{label}' and tag '{args.tag}'")
            continue

        if args.interpolate and len(run_dfs) >= 2:
            grid = build_shared_grid(run_dfs, num_points=args.grid_points)
            mat = interpolate_to_grid(run_dfs, grid)
            curve = aggregate_matrix(grid, mat, aggregate=args.aggregate)
        else:
            curve = aggregate_unaligned(run_dfs, aggregate=args.aggregate)

        if curve["step"].size == 0:
            print(f"[WARN] Empty curve for label '{label}' after filtering")
            continue
        method_curves[label] = smooth_curve(curve, args.smooth)

    if not method_curves:
        raise SystemExit("No curves to plot after loading the requested tag.")

    plt.figure(figsize=tuple(args.figsize), dpi=args.dpi)

    for label in sorted(method_curves.keys()):
        curve = method_curves[label]
        x = curve["step"]
        y = curve["center_s"]
        line, = plt.plot(x, y, linewidth=2.2, label=label)

        if args.band == "iqr":
            plt.fill_between(x, curve["q25_s"], curve["q75_s"], alpha=0.16, color=line.get_color())
        elif args.band == "std":
            std = curve["std_s"]
            plt.fill_between(x, y - std, y + std, alpha=0.16, color=line.get_color())

    plt.xlabel(args.xlabel, fontsize=20)
    plt.ylabel(args.ylabel or args.tag, fontsize=20)
    if args.title:
        plt.title(args.title, fontsize=20)
    plt.legend(frameon=False, fontsize=20, loc=args.legend_loc)
    plt.grid(True, alpha=0.22)

    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if args.x_in_millions:
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_million))
    if args.max_step is not None:
        ax.set_xlim(right=int(args.max_step))

    plt.tight_layout()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved plot to: {out_path}")

    if not args.no_show:
        plt.show()


def main() -> None:
    cli = parse_args()

    uses_dataset_cli = bool(cli.tag or cli.inputs or cli.group or cli.list_tags)
    if USE_BUILTIN_CONFIG and not uses_dataset_cli:
        args = override_builtin_with_cli(build_config_from_builtin(), cli)
    elif USE_BUILTIN_CONFIG and uses_dataset_cli and not (cli.inputs or cli.group) and not cli.list_tags:
        # Allows: python3 script.py --tag "..." --max-step 600000
        # while still using built-in GROUPS.
        args = override_builtin_with_cli(build_config_from_builtin(), cli)
    else:
        args = build_config_from_cli(cli)
    run_plot(args)


if __name__ == "__main__":
    main()
