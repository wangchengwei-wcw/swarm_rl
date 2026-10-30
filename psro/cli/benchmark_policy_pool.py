"""Cross-evaluate frozen policies; run with --help, no Isaac import needed.

All paths in the benchmark YAML are relative to that YAML. Rows are evaluated
policies, columns are fixed opponents. Evaluation is delegated to the existing
Isaac subprocess evaluator. Never trains policies or modifies their PSRO runs.

# 检查配置和策略文件，不启动仿真
/home/wcw/env_isaaclab50/bin/python -m psro.cli.benchmark_policy_pool \
  --manifest psro/configs/benchmark_policy_pool.yaml \
  --output outputs/policy_benchmark/main --dry-run

# 正式评测，同时输出两种热力图
python -m psro.cli.benchmark_policy_pool \
  --manifest psro/configs/benchmark_policy_pool.yaml \
  --output outputs/policy_benchmark/main --metric both

# 不启动仿真，重新画已有结果（中断后的部分矩阵也可以画）
/home/wcw/env_isaaclab50/bin/python -m psro.cli.benchmark_policy_pool \
  --output outputs/policy_benchmark/main --plot-only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import yaml

from psro.core.config import load_yaml
from psro.core.policy_pool import PolicyPool
from psro.core.policy_registry import StrategyMetadata
from psro.evaluation.payoff_evaluator import PayoffEvaluator, EVALUATION_SCHEMA_VERSION


def resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def select(entries: list, player: str, base: Path) -> list[tuple[str, StrategyMetadata]]:
    """Entries select explicit pool IDs, last N learned policies, or checkpoints."""
    result = []
    for entry in entries:
        label = entry['label']
        if 'run_dir' in entry:
            run = resolve(base, entry['run_dir'])
            pool = PolicyPool.load(run / f'{player}_pool.json')
            if pool.player != player:
                raise ValueError(f'Wrong player in {run}')
            if 'strategy_ids' in entry:
                strategies = [pool.get_strategy(s) for s in entry['strategy_ids']]
            elif 'last_n' in entry:
                count = int(entry['last_n'])
                strategies = sorted(
                    (s for s in pool if s.strategy_type == 'checkpoint'),
                    key=lambda s: (s.round, s.strategy_id),
                )
                if count <= 0 or count > len(strategies):
                    raise ValueError(f'{label}: last_n exceeds available learned policies')
                strategies = strategies[-count:]
            else:
                raise ValueError(f'{label}: specify strategy_ids or last_n')
        elif entry.get('controller') == 'apf':
            if player != 'evader':
                raise ValueError('APF is only supported for evaders')
            strategies = [StrategyMetadata(
                strategy_id='apf', player=player, strategy_type='rule_based',
                round=0, controller='apf', created_at='',
                controller_config=entry.get('controller_config', {}),
            )]
        else:
            checkpoint = resolve(base, entry['checkpoint_path'])
            config = resolve(base, entry['config_path']) if entry.get('config_path') else None
            if player == 'pursuer' and config is None:
                candidates = [checkpoint.parent / 'agent.yaml',
                              checkpoint.parent.parent / 'params' / 'agent.yaml']
                config = next((p for p in candidates if p.is_file()), None)
            strategies = [StrategyMetadata(
                strategy_id='direct', player=player, strategy_type='checkpoint',
                round=0, checkpoint_path=str(checkpoint),
                config_path=str(config) if config else None, created_at='',
            )]
        for strategy in strategies:
            if strategy.strategy_type == 'checkpoint':
                if not Path(strategy.checkpoint_path).is_file():
                    raise FileNotFoundError(strategy.checkpoint_path)
                if player == 'pursuer' and not strategy.config_path:
                    raise ValueError(f'{label}: pursuer requires config_path (agent.yaml)')
            if strategy.config_path and not Path(strategy.config_path).is_file():
                raise FileNotFoundError(strategy.config_path)
            display = label if len(strategies) == 1 else f'{label}/{strategy.strategy_id}'
            result.append((display, replace(strategy, strategy_id=f'{player}_{len(result):03d}')))
    labels = [label for label, _ in result]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError('Each side requires non-empty, unique display labels')
    return result


def metric_value(stats: dict, player: str, metric: str) -> float:
    if metric == 'payoff':
        return float(stats['payoff' if player == 'pursuer' else 'u_evader'])
    if player == 'pursuer':
        return float(stats['success_rate'])
    # Episode breakthrough, not per-target breach rate or 1 - pursuer success.
    return float(stats['termination_rates']['enemy_goal'])


def evaluation_config(manifest: dict, base: Path) -> dict:
    """Use one explicit saved run configuration for all matrix cells."""
    if manifest.get('config_run_dir'):
        path = resolve(base, manifest['config_run_dir']) / 'vanilla_psro.yaml'
    else:
        path = resolve(base, manifest['config'])
    config = load_yaml(path)
    environment = config['environment']
    overrides = environment.get('payoff_overrides', {})
    aeg = overrides.get('target_aeg_enable', not environment.get(
        'disable_aeg_during_payoff_eval', True))
    print(f'[Benchmark] shared evaluation config: {path}', flush=True)
    print(f'[Benchmark] AEG={aeg}; payoff_overrides={overrides}', flush=True)
    print('[Benchmark] training opponent_sampling.mode is unused for fixed pairs', flush=True)
    return config


def export(results: dict, output: Path, metric: str) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows, cols = results['policies'], results['opponents']
    matrix = np.full((len(rows), len(cols)), np.nan)
    for cell in results['cells']:
        matrix[cell['row'], cell['column']] = metric_value(
            cell['stats'], results['player'], metric)
    with (output / f'{metric}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['policy', *cols, 'uniform_opponent_mean'])
        for name, values in zip(rows, matrix):
            mean = float(values.mean()) if np.isfinite(values).all() else ''
            writer.writerow([name, *values, mean])
    fig, ax = plt.subplots(figsize=(max(8, len(cols) * .55), max(3, len(rows) * .6 + 2)))
    payoff = metric == 'payoff'
    artist = ax.imshow(matrix, aspect='auto', cmap='RdBu' if payoff else 'YlGnBu',
                       vmin=-1 if payoff else 0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha='right', fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=9)
    ax.set_xlabel('Fixed opponent policies')
    ax.set_ylabel(f"Evaluated {results['player']} policies")
    title = 'Payoff' if payoff else ('Task success rate' if results['player'] == 'pursuer'
                                   else 'Episode goal rate')
    ax.set_title(f"{results['player'].capitalize()} {title}")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=7)
    fig.colorbar(artist, ax=ax)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'{metric}.{suffix}', dpi=220)
    plt.close(fig)


def load_fixed_comparison(comparison_dir: Path) -> dict:
    """Read current candidate-only runs and older original/candidate runs."""
    arms = [arm for arm in ("original", "candidate")
            if (comparison_dir / arm / "final_evaluation.json").is_file()]
    if not arms:
        raise FileNotFoundError(f'No final_evaluation.json found in {comparison_dir}; '
                                'finish the final evaluation first')
    payloads = {}
    for arm in arms:
        path = comparison_dir / arm / "final_evaluation.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"Expected non-empty opponent results in {path}")
        payloads[arm] = payload
    pool_path = comparison_dir / 'frozen_evader_pool.json'
    opponents = (PolicyPool.load(pool_path).get_strategy_ids() if pool_path.is_file()
                 else list(payloads[arms[0]]))
    if any(set(payload) != set(opponents) for payload in payloads.values()):
        raise ValueError(
            "Final evaluations do not cover the same frozen opponent pool"
        )
    cells = []
    for row, arm in enumerate(arms):
        for column, opponent_id in enumerate(opponents):
            cells.append(
                dict(row=row, column=column, stats=payloads[arm][opponent_id])
            )
    return dict(
        player="pursuer",
        policies=list(arms),
        opponents=opponents,
        cells=cells,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', help='Benchmark YAML with config, policies, opponents')
    parser.add_argument('--output', required=True)
    parser.add_argument('--player', choices=['pursuer', 'evader'], help='Override manifest player')
    parser.add_argument('--metric', choices=['success_rate', 'payoff', 'both'], default='both')
    parser.add_argument('--dry-run', action='store_true', help='Validate and freeze plan without simulation')
    parser.add_argument('--plot-only', action='store_true', help='Replot existing results without simulation')
    parser.add_argument(
        '--fixed-comparison',
        help='Plot fixed-pool final_evaluation.json files without simulation',
    )
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    result_path = output / 'results.json'
    if args.fixed_comparison:
        comparison_dir = Path(args.fixed_comparison).expanduser().resolve()
        results = load_fixed_comparison(comparison_dir)
        output.mkdir(parents=True, exist_ok=True)
        result_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    elif args.plot_only:
        results = json.loads(result_path.read_text())
    else:
        if not args.manifest:
            parser.error('--manifest is required unless --plot-only')
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = yaml.safe_load(manifest_path.read_text())
        base = manifest_path.parent
        player = args.player or manifest.get('player', 'pursuer')
        if player not in ('pursuer', 'evader'):
            raise ValueError('player must be pursuer or evader')
        opponent = 'evader' if player == 'pursuer' else 'pursuer'
        rows = select(manifest['policies'], player, base)
        cols = select(manifest['opponents'], opponent, base)
        config = evaluation_config(manifest, base)
        seed_path = resolve(Path(config['_config_path']).parent, config['payoff']['fixed_seed_file'])
        seeds = (manifest['seeds'] if 'seeds' in manifest else
                 yaml.safe_load(seed_path.read_text())['evaluation']['seeds'])
        if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError('seeds must be a non-empty list of unique integers')
        episodes = int(manifest.get('episodes_per_pair', config['payoff']['episodes_per_pair']))
        num_envs = int(manifest.get('num_envs', config['environment'].get('num_envs_eval', 256)))
        if episodes < len(seeds) or num_envs <= 0:
            raise ValueError('episodes_per_pair must cover every seed; num_envs must be positive')
        config['payoff'].update(episodes_per_pair=episodes, num_envs=num_envs,
                               fixed_seed_file=str(output / 'seeds.yaml'))
        config['environment']['num_envs_eval'] = num_envs
        config['_config_path'] = str(output / 'evaluation_config.yaml')
        plan = dict(player=player, config=config, seeds=seeds,
                    evaluation_schema_version=EVALUATION_SCHEMA_VERSION,
                    policies=[dict(label=l, metadata=s.to_dict()) for l, s in rows],
                    opponents=[dict(label=l, metadata=s.to_dict()) for l, s in cols])
        # Content fingerprints prevent stale cache reuse after replacing a checkpoint.
        fingerprints = {}
        for _, strategy in rows + cols:
            for path in (strategy.checkpoint_path, strategy.config_path):
                if path and path not in fingerprints:
                    with open(path, 'rb') as f:
                        fingerprints[path] = hashlib.file_digest(f, 'sha256').hexdigest()
        plan['file_sha256'] = fingerprints
        output.mkdir(parents=True, exist_ok=True)
        plan_path = output / 'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('Output contains a different benchmark; choose a new --output directory')
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False))
        (output / 'evaluation_config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True))
        (output / 'seeds.yaml').write_text(yaml.safe_dump({'evaluation': {'seeds': seeds}}))
        print(f'{player}: {len(rows)} policies x {len(cols)} opponents; {episodes} episodes per pair', flush=True)
        for label, strategy in rows + cols:
            print(f'  {strategy.strategy_id}: {label}', flush=True)
        if args.dry_run:
            return
        results = dict(player=player, policies=[l for l, _ in rows],
                       opponents=[l for l, _ in cols], cells=[])
        evaluator = PayoffEvaluator(config, output)
        for i, (_, policy) in enumerate(rows):
            for j, (_, adversary) in enumerate(cols):
                pursuer, evader = (policy, adversary) if player == 'pursuer' else (adversary, policy)
                stats = evaluator.evaluate(pursuer, evader)
                results['cells'].append(dict(row=i, column=j, stats=stats))
                temporary = result_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))
                temporary.replace(result_path)
    for metric in (['success_rate', 'payoff'] if args.metric == 'both' else [args.metric]):
        export(results, output, metric)


if __name__ == '__main__':
    main()
