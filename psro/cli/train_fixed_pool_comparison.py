"""Train a single competence pursuer against a frozen evader pool.

The opponent set is derived from --parent by default: `--parent pursuer_003`
trains against the first 4 evaders (evader_000_apf, evader_001, evader_002,
evader_003) taken in the source evader pool's order. Pass --evader-ids
explicitly to override this behavior.

Training parameters are read from --config (default:
/home/wcw/swarm_rl/psro/configs/vanilla_psro.yaml), independent of the
source run's own YAML.

Default: prepare only. Pass --execute to train the candidate and evaluate
its final checkpoint. Existing plans can resume, but cannot change inputs.

python -m psro.cli.train_fixed_pool_comparison \
  --source-run psro/runs/2026-09-15_07-57-17_competence_nofov \
  --config /home/wcw/swarm_rl/psro/configs/vanilla_psro.yaml \
  --parent pursuer_004 \
  --steps 150000 \
  --seed 725 \
  --output psro/runs/fixed_pool_comparison_p004_junyun0 \
  --execute

150000 是额外训练的步数（vector steps）
--parent pursuer_003 表示：以已有的 pursuer_003 策略作为继续训练的初始化模型。


python -m psro.cli.train_fixed_pool_comparison \
  --source-run psro/runs/2026-09-15_07-57-17_competence_nofov \
  --parent-run psro/runs/fixed_pool_comparison_p004/candidate \
  --parent pursuer_candidate \
  --output-strategy-id pursuer_005 \
  --evader-ids \
    evader_000_apf \
    evader_001 \
    evader_002 \
    evader_003 \
    evader_004 \
    evader_005 \
  --config psro/configs/vanilla_psro.yaml \
  --steps 150000 \
  --seed 725 \
  --output psro/runs/fixed_pool_comparison_p005 \
  --execute

  
--source-run：提供 APF、E1～E5 的 evader 策略池。
--parent-run：提供你刚训练好的新 pursuer4。
--parent pursuer_candidate：选择上一轮输出的策略。
--output-strategy-id pursuer_005：将新策略登记为 pursuer_005。
--output：P5 的新训练目录，不能和 P4 使用相同目录。

"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil

import yaml

from psro.cli.run_vanilla_psro import prepare_config
from psro.core.config import load_yaml, pursuer_training_steps
from psro.core.policy_pool import PolicyPool
from psro.evaluation.payoff_evaluator import PayoffEvaluator


DEFAULT_CONFIG_PATH = '/home/wcw/swarm_rl/psro/configs/vanilla_psro.yaml'


def fingerprint(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def plan_differences(saved, current, prefix=''):
    """Describe changed inputs without dumping entire configurations."""
    if isinstance(saved, dict) and isinstance(current, dict):
        changes = []
        for key in sorted(saved.keys() | current.keys()):
            path = f'{prefix}.{key}' if prefix else key
            if key not in saved:
                changes.append(f'{path}: added')
            elif key not in current:
                changes.append(f'{path}: removed')
            else:
                changes.extend(plan_differences(saved[key], current[key], path))
        return changes
    return [] if saved == current else [f'{prefix}: saved={saved!r}, requested={current!r}']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True,
                        help='Source PSRO run that owns the evader pool')
    parser.add_argument(
        '--parent-run', default=None,
        help='Run containing the parent pursuer_pool.json; defaults to --source-run',
    )
    parser.add_argument('--config', default=DEFAULT_CONFIG_PATH,
                        help='Training config YAML (default: %(default)s)')
    parser.add_argument('--parent', default='pursuer_005')
    parser.add_argument(
        '--output-strategy-id', default='pursuer_candidate',
        help='Strategy ID written to the new candidate pursuer pool',
    )
    parser.add_argument('--evader-ids', nargs='+', default=None,
                        help='Evader pool IDs to train against. If omitted, '
                             'inferred from the numeric suffix of --parent: '
                             'pursuer_N trains against the first N+1 evaders '
                             'in the source evader pool.')
    parser.add_argument('--steps', type=int, default=None,
                        help='Explicit vector-step budget for this run; overrides YAML. '
                             'If omitted, use the YAML pursuer budget and selected pool size.')
    parser.add_argument('--seed', type=int, default=725)
    parser.add_argument('--output', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error('steps must be positive')

    source = Path(args.source_run).expanduser().resolve()
    parent_run = (
        Path(args.parent_run).expanduser().resolve()
        if args.parent_run else source
    )
    output = Path(args.output).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    if output == source or source in output.parents or output == parent_run or parent_run in output.parents:
        parser.error('Use an output directory outside the source and parent runs')
    if not config_path.is_file():
        parser.error(f'Config file not found: {config_path}')

    parent = PolicyPool.load(parent_run / 'pursuer_pool.json').get_strategy(args.parent)
    original = PolicyPool.load(source / 'evader_pool.json')

    # 若用户未显式指定 evader 集合，则从 parent 的数字后缀推导：
    # pursuer_003 -> 取源池中前 4 个 evader（evader_000_apf, evader_001, ..., evader_003）
    if args.evader_ids is None:
        match = re.search(r'(\d+)$', args.parent)
        if not match:
            parser.error(
                'Cannot infer evader IDs from --parent; '
                'please pass --evader-ids explicitly'
            )
        parent_index = int(match.group(1))
        available = list(original.get_strategy_ids())
        if parent_index + 1 > len(available):
            parser.error(
                f'--parent {args.parent} implies {parent_index + 1} evaders, '
                f'but the source evader pool only has {len(available)}: {available}'
            )
        args.evader_ids = available[: parent_index + 1]
        print(f'Inferred evader-ids from --parent {args.parent}: {args.evader_ids}',
              flush=True)

    if len(set(args.evader_ids)) != len(args.evader_ids):
        parser.error('evader IDs must be unique')

    pool = PolicyPool('evader', [original.get_strategy(s) for s in args.evader_ids])

    # 训练配置从 --config 读取，与源 run 的 YAML 无关
    config = prepare_config(load_yaml(config_path))
    if args.steps is None:
        args.steps = pursuer_training_steps(config['oracle']['pursuer'], len(pool))
    if config['opponent_sampling']['mode'] != 'competence':
        parser.error(f'Config {config_path} must use competence opponent sampling')
    if not parent.config_path:
        parser.error('Parent pursuer must include config_path')

    paths = [str(parent.checkpoint_path), str(parent.config_path), str(config_path)]
    paths += [str(p) for s in pool for p in (s.checkpoint_path, s.config_path) if p]
    plan = dict(source_run=str(source),
                parent_run=str(parent_run),
                output_strategy_id=args.output_strategy_id,
                config_path=str(config_path),
                parent=parent.to_dict(),
                opponents=[s.to_dict() for s in pool],
                steps=args.steps,
                seed=args.seed,
                config=config,
                sha256={p: fingerprint(p) for p in paths})

    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'comparison_plan.json'
    if plan_path.exists():
        changes = plan_differences(json.loads(plan_path.read_text()), plan)
        if changes:
            raise ValueError(
                f'Inputs changed for {output}:\n  ' + '\n  '.join(changes[:15])
                + '\nUse the saved inputs to resume, or a new --output directory '
                'for a different experiment. Existing results were not modified.'
            )
    elif any(output.iterdir()):
        raise ValueError('Output directory is not empty and has no comparison plan')
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False))

    def snapshot(path, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if fingerprint(destination) != plan['sha256'][path]:
                raise ValueError(f'Frozen snapshot changed: {destination}')
        else:
            shutil.copy2(path, destination)
        return str(destination)

    parent = replace(parent,
        checkpoint_path=snapshot(parent.checkpoint_path, output / 'frozen/parent/checkpoint.pt'),
        config_path=snapshot(parent.config_path, output / 'frozen/parent/agent.yaml'))
    frozen = PolicyPool('evader')
    for i, strategy in enumerate(pool):
        updates = {}
        for key, name in [('checkpoint_path', 'checkpoint.pt'), ('config_path', 'agent.yaml')]:
            path = getattr(strategy, key)
            if path:
                updates[key] = snapshot(path, output / f'frozen/evader_{i:03d}' / name)
        frozen.add_strategy(replace(strategy, **updates))
    frozen.save(output / 'frozen_evader_pool.json')
    print(f'Parent={args.parent}; opponents={frozen.get_strategy_ids()}; '
          f'steps={args.steps}; config={config_path}', flush=True)

    arm_dir = output / 'candidate'
    arm_dir.mkdir(exist_ok=True)
    effective = deepcopy(config)
    effective['_config_path'] = str(arm_dir / 'evaluation_config.yaml')
    oracle = effective['oracle']['pursuer']
    oracle.update(training_steps=args.steps, seed=args.seed,
                  parent_config=parent.config_path, prefer_latest_checkpoint=True,
                  opponent_sampling_enabled=True, success_rate_early_stop={'enabled': False})
    Path(effective['_config_path']).write_text(yaml.safe_dump(effective, allow_unicode=True))
    print(f'candidate: {arm_dir}; curriculum={effective["opponent_sampling"]["competence"]}',
          flush=True)

    if not args.execute:
        return

    from psro.training.oracle_trainer import OracleTrainer
    checkpoint = OracleTrainer(effective, arm_dir).train_pursuer_best_response(
        opponent_pool=frozen, opponent_meta_strategy=[1 / len(frozen)] * len(frozen),
        parent_checkpoint=parent.checkpoint_path, output_dir=arm_dir / 'pursuer_oracle',
        config=oracle)
    round_match = re.search(r'(\d+)$', args.output_strategy_id)
    output_round = int(round_match.group(1)) if round_match else parent.round + 1
    policy = replace(
        parent,
        strategy_id=args.output_strategy_id,
        round=output_round,
        parent_strategy_id=parent.strategy_id,
        checkpoint_path=checkpoint,
        config_path=str(arm_dir / 'pursuer_oracle/params/agent.yaml'),
    )
    PolicyPool('pursuer', [policy]).save(arm_dir / 'pursuer_pool.json')
    frozen.save(arm_dir / 'evader_pool.json')
    evaluator = PayoffEvaluator(effective, arm_dir)
    results = {}
    for opponent in frozen:
        results[opponent.strategy_id] = evaluator.evaluate(policy, opponent)
        temporary = arm_dir / 'final_evaluation.tmp'
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False))
        temporary.replace(arm_dir / 'final_evaluation.json')
    print(f'candidate: minimum SR={min(s["success_rate"] for s in results.values()):.3f}',
          flush=True)


if __name__ == '__main__':
    main()
