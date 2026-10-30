"""Train a single competence pursuer against a frozen evader pool.

Configure a bootstrap pursuer and evaders from any number of source runs:

python -m psro.cli.train_fixed_pool_comparison \
  --experiment psro/configs/fixed_pool_comparison.yaml --execute

Paths inside the experiment YAML are relative to that YAML. CLI --config,
--steps, --seed, --output, --output-strategy-id and --auc/--no-auc override
the corresponding experiment settings. Without --execute, only prepare inputs.

The opponent set is derived from --parent by default: `--parent pursuer_003`
trains against the first 4 evaders (evader_000_apf, evader_001, evader_002,
evader_003) taken in the source evader pool's order. Pass --evader-ids
explicitly to override this behavior.

Training parameters are read from --config (default:
/home/wcw/swarm_rl/psro/configs/vanilla_psro.yaml), independent of the
source run's own YAML.

Default: prepare only. Pass --execute to train the candidate and evaluate
its final checkpoint. Existing plans can resume with an increased step budget;
other training inputs must stay unchanged.
Resume by rerunning the same command with the same output and inputs; no
--resume flag is needed. The saved step budget is a total, not extra steps.
Add --auc to export the periodic fixed-pool success curve and normalized AUC.
This reuses curriculum-feedback evaluations; it does not launch held-out tests.

python -m psro.cli.train_fixed_pool_comparison \
  --source-run psro/runs/2026-09-15_07-57-17_competence_nofov \
  --config /home/wcw/swarm_rl/psro/configs/vanilla_psro.yaml \
  --parent pursuer_004 \
  --steps 150000 \
  --seed 725 \
  --output psro/runs/fixed_pool_comparison_p004_junyun0 \
  --execute

python -m psro.cli.train_fixed_pool_comparison \
  --experiment psro/configs/fixed_pool_comparison.yaml \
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
from psro.cli.benchmark_policy_pool import resolve, select
from psro.core.config import load_yaml, opponent_evaluation_interval, pursuer_training_steps
from psro.core.policy_pool import PolicyPool
from psro.core.payoff_matrix import PayoffMatrix
from psro.core.policy_registry import StrategyMetadata
from psro.evaluation.payoff_evaluator import PayoffEvaluator


DEFAULT_CONFIG_PATH = '/home/wcw/swarm_rl/psro/configs/vanilla_psro.yaml'


def fingerprint(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def plan_differences(saved, current, prefix=''):
    """Compare persisted JSON inputs, allowing tuples to round-trip as lists."""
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
    if isinstance(saved, (list, tuple)) and isinstance(current, (list, tuple)):
        if len(saved) != len(current):
            return [f'{prefix}: sequence length changed from {len(saved)} to {len(current)}']
        changes = []
        for index, (before, after) in enumerate(zip(saved, current)):
            changes.extend(plan_differences(before, after, f'{prefix}[{index}]'))
        return changes
    return [] if saved == current else [f'{prefix}: saved={saved!r}, requested={current!r}']


def resume_plan_differences(saved, current):
    """Allow a larger total budget, retaining all policy/config checks."""
    comparable = deepcopy(saved)
    config_path = current.get('config_path')
    if (config_path and config_path == saved.get('config_path')
            and not plan_differences(saved['config'], current['config'])):
        # Compare the resolved training settings, so comments/formatting in the
        # training YAML cannot block a resume. Policy file hashes remain checked.
        comparable['sha256'][config_path] = current['sha256'][config_path]
    if current['steps'] >= saved['steps']:
        comparable['steps'] = current['steps']
        experiment_path = current.get('experiment_path')
        if experiment_path and experiment_path == saved.get('experiment_path'):
            before = deepcopy(saved['experiment'])
            after = deepcopy(current['experiment'])
            before.pop('steps', None)
            after.pop('steps', None)
            if not plan_differences(before, after):
                comparable['experiment'] = current['experiment']
                # YAML formatting/comments and the budget are not training inputs.
                comparable['sha256'][experiment_path] = current['sha256'][experiment_path]
    return plan_differences(comparable, current)


def export_final_payoffs(output, policy, opponents, results):
    """Expose completed fixed-pool results in the standard PSRO plot format."""
    ids = opponents.get_strategy_ids()
    if set(results) != set(ids):
        raise ValueError('Final evaluation does not cover the frozen opponent pool')
    matrix = PayoffMatrix([policy.strategy_id], ids)
    for opponent_id in ids:
        stats = results[opponent_id]
        matrix.set_result(policy.strategy_id, opponent_id, stats['payoff'], stats)
    for directory in (Path(output), Path(output) / 'candidate'):
        matrix.save(directory / 'payoff_matrix.npy', directory / 'payoff_stats.json')


def experiment_inputs(path):
    """Resolve one explicit parent and a labeled pool from multiple sources."""
    path = Path(path).expanduser().resolve()
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(spec, dict):
        raise ValueError(f'Expected an experiment YAML mapping: {path}')
    allowed = {'config', 'output', 'steps', 'seed', 'auc', 'output_strategy_id',
               'pursuer', 'evaders'}
    if set(spec) - allowed:
        raise ValueError(f'Unknown experiment settings: {sorted(set(spec) - allowed)}')
    base = path.parent
    parent_spec = spec.get('pursuer')
    if not isinstance(parent_spec, dict):
        raise ValueError('Experiment requires a pursuer mapping')
    source_runs = []
    parent_run = None
    if 'run_dir' in parent_spec:
        if set(parent_spec) - {'run_dir', 'strategy_id'} or not parent_spec.get('strategy_id'):
            raise ValueError('pursuer run selection requires run_dir and one strategy_id')
        parent_run = resolve(base, parent_spec['run_dir'])
        source_runs.append(parent_run)
        parent_pool = PolicyPool.load(parent_run / 'pursuer_pool.json')
        if parent_pool.player != 'pursuer':
            raise ValueError('Expected a pursuer policy pool')
        parent = parent_pool.get_strategy(parent_spec['strategy_id'])
    else:
        if set(parent_spec) - {'checkpoint_path', 'config_path'}:
            raise ValueError('Direct pursuer selection accepts checkpoint_path and config_path')
        if not parent_spec.get('checkpoint_path') or not parent_spec.get('config_path'):
            raise ValueError('pursuer requires both checkpoint_path (.pt) and config_path (agent.yaml)')
        parent = StrategyMetadata(
            strategy_id='pursuer_bootstrap', player='pursuer', strategy_type='checkpoint',
            round=0, algorithm='ADTD-IPPO', created_at='',
            checkpoint_path=str(resolve(base, parent_spec['checkpoint_path'])),
            config_path=str(resolve(base, parent_spec['config_path'])),
        )
    if parent.strategy_type != 'checkpoint' or not parent.config_path:
        raise ValueError('Parent pursuer must be a checkpoint with an agent config')
    for value in (parent.checkpoint_path, parent.config_path):
        if not Path(value).is_file():
            raise FileNotFoundError(value)

    entries = spec.get('evaders')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Experiment evaders must be a non-empty list')
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Each evader selection must be a mapping')
        label = entry.get('label', '')
        if not isinstance(label, str) or not re.fullmatch(r'[\w.-]+', label) or label in {'.', '..'}:
            raise ValueError('Each evader label must contain only letters, digits, _, . or -')
        if 'run_dir' in entry:
            if (set(entry) - {'label', 'run_dir', 'strategy_ids', 'last_n'}
                    or ('strategy_ids' in entry) == ('last_n' in entry)):
                raise ValueError(f'{label}: use run_dir and exactly one of strategy_ids or last_n')
            if 'strategy_ids' in entry and (
                not isinstance(entry['strategy_ids'], list) or not entry['strategy_ids']
                or any(not isinstance(s, str) or not s for s in entry['strategy_ids'])
                or len(set(entry['strategy_ids'])) != len(entry['strategy_ids'])
            ):
                raise ValueError(f'{label}: strategy_ids must be non-empty unique strings')
            if 'last_n' in entry and (type(entry['last_n']) is not int or entry['last_n'] <= 0):
                raise ValueError(f'{label}: last_n must be a positive integer')
            source_runs.append(resolve(base, entry['run_dir']))
        elif 'controller' in entry:
            if entry['controller'] != 'apf' or set(entry) - {'label', 'controller', 'controller_config'}:
                raise ValueError(f'{label}: only the apf controller is supported')
        elif not entry.get('checkpoint_path') or set(entry) - {'label', 'checkpoint_path', 'config_path'}:
            raise ValueError(f'{label}: select a run, an APF controller, or a checkpoint_path')
    selections = select(entries, 'evader', base)
    # Source runs commonly reuse evader_001 etc.; keep their labels in the IDs
    # so both policies can coexist in the frozen pool and evaluation filenames.
    pool = PolicyPool('evader')
    for label, strategy in selections:
        strategy_id = label.replace('/', '__')
        if not re.fullmatch(r'[\w.-]+', strategy_id):
            raise ValueError(f'Unsafe opponent ID: {strategy_id}')
        pool.add_strategy(replace(strategy, strategy_id=strategy_id))
    return path, spec, parent, pool, parent_run, list(dict.fromkeys(source_runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', help='YAML selecting the pursuer, evaders and run settings')
    parser.add_argument('--source-run',
                        help='Source PSRO run that owns the evader pool')
    parser.add_argument(
        '--parent-run', default=None,
        help='Run containing the parent pursuer_pool.json; defaults to --source-run',
    )
    parser.add_argument('--config', help=f'Training config YAML (legacy default: {DEFAULT_CONFIG_PATH})')
    parser.add_argument('--parent', help='Parent strategy ID (legacy default: pursuer_005)')
    parser.add_argument(
        '--output-strategy-id', default=None,
        help='Strategy ID written to the new candidate pursuer pool',
    )
    parser.add_argument('--evader-ids', nargs='+', default=None,
                        help='Evader pool IDs to train against. If omitted, '
                             'inferred from the numeric suffix of --parent: '
                             'pursuer_N trains against the first N+1 evaders '
                             'in the source evader pool.')
    parser.add_argument('--steps', type=int, default=None,
                        help='Explicit vector-step budget for this run; overrides YAML. '
                             'Can increase on resume; this is a total, not extra steps. '
                             'If omitted, use the YAML pursuer budget and selected pool size.')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--output')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--auc', action=argparse.BooleanOptionalAction, default=None,
                        help='After training, export fixed-pool success curve/AUC '
                             'from saved periodic curriculum evaluations')
    args = parser.parse_args()
    experiment_path, experiment = None, {}
    if args.experiment:
        if any(value is not None for value in (args.source_run, args.parent_run, args.parent, args.evader_ids)):
            parser.error('--experiment cannot be combined with legacy source/parent/evader selection flags')
        try:
            experiment_path, experiment, parent, pool, parent_run, source_runs = experiment_inputs(args.experiment)
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
        if not args.config and not experiment.get('config'):
            parser.error('Experiment requires config: <training YAML> or --config')
        if not args.output and not experiment.get('output'):
            parser.error('Experiment requires output: <run directory> or --output')
        config_path = (Path(args.config).expanduser().resolve() if args.config else
                       resolve(experiment_path.parent, experiment['config']))
        output = (Path(args.output).expanduser().resolve() if args.output else
                  resolve(experiment_path.parent, experiment['output']))
        source = None
        if args.steps is None:
            args.steps = experiment.get('steps')
    else:
        if not args.source_run or not args.output:
            parser.error('Provide --experiment, or both --source-run and --output')
        source = Path(args.source_run).expanduser().resolve()
        parent_run = Path(args.parent_run).expanduser().resolve() if args.parent_run else source
        source_runs = list(dict.fromkeys([source, parent_run]))
        output = Path(args.output).expanduser().resolve()
        config_path = Path(args.config or DEFAULT_CONFIG_PATH).expanduser().resolve()
        args.parent = args.parent or 'pursuer_005'
        parent = PolicyPool.load(parent_run / 'pursuer_pool.json').get_strategy(args.parent)
        original = PolicyPool.load(source / 'evader_pool.json')
        if args.evader_ids is None:
            match = re.search(r'(\d+)$', args.parent)
            if not match:
                parser.error('Cannot infer evader IDs from --parent; please pass --evader-ids explicitly')
            count = int(match.group(1)) + 1
            available = list(original.get_strategy_ids())
            if count > len(available):
                parser.error(f'--parent {args.parent} implies {count} evaders, but only {len(available)} available: {available}')
            args.evader_ids = available[:count]
            print(f'Inferred evader-ids from --parent {args.parent}: {args.evader_ids}', flush=True)
        if len(set(args.evader_ids)) != len(args.evader_ids):
            parser.error('evader IDs must be unique')
        pool = PolicyPool('evader', [original.get_strategy(s) for s in args.evader_ids])

    if args.steps is not None and (type(args.steps) is not int or args.steps <= 0):
        parser.error('steps must be a positive integer')
    args.seed = args.seed if args.seed is not None else experiment.get('seed', 725)
    if type(args.seed) is not int:
        parser.error('seed must be an integer')
    args.auc = args.auc if args.auc is not None else experiment.get('auc', False)
    if type(args.auc) is not bool:
        parser.error('auc must be true or false')
    args.output_strategy_id = args.output_strategy_id or experiment.get('output_strategy_id', 'pursuer_candidate')
    if (not isinstance(args.output_strategy_id, str)
            or not re.fullmatch(r'[\w.-]+', args.output_strategy_id)
            or args.output_strategy_id in {'.', '..'}):
        parser.error('output strategy ID must be a non-empty filename-safe string')
    protected = [*source_runs, Path(parent.checkpoint_path).parent, Path(parent.config_path).parent] if parent.config_path else source_runs
    protected += [Path(value).parent for s in pool for value in (s.checkpoint_path, s.config_path) if value]
    if any(output == path or path in output.parents for path in protected):
        parser.error('Use an output directory outside the selected source runs and input file directories')
    if not config_path.is_file():
        parser.error(f'Config file not found: {config_path}')

    # 训练配置从 --config 读取，与源 run 的 YAML 无关
    config = load_yaml(config_path)
    if experiment_path:
        config.setdefault('initial_policies', {}).update(
            pursuer_checkpoint=parent.checkpoint_path, pursuer_config=parent.config_path)
    config = prepare_config(config)
    if args.steps is None:
        args.steps = pursuer_training_steps(config['oracle']['pursuer'], len(pool))
    if config['opponent_sampling']['mode'] != 'competence':
        parser.error(f'Config {config_path} must use competence opponent sampling')
    evaluation_interval = opponent_evaluation_interval(config['opponent_sampling'])
    if args.auc and evaluation_interval is None:
        print('interval_steps=null: using fixed initial sampling probabilities; '
              'skipping feedback-curve AUC export because no later curriculum '
              'evaluations are collected. Final policy evaluation is still enabled.', flush=True)
        args.auc = False
    if args.auc and not config['opponent_sampling'].get('evaluation', {}).get('evaluate_at_start', False):
        parser.error('--auc requires opponent_sampling.evaluation.evaluate_at_start: true')
    if not parent.config_path:
        parser.error('Parent pursuer must include config_path')

    paths = [str(parent.checkpoint_path), str(parent.config_path), str(config_path)]
    paths += [str(p) for s in pool for p in (s.checkpoint_path, s.config_path) if p]
    if experiment_path:
        paths.append(str(experiment_path))
    plan = dict(source_run=str(source) if source else None,
                parent_run=str(parent_run) if parent_run else None,
                output_strategy_id=args.output_strategy_id,
                config_path=str(config_path),
                parent=parent.to_dict(),
                opponents=[s.to_dict() for s in pool],
                steps=args.steps,
                seed=args.seed,
                config=config,
                sha256={p: fingerprint(p) for p in paths})
    if experiment_path:
        plan.update(experiment_path=str(experiment_path), experiment=experiment,
                    source_runs=[str(path) for path in source_runs])

    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'comparison_plan.json'
    saved_plan = None
    if plan_path.exists():
        saved_plan = json.loads(plan_path.read_text())
        changes = resume_plan_differences(saved_plan, plan)
        if changes:
            raise ValueError(
                f'Inputs changed for {output}:\n  ' + '\n  '.join(changes[:15])
                + '\nOnly steps may increase on resume. Use the saved inputs, or a new --output directory '
                'for a different experiment. Existing results were not modified.'
            )
    elif any(output.iterdir()):
        raise ValueError('Output directory is not empty and has no comparison plan')
    snapshots = [(parent.checkpoint_path, output / 'frozen/parent/checkpoint.pt'),
                 (parent.config_path, output / 'frozen/parent/agent.yaml')]
    for i, strategy in enumerate(pool):
        snapshots += [(path, output / f'frozen/evader_{i:03d}' / name)
                      for path, name in [(strategy.checkpoint_path, 'checkpoint.pt'),
                                         (strategy.config_path, 'agent.yaml')] if path]
    if experiment_path:
        snapshots.append((str(experiment_path), output / 'experiment.yaml'))
    # Check every existing snapshot before updating the saved plan or budget.
    for path, destination in snapshots:
        allowed_hashes = {plan['sha256'][path]}
        if saved_plan and path == str(experiment_path):
            allowed_hashes.add(saved_plan['sha256'][path])
        if destination.exists() and fingerprint(destination) not in allowed_hashes:
            if saved_plan and path == str(experiment_path):
                spec = yaml.safe_load(destination.read_text(encoding='utf-8'))
                if any(not plan_differences(spec, candidate) for candidate in
                       (saved_plan['experiment'], plan['experiment'])):
                    continue
            raise ValueError(f'Frozen snapshot changed: {destination}')

    def snapshot(path, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or fingerprint(destination) != plan['sha256'][path]:
            shutil.copy2(path, destination)
        return str(destination)

    if experiment_path:
        snapshot(str(experiment_path), output / 'experiment.yaml')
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
    temporary = plan_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(plan, indent=2, ensure_ascii=False))
    temporary.replace(plan_path)
    if saved_plan and args.steps > saved_plan['steps']:
        print(f'Extending total training budget: {saved_plan["steps"]} -> {args.steps}; '
              'resuming from the latest numbered checkpoint.', flush=True)
    print(f'Parent={parent.strategy_id}; opponents={frozen.get_strategy_ids()}; '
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
    # Pair IDs stay constant when the budget grows. Keep caches per endpoint so
    # the extended policy cannot reuse the previous endpoint's seed results.
    evaluator = PayoffEvaluator(effective, arm_dir / 'final_evaluations' / f'step_{args.steps:09d}')
    results = {}
    for opponent in frozen:
        results[opponent.strategy_id] = evaluator.evaluate(policy, opponent)
        temporary = arm_dir / 'final_evaluation.tmp'
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False))
        temporary.replace(arm_dir / 'final_evaluation.json')
    print(f'candidate: minimum SR={min(s["success_rate"] for s in results.values()):.3f}',
          flush=True)
    export_final_payoffs(output, policy, frozen, results)
    if args.auc:
        from psro.cli.summarize_fixed_pool_auc import export_runs
        export_runs([output], ['candidate'], output / 'auc')


if __name__ == '__main__':
    main()
