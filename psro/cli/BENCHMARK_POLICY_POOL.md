# 固定对手池对比实验

编辑 `psro/configs/benchmark_policy_pool.yaml` 中的路径。`config_run_dir` 会读取指定运行的 `vanilla_psro.yaml`，优先于 `config`。所有行共用该环境，训练时的 opponent_sampling.mode 不影响固定对战。`config` 指向所有对战共用的 PSRO 配置，确定 axis/drone 动力学、目标数量和场景参数；不能为不同方法分别使用不同环境。checkpoint 必须兼容该配置。

```bash
# 先解析策略清单、检查文件并保存实验计划，不启动 Isaac Sim
/home/wcw/env_isaaclab50/bin/python -m psro.cli.benchmark_policy_pool \
  --manifest psro/configs/benchmark_policy_pool.yaml \
  --output outputs/policy_benchmark/main --dry-run

# 正式评测，默认同时画成功率和 payoff
/home/wcw/env_isaaclab50/bin/python -m psro.cli.benchmark_policy_pool \
  --manifest psro/configs/benchmark_policy_pool.yaml \
  --output outputs/policy_benchmark/main --metric both

# 不启动仿真，重新画已有结果（中断后的部分矩阵也可以画）
/home/wcw/env_isaaclab50/bin/python -m psro.cli.benchmark_policy_pool \
  --output outputs/policy_benchmark/main --plot-only
```

- `policies` 是行，允许只放一个策略；`opponents` 是列，数量不限。
- `run_dir` 指向包含 pursuer_pool.json / evader_pool.json 的 PSRO 运行目录。用 `strategy_ids` 精确选择，或者 `last_n` 选择最后 N 个已注册 checkpoint。后者会按轮次排序，可能包括初始策略；正式实验建议核对 dry-run 的清单。
- 可直接提供 `checkpoint_path`；pursuer 还需要配套 `config_path`，或可自动找到的 agent.yaml。
- 评测 evader 时改 `player: evader`，`policies` 解析 evader 池，`opponents` 解析 pursuer 池，并删除 APF 对手条目。直接 checkpoint 条目也要替换成正确角色。
- 成功率：pursuer 使用环境的 `success_rate`；evader 使用 `termination_rates.enemy_goal`（episode 突破率），不是 per-target breach rate，也不是 1-SR。Payoff 按被评测角色取 pursuer payoff 或其相反数。
- 每个对战使用同样的 seed 列表、总局数和环境配置。CSV 最后一列是对手等权平均，不按 Nash 或训练分布加权。
- 输出包括 `plan.json`、冻结的环境配置、每对策略每个 seed 的原始结果、`results.json`，以及两种指标各自的 CSV / PNG / PDF。
- 使用同一命令继续中断实验，已有 seed 结果由现有评测器复用。输入配置、选择的策略或文件内容改变时需要新输出目录；checkpoint 使用 SHA256 校验，避免把旧结果用于新权重。
- 每个 pair/seed 会启动现有 Isaac 评测子进程，大矩阵耗时较长。模板为 5×26×500=65000 局。`--dry-run` 不运行这些仿真。

该实验测量固定策略的跨对手表现，不再训练 Oracle。同一训练轨迹的五个 checkpoint 不是五个独立训练随机种子；对手池内表现也不等同于未见对手泛化。若要报告训练方法的统计优势，需对多组独立训练种子分别执行此实验。

APF 调用环境内的控制函数：AEG 关闭时使用最终 env cfg 的静态参数，开启时使用任务生成器的动态参数。环境默认值先加载，再应用 payoff_overrides；旧运行 YAML 未记录的字段仍回退到当前代码默认值。APF metadata 的 controller_config 目前只保存而未应用，不应用它调整 APF。实际 AEG 和主要参数会在创建环境前打印。
