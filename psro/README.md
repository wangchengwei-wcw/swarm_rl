# 多无人机协同拦截 PSRO

本目录实现多无人机追击者与学习型目标之间的 Vanilla PSRO
（Policy-Space Response Oracles）训练流程。追击者队伍和目标队伍分别作为
零和博弈中的两个玩家：

准备审查整体架构或实验实现时，请先阅读 [REVIEW_GUIDE.md](REVIEW_GUIDE.md)。

- 一个追击者策略对应一个冻结的参数共享 ADTD-IPPO checkpoint。
- 初始目标策略为原有 APF 控制器。
- 后续目标策略为参数共享 PPO 训练得到的学习型策略 checkpoint。
- PSRO payoff 为追击者收益，目标收益取其相反数。

## 坐标轴 / 无人机后端

环境配置统一在 `psro/envs/psro_swarm_interception.py` 维护：
`PSROSwarmInterceptionCfg` 按功能分组设置模型、规模、动力学、策略、感知和奖励。
调度参数保留在 YAML：`payoff.num_envs` 设置评估并行数，`payoff.disable_aeg`
设置评估是否关闭课程，`oracle.enable_aeg` 设置训练是否启用课程。
任务默认使用 `PSRO-Swarm-Interception`。子进程默认沿用启动 CLI 的 Python，
无需填写 `runtime`；旧配置的 `runtime.python_executable` 仍兼容。
其中 `friendly_model` 已设为 `axis`，改为 `drone` 即可恢复物理模型。
示例 YAML 不再包含 `environment`。加载时读取 Python 字面量配置（不启动 Isaac Sim），
并把有效环境参数纳入运行快照。旧 YAML/快照若显式含有 `environment`，仍优先使用
其中的配置；修改 Python 默认值不会覆盖旧快照中的显式值。

- `axis`：追击者显示 XYZ 坐标轴，目标显示纯可视化球标记；双方无物理刚体，
  不读取 DJI 质量、惯量或碰撞形状。学习型目标仍保留速度、加速度、高度和转向限制。
- `drone`：追击者使用原无人机 Articulation，目标使用物理球和低层 Controller。
- 未单独指定 `oracle_overrides` 时，训练沿用 `payoff_overrides`。
  若设置了独立的 `oracle_overrides`，请在其中也设置相同的 `friendly_model`。

任务级命中半径和距离判定仍保留。切换后端会改变动力学，旧策略可加载不代表效果相同；
不要混用不同后端产生的旧 payoff 结果，建议使用新的 PSRO 运行目录。

## 目录结构

```text
psro/
├── cli/              # 正式训练、恢复、评估、求解和播放入口
├── configs/          # 正式训练配置与固定评估 seed
├── core/             # 策略池、payoff matrix、Nash 求解器和状态持久化
├── envs/             # PSRO 专用单文件环境
├── evaluation/       # 固定 seed 的策略组合评估
├──────isaac_evaluate_pair.py   # 真正跑仿真(实验员)
├──────Payoff_Evaluator.py      # 决定跑哪些 seed、每个 seed 跑多少回合、是否复用旧结果、最后如何合并(实验总管)
├── orchestration/    # 可恢复的 PSRO 外层调度
├──────psro_manager.py          # 整个 Vanilla PSRO 训练流程的总调度器
├── policies/         # 冻结追击者、目标策略和策略路由
├── sampling/         # 能力跟踪、rho 调度和混合对手分布
├── training/         # 追击者 Oracle 与目标 Oracle
└── tests/            # 核心逻辑单元测试
```

学习型目标的环境配置、observation、reward、动作接口、目标策略路由和
episode outcome 全部集中在：

```text
psro/envs/psro_swarm_interception.py
```

该环境注册为 `PSRO-Swarm-Interception`，并继承原始
`SwarmInterceptionEnv`。追击者 observation、追击者 reward、AEG 和 APF
决策逻辑仍由原环境维护；PSRO 环境额外创建目标 PhysX 刚体球。

普通的 `Swarm-Interception` 任务仍然只使用原始 APF/AEG 目标，不会加载
PSRO 学习型目标逻辑。

PSRO 环境可通过 `pursuer_hover_on_abnormal_height` 启用逐追击者高度保护。单架
追击者低于 `friend_cyl_z_band_low`，或高于正常动态上界时，会在当前位置锁定
hover 到 episode reset；其他追击者继续执行策略。该保护不修改原有 overshoot
判定，主环境中更宽的硬高度 reset 范围仍作为最终保护。

PSRO 环境通过 `psro_training_role` 区分两侧 Oracle 的终止规则，该字段由训练
入口自动设置，不需要在 YAML 中手动切换：

- 训练 evader 时，pursuer 的高度/XY 越界、异常姿态和友机过近不再结束
  episode；目标突破、全部目标被捕获、目标自身动力学失败和超时仍然有效。
- 训练 pursuer 时，evader 可恢复的高度或姿态异常不再冻结目标，也不触发
  episode 结束；pursuer 自身终止条件和任务终止条件仍然有效。
- payoff 评估与回放使用 `evaluation`，保留双方完整终止规则。
- 任一侧出现 NaN/Inf 都会立即结束 episode，避免损坏的 PhysX 状态继续传播。
- 两个仍活跃的目标中心距离小于 `enemy_collision_reset_threshold` 时结束并
  reset；已捕获和无效目标不参与判断。若同一步已有目标到达 goal，则优先记为突破。

学习式目标采用团队突破奖励：任意一个仍活跃目标到达 goal 时，本局所有有效
目标都获得 `evader_breach_reward_weight`，使训练奖励与“任意目标突破即获胜”的
PSRO payoff 保持一致。目标间 separation penalty 仍保留为软碰撞规避项。

## PSRO 训练顺序

正式策略池开始时包含：

- `P0`：由旧追击者 checkpoint 针对物理 APF 预适配得到的追击者。
- `E0`：通过 PhysX + Controller 执行的 APF 目标策略。

旧追击者不会直接注册进策略池。系统先用它作为 warm start，将
`bootstrap_pursuer.training_steps` 作为最大训练步数。每个 PPO update 边界直接
检查环境上报的原始 `Success Rate`；当成功率达到阈值并且全局训练步数达到
`min_training_steps` 时，保存 checkpoint 并提前结束适配。随后
用固定 seed 评估 500 局；评估成功率达到 `min_success_rate` 后才注册为 `P0`。这避免旧策略
面对从未见过的物理目标状态时乱飞，并阻止异常追击者 rollout 污染 E1。

如果训练内早停候选没有通过正式 500 局质量门，`--resume` 会从最新编号
checkpoint 继续跑满剩余 bootstrap 预算，并在重试期间关闭训练内早停。失败的
评估和早停状态会保存为 `*.rejected_step_<步数>.json`，跑满预算后重新评估；若
已经到达最大预算仍未通过，才会继续保持失败状态。

不同 opponent-sampling 实验应共享同一个 P0。将
`bootstrap_pursuer.reuse_checkpoint` 和 `reuse_config` 同时指向一组已经通过
准入评估的 `bootstrap/pursuer_adaptation/checkpoints/best_agent.pt` 与
`bootstrap/pursuer_adaptation/params/agent.yaml` 后，新 run 会把
它们复制到自己的 `bootstrap/` 目录并跳过适配训练，但仍执行固定 seed 准入
评估。两项都设为 `null` 时才会重新训练 bootstrap。

恢复运行时显式提供 `--config`，会完整替换已有 run 的配置。bootstrap checkpoint 发生变化后，旧的五种子
评估缓存会自动归档并重新计算，不会因为候选仍使用 `pursuer_000` ID 而复用旧结果。

每轮采用非对称交替更新：

1. 评估当前策略池中尚未计算的追击者与目标组合。
2. 求解当前零和 payoff matrix，得到双方 Nash 混合策略。
3. 冻结追击者混合，训练并注册新的目标 best response。
4. 评估新目标对应的 payoff 列，重新求解 Nash 混合。
5. 冻结更新后的目标混合，训练并注册新的追击者 best response。
6. 评估新追击者对应的 payoff 行，再次求解完整矩阵。
7. 保存本轮状态并进入下一轮。

因此第一轮会先完成物理目标适配并冻结 `P0`，再由这个适配后的 P0 推动
学习型目标 `E1` 训练，之后才会用包含 `E1` 的目标混合训练新追击者 `P1`。

## Nash 与能力感知混合采样

完整 PSRO 支持 `opponent_sampling.mode: pfsp`：Hard 使用
`f(w)=(1-w)^hard_power`，Var 使用 `f(w)=w(1-w)`，并按权重归一化。
`w` 是当前 Oracle 对各对手的胜率：追击者使用 `success_rate`，逃逸者使用
`termination_rates.enemy_goal`。超时可能使双方均未获胜，因此逃逸方胜率不一定
等于 `1-success_rate`。

PFSP 使用 `evaluation.interval_steps` 定期暂停训练并评估，每个对手评估
`episodes_per_opponent` 局；该间隔必须为正整数。`evaluate_at_start` 为 true 时
先评估父策略；首个学习型逃逸者没有父 checkpoint 时，从均匀采样开始，第一段
训练结束后再评估。`pfsp.uniform_epsilon` 和 `pfsp.max_distribution_kl` 是可选
的均匀混合及 KL 限幅，分别设为 `0.0` 和 `null` 可得到纯权重归一化的 PFSP。
这是一种在 PSRO 中使用 PFSP 的对照，不是 AlphaStar 完整联赛的复现。

正式配置默认使用 `opponent_sampling.mode: hybrid`。每个 Oracle 开始时仍读取
当前 payoff matrix 的 Nash 元策略；训练前期将它与能力感知分布混合，随后按
`rho_schedule` 逐渐降低能力课程占比：

```text
q_final = (1-rho) * q_Nash + rho * q_competence
```

能力评估在 `evaluation.interval_steps` 指定的 checkpoint 边界进行。训练子进程
先保存模型和 optimizer 并退出，然后使用固定 seed 将当前 checkpoint 分别与
每个历史对手评估，计算 EMA 能力、能力缺口和遗忘值，再启动下一训练段。每个
并行环境只在 episode reset 时按当前分布重新选择对手，episode 内不会切换。

消融实验可将 `opponent_sampling.evaluation.interval_steps` 设为 `null`，并保留
`evaluate_at_start: true`。此时每个 Oracle 只在 step 0 用父策略评估当前对手池，
按现有公式计算并冻结实际采样概率；训练期间及训练终点不再执行课程评估，
KL 限幅、hybrid 的 `rho` 调度、断点恢复和预算延长也不会改变这组概率。
新一轮 Oracle 面对新的对手池时会重新执行自己的初始评估。
冷启动的 evader 没有可供评估的父 checkpoint，需先提供父策略或使用正整数间隔。
设回正整数（例如 `20000`）即可恢复周期评估和更新。
固定池消融应使用新的 `output` 目录；最终策略胜率仍会评估并可画热力图，
自动 AUC 导出会跳过，因为只有初始点不能形成训练过程成功率曲线。

追逐方能力使用 `0.7 * SR + 0.3 * TIR`；逃逸方能力使用
`0.7 * episode突破率 + 0.3 * (1-TIR)`。APF 最低概率通过重新分配剩余概率实现，
不会在归一化后直接硬加。完整状态和每次更新分别保存在 Oracle 目录下：

```text
opponent_sampling/state.json
opponent_sampling/updates.jsonl
opponent_sampling/step_<step>.json
opponent_sampling/competence_eval/
```

训练得到的是针对 Nash 与能力课程混合分布的热启动近似最佳响应。默认线性调度
使 `rho` 在训练末期降到 0，此时优化目标才逐步重新对齐标准 Nash 元策略；若
APF 最低概率约束正在生效，则最终对应的是满足该下限的受约束 Nash 分布。

切换模式只需修改正式 YAML：

```yaml
opponent_sampling:
  mode: latest     # 或 uniform / nash / competence / hybrid / amspbh / amsdrl
```

`mode: nash` 不执行能力评估且不应用 APF 下限，与原标准 PSRO 行为一致；
`latest` 和 `uniform` 同样不产生额外评估开销。追逐方和逃逸方 Oracle 都由正常
`run_vanilla_psro` 流程自动启动，不需要另开训练命令。

`mode: amspbh` 实现论文中的 Hedge 对手分布。Oracle 开始时读取当前热启动父
策略对池内每个对手的正式 payoff `success_rate`，令挑战度 `c_j = 1-w_j`，并
在整段 Oracle 训练中固定使用：

```text
p_j = gamma_h / N + (1-gamma_h) * c_j^eta_h / sum(c^eta_h)
```

追逐方的 `w_j` 为任务成功率，逃逸方的 `w_j` 为 `1-任务成功率`；若所有
挑战度均为零，则退化为均匀分布。参数位于 `opponent_sampling.amspbh`，论文
默认值为 `gamma_h: 0.7`、`eta_h: 2.0`。

`mode: amspbh` 还会按照论文的 generation 隔离方式，让本轮逃逸方和追逐方
都只对抗本轮开始前的对手池；因此追逐方不会看到同一轮刚注册的逃逸方。

`mode: amsdrl` 实现论文的异步最新对手训练规则。在当前先训练逃逸方、再训练
追逐方的顺序 PSRO 流程中，每个 Oracle 都只采样对手池最后一个已注册策略，
概率为 one-hot；追逐方会对抗同一轮刚训练出的逃逸方。两种新增模式都不运行
competence 定期评估，不应用 competence KL 约束或 APF 最低概率；原有采样
模式的逻辑保持不变。

混合分布 smoke test：

```bash
python3 -m psro.cli.smoke_hybrid_sampling
```

完整纯逻辑测试：

```bash
python3 -m pytest -q psro/tests
```

## 学习型目标

目标策略采用参数共享 PPO。所有目标共享同一个 actor 和 critic，但每个目标
根据自己的局部 observation 独立输出动作。

学习式目标训练数量由正式 YAML 中的接口控制：

```yaml
oracle:
  evader:
    num_evaders: 1
```

该字段只设置 evader Oracle 每个并行环境中的目标数量。当前先设为 `1` 做
1v1 验证；修改后必须新建 run，不能用不同目标数量的 checkpoint 直接续训。
正式 payoff 的目标数量仍由 `environment.payoff_overrides.enemy_size` 控制，
做 1v1 验证时两者都应为 `1`。

目标 observation 包括：

- 自身相对目标点的位置。
- 自身三维速度。
- 局部可见追击者的相对位置与相对速度。
- 邻近目标队友的相对位置与相对速度。
- 有效性 mask。

学习型目标不是直接修改位置的运动学点，而是关闭实体碰撞的红色 PhysX
刚体球。球体使用与 `drone_0` 相同的质量和完整转动惯量，并由独立的同型
`Controller` 施加机体系推力和力矩。

目标策略输出三维归一化速度指令 `[vx, vy, vz]`。目标速度参数集中定义在
`PSROSwarmInterceptionCfg`：APF 标称速度为 `enemy_speed`，XY 合速度上限为
`enemy_v_max_xy`，Z 速度上限为 `enemy_v_max_z`。主环境的 `v_max_xy` 和
`v_max_z` 只用于追击者。目标航向自动跟随 XY 速度方向，不再由策略输出
yaw-rate。学习型策略之后经过加速度限制、期望状态积分、Controller 和
PhysX 动力学。

正式配置使用 `baseline_apf_kinematic_dynamics: false`。规则型 E0 和所有
学习型 evader 都经过相同的速度限制、Controller 与 PhysX 动力学；旧追击者
通过前置 bootstrap 适应这一变化，不再混用运动学 E0 与物理 E1。

首个学习型 E1 使用 APF 残差渐退课程。网络输出从 10% 权重开始，在训练前
50% 线性增加到 100%，后 50% 完全使用网络动作。E1 actor 的输出层从零开始，
初始 `log_std=-2.0`。E2 及以后从已有 learned checkpoint 热启动，直接执行
纯网络动作，不再重复 APF 课程。

目标高度硬上限不会超过主环境 `_get_dones()` 使用的追击者高度带：
`friend_cyl_z_band_high - friend_z_margin_above_enemy`。控制器还会使用更窄
的安全区间并在接近上下边界时逐渐减小 Z 速度。突破判定仍使用 XY 保护圆柱。
由于学习式目标是有半径的 PhysX 球，默认在“目标球边缘接触保护圆”时立即
判定突破；同时对相邻环境 step 的 XY 运动线段做连续检测，避免目标一步穿过
保护圆却因离散采样漏判。该行为由
`environment.payoff_overrides.enemy_goal_include_target_radius` 控制。

目标 PPO 使用稠密 shaping reward 训练，主要包括目标点推进、突破奖励、
被捕获惩罚、动作平滑和目标间安全距离。

## Payoff 定义

单局追击者 payoff 为：

```text
任意目标突破：-1
没有目标突破：正常捕获目标数量 / 本局目标总数
```

- 任意一个目标到达保护区都会覆盖此前的捕获收益，整局记为 -1。
- 没有目标突破时，每个正常捕获目标贡献 `1 / 本局目标总数`。
- 目标动力学失败只作为诊断项，不视为捕获，也不参与 payoff。
- episode 结束时仍未解决的目标不贡献收益。
- 目标玩家收益为追击者收益的相反数。

正式 payoff 评估默认关闭 AEG 自适应更新，并使用固定环境参数和固定 seed，
保证不同策略组合之间具有可比性。是否在 Oracle 训练阶段启用 AEG 由
`environment.enable_aeg_during_oracle_training` 控制。

## 正式配置

正式配置文件为：

```text
psro/configs/vanilla_psro.yaml
```

正式训练前应检查 `initial_policies` 下的追击者 checkpoint 和 agent YAML
路径是否存在，并且两者来自同一次追击者训练。

## 开始新的正式训练

先进入工程根目录并激活 Isaac Lab 环境：

```bash
cd /home/wcw/swarm_rl
source /home/wcw/env_isaaclab50/bin/activate
```

创建一个全新的正式运行：

```bash
python3 -m psro.cli.run_vanilla_psro \
  --config psro/configs/vanilla_psro.yaml \
  --run_name vanilla_psro_formal
```

首轮执行顺序固定为：

```text
旧追击者针对物理 E0(APF) 预适配
→ 固定 5 个 seed 评估并检查配置的准入门槛
→ 注册适配后的 P0
→ 求解初始 1x1 meta game
→ 冻结 P0，用 APF 残差渐退课程训练学习型 E1
→ 注册并评估 E1
→ 再训练新的追击者 P1
```

## 继续当前正式训练

恢复新的 PhysX 目标训练应执行：

```bash
cd /home/wcw/swarm_rl

python3 -m psro.cli.run_vanilla_psro \
  --resume psro/runs/2026-07-31_14-30-00_vanilla_psro_formal
```

默认恢复会继续使用 run 内保存的冻结配置。若要使用当前配置接着训练，请显式传入更新后的配置：

```bash
python3 -m psro.cli.run_vanilla_psro \
  --resume psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --config psro/configs/vanilla_psro.yaml
```

程序直接采用传入的完整配置，包括网络、PPO、环境和 payoff 参数，不与旧配置
按字段合并。配置保存为 run 下的 `resume_effective_config.yaml`，后续不传
`--config` 也会继续使用该配置。

恢复时程序读取 `state.json` 判断 PSRO 阶段，并从 Oracle 目录中训练步数最大
的有效 checkpoint 继续。已经完成的 payoff cell、Nash 求解和策略注册不会
重复执行。

训练可以使用 `Ctrl+C` 停止。只要 checkpoint 和 `state.json` 没有被手动
删除，再次执行相同的 `--resume` 命令即可继续。

## 训练进度

终端会输出当前 PSRO 轮次、阶段、Oracle 训练进度、迭代耗时、已完成 step、
checkpoint 保存和 payoff 评估进度。目标 Oracle 每次周期保存时会打印
checkpoint 的完整路径。

目标 Oracle 的 TensorBoard 日志保存在：

```text
psro/runs/<运行名称>/rounds/round_<轮次>/evader_oracle/tensorboard/
```

查看当前正式运行的训练曲线：

```bash
cd /home/wcw/swarm_rl

tensorboard \
  --logdir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal/rounds/round_000/evader_oracle/tensorboard \
  --port 6006
```

然后在浏览器打开 `http://localhost:6006`。主要曲线包括：

- `Train/MeanEpisodeReturn`：最近 episode 的平均目标回报。
- `Train/BestMeanEpisodeReturn`：训练至今最好的平均目标回报。
- `Loss/Policy`：PPO policy loss。
- `Loss/Value`：critic value loss。
- `Policy/Entropy`：策略探索程度。
- `Curriculum/NetworkFraction`、`Curriculum/APFFraction`：E1 当前网络/APF 动作比例。
- `PursuerTermination/<原因>`：冻结追击者的各类 episode 终止率。
- `PursuerTermination/OutOfBoundsRate`：水平越界与高度越界终止率的合计。
- `PursuerTermination/PursuerHeightHoverRate`：至少一架追击者因高度异常被锁定 hover 的
  episode 比例；此项是悬停诊断，不代表 episode 终止。
- `Task/EvaderBreakthroughRate`：至少一个目标抵达保护区的 episode 数除以已结束
  episode 总数；与“一架突破即整局结束”的任务定义一致。
- `EvaderReward/StepMean/progress`：每个活跃目标、每步的加权推进奖励。
- `EvaderReward/StepMean/breach`：每个活跃目标、每步的加权突破奖励。
- `EvaderReward/StepMean/capture_penalty`：被捕获产生的加权负奖励。
- `EvaderReward/StepMean/survival`：每步生存奖励。
- `EvaderReward/StepMean/action_smoothness_penalty`：动作突变产生的加权负奖励。
- `EvaderReward/StepMean/separation_penalty`：目标间距过小产生的加权负奖励。
- `EvaderReward/StepMean/total`：上述目标奖励分项之和。
- `EvaderReward/EpisodeSum/<分项>`：完整 episode 内所有目标对应分项的累计和。
- `Performance/UpdateTimeSeconds`：每次 PPO update 耗时。
- `Performance/TransitionsPerSecond`：训练吞吐率。
- `Progress/ETASeconds`：预计剩余训练时间。

判断目标策略是否在学习时，应优先观察
`Train/MeanEpisodeReturn` 的平滑趋势以及后续 payoff 评估结果。PPO 的
`Loss/Policy` 通常在 0 附近上下波动，并不要求像监督学习 loss 一样持续
下降；`Loss/Value` 也会随着回报分布变化而波动，主要用于检查 critic 是否
出现持续发散。TensorBoard 右上角可以调节 smoothing，使长期趋势更清晰。

目标 Oracle checkpoint 默认保存在：

```text
psro/runs/<运行名称>/rounds/round_<轮次>/evader_oracle/checkpoints/
```

追击者 Oracle checkpoint 默认保存在：

```text
psro/runs/<运行名称>/rounds/round_<轮次>/pursuer_oracle/checkpoints/
```

周期 checkpoint 用于中断恢复。Oracle 完成且策略正式注册后，会复制到
`policies/` 下的只读策略目录，策略池只引用正式策略副本。

## 输出文件

一个正式运行目录的主要内容如下：

```text
psro/runs/<运行名称>/
├── vanilla_psro.yaml        # 本次运行的冻结配置快照
├── bootstrap/               # 旧追击者的物理 APF 预适配
│   ├── seed_checkpoint.pt
│   ├── seed_agent.yaml
│   ├── vanilla_psro.yaml
│   ├── physical_apf_evaluation.json # 500 局准入评估与是否通过
│   ├── source_snapshot/
│   └── pursuer_adaptation/  # checkpoint、params、TensorBoard 等
├── source_snapshot/         # 本次训练启动时的环境源码快照
│   ├── envs/swarm_interception.py
│   └── psro/envs/psro_swarm_interception.py
├── state.json               # 当前轮次、阶段、Nash 策略和恢复信息
├── pursuer_pool.json        # 已注册追击者策略池
├── evader_pool.json         # 已注册目标策略池
├── payoff_matrix.npy        # 追击者 payoff matrix
├── payoff_matrix.ids.json   # 矩阵行列对应的策略 ID
├── payoff_stats.json        # 每个策略组合的评估统计
├── psro_metrics.jsonl       # 各轮博弈值和训练指标
├── policies/                # 已冻结并正式注册的策略
├── evaluations/             # payoff 评估结果
└── rounds/                  # 每轮双方 Oracle 的训练目录
```

每次创建新 run 时，程序都会写入完整有效 YAML，并复制主环境与 PSRO 环境
源码。`--resume` 不会覆盖这些文件，因此不同 run 可以直接比较参数和环境
实现。旧追击者的原始配置保存在 `bootstrap/seed_agent.yaml`，适配后正式 P0
使用的配置保存在 `policies/pursuer_000/agent.yaml`。

不要在训练过程中手动修改 `state.json`、策略池 JSON 或 payoff matrix。
这些文件共同描述同一个可恢复状态。

## 查看训练中或训练后的策略

查看策略池中可用的追击者和目标：

```bash
python3 -m psro.cli.play_psro_pair \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --list_strategies
```

可视化最新追击者和学习型目标：

```bash
python3 -m psro.cli.play_psro_pair \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --pursuer latest \
  --evader latest_learned \
  --num_envs 1
```

脚本会自动把相机对准第 0 个环境并预热 Viewport。Isaac Sim 5.0
首次编译 RTX 着色器时，窗口可能黑屏约 1--2 分钟；终端打印
`[PSRO][Play] 画面已就绪` 后再判断是否异常。可以自定义相机相对位置和观察点：

```bash
python3 -m psro.cli.play_psro_pair \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --pursuer latest \
  --evader latest_learned \
  --num_envs 1 \
  --camera_eye 10 -10 8 \
  --camera_lookat 0 0 1
```

无窗口运行指定局数：

```bash
python3 -m psro.cli.play_psro_pair \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --pursuer latest \
  --evader latest_learned \
  --num_envs 1 \
  --episodes 10 \
  --headless \
  --no_real_time
```

`latest_learned` 会同时检查正式注册到 `evader_pool.json` 的学习策略，以及
`rounds/round_*/evader_oracle/checkpoints/agent_*.pt` 中训练步数最大的周期
checkpoint。若当前轮 Oracle 尚未完成，它会自动播放训练中的最新 checkpoint，
并在终端标注 `using unregistered evader Oracle checkpoint`。

如需明确强制使用训练中的最新周期 checkpoint，可执行：

```bash
python3 -m psro.cli.play_psro_pair \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --pursuer latest \
  --evader latest_oracle \
  --num_envs 1
```

Oracle 目录中的 checkpoint 只用于观察，不会因此注册进策略池，也不会参与
payoff matrix 或 Nash 求解。Oracle 完成后，PSRO 调度仍会按原流程复制并注册
正式策略。`latest_oracle` 强制选择周期 checkpoint，即使同一轮已经注册了
`best_agent.pt`，因此它不等同于 `latest_learned`。

若 TensorBoard 正在显示 `round_002/pursuer_oracle`，需要同时回放该目录中尚未
注册的新追击者和当前正式学习型目标，可执行：

```bash
python3 -m psro.cli.play_psro_pair \
  --run_dir psro/runs/<运行名称> \
  --pursuer latest_oracle \
  --evader latest_learned \
  --num_envs 1
```

`--pursuer latest` 只选择 `pursuer_pool.json` 中已经注册的最新追击者，不会选择
正在训练的 pursuer Oracle。使用 `--list_strategies` 可以同时查看策略池成员以及
两侧最新的未注册 Oracle checkpoint。

## 固定策略池的学习曲线与 AUC

使用 `psro/configs/fixed_pool_comparison.yaml` 选择初始化追击者和固定 evader 池。
`pursuer.checkpoint_path` 与 `config_path` 指定已训练的 bootstrap `.pt` 及配套
`agent.yaml`；也可以改用 `pursuer.run_dir` 和 `strategy_id` 读取已注册策略。
这里从所选权重继续训练，不重新执行 bootstrap 阶段。

`evaders` 列表可以混合任意多个运行的策略。例如 uniform、competence 两个
来源均可设置 `run_dir` 与 `strategy_ids`，或用 `last_n` 选最后 N 个学习型策略；
也支持 `controller: apf` 和直接填写 `checkpoint_path`。各组 `label` 用于区分
不同来源的同名策略，多策略组会生成 `uniform__evader_001` 这样的 ID。

`config` 指向基础训练 YAML（默认示例为 `vanilla_psro.yaml`）；所有 competence
采样参数，包括 `progress_weight` 和 `forgetting_weight`，统一从该训练 YAML 读取。
`steps`、`seed`、`output`、`auc` 设置预算、随机种子、输出及 AUC 导出。
此实验 YAML 中的所有相对路径均相对它所在的目录解析。

```bash
# 读取 cfg，冻结所选权重和输入计划；不启动训练
python -m psro.cli.train_fixed_pool_comparison \
  --experiment psro/configs/fixed_pool_comparison.yaml

# 训练并按 cfg 中的 auc: true 导出曲线
python -m psro.cli.train_fixed_pool_comparison \
  --experiment psro/configs/fixed_pool_comparison.yaml --execute
```

命令行 `--config`、`--steps`、`--seed`、`--output`、`--output-strategy-id` 和
`--auc/--no-auc` 可以覆盖实验 YAML 的对应值；命令行路径相对工作目录解析。
原有 `--source-run`、`--parent-run`、`--parent`、`--evader-ids` 用法仍然可用，
策略选择部分与 `--experiment` 二选一。相同输出目录可直接重复命令续训，
也可仅增大 `steps`：50 万改为 80 万会从最新 checkpoint 继续至总共 80 万步。
模型、对手池、随机种子或训练参数发生变化时仍需新的输出目录。
训练 YAML 仅修改注释或格式、解析后的实际配置一致时，可以继续使用原目录。
最终评估按训练终点分别缓存，延长训练后会评估新模型。

训练完成后，根目录与 `candidate/` 均导出标准 `payoff_matrix.npy`、
`payoff_matrix.ids.json`、`payoff_stats.json`，可直接供原有成功率热力图脚本读取。
仓库内的热力图入口还支持读取已有固定池实验，历史结果无需重新训练或评估：

```bash
python -m psro.cli.plot_success_rate_heatmap psro/runs/<固定池实验> --short-labels
python -m psro.cli.plot_success_rate_heatmap psro/runs/<固定池实验> \\
  --training --short-labels --csv outputs/analysis/fixed_pool_training.csv
```

`--training` 显示已完成的逐 checkpoint 评估；`--latest` 只显示最后一次，
`--watch 60` 可定期刷新。`--pursuer N` 仍可用于普通 PSRO 运行。

固定追击者父策略和 evader 池后，使用 `train_fixed_pool_comparison` 训练。
在原有命令后添加 `--auc`，训练结束会在 `<output>/auc/` 导出
`auc.csv`、`summary.json`、`learning_curve.csv` 和 PNG/PDF 曲线。
配置必须启用 `opponent_sampling.evaluation.evaluate_at_start: true`；
`interval_steps` 控制评估间隔，最后不足一个间隔的终点也会参与积分。

已完成的实验可以直接汇总，无需重新训练或启动 Isaac：

```bash
python -m psro.cli.summarize_fixed_pool_auc \
  --runs psro/runs/fixed_full psro/runs/fixed_no_lp \
  --labels Full NoLP \
  --output outputs/analysis/fixed_pool_auc
```

训练中途可添加 `--allow-partial`，只比较所有运行都已完整评估的共同前缀。
例如 Full 完成 30 万步、NoLP 完成到 14 万步时，双方都使用 0～14 万步的
评估点计算 AUC，归一化分母也是 14 万；不把尚未完成的部分记为零。
若要固定可复现的截止点，使用 `--until-step 140000`。

```bash
python -m psro.cli.summarize_fixed_pool_auc \
  --runs psro/runs/fixed_pool_bootstrap_full_s725 psro/runs/fixed_pool_bootstrap_nolp_s725 \
  --labels Full NoLP --allow-partial \
  --output outputs/analysis/fixed_pool_auc_partial
```

除成功率曲线外，还会导出 `cumulative_auc.png/.pdf`：左图为从第 0 步累计的
原始 AUC，右图为每个时刻的 `AUC(0,t)/t`。第 0 步的归一化值未定义，不画为零。
`learning_curve.csv` 包含逐时刻的累计 AUC，`per_opponent_auc.csv` 包含逐对手结果。
中途报告的 `endpoint_*` 指截止点表现，`final_*` 留空，避免误认为完整训练终值。

每个时间点先按局数合并各 seed 对同一对手的原始成功率，再对所有固定对手
等权平均。使用梯形积分，`normalized_auc = AUC / 额外向量训练步数`，取值
在 0–1 之间，越高表示整个预算内的平均表现越好。该指标不使用训练采样权重、
EMA competence 或历史最佳 checkpoint。额外训练从父策略处记为 step 0；
父策略的既有训练及评估成本不计入横轴。

汇总要求完整覆盖初始点、每次定期评估和训练终点；缺少评估时会报错，不跨缺失
点补线。多实验比较还会检查父策略及 evader 权重/配置的内容指纹、预算、评估
间隔、并行环境数、评估配置、seeds/局数及初始场景是否一致。每行结果对应一次
训练，评估 seeds 不能替代多个独立训练重复。这里复用的是课程采样反馈所用的
评估，只能作为固定训练池上的学习效率指标；独立测试仍需另选评估场景或对手。

## 补算 Payoff

只评估当前矩阵中缺失的策略组合：

```bash
python3 -m psro.cli.evaluate_psro_payoffs \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --only_missing
```

根据已经保存的矩阵重新求解 Nash 策略：

```bash
python3 -m psro.cli.solve_psro_meta_game \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal
```

检查 Nash 混合在大量采样下的经验频率：

```bash
python3 -m psro.cli.verify_opponent_sampling \
  --run_dir psro/runs/2026-07-31_14-30-00_vanilla_psro_formal \
  --num_samples 100000
```

这些命令不会替代完整的 `run_vanilla_psro` 调度。正常情况下直接使用正式
训练命令和 `--resume` 即可。
