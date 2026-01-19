from __future__ import annotations

import math
import os
import torch
import gymnasium as gym
import numpy as np
from gymnasium import spaces
import time
from isaaclab.utils import configclass
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers import CUBOID_MARKER_CFG
try:
    from isaaclab.markers import FRAME_MARKER_CFG as AXIS_MARKER_CFG
    HAS_AXIS_MARKER = True
except Exception:
    AXIS_MARKER_CFG = None
    HAS_AXIS_MARKER = False
try:
    from isaaclab.markers import SPHERE_MARKER_CFG
    HAS_SPHERE_MARKER = True
except Exception:
    HAS_SPHERE_MARKER = False

from isaaclab.markers import GIMBAL_RAY_MARKER_CFG
from isaaclab.markers import Loitering_Munition_MARKER_CFG
from envs.interception_utils.bearing_estimation import CooperativeCVEKFEstimator
from envs.interception_utils.visualization import VisualizationHelper
from envs.interception_utils.ibra import IBRA, IBRAConfig
from collections import deque

from isaaclab.assets import Articulation, ArticulationCfg
from envs.quadcopter import DJI_FPV_CFG
from utils.controller import Controller


@configclass
class SwarmInterceptionCfg(DirectMARLEnvCfg):
    viewer = ViewerCfg(eye=(3.0, -3.0, 30.0))

    # ---------- 数量控制 ----------
    swarm_size: int = 5                 # 便捷参数：同时设置友机/敌机数量
    # friendly_size: int = math.floor(30 * 1.25)
    friendly_size: int = 5
    enemy_size: int = 5

    # 敌机相关
    debug_vis_enemy = True
    enemy_height_min = 5.0
    enemy_height_max = 5.0
    enemy_speed = 5.0
    enemy_target_alt = 5.0
    enemy_goal_radius = 1.0
    enemy_cluster_ring_radius: float = 50.0  # 敌机的生成距离
    enemy_cluster_radius: float = 5.0        # 敌机团的半径(固定队形中未使用)
    enemy_min_separation: float = 3.0         # 敌机间最小水平间隔
    enemy_vertical_separation: float = 3.0    # 立体队形敌机间最小垂直间隔
    hit_radius = 0.3                          # 命中半径
    enemy_max_num: int = 5                   # 敌机最多数量（可变编队时使用）
    enemy_min_num: int = 1                   # 敌机最少数量（可变编队时使用）
    friend_follow_enemy_num: bool = True      # 便捷开关：是否让友机数量自动跟随敌机数量（一对一）

    # 友方控制/速度范围/位置间隔
    flight_altitude = 5.0              # 友机最底层飞机高度
    # 友机队形参数
    agents_per_row: int     = 5       # 每排数量 (建议 10)
    lat_spacing: float      = 1.0      # 横向间隔 (同一排飞机间距)
    row_spacing: float      = 3.0      # 纵向间隔 (排与排之间距，需>4m以避开水平FOV)
    row_height_diff: float  = 3.0      # 高度阶梯 (后排比前排高 1m)

    # 观测相关配置
    obs_k_target: int = 5   # 观测最近的多少个敌机
    obs_k_friends: int = 5   # 观测最近的多少个友机
    obs_k_friend_bearing: int = 5  # 观测最近友机的 Top-K bearing
    obs_bearing_noise_enable: bool = False   # 是否启用 bearing 观测噪声

    centroid_approach_weight: float = 0.02
    hit_reward_weight: float = 10.0
    mission_success_weight: float = 10.0
    leak_margin: float = 1.0
    leak_penalty_weight: float = 0.01
    enemy_reach_goal_penalty_weight: float = 10.0
    w_gimbal_friend_block: float = 0.8
    vc_zero_inside: float = 15.0
    target_guide_weight: float = 0.025
    dif_reward_weight: float = 0.04
    conflict_penalty_weight: float = 0.04
    switch_bonus_weight: float = 0.22

    # 友机-友机避障参数
    friend_collision_radius: float = 0.5          # 每架友机的虚拟球半径 (m)，两机间距 < 2*radius 视为碰撞
    friend_collision_penalty_weight: float = 0.5  # 友机之间发生碰撞的惩罚权重

    # for debug
    per_train_data_print: bool = False       # reset中打印

    # ==== Gimabl VIS ====
    gimbal_vis_enable: bool = True          # 云台视野可视化开关
    gimbal_axis_vis_enable: bool = False     # 可视化云台光轴
    gimbal_fov_h_deg: float = 10.0      # 水平总 FOV（度）
    gimbal_fov_v_deg: float = 12.0      # 垂直总 FOV（度）
    gimbal_effective_range: float = 100.0  # 云台“有效拍摄距离”（米）

    # ==== Bearing Vis ====
    bearing_vis_enable: bool = False       # 是否可视化 bearing 射线与估计点
    bearing_vis_max_envs: int = 1          # 可视化的前几个 env
    bearing_vis_num_friends: int = 30       # 每个 env 画前多少个友机的射线
    bearing_vis_num_enemies: int = 30       # 每个 env 画前多少个敌机/估计点
    bearing_vis_length: float = 100.0      # 射线长度（米）

    # ==== Traj Vis ====
    traj_vis_enable: bool = False            # 轨迹可视化开关
    traj_vis_max_envs: int = 1              # 只画前几个 env
    traj_vis_len: int = 500                 # 每个友机最多保留多少个轨迹点（循环缓冲）
    traj_vis_every_n_steps: int = 2         # 每隔多少个物理步记录/刷新一次
    traj_marker_size: tuple[float,float,float] = (0.05, 0.05, 0.05)  # 面包屑小方块尺寸

    # === Intent Bearing Vis ===
    intent_vis_enable = False
    intent_vis_length = 100.0
    intent_vis_max_envs = 1
    intent_vis_num_friends = 10
    intent_vis_winner_only = True

    # ==== Friend ID Vis ====
    friend_id_vis_enable = False
    friend_id_vis_max_envs = 1
    friend_id_vis_num_friends = 10
    friend_id_vis_height = 3.0
    friend_id_vis_font_size = 40
    friend_id_vis_show_env_id = False

    # 频率
    episode_length_s = 50.0
    physics_freq = 200.0
    action_freq = 50.0
    gui_render_freq = 50.0
    decimation = math.ceil(physics_freq / action_freq)
    render_decimation = physics_freq // gui_render_freq

    control_freq = 100.0
    control_decimation: int = 1  # 在 __post_init__ 里计算

    a_max: float = 6.0
    v_max: float = 2.0
    lowpass_filter_cutoff_freq: float = 10000.0
    torque_ctrl_delay_s: float = 0.0

    # Robot
    drone_cfg: ArticulationCfg = DJI_FPV_CFG.copy()
    num_drones: int = 0

    # —— 单 agent 观测/动作维（用于 MARL 的 per-agent 空间）——
    single_observation_space: int = 9     # 将在 __post_init__ 基于 E 自动覆盖
    single_action_space: int = 3          # (ny, nz, throttle)

    # 仿真与地面
    sim: SimulationCfg = SimulationCfg(
        dt=1 / physics_freq,
        render_interval=render_decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1000, env_spacing=15, replicate_physics=True)

    debug_vis = True

    observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)
    action_space      = spaces.Box(low=-1.0,   high=1.0,   shape=(1,), dtype=np.float32)
    state_space       = spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)
    clip_action       = 1.0
    possible_agents: list[str] = []
    action_spaces: dict[str, gym.Space] = {}
    observation_spaces: dict[str, gym.Space] = {}

    def __post_init__(self):
        M = self.friendly_size if getattr(self, "friendly_size", None) is not None else self.swarm_size
        E = self.enemy_size    if getattr(self, "enemy_size", None)    is not None else self.swarm_size

        # agent 名单
        self.possible_agents = [f"drone_{i}" for i in range(int(M))]

        # 单智能体维度
        single_obs_dim = 3 * self.obs_k_friends + 3 * self.obs_k_friends + 3 + 3 + 4 * self.obs_k_target + self.obs_k_friends * self.obs_k_friend_bearing * 3
        # single_obs_dim = 3 * self.obs_k_friends + 3 * self.obs_k_friends + 4 * self.obs_k_friends + 3 + 3 + 4 * self.obs_k_target + self.obs_k_friends * 5 * 3
        single_act_dim = 3                  # (ny, nz, throttle)

        self.single_observation_space = single_obs_dim
        self.single_action_space = single_act_dim
        self.observation_spaces = {ag: single_obs_dim for ag in self.possible_agents}
        self.action_spaces      = {ag: single_act_dim for ag in self.possible_agents}
        self.num_drones = int(M)
        self.control_decimation = max(1, int(math.ceil(self.physics_freq / self.control_freq)))

class SwarmInterceptionEnv(DirectMARLEnv):
    """多智能体（分布式）版拦截环境：按 agent 字典进行 obs/action/reward/done 交互。"""
    cfg: SwarmInterceptionCfg
    _is_closed = True

    def __init__(self, cfg: SwarmInterceptionCfg, render_mode: str | None = None, **kwargs):
         # ------------------ 维度与空间 ------------------
        M = cfg.friendly_size if cfg.friendly_size is not None else cfg.swarm_size
        E = cfg.enemy_size    if cfg.enemy_size    is not None else cfg.swarm_size
        act_dim = int(cfg.single_action_space)
        single_obs_dim = 3 * cfg.obs_k_friends + 3 * cfg.obs_k_friends + 3 + 3 + 4 * cfg.obs_k_target + cfg.obs_k_friends * cfg.obs_k_friend_bearing * 3
        # single_obs_dim = 3 * cfg.obs_k_friends + 3 * cfg.obs_k_friends + 4 * cfg.obs_k_friends + 3 + 3 + 4 * cfg.obs_k_target + cfg.obs_k_friends * 5 * 3
        cfg.single_observation_dim = single_obs_dim
        cfg.single_observation_space = single_obs_dim

        agents = [f"drone_{i}" for i in range(M)]
        cfg.possible_agents = agents

        ma_act_space  = spaces.Box(low=-1.0, high=1.0, shape=(act_dim,),        dtype=np.float32)
        ma_obs_space  = spaces.Box(low=-np.inf, high=np.inf, shape=(single_obs_dim,), dtype=np.float32)
        cfg.action_spaces      = {a: ma_act_space for a in agents}
        cfg.observation_spaces = {a: ma_obs_space for a in agents}

        # 计算实际状态维度
        # 友机位置、速度、姿态(M*10) + 敌机位置、速度(E*6) + 敌机团中心位置(3)
        state_dim = M * 10 + E * 6 + 3
        cfg.state_space = spaces.Box(low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32)

        # 占位的“单智能体”Space（部分工具链会读取）
        cfg.action_space      = ma_act_space
        cfg.observation_space = ma_obs_space

        # 让父类完成 IsaacLab 的设备/并行环境初始化
        super().__init__(cfg, render_mode, **kwargs)
        self._is_closed = False

        # ------------------ 基本属性与空间引用 ------------------
        self.is_multi_agent      = True
        self.possible_agents     = list(cfg.possible_agents)           # list[str]
        self.action_spaces       = cfg.action_spaces                   # dict[str, Space]
        self.observation_spaces  = cfg.observation_spaces              # dict[str, Space]
        self.single_action_space = cfg.action_space                    # Space
        self.single_observation_space = cfg.observation_space          # Space
        self.action_space      = self.single_action_space
        self.observation_space = self.single_observation_space
        if getattr(cfg, "state_space", None) is not None:
            self.state_space = cfg.state_space

        # ------------------ 尺寸/设备/类型 ------------------
        self.M = int(M)
        self.E = int(E)
        N      = self.num_envs
        dev    = self.device
        dtype  = torch.float32

        # ------------------ 友/敌状态与动力学 ------------------
        self.fr_pos   = torch.zeros(N, self.M, 3, device=dev, dtype=dtype)
        self.fr_vel_w = torch.zeros(N, self.M, 3, device=dev, dtype=dtype)

        self.enemy_pos = torch.zeros(N, self.E, 3, device=dev, dtype=dtype)
        self.enemy_vel = torch.zeros(N, self.E, 3, device=dev, dtype=dtype)

        self.g0    = 9.81
        self.theta = torch.zeros(N, self.M, device=dev, dtype=dtype)
        self.psi_v = torch.zeros(N, self.M, device=dev, dtype=dtype)

        self._enemy_exists_mask = torch.ones(N, self.E, device=dev, dtype=torch.bool)         # 哪些敌机槽位“真正存在”（用于变编队数量）
        self._enemy_count = torch.full((N,), E, dtype=torch.long, device=dev)

        # ------------------ 冻结/命中缓存 ------------------
        self.friend_frozen       = torch.zeros(N, self.M, device=dev, dtype=torch.bool)
        self.enemy_frozen        = torch.zeros(N, self.E, device=dev, dtype=torch.bool)
        self.friend_capture_pos  = torch.zeros(N, self.M, 3, device=dev, dtype=dtype)
        self.enemy_capture_pos   = torch.zeros(N, self.E, 3, device=dev, dtype=dtype)

        # ------------------ 统计与一次性事件 ------------------
        self.episode_sums = {}
        self._newly_frozen_friend = torch.zeros(N, self.M, dtype=torch.bool, device=dev)
        self._newly_frozen_enemy  = torch.zeros(N, self.E, dtype=torch.bool, device=dev)

        # ==== TRAJ VIS ====
        self._traj_buf  = torch.zeros(self.num_envs, self.M, int(self.cfg.traj_vis_len), 3, device=dev, dtype=dtype)  # [N,M,K,3]
        self._traj_len  = torch.zeros(self.num_envs, self.M, device=dev, dtype=torch.long) # [N,M]

        # —— 云台角 ——
        self._gimbal_yaw   = torch.zeros(N, self.M, device=dev, dtype=dtype)  # [-pi,pi)
        self._gimbal_pitch = torch.zeros(N, self.M, device=dev, dtype=dtype)  # 仰角

        # ------------------ 可视化与调试 ------------------
        self.friendly_visualizer = None
        self.enemy_visualizer    = None
        self.centroid_marker     = None
        self._fov_marker         = None
        self._traj_markers = []  # per-friend trajectory markers

        # Bearing 调试可视化
        self._bearing_ray_markers = []
        self._bearing_est_marker = None
        self._dbg_bearings = torch.zeros(N, self.M, self.E, 3, device=dev, dtype=dtype)
        self._dbg_est_pos_world = torch.zeros(N, self.E, 3, device=dev, dtype=dtype)
        self._dbg_vis_fe = torch.zeros(N, self.M, self.E, dtype=torch.bool, device=dev)

        # intent bearing vis
        self._intent_ray_markers = []
        self._dbg_intent_dir = torch.zeros(N, self.M, 3, device=dev, dtype=dtype)
        self._dbg_intent_valid = torch.zeros(N, self.M, dtype=torch.bool, device=dev)
        self._dbg_intent_slot = torch.full((N, self.M), -1, device=dev, dtype=torch.long)

        # winner-only intent（拿到引导奖励的那根线）：独立 buffer，避免被 _get_observations() 覆盖
        self._dbg_winner_intent_dir = torch.zeros(N, self.M, 3, device=dev, dtype=dtype)
        self._dbg_winner_intent_valid = torch.zeros(N, self.M, dtype=torch.bool, device=dev)

        self._prev_bid = torch.zeros((self.num_envs, self.M), device=self.device, dtype=self.fr_pos.dtype)
        self._prev_conflict_loser = torch.zeros((self.num_envs, self.M), device=self.device, dtype=torch.bool)

        # 创建可视化辅助实例
        self._vis_helper = VisualizationHelper(self)
        self._vis_helper._bearing_ray_markers = self._bearing_ray_markers
        self._vis_helper._bearing_est_marker = self._bearing_est_marker
        self._vis_helper._traj_markers = self._traj_markers
        self._vis_helper._intent_ray_markers = self._intent_ray_markers
        # 同步 gimbal FOV marker（如果需要的话）
        if hasattr(self, "_gimbal_fov_ray_marker"):
            self._vis_helper._gimbal_fov_ray_marker = self._gimbal_fov_ray_marker

        self.set_debug_vis(self.cfg.debug_vis)

        # ------------------- 奖励与指标缓存 ----------------------
        self.prev_dist_centroid = torch.zeros(N, M, device=self.device, dtype=torch.float32)

        # 用于统计“隐式分配质量”的 episode 级指标（仅做 logging，不参与梯度与决策）：
        # - _metric_steps:           每个 env 累计了多少个物理步（用于求时间平均）
        # - _metric_assign_coverage: 每步的"被看到敌机占比”之和
        # - _metric_conflict:        每步的"多友机追同一敌机占比”之和
        # - _metric_uncovered:       每步的"无人追踪敌机占比”之和
        self._metric_steps = torch.zeros(N, device=dev, dtype=torch.float32)              # [N]
        self._metric_assign_coverage_sum = torch.zeros(N, device=dev, dtype=torch.float32)  # [N]
        self._metric_conflict_sum = torch.zeros(N, device=dev, dtype=torch.float32)         # [N]
        self._metric_uncovered_sum = torch.zeros(N, device=dev, dtype=torch.float32)  # [N]

        # ------------------ 敌团缓存（每步更新） ------------------
        self._enemy_centroid_init = torch.zeros(N, 3, device=dev, dtype=dtype)
        self._enemy_centroid      = torch.zeros(N, 3, device=dev, dtype=dtype)
        self._enemy_active        = torch.zeros(N, self.E, device=dev, dtype=torch.bool)
        self._enemy_active_any    = torch.zeros(N, device=dev, dtype=torch.bool)
        self._goal_e              = None
        self._axis_hat            = torch.zeros(N, 3, device=dev, dtype=dtype)
        self._axis_hat_xy         = torch.zeros(N, 2, device=dev, dtype=dtype)
        self.enemy_goal_height    = torch.zeros(N, 1, device=dev, dtype=dtype)

        # ---- agent id one-hot feature ----
        self._agent_id_onehot = torch.eye(self.M, device=dev, dtype=torch.float32).unsqueeze(0)

        if self.cfg.decimation < 1:
            raise ValueError("Action decimation must be >= 1")

        # body id for external force/torque
        self.body_ids = {ag: self.robots[ag].find_bodies("body")[0] for ag in self.possible_agents}
        self.robot_masses = {ag: self.robots[ag].root_physx_view.get_masses()[0, 0].to(self.device) for ag in self.possible_agents}
        self.robot_inertias = {ag: self.robots[ag].root_physx_view.get_inertias()[0, 0].to(self.device) for ag in self.possible_agents}
        self.gravity = torch.tensor(self.sim.cfg.gravity, device=self.device)

        # high-level desired state
        self.p_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.v_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.a_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.j_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.yaw_desired = {ag: torch.zeros(self.num_envs, 1, device=self.device) for ag in self.possible_agents}
        self.yaw_dot_desired = {ag: torch.zeros(self.num_envs, 1, device=self.device) for ag in self.possible_agents}

        # controller outputs
        self.a_desired_total = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.thrust_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.q_desired = {ag: torch.zeros(self.num_envs, 4, device=self.device) for ag in self.possible_agents}
        self.w_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.m_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}

        self.controller = Controller(
            1 / float(self.cfg.control_freq),
            self.gravity,
            self.robot_masses["drone_0"],
            self.robot_inertias["drone_0"],
            self.num_envs * self.cfg.num_drones,
        )

        self.control_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # action cmd buffers
        self.a_xy_desired_normalized = {ag: torch.zeros(self.num_envs, 2, device=self.device) for ag in self.possible_agents}
        self.prev_a_xy_desired_normalized = {ag: torch.zeros(self.num_envs, 2, device=self.device) for ag in self.possible_agents}

        # lowpass
        self.lowpass_filter_alpha = (2 * math.pi * float(self.cfg.lowpass_filter_cutoff_freq) * self.physics_dt) / (
            2 * math.pi * float(self.cfg.lowpass_filter_cutoff_freq) * self.physics_dt + 1.0
        )
        self.a_desired_smoothed = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}
        self.prev_a_desired = {ag: torch.zeros(self.num_envs, 3, device=self.device) for ag in self.possible_agents}

        # torque delay buffers
        delay_steps = max(int(math.ceil(float(self.cfg.torque_ctrl_delay_s) / self.physics_dt)), 1)
        self.thrust_buffer = {ag: deque([torch.zeros(self.num_envs, 3, device=self.device) for _ in range(delay_steps)]) for ag in self.possible_agents}
        self.m_buffer = {ag: deque([torch.zeros(self.num_envs, 3, device=self.device) for _ in range(delay_steps)]) for ag in self.possible_agents}


    # —————————————————— ↓↓↓↓↓工具/可视化区↓↓↓↓↓ ——————————————————
    def _tilt_deg_between_body_z_and_world_z(self, quat_wxyz: torch.Tensor) -> torch.Tensor:
        """
        quat_wxyz: [...,4]  (w,x,y,z)  表示 body->world 的旋转
        返回: [...], 机体 z 轴与世界 z 轴夹角(度)，0=正立，90=侧翻，180=倒立
        """
        w, x, y, z = quat_wxyz.unbind(dim=-1)
        # R[2,2] = 1 - 2(x^2 + y^2) = body_z_axis_world · world_z
        cos_ang = (1.0 - 2.0 * (x * x + y * y)).clamp(-1.0, 1.0)
        ang = torch.acos(cos_ang)
        return torch.rad2deg(ang)

    def _friendly_world_quats_zup(self) -> torch.Tensor:
        quats = []
        for ag in self.possible_agents:
            quats.append(self.robots[ag].data.root_link_quat_w.unsqueeze(1))
        return torch.cat(quats, dim=1)

    def env_ids_to_ctrl_ids(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        drone_offsets = torch.arange(self.cfg.num_drones, dtype=torch.long, device=self.device) * self.num_envs
        return (drone_offsets[:, None] + env_ids[None, :]).reshape(-1)

    def _quat_rotate(self, quat_wxyz: torch.Tensor, vec_xyz: torch.Tensor) -> torch.Tensor:
        """
        quat_wxyz: [...,4]  (w,x,y,z)  body->world
        vec_xyz:   [3] 或 [...,3]
        return:    [...,3]  把 vec 从 body 旋到 world
        """
        w, x, y, z = quat_wxyz.unbind(dim=-1)
        qv = torch.stack([x, y, z], dim=-1)

        # broadcast vec
        v = vec_xyz
        if v.ndim == 1:
            v = v.view(*([1] * (quat_wxyz.ndim - 1)), 3).expand_as(qv)

        # t = 2 * cross(qv, v)
        t = 2.0 * torch.cross(qv, v, dim=-1)
        # v' = v + w*t + cross(qv, t)
        v_rot = v + w.unsqueeze(-1) * t + torch.cross(qv, t, dim=-1)
        return v_rot

    def _sync_friend_state_from_sim(self):
        # pull latest pose/vel from sim
        quats = []
        for i, ag in enumerate(self.possible_agents):
            self.fr_pos[:, i] = self.robots[ag].data.root_pos_w
            self.fr_vel_w[:, i] = self.robots[ag].data.root_lin_vel_w
            quats.append(self.robots[ag].data.root_link_quat_w.unsqueeze(1))  # [N,1,4]

        fr_quat = torch.cat(quats, dim=1)  # [N,M,4] wxyz

        # ===== 用“机体姿态”计算朝向（云台与机体固连）=====
        fwd_body = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=fr_quat.dtype)  # body x轴
        fwd_w = self._quat_rotate(fr_quat, fwd_body)  # [N,M,3] 机体前向在世界系

        fx, fy, fz = fwd_w[..., 0], fwd_w[..., 1], fwd_w[..., 2]
        yaw = torch.atan2(fy, fx)
        pitch = torch.atan2(fz, torch.sqrt(fx * fx + fy * fy).clamp_min(1e-6))

        self.psi_v = self._wrap_pi(yaw)
        self.theta = pitch

        # 云台固连：直接跟随机体
        self._gimbal_control()

    def close(self):
        if getattr(self, "_is_closed", True):
            return
        super().close()
        self._is_closed = True

    def _rebuild_goal_e(self):
        origins = self.terrain.env_origins
        self._goal_e = torch.stack(
            [origins[:, 0], origins[:, 1], origins[:, 2] + float(self.cfg.enemy_target_alt)],
            dim=-1
        )

    def _refresh_enemy_cache(self):
        exists = self._enemy_exists_mask                     # [N,E]
        enemy_active = exists & (~self.enemy_frozen)         # [N,E]
        e_mask = enemy_active.unsqueeze(-1).float()          # [N,E,1]
        sum_pos = (self.enemy_pos * e_mask).sum(dim=1)
        cnt     = e_mask.sum(dim=1).clamp_min(1.0)
        centroid = sum_pos / cnt

        self._enemy_centroid = centroid
        self._enemy_active   = enemy_active
        self._enemy_active_any = enemy_active.any(dim=1)

        axis = centroid - self._goal_e
        norm = axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self._axis_hat = axis / norm                # 敌方目标点指向敌团质心的单位向量

        axis_xy = centroid[:, :2] - self._goal_e[:, :2]
        norm_xy = axis_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self._axis_hat_xy = axis_xy / norm_xy

    # 无残缺队形
    def _spawn_enemy(self, env_ids: torch.Tensor):
        # ---- 基本量 ----
        dev = self.fr_pos.device
        dtype = self.fr_pos.dtype
        env_ids = env_ids.to(dtype=torch.long, device=dev)
        N = env_ids.shape[0]

        # 槽位数（固定，和训练时一致）
        E_slots = int(self.E)

        origins_all = self.terrain.env_origins
        if origins_all.device != dev:
            origins_all = origins_all.to(dev)
        origins = origins_all[env_ids]  # [N, 3]

        if self._goal_e is None:
            self._rebuild_goal_e()
        goal_e = self._goal_e[env_ids]  # [N, 3]

        # 敌机实际启用数量上下界（可随便改）
        E_min_cfg = int(getattr(self.cfg, "enemy_min_num", 12))
        E_max_cfg = int(getattr(self.cfg, "enemy_max_num", E_slots))
        E_min = max(1, min(E_slots, E_min_cfg))
        E_max = max(E_min, min(E_slots, E_max_cfg))

        s_min = float(self.cfg.enemy_min_separation)                            # 敌机间隔
        sz_v = float(getattr(self.cfg, "enemy_vertical_separation", s_min))     # 垂直间隔
        hmin = float(self.cfg.enemy_height_min)                                 # 敌机最小高度
        hmax = float(self.cfg.enemy_height_max)                                 # 敌机最大高度(立体队形会超过这个高度，这里的最小最高值仅作为初始生成高度范围)
        R_center = float(getattr(self.cfg, "enemy_cluster_ring_radius", 8.0))   # 敌机团距离原点的生成距离

        # 泊松盘相关参数
        eta_poisson = float(getattr(self.cfg, "enemy_poisson_eta", 0.7))
        r_small = float(getattr(self.cfg, "enemy_cluster_radius", 10.0))

        # ==================================================================
        #  工具函数：中心化 / 网格 / 各种队形模板
        # ==================================================================
        def _centerize(xyz: torch.Tensor) -> torch.Tensor:
            return xyz - xyz.mean(dim=-2, keepdim=True)

        def _rect2d_dims_exact(E: int, aspect_pref: float = 2.0, aspect_max: float = 3.0):
            best = None
            best_rc = None
            for r in range(1, int(math.sqrt(E)) + 1):
                if E % r != 0:
                    continue
                c = E // r
                aspect = max(c / r, r / c)
                if aspect > aspect_max:
                    continue
                err = abs((c / r) - aspect_pref)
                score = (err, aspect)
                if best is None or score < best:
                    best = score
                    best_rc = (r, c)
            return best_rc

        def _rect2d_dims(E: int, aspect_w: float = 2.0) -> tuple[int, int]:
            cols = max(1, int(math.ceil(math.sqrt(E * max(1e-3, aspect_w)))))
            rows = int(math.ceil(E / cols))
            return rows, cols

        def _grid2d(rows: int, cols: int, s: float) -> torch.Tensor:
            xs = torch.arange(cols, dtype=dtype, device=dev)
            ys = torch.arange(rows, dtype=dtype, device=dev)
            X, Y = torch.meshgrid(xs, ys, indexing="xy")
            X = X.t().reshape(-1)
            Y = Y.t().reshape(-1)
            xyz = torch.stack([X * s, Y * s, torch.zeros_like(X)], dim=-1)
            return _centerize(xyz)

        def _grid3d(rows: int, cols: int, layers: int, sx: float, sy: float, sz_: float) -> torch.Tensor:
            xs = torch.arange(cols, dtype=dtype, device=dev)
            ys = torch.arange(rows, dtype=dtype, device=dev)
            zs = torch.arange(layers, dtype=dtype, device=dev)
            X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="xy")
            X = X.permute(1, 0, 2).reshape(-1)
            Y = Y.permute(1, 0, 2).reshape(-1)
            Z = Z.permute(1, 0, 2).reshape(-1)
            xyz = torch.stack([X * sx, Y * sy, Z * sz_], dim=-1)
            return _centerize(xyz)

        def _best_rc(cap_layer: int, aspect_xy: float = 2.0) -> tuple[int, int]:
            aspect_xy = max(1e-6, float(aspect_xy))
            best = None
            best_rc = (1, cap_layer)
            for r in range(1, cap_layer + 1):
                c = math.ceil(cap_layer / r)
                area_over = r * c - cap_layer
                aspect_err = abs((c / r) - aspect_xy)
                score = (area_over, aspect_err)
                if best is None or score < best:
                    best = score
                    best_rc = (r, c)
            return best_rc

        # ---- 队形模板 ----
        def _tmpl_v_wedge_2d(E: int, s: float) -> torch.Tensor:
            if E <= 0:
                return torch.zeros(0, 3, dtype=dtype, device=dev)
            step = s / math.sqrt(2.0)
            if E == 1:
                return torch.tensor([[0.0, 0.0, 0.0]], dtype=dtype, device=dev)
            K = (E - 1) // 2
            ks = torch.arange(1, K + 1, dtype=dtype, device=dev)
            up = torch.stack([ks * step, ks * step, torch.zeros_like(ks)], dim=-1)
            down = torch.stack([ks * step, -ks * step, torch.zeros_like(ks)], dim=-1)
            pts = torch.cat([torch.zeros(1, 3, dtype=dtype, device=dev), up, down], dim=0)
            if (E - 1) % 2 == 1:
                extra_k = torch.tensor([(K + 1) * step], dtype=dtype, device=dev)
                extra = torch.stack([extra_k, extra_k, torch.zeros_like(extra_k)], dim=-1)
                pts = torch.cat([pts, extra], dim=0)
            return _centerize(pts[:E, :])

        def _tmpl_rect_2d(E: int, s: float, aspect: float = 2.0) -> torch.Tensor:
            rc = _rect2d_dims_exact(E, aspect_pref=aspect, aspect_max=3.0)
            if rc is None:
                r, c = _rect2d_dims(E, aspect)
            else:
                r, c = rc
            xyz = _grid2d(r, c, s)[:E, :]
            return xyz

        def _tmpl_square_2d(E: int, s: float) -> torch.Tensor:
            return _tmpl_rect_2d(E, s, aspect=1.0)

        def _tmpl_rect_3d(E: int, s: float, sz_: float, aspect_xy: float = 2.0) -> torch.Tensor:
            L = 2
            cap_layer = max(1, math.ceil(E / L))
            r, c = _best_rc(cap_layer, aspect_xy)
            xyz = _grid3d(r, c, L, s, s, sz_)[:E, :]
            return xyz

        def _tmpl_cube_3d(E: int, s: float, sz_: float) -> torch.Tensor:
            if E <= 0:
                return torch.zeros(0, 3, dtype=dtype, device=dev)
            n = round(E ** (1.0 / 3.0))
            assert n ** 3 == E, f"Cube 模板只应该接到完全立方数, got E={E}"
            xs = torch.arange(n, dtype=dtype, device=dev)
            ys = torch.arange(n, dtype=dtype, device=dev)
            zs = torch.arange(n, dtype=dtype, device=dev)
            X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
            Xf, Yf, Zf = X.reshape(-1), Y.reshape(-1), Z.reshape(-1)
            base_xyz = torch.stack([Xf * s, Yf * s, Zf * sz_], dim=-1)
            return _centerize(base_xyz)

        def _tmpl_poisson_3d(E: int, s: float, eta: float = 0.7) -> torch.Tensor:
            """
            在局部坐标系内做 Poisson disk 采样，返回 [E,3]。
            XY: Poisson disk 分布。
            Z : 在高度范围内随机分布（相对于中心平面）。
            """
            if E <= 0:
                return torch.zeros(0, 3, dtype=dtype, device=dev)

            two_pi = 2.0 * math.pi
            r_needed = 0.5 * s * math.sqrt(E / max(eta, 1e-6))
            r_env = max(r_small, r_needed * 1.02)

            BATCH        = 128
            MAX_ROUNDS   = 256
            STAGN_ROUNDS = 5
            GROW_FACTOR  = 1.05

            pts = torch.zeros(E, 2, dtype=dtype, device=dev)
            filled = 0
            stagn  = 0
            s2 = s * s

            # --- 1. 生成 2D Poisson Disk (XY) ---
            for _ in range(MAX_ROUNDS):
                if filled >= E:
                    break

                u = torch.rand(BATCH, device=dev, dtype=dtype)
                v = torch.rand(BATCH, device=dev, dtype=dtype)
                rr  = r_env * torch.sqrt(u.clamp_min(1e-12))
                ang = two_pi * v
                cand = torch.stack([rr * torch.cos(ang), rr * torch.sin(ang)], dim=-1)

                if filled == 0:
                    pts[0] = cand[0]
                    filled = 1
                    stagn = 0
                    continue

                diff = cand.unsqueeze(1) - pts[:filled].unsqueeze(0)
                sq   = (diff ** 2).sum(dim=-1)
                min_sq, _ = sq.min(dim=1)
                ok = min_sq >= s2

                if ok.any():
                    idx = torch.nonzero(ok, as_tuple=False)[0, 0]
                    pts[filled] = cand[idx]
                    filled += 1
                    stagn = 0
                else:
                    stagn += 1
                    if stagn >= STAGN_ROUNDS:
                        r_env *= GROW_FACTOR
                        stagn = 0

            # 备份策略
            if filled < E:
                EXTRA_GROW_STEPS = 8
                for _ in range(EXTRA_GROW_STEPS):
                    if filled >= E:
                        break
                    r_env *= GROW_FACTOR

                    u = torch.rand(BATCH, device=dev, dtype=dtype)
                    v = torch.rand(BATCH, device=dev, dtype=dtype)
                    rr  = r_env * torch.sqrt(u.clamp_min(1e-12))
                    ang = two_pi * v
                    cand = torch.stack([rr * torch.cos(ang), rr * torch.sin(ang)], dim=-1)

                    if filled == 0:
                        pts[0] = cand[0]
                        filled = 1
                        continue

                    diff = cand.unsqueeze(1) - pts[:filled].unsqueeze(0)
                    sq   = (diff ** 2).sum(dim=-1)
                    min_sq, _ = sq.min(dim=1)
                    ok = min_sq >= s2

                    if ok.any():
                        idx = torch.nonzero(ok, as_tuple=False)[0, 0]
                        pts[filled] = cand[idx]
                        filled += 1

            if filled < E:
                raise RuntimeError(
                    f"Poisson template failed for E={E}, s_min={s}. "
                    f"Consider increasing enemy_cluster_radius or decreasing E/s_min."
                )

            # --- 2. 生成随机 Z 高度（相对偏移） ---
            vertical_spread = (hmax - hmin) * 0.5
            z = (torch.rand(E, 1, dtype=dtype, device=dev) - 0.5) * (2.0 * vertical_spread)

            xyz = torch.cat([pts, z], dim=-1)  # [E,3]
            return _centerize(xyz)

        # ==================================================================
        # 1) 先在 [E_min, E_max] 内，为每种模板计算“合法数量”
        #    模板ID: 0 V字, 1 Rect2D, 2 Square2D, 3 Rect3D, 4 Cube3D, 5 Poisson3D
        # ==================================================================
        NUM_TEMPLATES = 6

        def get_valid_counts(tmpl_id: int, min_n: int, max_n: int):
            valid = []
            if tmpl_id == 0:  # V 字
                for x in range(min_n, max_n + 1):
                    if x % 2 == 1:
                        valid.append(x)
            elif tmpl_id == 1:  # Rect 2D
                for x in range(min_n, max_n + 1):
                    if _rect2d_dims_exact(x, aspect_pref=2.0, aspect_max=3.0) is not None:
                        valid.append(x)
            elif tmpl_id == 2:  # Square 2D
                k = 1
                while True:
                    sq = k * k
                    if sq > max_n:
                        break
                    if sq >= min_n:
                        valid.append(sq)
                    k += 1
            elif tmpl_id == 3:  # Rect 3D
                for x in range(min_n, max_n + 1):
                    if x % 2 != 0:
                        continue
                    cap = x // 2
                    r, c = _best_rc(cap, aspect_xy=2.0)
                    if r * c == cap:
                        valid.append(x)
            elif tmpl_id == 4:  # Cube 3D
                k = 1
                while True:
                    cb = k ** 3
                    if cb > max_n:
                        break
                    if cb >= min_n:
                        valid.append(cb)
                    k += 1
            elif tmpl_id == 5:  # Poisson 3D
                for x in range(min_n, max_n + 1):
                    valid.append(x)
            return valid

        # 汇总所有模板“能拼出”的数量
        all_valid_counts = set()
        for t in range(NUM_TEMPLATES):  # 模板 0~5
            all_valid_counts.update(get_valid_counts(t, E_min, E_max))
        all_valid_counts = sorted(list(all_valid_counts))

        if not all_valid_counts:
            all_valid_counts = list(range(E_min, E_max + 1))

        counts_tensor = torch.tensor(all_valid_counts, device=dev, dtype=torch.long)
        rand_idx = torch.randint(0, len(all_valid_counts), (N,), device=dev)
        chosen_counts = counts_tensor[rand_idx]  # [N]

        self._enemy_count[env_ids] = chosen_counts
        if hasattr(self, "_current_active_count"):
            self._current_active_count[env_ids] = chosen_counts

        # ==================================================================
        # 2) 对于每个数量 Ei，再选一个能拼出 Ei 的模板 ID
        # ==================================================================
        def _valid_templates_for_E(Ei: int) -> list[int]:
            t_list = []
            for tid in range(NUM_TEMPLATES):
                vc = get_valid_counts(tid, Ei, Ei)
                if len(vc) > 0:
                    t_list.append(tid)
            if not t_list:
                return list(range(NUM_TEMPLATES))
            return t_list

        template_ids = torch.zeros(N, dtype=torch.long, device=dev)
        for i in range(N):
            Ei = int(chosen_counts[i].item())
            valid_tpl = _valid_templates_for_E(Ei)
            tid = valid_tpl[torch.randint(0, len(valid_tpl), (), device=dev).item()]
            template_ids[i] = tid

        # ==================================================================
        # 3) 生成“局部坐标系下”的敌机点云
        # ==================================================================
        local_pos_buffer = torch.zeros(N, E_slots, 3, device=dev, dtype=dtype)

        for t_id in range(NUM_TEMPLATES):
            env_mask = (template_ids == t_id)
            if not env_mask.any():
                continue
            idx_env = torch.nonzero(env_mask, as_tuple=False).squeeze(-1)
            counts_this = chosen_counts[idx_env]

            unique_counts = torch.unique(counts_this)
            for c in unique_counts:
                count_val = int(c.item())
                sub_mask = (counts_this == c)
                final_indices = idx_env[sub_mask]

                if t_id == 0:
                    pts = _tmpl_v_wedge_2d(count_val, sz_v)
                elif t_id == 1:
                    pts = _tmpl_rect_2d(count_val, s_min, aspect=2.0)
                elif t_id == 2:
                    pts = _tmpl_square_2d(count_val, s_min)
                elif t_id == 3:
                    pts = _tmpl_rect_3d(count_val, s_min, sz_v, aspect_xy=2.0)
                elif t_id == 4:
                    pts = _tmpl_cube_3d(count_val, s_min, sz_v)
                elif t_id == 5:
                    pts = _tmpl_poisson_3d(count_val, s_min, eta_poisson)
                else:
                    pts = _tmpl_rect_2d(count_val, s_min)

                pts = pts.clone()
                pts[..., 0] *= -1.0  # 翻转 X

                local_pos_buffer[final_indices, :count_val, :] = pts.unsqueeze(0)

        # ==================================================================
        # 4) 旋转 / 平移到世界坐标 + 处理高度
        # ==================================================================
        theta = 2.0 * math.pi * torch.rand(N, device=dev, dtype=dtype)
        centers = torch.stack(
            [
                origins[:, 0] + R_center * torch.cos(theta),
                origins[:, 1] + R_center * torch.sin(theta),
            ],
            dim=1,
        )

        head_vec = (goal_e[:, :2] - centers)
        head = head_vec / head_vec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        c, s = head[:, 0], head[:, 1]

        Rm = torch.stack(
            [
                torch.stack([c, -s], dim=-1),
                torch.stack([s,  c], dim=-1),
            ],
            dim=1,
        )

        local_xy = local_pos_buffer[:, :, :2]
        xy_rot = torch.matmul(local_xy, Rm.transpose(1, 2))
        xy = centers.unsqueeze(1) + xy_rot

        # 高度处理
        local_z = local_pos_buffer[:, :, 2:3]

        # 基础高度也在 hmin 到 hmax 之间随机
        z_bottom = hmin + torch.rand(N, 1, 1, device=dev, dtype=dtype) * max(1e-6, (hmax - hmin))
        z_abs = origins[:, 2:3].unsqueeze(1) + z_bottom + local_z

        enemy_pos = torch.cat([xy, z_abs], dim=-1)

        # ==================================================================
        # 5) 根据 chosen_counts 构造 exists_mask / frozen
        # ==================================================================
        idx_e = torch.arange(E_slots, device=dev).unsqueeze(0)
        cnts = chosen_counts.unsqueeze(1)
        exists_mask = idx_e < cnts

        enemy_pos = torch.where(exists_mask.unsqueeze(-1), enemy_pos, torch.zeros_like(enemy_pos))

        self.enemy_pos[env_ids] = enemy_pos
        self.enemy_capture_pos[env_ids] = enemy_pos

        self._enemy_exists_mask[env_ids] = exists_mask
        self.enemy_frozen[env_ids] = ~exists_mask

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            # if self.friendly_visualizer is None:
            #     # from isaaclab.markers import VisualizationMarkers, Loitering_Munition_MARKER_CFG
            #     # f_cfg = Loitering_Munition_MARKER_CFG.copy()
            #     # f_cfg.prim_path = "/Visuals/FriendlyModel"  # 每类 marker 建议单独命名路径
            #     # # 如果你想额外调节缩放或材质，这里也可以覆盖：
            #     # f_cfg.markers["mymodel"].scale = (10.5, 10.5, 10.5)
            #     # # 创建 USD 模型 marker
            #     # self.friendly_visualizer = VisualizationMarkers(f_cfg)
            #     # self.friendly_visualizer.set_visibility(True)
            #     if HAS_AXIS_MARKER and AXIS_MARKER_CFG is not None:
            #         f_cfg = AXIS_MARKER_CFG.copy()
            #         f_cfg.prim_path = "/Visuals/FriendlyAxis"
            #         f_cfg.markers["frame"].scale = (1, 1, 1)
            #         self.friendly_visualizer = VisualizationMarkers(f_cfg)
            #     self.friendly_visualizer.set_visibility(True)

            if self.cfg.debug_vis_enemy and self.enemy_visualizer is None:
                if getattr(self.cfg, "enemy_render_as_sphere", True) and HAS_SPHERE_MARKER:
                    # —— 敌机球体可视化（半径 = hit_radius）——
                    e_cfg = SPHERE_MARKER_CFG.copy()
                    # 颜色
                    e_cfg.markers["sphere"].visual_material = sim_utils.PreviewSurfaceCfg(
                        diffuse_color=tuple(getattr(self.cfg, "enemy_sphere_color", (1.0, 0.3, 0.3)))
                    )
                    # 半径 = 拦截半径
                    if hasattr(e_cfg.markers["sphere"], "radius"):
                        e_cfg.markers["sphere"].radius = float(self.cfg.hit_radius)
                    else:
                        s = 2.0 * float(self.cfg.hit_radius)
                        if hasattr(e_cfg.markers["sphere"], "scale"):
                            e_cfg.markers["sphere"].scale = (s, s, s)
                    e_cfg.prim_path = "/Visuals/Enemy"
                    self.enemy_visualizer = VisualizationMarkers(e_cfg)
                    self.enemy_visualizer.set_visibility(True)
                    self._enemy_vis_kind = "sphere"
        else:
            if self.friendly_visualizer is not None:
                self.friendly_visualizer.set_visibility(False)
            if self.enemy_visualizer is not None:
                self.enemy_visualizer.set_visibility(False)
            if self.centroid_marker is not None:
                self.centroid_marker.set_visibility(False)
            if self.ray_marker is not None:
                self.ray_marker.set_visibility(False)

    def _flatten_agents(self, X: torch.Tensor) -> torch.Tensor:
        return X.reshape(-1, X.shape[-1])

    def _debug_vis_callback(self, event):
        # if self.friendly_visualizer is not None:
        #     pos = self.fr_pos.reshape(-1, 3)  # [N*M,3]
        #     quat = torch.zeros(pos.shape[0], 4, device=self.device)
        #     quat[:, 0] = 1.0  # 单位四元数 (w=1,x=0,y=0,z=0)
        #     scale = torch.ones_like(pos)
        #     self.friendly_visualizer.visualize(translations=pos, orientations=quat, scales=scale)
        # if self.friendly_visualizer is not None:
        #     fr_quats = self._friendly_world_quats_zup()
        #     self.friendly_visualizer.visualize(
        #         translations=self._flatten_agents(self.fr_pos),
        #         orientations=self._flatten_agents(fr_quats)
        #     )
        # if self.enemy_visualizer is not None:
        #     self.enemy_visualizer.visualize(translations=self._flatten_agents(self.enemy_pos))
        if self.enemy_visualizer is not None:
            pos_flat    = self.enemy_pos.reshape(-1, 3)
            exists_flat = self._enemy_exists_mask.reshape(-1)
            if exists_flat.any():
                self.enemy_visualizer.visualize(translations=pos_flat[exists_flat])
            else:
                self.enemy_visualizer.visualize(translations=torch.empty(0, 3, device=self.device))
        if getattr(self.cfg, "friend_id_vis_enable", False):
            try:
                self._vis_helper.update_friend_id_vis()
            except Exception:
                pass

    def _setup_scene(self):
        self.robots = {}
        for i, agent in enumerate(self.cfg.possible_agents):
            init_pos = (0.0, 0.0, 1.0)
            drone = Articulation(
                self.cfg.drone_cfg.replace(
                    prim_path=f"/World/envs/env_.*/Robot_{i}",
                    init_state=self.cfg.drone_cfg.init_state.replace(pos=init_pos),
                )
            )
            self.robots[agent] = drone
            self.scene.articulations[agent] = drone

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.clone_environments(copy_from_source=False)

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _dir_from_yaw_pitch(self, yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        # z-up: (cos p cos y, cos p sin y, sin p)。返回在z-up世界坐标系下，这个yaw/pitch对应的单位方向向量，目前看没有问题
        cp = torch.cos(pitch); sp = torch.sin(pitch)
        cy = torch.cos(yaw);   sy = torch.sin(yaw)
        return torch.stack([cp * cy, cp * sy, sp], dim=-1)

    def _wrap_pi(self, x: torch.Tensor) -> torch.Tensor:
        return (x + math.pi) % (2.0 * math.pi) - math.pi

    def _gimbal_control(self):
        self._gimbal_yaw = self._wrap_pi(self.psi_v)
        self._gimbal_pitch = self.theta

        # 可视化
        if getattr(self.cfg, "gimbal_vis_enable", False):
            k = int(getattr(self.cfg, "gimbal_vis_stride", 1))  # 每 k 步可视化一次
            if (k <= 1) or (int(self.progress_buf[0].item()) % k == 0):
                self._vis_helper.update_gimbal_fov_vis()

    @torch.no_grad()
    def _gimbal_enemy_visible_mask(self) -> torch.Tensor:
        """同一云台：敌机是否被拍到（含作用距离 + 质心距离门限）→ [N,M,E]"""
        N, M, E = self.num_envs, self.M, self.E
        if E == 0:
            return torch.zeros(N, M, 0, dtype=torch.bool, device=self.device)
        eps = 1e-9
        half_h = 0.5 * math.radians(float(self.cfg.gimbal_fov_h_deg)) # 角度值转为弧度制
        half_v = 0.5 * math.radians(float(self.cfg.gimbal_fov_v_deg))
        Rcam   = float(self.cfg.gimbal_effective_range)

        rel = self.enemy_pos.unsqueeze(1) - self.fr_pos.unsqueeze(2)     # 敌机相对于云台的相对位置向量 [N,M,E,3]
        dx, dy, dz = rel[...,0], rel[...,1], rel[...,2]
        az  = torch.atan2(dy, dx)                                # 方位角（azimuth）敌机相对于云台的水平偏角
        horiz = torch.sqrt((dx*dx + dy*dy).clamp_min(eps))       # 水平距离
        el  = torch.atan2(dz, horiz)                             # 俯仰角（elevation）
        dist = torch.linalg.norm(rel, dim=-1)                    # 欧氏距离

        gy = self._gimbal_yaw.unsqueeze(-1); gp = self._gimbal_pitch.unsqueeze(-1)
        dyaw   = torch.abs(self._wrap_pi(az - gy))
        dpitch = torch.abs(el - gp)
        in_fov = (dyaw <= half_h) & (dpitch <= half_v)
        in_rng = (dist <= Rcam)

        alive_e = (~self.enemy_frozen).unsqueeze(1)                 # [N,1,E]
        exists_alive_e = (self._enemy_exists_mask & (~self.enemy_frozen)).unsqueeze(1)  # [N,1,E]
        alive_f = (~self.friend_frozen).unsqueeze(-1)  # [N,M,1]

        # m = in_fov & in_rng & exists_alive_e  # [N_env, N_fr, N_en]
        # env_id = 0
        # print("======= env", env_id, "gimbal visible enemies per friend =======")
        # for fr_id in range(M):
        #     vis_idx = m[env_id, fr_id].nonzero(as_tuple=True)[0]  # [K] 敌机下标
        #     print(f"env {env_id}, friend {fr_id}, enemies idx:", vis_idx.tolist())
        # print("=======================================================")

        return in_fov & in_rng & exists_alive_e & alive_f

    @torch.no_grad()
    def _gimbal_friend_visible_mask(self) -> torch.Tensor:
        """同一云台：友机是否被拍到（含作用距离；不受质心门限）→ [N,M,M] (i 看 j)
           i≠j、i与j都存活、j在i的视场角内、j在i的有效距离内"""
        N, M = self.num_envs, self.M
        if M <= 1:
            return torch.zeros(N, M, M, dtype=torch.bool, device=self.device)
        eps = 1e-9
        half_h = 0.5 * math.radians(float(self.cfg.gimbal_fov_h_deg))
        half_v = 0.5 * math.radians(float(self.cfg.gimbal_fov_v_deg))
        Rcam   = float(self.cfg.gimbal_effective_range)

        pos_i = self.fr_pos.unsqueeze(2)      # [N, M, 1, 3]
        pos_j = self.fr_pos.unsqueeze(1)      # [N, 1, M, 3]
        rel = pos_j - pos_i                   # [N, M, M, 3]，i -> j

        dx, dy, dz = rel[...,0], rel[...,1], rel[...,2]
        az  = torch.atan2(dy, dx)
        horiz = torch.sqrt((dx*dx + dy*dy).clamp_min(eps))
        el  = torch.atan2(dz, horiz)
        dist = torch.linalg.norm(rel, dim=-1)

        gy = self._gimbal_yaw.unsqueeze(2).expand_as(az)
        gp = self._gimbal_pitch.unsqueeze(2).expand_as(el)
        dyaw   = torch.abs(self._wrap_pi(az - gy))
        dpitch = torch.abs(el - gp)
        in_fov = (dyaw <= half_h) & (dpitch <= half_v)
        in_rng = (dist <= Rcam)

        eye = torch.eye(M, dtype=torch.bool, device=self.device).unsqueeze(0).expand(N,-1,-1) # [N,M,M] 排除自身
        alive = (~self.friend_frozen)

        # m = in_fov & in_rng & alive  # [N_env, N_fr, N_en]
        # env_id = 0
        # print("======= FRIEND gimbal visible (env", env_id, ") =======")
        # for fr_i in range(M):
        #     vis_idx = m[env_id, fr_i].nonzero(as_tuple=True)[0]  # [K]，所有 j 的索引
        #     print(f"env {env_id}, friend {fr_i} sees friends:", vis_idx.tolist())
        # print("=======================================================")

        return in_fov & in_rng & (~eye) & alive.unsqueeze(2) & alive.unsqueeze(1)

    # —————————————————— ↑↑↑ 工具/可视化区 ↑↑↑ ——————————————————

    # ============================ MARL交互实现 ============================
    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        for ag in self.possible_agents:
            a = actions[ag].to(self.device, self.fr_pos.dtype)
            a = a.clamp(-self.cfg.clip_action, self.cfg.clip_action) / self.cfg.clip_action

            a_xyz = a[:, :3]
            a_xyz_desired = a_xyz * float(self.cfg.a_max)
            norm_xyz = torch.norm(a_xyz_desired, dim=1, keepdim=True)
            clip_scale = torch.clamp(norm_xyz / float(self.cfg.a_max), min=1.0)
            self.a_desired[ag][:, :3] = a_xyz_desired / clip_scale


            # # XY
            # a_xy = a[:, :2]
            # a_xy_desired = a_xy * float(self.cfg.a_max)
            # norm_xy = torch.norm(a_xy_desired, dim=1, keepdim=True)
            # clip_scale = torch.clamp(norm_xy / float(self.cfg.a_max), min=1.0)
            # self.a_desired[ag][:, :2] = a_xy_desired / clip_scale

            # # Z  (新增)
            # a_z = a[:, 2:3] * float(self.cfg.a_max)
            # self.a_desired[ag][:, 2:3] = a_z

    @torch.no_grad()
    def _continuous_hit_detection(self,
                                fr_pos0: torch.Tensor,
                                en_pos0: torch.Tensor,
                                fr_vel_w_step: torch.Tensor,
                                enemy_vel_step: torch.Tensor,
                                dt: float):
        """在 [t, t+dt] 内做友机-敌机连续碰撞检测（CCD），更新 frozen 与 capture_pos

        采用相对运动：d(t)=d0+v_rel*t，判断是否存在 t∈[0,dt] 使 |d(t)|<=r。
        若命中，则为每个“新命中的敌机”选择一个责任友机（最早碰撞时刻 t_hit 最小），并冻结该友机和敌机。
        """
        r = float(self.cfg.hit_radius)

        fz = self.friend_frozen    # [N,M]
        ez = self.enemy_frozen     # [N,E]
        active_pair = (~fz).unsqueeze(2) & (~ez).unsqueeze(1)   # [N,M,E]
        if not active_pair.any():
            return

        # [N,M,E,3]
        d0 = fr_pos0.unsqueeze(2) - en_pos0.unsqueeze(1)
        v_rel = fr_vel_w_step.unsqueeze(2) - enemy_vel_step.unsqueeze(1)

        d0_sq = (d0 * d0).sum(dim=-1)                             # [N,M,E]
        a = (v_rel * v_rel).sum(dim=-1)                           # [N,M,E]
        b = 2.0 * (d0 * v_rel).sum(dim=-1)                        # [N,M,E]
        c = d0_sq - (r * r)                                       # [N,M,E]

        EPS_A = 1e-8
        small_a = a < EPS_A

        # 初始化：未命中记为 +inf
        INF = torch.tensor(float("inf"), device=self.device, dtype=d0_sq.dtype)
        t_hit_all = torch.full_like(d0_sq, INF)

        # 情况1：几乎无相对运动 => 距离基本不变，只看起点是否在半径内
        inside_start = (d0_sq <= (r * r)) & active_pair
        t_hit_all = torch.where(inside_start, torch.zeros_like(t_hit_all), t_hit_all)

        # 情况2：正常相对运动 => 解二次不等式 a t^2 + b t + c <= 0
        a_safe = a.clamp_min(EPS_A)
        disc = b * b - 4.0 * a_safe * c
        valid_disc = (disc >= 0.0) & (~small_a) & active_pair

        if valid_disc.any():
            sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))
            t1 = (-b - sqrt_disc) / (2.0 * a_safe)
            t2 = (-b + sqrt_disc) / (2.0 * a_safe)

            # 命中条件：区间 [t1,t2] 与 [0,dt] 有交集
            hit = valid_disc & (t2 >= 0.0) & (t1 <= dt)

            # 取最早进入半径的时刻
            t_first = torch.clamp(t1, 0.0, dt)
            t_hit_all = torch.where(hit, torch.minimum(t_hit_all, t_first), t_hit_all)

        # 命中对
        hit_pair = torch.isfinite(t_hit_all) & (t_hit_all <= dt) & active_pair
        if not hit_pair.any():
            return

        newly_hitted_enemy = hit_pair.any(dim=1)  # [N,E]
        if not newly_hitted_enemy.any():
            return

        # 为每个敌机选择“责任友机”：t_hit 最小
        t_masked = torch.where(hit_pair, t_hit_all, INF)          # [N,M,E]
        hitter_idx = t_masked.argmin(dim=1)                       # [N,E]

        env_idx, enemy_idx = newly_hitted_enemy.nonzero(as_tuple=False).T  # [K]
        friend_idx = hitter_idx[env_idx, enemy_idx]                          # [K]
        t_hit = t_hit_all[env_idx, friend_idx, enemy_idx].unsqueeze(-1)      # [K,1]

        fr_hit_pos = fr_pos0[env_idx, friend_idx] + fr_vel_w_step[env_idx, friend_idx] * t_hit
        en_hit_pos = en_pos0[env_idx, enemy_idx]   + enemy_vel_step[env_idx, enemy_idx] * t_hit

        # 捕获点：取中点（可视化更干净）
        cap_pos = 0.5 * (fr_hit_pos + en_hit_pos)
        # cap_pos = 0.0
        self.friend_capture_pos[env_idx, friend_idx] = cap_pos
        self.enemy_capture_pos[env_idx, enemy_idx]   = cap_pos

        hit_friend_mask = torch.zeros_like(self.friend_frozen)
        hit_friend_mask[env_idx, friend_idx] = True

        self._newly_frozen_friend |= hit_friend_mask
        self._newly_frozen_enemy  |= newly_hitted_enemy

        self.friend_frozen |= hit_friend_mask
        self.enemy_frozen  |= newly_hitted_enemy

    def _apply_action(self):
        dt = float(self.physics_dt)

        # 先同步仿真里的 friend 状态（用于 CCD / gimbal / obs）
        self._sync_friend_state_from_sim()

        fr_pos0 = self.fr_pos.clone()
        en_pos0 = self.enemy_pos.clone()
        fr_vel0 = self.fr_vel_w.clone()

        # ========== enemy update (same as original L_M) ==========
        ez = self.enemy_frozen
        v_enemy_xy = -self._axis_hat_xy
        zeros_z = torch.zeros_like(v_enemy_xy[:, :1])
        v_move_3d = torch.cat([v_enemy_xy, zeros_z], dim=-1)
        v_move_expanded = v_move_3d.unsqueeze(1).expand(-1, self.E, -1)

        enemy_vel_step = v_move_expanded * float(self.cfg.enemy_speed)
        enemy_vel_step = torch.where(ez.unsqueeze(-1), torch.zeros_like(enemy_vel_step), enemy_vel_step)

        # ========== CCD hit detection ==========
        self._continuous_hit_detection(
            fr_pos0=fr_pos0,
            en_pos0=en_pos0,
            fr_vel_w_step=fr_vel0,
            enemy_vel_step=enemy_vel_step,
            dt=dt,
        )

        # refresh masks
        fz = self.friend_frozen
        ez = self.enemy_frozen

        # ========== apply enemy movement ==========
        en_pos1 = en_pos0 + enemy_vel_step * dt
        if ez.any():
            enemy_vel_step = torch.where(ez.unsqueeze(-1), torch.zeros_like(enemy_vel_step), enemy_vel_step)
            en_pos1 = torch.where(ez.unsqueeze(-1), self.enemy_capture_pos, en_pos1)

        self.enemy_pos = en_pos1
        self.enemy_vel = enemy_vel_step

        # ========== high-level integration (a -> v -> p) ==========
        prev_v_desired = {}
        a_after_v_clip = {}

        for ag in self.possible_agents:
            self.a_desired_smoothed[ag] = self.lowpass_filter_alpha * self.a_desired[ag] + (1.0 - self.lowpass_filter_alpha) * self.prev_a_desired[ag]
            self.prev_a_desired[ag] = self.a_desired_smoothed[ag].clone()

            prev_v_desired[ag] = self.v_desired[ag].clone()
            # XY 原样
            self.v_desired[ag][:, :2] += self.a_desired_smoothed[ag][:, :2] * dt
            speed_xy = torch.norm(self.v_desired[ag][:, :2], dim=1, keepdim=True)
            clip_scale = torch.clamp(speed_xy / float(self.cfg.v_max), min=1.0)
            self.v_desired[ag][:, :2] /= clip_scale

            # Z 新增：积分 + 限速
            self.v_desired[ag][:, 2:3] += self.a_desired_smoothed[ag][:, 2:3] * dt
            vz_abs = self.v_desired[ag][:, 2:3].abs()
            vz_scale = torch.clamp(vz_abs / float(getattr(self.cfg, "v_z_max", 2.0)), min=1.0)
            self.v_desired[ag][:, 2:3] /= vz_scale

            # a_after_v_clip 原样计算（现在会包含 z）
            a_after_v_clip[ag] = (self.v_desired[ag] - prev_v_desired[ag]) / dt

            # 位置积分：XY 原样 + Z 新增
            self.p_desired[ag][:, :2] += prev_v_desired[ag][:, :2] * dt + 0.5 * a_after_v_clip[ag][:, :2] * dt * dt
            self.p_desired[ag][:, 2:3] += prev_v_desired[ag][:, 2:3] * dt + 0.5 * a_after_v_clip[ag][:, 2:3] * dt * dt


        # ========== low-level controller (thrust/torque) ==========
        get_control_idx = (self.control_counter % int(self.cfg.control_decimation) == 0).nonzero(as_tuple=False).squeeze(-1)
        if len(get_control_idx) > 0:
            root_state_w_all = [self.robots[ag].data.root_state_w[get_control_idx] for ag in self.possible_agents]
            root_state_w_all = torch.cat(root_state_w_all, dim=0)

            state_desired_all = []
            for i, ag in enumerate(self.possible_agents):
                cur_pos = self.robots[ag].data.root_pos_w[get_control_idx]
                cur_vel = self.robots[ag].data.root_lin_vel_w[get_control_idx]
                cur_yaw = self.yaw_desired[ag][get_control_idx]
                cur_yaw_dot = self.yaw_dot_desired[ag][get_control_idx]

                frozen_mask = self.friend_frozen[get_control_idx, i]
                p_hold = torch.where(frozen_mask.unsqueeze(-1), self.friend_capture_pos[get_control_idx, i], self.p_desired[ag][get_control_idx])
                v_hold = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(cur_vel), self.v_desired[ag][get_control_idx])
                a_hold = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(a_after_v_clip[ag][get_control_idx]), a_after_v_clip[ag][get_control_idx])
                j_hold = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(self.j_desired[ag][get_control_idx]), self.j_desired[ag][get_control_idx])
                yaw_dot_hold = torch.where(frozen_mask, torch.zeros_like(cur_yaw_dot), cur_yaw_dot)

                cmd = torch.cat((p_hold, v_hold, a_hold, j_hold, cur_yaw, yaw_dot_hold), dim=1)
                state_desired_all.append(cmd)

            state_desired_all = torch.cat(state_desired_all, dim=0)

            a_tot, thrust1, q_des, w_des, m_des = self.controller.get_control(
                root_state_w_all, state_desired_all, self.env_ids_to_ctrl_ids(get_control_idx)
            )

            num = len(get_control_idx)
            thrust3 = torch.cat((torch.zeros(self.cfg.num_drones * num, 2, device=self.device), thrust1.unsqueeze(1)), dim=1)

            a_chunks = torch.split(a_tot, num, dim=0)
            thrust_chunks = torch.split(thrust3, num, dim=0)
            q_chunks = torch.split(q_des, num, dim=0)
            w_chunks = torch.split(w_des, num, dim=0)
            m_chunks = torch.split(m_des, num, dim=0)

            for i, ag in enumerate(self.possible_agents):
                self.a_desired_total[ag][get_control_idx] = a_chunks[i]
                self.thrust_desired[ag][get_control_idx] = thrust_chunks[i]
                self.q_desired[ag][get_control_idx] = q_chunks[i]
                self.w_desired[ag][get_control_idx] = w_chunks[i]
                self.m_desired[ag][get_control_idx] = m_chunks[i]

            self.control_counter[get_control_idx] = 0

        self.control_counter += 1

        # ========== apply force/torque with optional delay ==========
        for ag in self.possible_agents:
            delayed_thrust = self.thrust_buffer[ag].popleft()
            delayed_m = self.m_buffer[ag].popleft()
            self.thrust_buffer[ag].append(self.thrust_desired[ag].clone())
            self.m_buffer[ag].append(self.m_desired[ag].clone())

            self.robots[ag].set_external_force_and_torque(
                delayed_thrust.unsqueeze(1), delayed_m.unsqueeze(1), body_ids=self.body_ids[ag]
            )

        # update enemy cache
        self._refresh_enemy_cache()

        # visualization hooks (keep original)
        if getattr(self.cfg, "traj_vis_enable", False):
            self._vis_helper.update_traj_vis()
        if getattr(self.cfg, "bearing_vis_enable", False):
            self._vis_helper.update_bearing_vis()
        if getattr(self.cfg, "intent_vis_enable", False):
            self._vis_helper.update_intent_vis()
        if getattr(self.cfg, "friend_id_vis_enable", False):
            self._vis_helper.update_friend_id_vis()

    # 根据差分惩罚冲突
    def _get_rewards(self) -> dict[str, torch.Tensor]:
        self._sync_friend_state_from_sim()
        N, M, E = self.num_envs, self.M, self.E
        dev = self.device
        dtype = self.fr_pos.dtype

        # --- 权重 ---
        centroid_weight  = float(getattr(self.cfg, "centroid_approach_weight", 1.0))
        hit_weight       = float(getattr(self.cfg, "hit_reward_weight", 100.0))
        fb_weight        = float(getattr(self.cfg, "w_gimbal_friend_block", 0.1))
        R0               = float(getattr(self.cfg, "vc_zero_inside", 10.0))
        mission_success_weight = float(getattr(self.cfg, "mission_success_weight", 10.0))
        leak_margin      = float(getattr(self.cfg, "leak_margin", 1.0))
        friend_collision_radius = float(getattr(self.cfg, "friend_collision_radius", 0.5))
        friend_collision_penalty_weight = float(getattr(self.cfg, "friend_collision_penalty_weight", 0.5))
        target_guide_weight = float(getattr(self.cfg, "target_guide_weight", 0.0))
        enemy_reach_goal_weight = float(getattr(self.cfg, "enemy_reach_goal_penalty_weight", 10.0))
        leak_penalty_weight = float(getattr(self.cfg, "leak_penalty_weight", 0.01))

        dif_reward_weight = float(getattr(self.cfg, "dif_reward_weight", 0.00))
        conflict_penalty_weight = float(getattr(self.cfg, "conflict_penalty_weight", 0.02))
        switch_bonus_weight = float(getattr(self.cfg, "switch_bonus_weight", 0.35))
        # 差分分配权重（团队潜在函数 G）
        w_u = float(getattr(self.cfg, "diff_unique_w", 1.0))
        w_c = float(getattr(self.cfg, "diff_conflict_w", 1.0))
        w_0 = float(getattr(self.cfg, "diff_uncovered_w", 3.0))

        # --- 活跃 / 可见 ---
        friend_active = (~self.friend_frozen)     # [N,M] bool
        enemy_active  = (~self.enemy_frozen)      # [N,E] bool
        enemy_active_any = self._enemy_active_any # [N] bool
        vis_fe = self._gimbal_enemy_visible_mask()  # [N,M,E]
        vis_ff = self._gimbal_friend_visible_mask() # [N,M,M]
        friend_active_f = friend_active.to(dtype)

        # --- 初始化 ---
        collision_penalty_each = torch.zeros((N, M), device=dev, dtype=dtype)
        conflict_penalty_each  = torch.zeros((N, M), device=dev, dtype=dtype)
        dif_reward_each   = torch.zeros((N, M), device=dev, dtype=dtype)  # 这里放 bid（可正可负）
        target_guide_reward = torch.zeros((N, M), device=dev, dtype=dtype)
        switch_bonus_each = torch.zeros((N, M), device=dev, dtype=dtype)  # loser 换目标的正反馈

        # 占位，避免 E==0 报错
        intent_idx   = torch.zeros((N, M), device=dev, dtype=torch.long)
        intent_valid = torch.zeros((N, M), device=dev, dtype=torch.bool)
        intent_dir   = torch.zeros((N, M, 3), device=dev, dtype=dtype)

        # ———————————————————— 友机-友机虚拟球避障惩罚 ————————————————————
        if M > 1 and friend_collision_penalty_weight != 0.0 and friend_collision_radius > 0.0:
            p_i = self.fr_pos.unsqueeze(2)  # [N,M,1,3]
            p_j = self.fr_pos.unsqueeze(1)  # [N,1,M,3]
            dist_ff = torch.linalg.norm(p_i - p_j, dim=-1)  # [N,M,M]
            eye = torch.eye(M, device=dev, dtype=torch.bool).unsqueeze(0)
            fa_i = friend_active.unsqueeze(2)
            fa_j = friend_active.unsqueeze(1)
            valid_mask = fa_i & fa_j & (~eye)
            safe_dist_ff = dist_ff.clamp_min(1e-6)
            collision_penalty_raw = torch.where(
                valid_mask,
                torch.exp(-safe_dist_ff / friend_collision_radius),
                torch.zeros_like(dist_ff),
            )
            collision_penalty_each = collision_penalty_raw.sum(dim=-1) * friend_active_f

        # ———————————————————— 质心接近增量 ————————————————————
        centroid = self._enemy_centroid.unsqueeze(1).expand(N, M, 3)
        diff = centroid - self.fr_pos
        dist_now = torch.linalg.norm(diff, dim=-1)
        dist_to_centroid_now = torch.where(enemy_active_any.unsqueeze(1), dist_now, self.prev_dist_centroid)
        delta_dist = self.prev_dist_centroid - dist_to_centroid_now
        has_lock = vis_fe.any(dim=-1)
        gate_lock = (~has_lock).float()
        double_lock = (dist_to_centroid_now > R0).float() * gate_lock
        centroid_each = delta_dist * gate_lock * friend_active_f

        # ———————————————————— 目标分配相关：intent + difference bid + winner-only guide ————————————————————
        if E > 0:
            rel_all = self.enemy_pos.unsqueeze(1) - self.fr_pos.unsqueeze(2)  # [N,M,E,3]
            dist_all = torch.linalg.norm(rel_all, dim=-1, keepdim=True).clamp_min(1e-6)
            dir_all = rel_all / dist_all                                      # [N,M,E,3]
            cam_dir = self._dir_from_yaw_pitch(self._gimbal_yaw, self._gimbal_pitch).unsqueeze(2)  # [N,M,1,3]
            vis_effective = vis_fe & enemy_active.unsqueeze(1)  # [N,M,E]

            def _gather_enemy_dir_and_valid(idx_nm: torch.Tensor):
                idx3 = idx_nm.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 3)  # [N,M,1,3]
                d = torch.gather(dir_all, 2, idx3).squeeze(2)                   # [N,M,3]
                v = torch.gather(vis_effective, 2, idx_nm.unsqueeze(-1)).squeeze(-1)  # [N,M]
                return d, v

            # ===== 1) intent 由“速度方向”隐式选择（策略可控） =====
            speed = self.fr_vel_w.norm(dim=-1)  # [N,M]
            v_min = 0.2
            moving = speed >= v_min
            v_norm = self.fr_vel_w / speed.unsqueeze(-1).clamp_min(1e-6)  # [N,M,3]
            selector_dir = torch.where(moving.unsqueeze(-1), v_norm, cam_dir.squeeze(2))  # [N,M,3]

            # 用 selector_dir 与 dir_all 的点积选最对准的可见敌机
            cos_sel = (selector_dir.unsqueeze(2) * dir_all).sum(dim=-1)  # [N,M,E]
            NEG_BIG = torch.tensor(-1e9, device=dev, dtype=dtype)
            cos_sel_masked = torch.where(vis_effective, cos_sel, NEG_BIG)
            intent_idx = cos_sel_masked.argmax(dim=-1)  # [N,M]
            intent_dir, intent_ok = _gather_enemy_dir_and_valid(intent_idx)
            intent_valid = intent_ok & friend_active

            # ===== 2) 计算 difference bid（边际贡献） =====
            enemy_idx_grid = torch.arange(E, device=dev).view(1, 1, E)
            intent_match = (intent_idx.unsqueeze(-1) == enemy_idx_grid) & intent_valid.unsqueeze(-1)  # [N,M,E]
            counts_e = intent_match.sum(dim=1).to(torch.long)  # [N,E]

            # 只对“当前至少被任意友机看到”的敌机算 G（避免不可见目标导致无解的 uncovered 惩罚）
            # visible_any = vis_fe.any(dim=1) & enemy_active  # [N,E]
            # active_e = visible_any.to(torch.bool)
            # active_cnt = active_e.sum(dim=1).clamp_min(1).to(dtype)
            # 全部存活的敌机都算入bid中
            active_e = enemy_active  # 把不可见的也算进 uncovered
            active_cnt = active_e.sum(dim=1).clamp_min(1).to(dtype)

            with torch.no_grad():
                unique = ((counts_e == 1) & active_e).to(dtype).sum(dim=1) / active_cnt
                conflict = ((counts_e >= 2) & active_e).to(dtype).sum(dim=1) / active_cnt
                uncovered = ((counts_e == 0) & active_e).to(dtype).sum(dim=1) / active_cnt
                G_before = w_u * unique - w_c * conflict - w_0 * uncovered  # [N]

                counts_woi = counts_e.unsqueeze(1) - intent_match.to(torch.long)  # [N,M,E]
                unique_woi = ((counts_woi == 1) & active_e.unsqueeze(1)).to(dtype).sum(dim=2) / active_cnt.unsqueeze(1)
                conflict_woi = ((counts_woi >= 2) & active_e.unsqueeze(1)).to(dtype).sum(dim=2) / active_cnt.unsqueeze(1)
                uncovered_woi = ((counts_woi == 0) & active_e.unsqueeze(1)).to(dtype).sum(dim=2) / active_cnt.unsqueeze(1)
                G_after = w_u * unique_woi - w_c * conflict_woi - w_0 * uncovered_woi  # [N,M]

                bid = (G_before.unsqueeze(1) - G_after) * friend_active_f  # [N,M]
                # dif_reward_each = bid  # 可正可负（正=贡献，负=破坏）

                # 1.
                # vis_eff = vis_fe & enemy_active.unsqueeze(1)        # [N,M,E]
                # vis_cnt_e = vis_eff.sum(dim=1)                      # [N,E]
                # unseen_e = enemy_active & (vis_cnt_e == 0)          # [N,E]
                # unseen_cnt = unseen_e.sum(dim=1).to(dtype)          # [N]
                # alive_cnt = enemy_active.sum(dim=1).clamp_min(1).to(dtype)

                # need_discover = (unseen_cnt > 0).unsqueeze(1)       # [N,1] bool
                # unique_vis_i = (vis_eff & (vis_cnt_e.unsqueeze(1) == 1)).to(dtype).sum(dim=2) / alive_cnt.unsqueeze(1)  # [N,M]

                # # ---------- allocation bad? (based on your G terms, which use active_e / active_cnt) ----------
                # alloc_bad = ((uncovered > 0.0) | (conflict > 0.0)).unsqueeze(1)  # [N,1] bool

                # # ---------- final dif reward ----------
                # # 1) 如果还没扫全：只给 discover 信号（不发 bid，避免早期被分配势函数牵引锁中心）
                # # 2) 扫全后但分配还不好：给 bid
                # # 3) 分配已经好：不再发 dif_reward（避免后期持续发钱盖过 guide/hit）
                # dif_reward_each = torch.where(need_discover, unique_vis_i, dif_reward_each)
                # dif_reward_each = torch.where((~need_discover) & alloc_bad, bid, dif_reward_each)
                # dif_reward_each = dif_reward_each * friend_active_f

                # # 2.===== delta-bid shaping：只奖励“分配变好”的变化，不给“维持好状态”的工资 =====
                # if (not hasattr(self, "_prev_G_before")) or (self._prev_G_before.shape[0] != N):
                #     self._prev_G_before = torch.zeros((N,), device=dev, dtype=dtype)
                #     self._prev_G_after  = torch.zeros((N, M), device=dev, dtype=dtype)
                # dG_team = (G_before - self._prev_G_before)                  # [N]
                # dG_woi  = (G_after  - self._prev_G_after)                   # [N,M]
                # delta_bid = (dG_team.unsqueeze(1) - dG_woi) * friend_active_f  # [N,M]
                # G_scale = (w_u + w_c + w_0) + 1e-6
                # delta_bid = (delta_bid / G_scale).clamp(-1.0, 1.0)
                # self._prev_G_before = G_before.detach()
                # self._prev_G_after  = G_after.detach()
                # vis_eff = vis_fe & enemy_active.unsqueeze(1)        # [N,M,E]
                # vis_cnt_e = vis_eff.sum(dim=1)                      # [N,E]
                # unseen_e = enemy_active & (vis_cnt_e == 0)          # [N,E]
                # unseen_cnt = unseen_e.sum(dim=1).to(dtype)          # [N]
                # alive_cnt = enemy_active.sum(dim=1).clamp_min(1).to(dtype)
                # need_discover = (unseen_cnt > 0).unsqueeze(1)       # [N,1] bool
                # unique_vis_i = (vis_eff & (vis_cnt_e.unsqueeze(1) == 1)).to(dtype).sum(dim=2) / alive_cnt.unsqueeze(1)  # [N,M]
                # alloc_bad = ((uncovered > 0.0) | (conflict > 0.0)).unsqueeze(1)  # [N,1] bool
                # dif_reward_each = torch.zeros((N, M), device=dev, dtype=dtype)
                # dif_reward_each = torch.where(need_discover, unique_vis_i, dif_reward_each)
                # dif_reward_each = torch.where((~need_discover) & alloc_bad, delta_bid, dif_reward_each)
                # dif_reward_each = dif_reward_each * friend_active_f

                # 3.直接0、1切换
                # vis_eff = vis_fe & enemy_active.unsqueeze(1)        # [N,M,E]
                # vis_cnt_e = vis_eff.sum(dim=1)                      # [N,E]
                # unseen_e = enemy_active & (vis_cnt_e == 0)          # [N,E]
                # unseen_cnt = unseen_e.sum(dim=1).to(dtype)          # [N]
                # active_cnt = enemy_active.sum(dim=1).clamp_min(1).to(dtype)
                # alpha = (unseen_cnt > 0).to(dtype).unsqueeze(1)     # [N,1] 0/1
                # unique_vis_i = (vis_eff & (vis_cnt_e.unsqueeze(1) == 1)).to(dtype).sum(dim=2) / active_cnt.unsqueeze(1)  # [N,M]
                # dif_reward_each = alpha * unique_vis_i + (1 - alpha) * bid
                # dif_reward_each = dif_reward_each * friend_active_f

                # 4.按照比例来切换
                vis_eff = vis_fe & enemy_active.unsqueeze(1)        # [N,M,E]
                vis_cnt_e = vis_eff.sum(dim=1)                      # [N,E]
                unseen_e = enemy_active & (vis_cnt_e == 0)          # [N,E]
                unseen_cnt = unseen_e.sum(dim=1).to(dtype)          # [N]
                active_cnt = enemy_active.sum(dim=1).clamp_min(1).to(dtype)
                unseen_ratio = (unseen_cnt / active_cnt).clamp(0.0, 1.0)   # [N]
                alpha = unseen_ratio.unsqueeze(1)                          # [N,1]
                unique_vis_i = (vis_eff & (vis_cnt_e.unsqueeze(1) == 1)).to(dtype).sum(dim=2) / active_cnt.unsqueeze(1)  # [N,M]
                dif_reward_each = alpha * unique_vis_i + (1 - alpha) * bid
                dif_reward_each = dif_reward_each * friend_active_f

            # ===== 3) winner 判定：同一目标内 bid 最大者胜 =====
            agent_eps = (torch.arange(M, device=dev, dtype=dtype).view(1, M, 1) * 1e-6)  # tie-break
            NEG_INF = torch.tensor(float("-inf"), device=dev, dtype=dtype)
            masked_bid = torch.where(intent_match, (bid.unsqueeze(-1) + agent_eps), NEG_INF)  # [N,M,E]
            max_bid_per_enemy = masked_bid.max(dim=1).values  # [N,E]

            # winner_mask[n,m,e]=True 表示 m 是 e 的赢家
            winner_mask = intent_match & ((bid.unsqueeze(-1) + agent_eps) >= (max_bid_per_enemy.unsqueeze(1) - 1e-9))
            is_winner_agent = winner_mask.any(dim=2) & intent_valid  # [N,M]

            # 冲突判定：自己选的敌机 count>=2
            idx_safe = intent_idx.clamp(0, E - 1).to(torch.long)
            c_my = torch.gather(counts_e, 1, idx_safe)
            c_my = c_my * intent_valid.to(torch.long)
            is_conflict_agent = intent_valid & (c_my >= 2)

            # ===== 4) 惩罚逻辑 =====
            # 抢同一目标的非 winner 罚
            conflict_loser = is_conflict_agent & (~is_winner_agent)
            # conflict_penalty_each = (conflict_loser).to(dtype) * friend_active_f
            """所有冲突者都罚"""
            conflict_penalty_each = (is_conflict_agent).to(dtype) * friend_active_f
            """按照拥挤程度罚"""
            # conflict_penalty_each = ((c_my - 1).clamp_min(0)).to(dtype) * friend_active_f

            # todo-这个换目标奖励项到底该如何设计？智能体很容易就学会了刷分
            # 鼓励智能体换到对团队贡献更大的目标，该项对策略影响较大，需十分仔细的调参
            delta_bid = (bid - self._prev_bid).clamp_min(0.0).clamp_max(1.0)
            switch_mask = self._prev_conflict_loser & (~is_conflict_agent) & intent_valid & (delta_bid > 1e-4) & (c_my == 1) & ((uncovered > 0.0).unsqueeze(1))
            switch_bonus_each = switch_mask.to(dtype) * delta_bid * friend_active_f
            self._prev_conflict_loser = conflict_loser.detach()
            self._prev_bid = bid.detach()
            """只有在变换后整体分配变好时才给奖励"""
            # ---------- buffers init ----------
            # if (not hasattr(self, "_prev_G_before")) or (self._prev_G_before.shape[0] != N):
            #     self._prev_G_before = torch.zeros((N,), device=dev, dtype=dtype)
            # if (not hasattr(self, "_prev_intent_idx")) or (self._prev_intent_idx.shape[0] != N):
            #     self._prev_intent_idx = torch.zeros((N, M), device=dev, dtype=torch.long)
            #     self._prev_intent_valid = torch.zeros((N, M), device=dev, dtype=torch.bool)
            # if (not hasattr(self, "_prev_conflict_loser")) or (self._prev_conflict_loser.shape[0] != N):
            #     self._prev_conflict_loser = torch.zeros((N, M), device=dev, dtype=torch.bool)

            # # ---------- delta global potential ----------
            # dG = (G_before - self._prev_G_before)                    # [N]
            # dG_pos = torch.relu(dG)                                 # 只奖整体变好

            # # ---------- who switched? ----------
            # switched = (intent_idx.to(torch.long) != self._prev_intent_idx) \
            #         & intent_valid & self._prev_intent_valid       # [N,M]

            # # 你想鼓励：上一帧冲突 loser -> 这一帧脱离冲突，并且发生了切换
            # switch_mask = self._prev_conflict_loser \
            #             & (~is_conflict_agent) \
            #             & switched

            # # 可选：只在“整体分配还不够好”时启用（避免后期持续刷）
            # alloc_bad_env = ((uncovered > 0.0) | (conflict > 0.0)).unsqueeze(1)  # [N,1]
            # switch_mask = switch_mask & alloc_bad_env

            # # ---------- split reward among switchers in the same env ----------
            # num_sw = switch_mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype)   # [N,1]
            # switch_bonus_each = (dG_pos.unsqueeze(1) * switch_mask.to(dtype) / num_sw) * friend_active_f

            # # ---------- update prev ----------
            # self._prev_G_before = G_before.detach()
            # self._prev_intent_idx = intent_idx.detach().to(torch.long)
            # self._prev_intent_valid = intent_valid.detach()
            # self._prev_conflict_loser = (is_conflict_agent & (~is_winner_agent)).detach()


            # ===== 5) guide 逻辑：只有 bid>0 且 winner 才给引导 =====
            # todo-是否需要给dense的引导奖励加上门控？以防过早锁定到不合适的目标
            """全程有引导奖励"""
            v_dot = (v_norm * intent_dir).sum(dim=-1).clamp_min(0.0)  # [N,M]
            # guide_mask = intent_valid & moving & is_winner_agent & (bid > 1e-4)
            guide_mask = intent_valid & moving & is_winner_agent & (bid > 1e-4) & (c_my == 1)
            target_guide_reward = guide_mask.to(dtype) * v_dot * friend_active_f
            """按照覆盖率给门控，覆盖率低引导奖励低、避免过早锁定"""
            # coverage = (1.0 - uncovered).clamp(0.0, 1.0)   # [N]
            # cov = coverage.unsqueeze(1)  # [N,1]
            # kappa = ((cov - 0.7) / 0.2).clamp(0.0, 1.0)  # 0~1，coverage<0.7几乎为0，>0.9接近1
            # target_guide_reward = kappa * (guide_mask.to(dtype) * v_dot * friend_active_f)

            # 可视化意图bearing
            if getattr(self.cfg, "intent_vis_enable", False):
                if E > 0:
                    idx_clamped = intent_idx.clamp(0, E - 1).to(torch.long)     # [N,M]
                    idx3 = idx_clamped.unsqueeze(-1).expand(-1, -1, 3)          # [N,M,3]
                    e_pos_sel = torch.gather(self.enemy_pos, 1, idx3)           # [N,M,3]
                    rel_vec = (e_pos_sel - self.fr_pos)                         # [N,M,3]
                    rel_vec = rel_vec * intent_valid.unsqueeze(-1).to(dtype)    # invalid -> 0
                else:
                    rel_vec = torch.zeros((N, M, 3), device=dev, dtype=dtype)
                if hasattr(self, "_dbg_intent_dir"):
                    self._dbg_intent_dir[:] = rel_vec
                    self._dbg_intent_valid[:] = intent_valid
                if hasattr(self, "_dbg_intent_slot"):
                    self._dbg_intent_slot[:] = intent_idx.to(torch.long)
                if hasattr(self, "_dbg_winner_intent_dir"):
                    self._dbg_winner_intent_dir[:] = rel_vec
                    winner_vis_mask = (is_winner_agent & intent_valid)
                    if bool(getattr(self.cfg, "intent_vis_guide_only", True)):
                        winner_vis_mask = guide_mask
                    self._dbg_winner_intent_valid[:] = winner_vis_mask

            # ===== 6) metrics（按 intent 统计）=====
            with torch.no_grad():
                per_enemy_counts = intent_match.sum(dim=1).float()  # [N,E]
                active_counts = enemy_active.sum(dim=1).clamp_min(1).float()

                visible_enemy = (vis_fe.any(dim=1)) & enemy_active
                covered_counts = visible_enemy.float().sum(dim=1)
                CoverageRate = covered_counts / active_counts

                intended_enemy = (per_enemy_counts >= 1.0) & enemy_active
                conflict_enemy = (per_enemy_counts >= 2.0) & enemy_active
                intended_counts = intended_enemy.float().sum(dim=1).clamp_min(1.0)
                conflict_counts = conflict_enemy.float().sum(dim=1)
                conflict_rate = conflict_counts / intended_counts # 在所有被关注到/被分配到的目标里，有多少比例是多人重复分配的

                uncovered_enemy = ((per_enemy_counts < 0.5) & enemy_active).float().sum(dim=1)  # [N]
                uncovered_rate = uncovered_enemy / active_counts                                # [N]

                self._metric_assign_coverage_sum += CoverageRate
                self._metric_conflict_sum += conflict_rate
                self._metric_uncovered_sum += uncovered_rate
                self._metric_steps += 1.0

        # ———————————————————— 命中奖励 ————————————————————
        per_agent_hit = self._newly_frozen_friend.float()  # [N,M]

        # ———————————————————— 全歼奖励 ————————————————————
        enemy_exists = self._enemy_exists_mask
        mission_success = ((~enemy_exists) | self.enemy_frozen).all(dim=1, keepdim=True).float()  # [N,1]

        # ———————————————————— 导引头视野内不能有友机惩罚 ————————————————————
        alive_friend_nums = friend_active.sum(dim=1).to(dtype)
        alive_friend_nums_ = (alive_friend_nums - 1.0).clamp_min(1.0).unsqueeze(1)
        pen_friend_each_cnt = vis_ff.float().sum(dim=2)
        penalty_friend_each = (pen_friend_each_cnt / alive_friend_nums_) * friend_active_f

        # ———————————————————— 敌人质心抵达目标点惩罚 ————————————————————
        cen = self._enemy_centroid
        diff_c = cen[..., :2] - self._goal_e[..., :2]
        dist2_c = diff_c.square().sum(dim=-1)
        enemy_goal_any = dist2_c < (float(self.cfg.enemy_goal_radius) ** 2)
        enemy_reach_goal_any = enemy_goal_any.float().unsqueeze(1) * friend_active_f

        # ———————————————————— overshoot惩罚（漏敌机） ————————————————————
        leak_each = torch.zeros((N, M), device=dev, dtype=dtype)
        if leak_penalty_weight != 0.0 and E > 0:
            gk_3d = self._goal_e
            axis_3d = self._axis_hat

            axis_xy = axis_3d[..., :2]
            norm_xy = torch.linalg.norm(axis_xy, dim=-1, keepdim=True).clamp_min(1e-6)
            axis_hat = torch.cat([axis_xy / norm_xy, torch.zeros_like(axis_3d[..., 2:3])], dim=-1)

            sf = ((self.fr_pos - gk_3d.unsqueeze(1)) * axis_hat.unsqueeze(1)).sum(dim=-1)
            se = ((self.enemy_pos - gk_3d.unsqueeze(1)) * axis_hat.unsqueeze(1)).sum(dim=-1)

            INF = torch.tensor(float("inf"), dtype=dtype, device=dev)
            NEG_INF2 = torch.tensor(float("-inf"), dtype=dtype, device=dev)
            sf_mask = torch.where(friend_active, sf, INF)
            se_mask = torch.where(enemy_active, se, NEG_INF2)

            friend_min = sf_mask.min(dim=1, keepdim=True).values
            leaked_enemy = enemy_active & (se_mask < (friend_min - leak_margin))
            num_leaked = leaked_enemy.float().sum(dim=1, keepdim=True)

            leak_each = num_leaked * friend_active_f

        # ———————————————————— 合成 per-agent reward ————————————————————
        r_each = centroid_weight * centroid_each
        r_each = r_each + target_guide_weight * target_guide_reward
        r_each = r_each + hit_weight * per_agent_hit
        r_each = r_each - fb_weight * penalty_friend_each
        r_each = r_each - leak_penalty_weight * leak_each
        r_each = r_each - enemy_reach_goal_weight * enemy_reach_goal_any
        r_each = r_each + mission_success * mission_success_weight
        r_each = r_each - friend_collision_penalty_weight * collision_penalty_each
        r_each = r_each + dif_reward_weight * dif_reward_each
        r_each = r_each - conflict_penalty_weight * conflict_penalty_each
        r_each = r_each + switch_bonus_weight * switch_bonus_each

        rewards = {agent: r_each[:, i] for i, agent in enumerate(self.possible_agents)}

        # --- 状态缓存/一次性标志 ---
        self.prev_dist_centroid = dist_to_centroid_now
        self._newly_frozen_enemy[:] = False
        self._newly_frozen_friend[:] = False

        # ========================== 日志项 ==========================
        reward_terms = {
            "centroid":         centroid_weight * centroid_each,
            "hit":              hit_weight * per_agent_hit,
            "gimbal_friend":    -fb_weight * penalty_friend_each,
            "overshoot":        -leak_penalty_weight * leak_each,
            "enemy_reach_goal": -enemy_reach_goal_weight * enemy_reach_goal_any,
            "all_killed":       mission_success_weight * mission_success,
            "target_guide":     target_guide_weight * target_guide_reward,
            "friend_collision": -friend_collision_penalty_weight * collision_penalty_each,
            "dif_reward":   dif_reward_weight * dif_reward_each,  # bid
            "conflict":         -conflict_penalty_weight * conflict_penalty_each,
            "switch_bonus": switch_bonus_weight * switch_bonus_each,
        }

        r_total = sum(reward_terms.values())

        if "centroid" not in self.episode_sums:
            for k, v in reward_terms.items():
                if k == "all_killed":
                    continue
                self.episode_sums[k] = torch.zeros_like(r_total) if v.ndim < r_total.ndim else torch.zeros_like(v)
            self.episode_sums["all_killed_count"] = torch.zeros(N, device=dev, dtype=torch.long)

        for k, v in reward_terms.items():
            if k == "all_killed":
                continue
            if v.shape != self.episode_sums[k].shape:
                v = v.expand_as(self.episode_sums[k])
            self.episode_sums[k] += v

        all_killed_happened = mission_success.squeeze(-1) > 0
        self.episode_sums["all_killed_count"] += all_killed_happened.long()

        return rewards

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        self._sync_friend_state_from_sim()
        N         = self.num_envs
        M         = self.M
        device    = self.device
        r2_goal = float(self.cfg.enemy_goal_radius) ** 2
        xy_max2 = float(self.cfg.enemy_cluster_ring_radius + 50.0) ** 2
        # ---------- 基本终止判据（逐env） ----------
        enemy_exists = self._enemy_exists_mask                                    # [N,E]
        success_all_enemies = ((~enemy_exists) | self.enemy_frozen).all(dim=1)   # [N]
        if success_all_enemies.any():
            print("all enemies destroied!!!!!!")

        # ---------------- 新增：姿态角过大 / 炸鸡 判据（env 级） ----------------
        # 读真实仿真姿态四元数与位置
        fr_quat = torch.stack([self.robots[ag].data.root_link_quat_w for ag in self.possible_agents], dim=1)  # [N,M,4]
        fr_pos  = self.fr_pos  # 已 sync，等价于 stack(root_pos_w) 的缓存版 [N,M,3]

        # 只对“活跃友机”判定（冻结的不管它姿态）
        friend_active = ~self.friend_frozen  # [N,M]

        # 1) 姿态过大（roll/pitch 很大也会表现为 tilt 很大）
        tilt_limit_deg = float(getattr(self.cfg, "friend_max_tilt_deg", 80.0))
        tilt_deg = self._tilt_deg_between_body_z_and_world_z(fr_quat)  # [N,M]
        attitude_bad_any = ((tilt_deg > tilt_limit_deg) & friend_active).any(dim=1)  # [N]

        # 2) 炸鸡/高度越界（用相对 env origin 的高度更稳）
        z_rel = fr_pos[:, :, 2] - self.terrain.env_origins[:, 2].unsqueeze(1)  # [N,M]
        z_min = float(getattr(self.cfg, "friend_z_min", 0.2))

        # 上限：别再用 z_enemy_max + 6 这种“锁死高度”的写法了，给足 margin
        z_abs_max = float(getattr(self.cfg, "friend_z_abs_max", 200.0))
        z_margin_above_enemy = float(getattr(self.cfg, "friend_z_margin_above_enemy", 60.0))
        z_enemy_max, _ = self.enemy_pos[:, :, 2].max(dim=1)                     # [N]
        z_enemy_max_rel = z_enemy_max - self.terrain.env_origins[:, 2]          # [N]
        z_max_rel = torch.minimum(
            z_enemy_max_rel + z_margin_above_enemy,
            torch.full_like(z_enemy_max_rel, z_abs_max, dtype=z_enemy_max_rel.dtype, device=device),
        ).unsqueeze(1)  # [N,1]

        crash_z_any = (((z_rel < z_min) | (z_rel > z_max_rel)) & friend_active).any(dim=1)  # [N]
        # ---------------------------------------------------------------------

        origin_xy = self.terrain.env_origins[:, :2].unsqueeze(1)
        dxy = self.fr_pos[..., :2] - origin_xy
        out_xy_any = (dxy.square().sum(dim=-1) > xy_max2).any(dim=1)              # [N] XY 越界。dxy.square()是逐元素平方，dx^2,dy^2，然后sum(dim=-1)是把最后一个维度加起来，得到dx^2+dy^2，然后和xy_max2比大小

        nan_inf_any = ~torch.isfinite(self.fr_pos).all(dim=(1, 2))                # [N] NaN/Inf

        # 敌人抵达目标点
        enemy_alive_any = (self._enemy_exists_mask & (~self.enemy_frozen)).any(dim=1)  # [N]
        cen = self._enemy_centroid
        diff_c = cen[..., :2] - self._goal_e[..., :2]
        dist2_c = diff_c.square().sum(dim=-1)
        enemy_goal_any = enemy_alive_any & (dist2_c < r2_goal)

        if enemy_goal_any.any():
            print("enemy_reach_goal!!!!!!")

        # 友机距离过近终止条件
        friend_collision_reset_threshold = float(getattr(self.cfg, "friend_collision_reset_threshold", 0.1))  # 默认0.5米
        friend_too_close_any = torch.zeros(N, dtype=torch.bool, device=device)  # [N]
        if M > 1:
            # 计算友机间最小距离
            p_i = self.fr_pos.unsqueeze(2)  # [N,M,1,3]
            p_j = self.fr_pos.unsqueeze(1)  # [N,1,M,3]
            dist_ff = torch.linalg.norm(p_i - p_j, dim=-1)  # [N,M,M]
            eye = torch.eye(M, device=device, dtype=torch.bool).unsqueeze(0)  # [1,M,M]
            # 排除自身，只考虑活跃友机
            friend_active = (~self.friend_frozen)  # [N,M]
            fa_i = friend_active.unsqueeze(2)
            fa_j = friend_active.unsqueeze(1)
            valid_dist_mask = fa_i & fa_j & (~eye)  # [N,M,M]
            # 将无效距离设为无穷大
            INF = torch.tensor(float('inf'), device=device, dtype=dist_ff.dtype)
            valid_dist = torch.where(valid_dist_mask, dist_ff, INF)
            # 找到每对友机间的最小距离
            min_dist_per_env = valid_dist.min(dim=-1).values.min(dim=-1).values  # [N]
            friend_too_close_any = min_dist_per_env < friend_collision_reset_threshold
            if friend_too_close_any.any():
                print("friend_too_close!!!!!!")

        overshoot_any  = torch.zeros(N, dtype=torch.bool, device=device)  # [N]
        alive_mask = ~(success_all_enemies | crash_z_any | out_xy_any | nan_inf_any | enemy_goal_any)  # [N]
        idx = alive_mask.nonzero(as_tuple=False).squeeze(-1)
        if alive_mask.any():
            tol = float(getattr(self.cfg, "overshoot_tol", 1.0))
            idx = alive_mask.nonzero(as_tuple=False).squeeze(-1)          # [n]
            friend_active = (~self.friend_frozen[idx])                    # [n,M]
            enemy_exists  = self._enemy_exists_mask[idx]                  # [n,E]
            enemy_active  = enemy_exists & (~self.enemy_frozen[idx])      # [n,E]
            # enemy_active  = (~self.enemy_frozen[idx])                     # [n,E]
            have_both = friend_active.any(dim=1) & enemy_active.any(dim=1)
            if have_both.any():
                k_idx = have_both.nonzero(as_tuple=False).squeeze(-1)     # [k]
                gk_3d    = self._goal_e[idx][k_idx]                       # [k,3]
                axis_3d  = self._axis_hat[idx][k_idx]                     # [k,3]

                axis_xy  = axis_3d[..., :2]                               # [k,2]
                norm_xy  = torch.linalg.norm(axis_xy, dim=-1, keepdim=True).clamp_min(1e-6)
                axis_hat = torch.cat([axis_xy / norm_xy, torch.zeros_like(axis_3d[..., 2:3])], dim=-1)        # [k,3]

                sf = ((self.fr_pos[idx][k_idx]    - gk_3d.unsqueeze(1)) * axis_hat.unsqueeze(1)).sum(dim=-1)  # [k,M] 友机在目标轴上的投影
                se = ((self.enemy_pos[idx][k_idx] - gk_3d.unsqueeze(1)) * axis_hat.unsqueeze(1)).sum(dim=-1)  # [k,E]

                INF     = torch.tensor(float("inf"),  dtype=sf.dtype, device=sf.device)
                NEG_INF = torch.tensor(float("-inf"), dtype=sf.dtype, device=sf.device)
                sf_masked_for_min = torch.where(friend_active[k_idx], sf, INF)
                se_masked_for_max = torch.where(enemy_active[k_idx],  se, NEG_INF)

                friend_min = sf_masked_for_min.min(dim=1).values          # [k]
                enemy_max  = se_masked_for_max.max(dim=1).values          # [k]
                separated  = friend_min >= (enemy_max + tol)
                overshoot_any[idx[k_idx]] = separated

        died     = crash_z_any | out_xy_any | nan_inf_any | success_all_enemies | enemy_goal_any | overshoot_any | friend_too_close_any | attitude_bad_any  # [N]
        time_out = self.episode_length_buf >= self.max_episode_length - 1                                       # [N]

        dones  = {agent: died     for agent in self.possible_agents}
        truncs = {agent: time_out for agent in self.possible_agents}

        # ---------- 终止原因统计（仅统计“本步结束”的 env；按优先级做互斥分类） ----------
        ended = died | time_out                             # 本步确实结束的 env
        if ended.any():
            remaining = ended.clone()

            # 先把“纯超时”分出来（非 died 且 time_out）
            timeout_mask = remaining & (~died) & time_out
            cnt_timeout = int(timeout_mask.sum().item())
            remaining = remaining & (~timeout_mask)

            # 再对 died 的 env 做互斥分类（优先级避免重复计数）
            def take(mask: torch.Tensor) -> int:
                nonlocal remaining
                m = (remaining & died & mask)
                c = int(m.sum().item())
                remaining = remaining & (~m)
                return c

            cnt_nan_inf        = take(nan_inf_any)
            cnt_oob_xy         = take(out_xy_any)
            cnt_oob_z          = take(crash_z_any)
            cnt_attitude_bad   = take(attitude_bad_any)
            cnt_overshoot      = take(overshoot_any)
            cnt_friend_close   = take(friend_too_close_any)
            cnt_enemygoal      = take(enemy_goal_any)
            cnt_success        = take(success_all_enemies)

            # 剩余兜底（理论应为 0）
            cnt_other = int(remaining.sum().item())

            # 写入 extras，供 reset() 打印
            if not hasattr(self, "extras") or self.extras is None:
                self.extras = {}
            self.extras["termination"] = {
                "done_total"         : int(ended.sum().item()),
                "timeout"            : cnt_timeout,
                "nan_or_inf"         : cnt_nan_inf,
                "out_of_bounds_xy"   : cnt_oob_xy,
                "crash"              : cnt_oob_z,
                "attitude_bad"       : cnt_attitude_bad,
                "overshoot"          : cnt_overshoot,
                "friend_too_close"   : cnt_friend_close,
                "enemy_goal"         : cnt_enemygoal,
                "success_all_enemies": cnt_success,
                "other"              : cnt_other
            }

        return dones, truncs

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if not hasattr(self, "terrain"):
            self._setup_scene()
        if self._goal_e is None:
            self._rebuild_goal_e()
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)

        # ========================== 打印各种统计信息 ==========================
        if getattr(self.cfg, "per_train_data_print", False):
            # === 打印上一次 episode 的终止原因 ===
            if hasattr(self, "extras") and isinstance(self.extras, dict) and "termination" in self.extras:
                term = self.extras["termination"]
                print("\n--- Episode Termination Summary ---")
                for k, v in term.items():
                    print(f"{k:<20}: {v}")
                print("-----------------------------------")
            # === 打印本次 reset 的 env 的 reward 各分量 episode 累积和 ===
            # 注意：此时 episode_sums 里存的是"上一段 episode"的累计值
            if len(self.episode_sums) > 0 and env_ids is not None and len(env_ids) > 0:
                print("Reward components (sum over episode, per env; sum over agents):")
                for name, buf in self.episode_sums.items():
                    if name == "all_killed_count":
                        # all_killed_count 是 [N] 形状，不需要对 agent 维求和
                        vals = buf[env_ids].float()  # [len(env_ids)]，转换为浮点数
                    else:
                        # buf: [num_envs, M]，先对 agent 维求和 → [num_envs]
                        vals = buf[env_ids].sum(dim=1)  # 每个 env 的总和
                    mean = vals.mean().item()
                    vmin = vals.min().item()
                    vmax = vals.max().item()
                    print(f"  {name:<16}: mean={mean:10.3f}  min={vmin:10.3f}  max={vmax:10.3f}")
                print("---------------------------------------------------------")
            if len(env_ids) > 0 and len(self.episode_sums) > 0:
                env0 = env_ids[0].item()
                M = self.M

                print(f"Reward components per agent for env {env0} (this episode):")
                for name, buf in self.episode_sums.items():
                    if name == "all_killed_count":
                        # all_killed_count 是 [N] 形状，是标量值
                        val = buf[env0].item()
                        print(f"  {name:<16}: {val}")
                    else:
                        # buf: [N, M]
                        row = buf[env0]  # [M]，这一 env 下每个 agent 的累计奖励
                        # 打印成列表好看一点
                        vals = row.detach().cpu().tolist()
                        # 如果 agent 太多，可以只打印前几个
                        # vals = vals[:10]
                        print(f"  {name:<16}: {vals}")
                print("---------------------------------------------------------")

            # === 打印拦截率（冻结敌机数 / 总敌机数） ===
            if self.E > 0 and env_ids is not None and len(env_ids) > 0:
                exists     = self._enemy_exists_mask[env_ids]          # [N_reset,E]
                frozen     = self.enemy_frozen[env_ids] & exists       # 只统计真实存在的敌机
                frozen_cnt = frozen.sum(dim=1)                         # [N_reset]
                total_per_env = exists.sum(dim=1).clamp_min(1)         # [N_reset]
                rate = frozen_cnt.float() / total_per_env.float()      # [N_reset]

                print("Interception rate per env (frozen existing enemies / existing enemies):")
                for i_local, env_id in enumerate(env_ids.tolist()):
                    c   = int(frozen_cnt[i_local].item())
                    tot = int(total_per_env[i_local].item())
                    r   = rate[i_local].item()
                    print(f"  Env {env_id}: {c} / {tot} = {r:.3f}")
                print(
                    f"  Summary: mean={rate.mean().item():.3f}  "
                    f"min={rate.min().item():.3f}  max={rate.max().item():.3f}"
                )

        # ========================== LOGGING TO TENSORBOARD ==========================
        if not hasattr(self, "extras"):
            self.extras = {}
        if "log" not in self.extras:
            self.extras["log"] = {}

        # 遍历所有累积的奖励分项
        if len(self.episode_sums) > 0:
            for k, v in self.episode_sums.items():
                if k == "all_killed_count":
                    # 单独处理 all_killed_count：显示为计数指标而非奖励值
                    metric_val = v[env_ids].float().mean()
                    self.extras["log"]["Episode_Metric/All_Killed_Count"] = metric_val
                else:
                    # 方式 A：平均每个智能体的平均奖励 (Average Reward per Agent)
                    # metric_val = v[env_ids].mean()

                    # 方式 B：整个集群的总奖励 (Total Swarm Reward)，所有重置环境中的所有友机各奖励分项的总和的平均，比如是所有agent的靠近质心奖励总和然后再除以重置的环境数求的平均
                    metric_val = v[env_ids].sum(dim=1).mean()

                    self.extras["log"][f"Episode_Reward/{k}"] = metric_val

                # 清零该环境的累积器
                self.episode_sums[k][env_ids] = 0.0

            # 拦截率统计 (Interception Rate)
            if self.E > 0:
                exists     = self._enemy_exists_mask[env_ids]          # [N_reset,E]
                frozen     = self.enemy_frozen[env_ids] & exists       # 只统计真实存在的敌机
                frozen_cnt = frozen.sum(dim=1)                         # [N_reset]
                total_per_env = exists.sum(dim=1).clamp_min(1)         # [N_reset]
                rate = frozen_cnt.float() / total_per_env.float()      # [N_reset]
                self.extras["log"]["Episode_Metric/Interception_Rate"] = rate.mean()

        # ========================== 隐式目标分配质量指标 ==========================
        # 这些指标完全基于环境内部统计，仅用于 TensorBoard 观测，不影响策略与梯度。
        if hasattr(self, "_metric_steps") and len(env_ids) > 0:
            steps = self._metric_steps[env_ids].clamp_min(1.0)  # [N_reset]

            # 1) 可见性覆盖率：活跃的敌机中至少被一个友机看到的比例的时间平均
            cov_env = self._metric_assign_coverage_sum[env_ids] / steps  # [N_reset]
            self.extras["log"]["Episode_Metric/Assign_CoverageRate"] = cov_env.mean()

            # 2) 冲突率：每步“被>=2个友机同时分配的存活敌机占比”的时间平均
            conf_env = self._metric_conflict_sum[env_ids] / steps        # [N_reset]
            self.extras["log"]["Episode_Metric/Assign_ConflictRate"] = conf_env.mean()

            # 3) 未覆盖率：活跃敌机中没有被任何友机分配的比例的时间平均
            uncov_env = self._metric_uncovered_sum[env_ids] / steps
            self.extras["log"]["Episode_Metric/Assign_UncoveredRate"] = uncov_env.mean()

            # 清零这些 env 的统计缓存，避免污染下一段 episode
            self._metric_steps[env_ids] = 0.0
            self._metric_assign_coverage_sum[env_ids] = 0.0
            self._metric_conflict_sum[env_ids] = 0.0
            self._metric_uncovered_sum[env_ids] = 0.0

        N = len(env_ids)
        dev, dtype = self.device, self.fr_pos.dtype
        origins = self.terrain.env_origins[env_ids]

        # 清零 episode 统计
        for k in list(self.episode_sums.keys()):
            self.episode_sums[k][env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0

        # 清空冻结状态与捕获点
        self.friend_frozen[env_ids] = False
        self.enemy_frozen[env_ids]  = False
        self._newly_frozen_friend[env_ids] = False
        self._newly_frozen_enemy[env_ids]  = False
        self.friend_capture_pos[env_ids] = 0.0
        self.enemy_capture_pos[env_ids]  = 0.0

        # 1.13
        # ---------- reset debug visualization buffers (avoid stale rays after reset) ----------
        if hasattr(self, "_dbg_intent_dir"):
            self._dbg_intent_dir[env_ids] = 0.0
        if hasattr(self, "_dbg_intent_valid"):
            self._dbg_intent_valid[env_ids] = False
        if hasattr(self, "_dbg_intent_slot"):
            self._dbg_intent_slot[env_ids] = -1
        if hasattr(self, "_dbg_winner_intent_dir"):
            self._dbg_winner_intent_dir[env_ids] = 0.0
        if hasattr(self, "_dbg_winner_intent_valid"):
            self._dbg_winner_intent_valid[env_ids] = False
        if hasattr(self, "_prev_conflict_loser") and (self._prev_conflict_loser is not None):
            self._prev_conflict_loser[env_ids] = False
        if hasattr(self, "_prev_bid") and (self._prev_bid is not None):
            self._prev_bid[env_ids] = 0.0
        if hasattr(self, "_prev_G_before"):
            self._prev_G_before[env_ids] = 0
        if hasattr(self, "_prev_G_after"):
            self._prev_G_after[env_ids] = 0
        if hasattr(self, "_prev_intent_idx"):
            self._prev_intent_idx[env_ids] = 0  # long
        if hasattr(self, "_prev_intent_valid"):
            self._prev_intent_valid[env_ids] = False

        # 轨迹缓存重置
        self._traj_len[env_ids] = 0
        self._traj_buf[env_ids] = 0.0

        # --------------- 敌机出生 ---------------
        self._spawn_enemy(env_ids)

        # === 刷新敌团缓存（保证 _axis_hat / _enemy_centroid 与本轮出生一致）===
        self._refresh_enemy_cache()

        # 重置敌机初速度
        axis_hat = self._axis_hat[env_ids]                      # [N_reset, 3]
        axis_xy = axis_hat[..., :2]                             # [N_reset, 2]
        norm_xy = torch.linalg.norm(axis_xy, dim=-1, keepdim=True).clamp_min(1e-6)
        axis_xy_unit = axis_xy / norm_xy                        # [N_reset, 2]
        axis_level = torch.cat([axis_xy_unit, torch.zeros_like(axis_hat[..., 2:3])], dim=-1)         # [N_reset, 3]
        v_dir0 = (-axis_level).unsqueeze(1).expand(-1, self.E, -1)  # [N_reset, E, 3]
        enemy_vel0 = v_dir0 * float(self.cfg.enemy_speed)           # [N_reset, E, 3]
        self.enemy_vel[env_ids] = enemy_vel0

        # --------------- 友方出生(交错立体队形版) ---------------
        # NOTE: 这里改为“真实 PhysX 无人机（Articulation）出生 + 控制器 buffer 重置”，
        #       不再直接写 self.fr_pos/self.fr_vel_w 来驱动动力学。

        # 0) 先 reset 这些 env 的机器人内部缓存（很关键，避免上一回合残留）
        for ag in self.possible_agents:
            self.robots[ag].reset(env_ids)

        # 1) 计算朝向：axis_hat 指向“原点->质心”，所以面向质心用 axis_hat
        axis_hat_xy = self._axis_hat[env_ids, :2]                     # [N,2]
        face_xy     = axis_hat_xy
        face_norm   = torch.linalg.norm(face_xy, dim=-1, keepdim=True).clamp_min(1e-6)
        f_hat       = face_xy / face_norm                             # [N,2] 前向(指向敌团)
        r_hat       = torch.stack([-f_hat[..., 1], f_hat[..., 0]], dim=-1)  # [N,2]

        # 2) 队形参数配置
        agents_per_row = int(self.cfg.agents_per_row)
        lat_spacing    = float(self.cfg.lat_spacing)
        row_spacing    = float(self.cfg.row_spacing)
        row_height_diff= float(self.cfg.row_height_diff)
        base_altitude  = float(self.cfg.flight_altitude)

        # 3) 计算每个 Agent 的局部坐标 (M个)
        agent_idxs = torch.arange(self.M, device=dev, dtype=dtype)          # [M]
        row_idxs   = (agent_idxs // agents_per_row)                         # [M]

        # --- 纵向(X_local):沿f_hat反方向延伸(0, -5, -10...)
        x_local = - row_idxs * row_spacing

        # --- 横向 (Y_local): 从中间开始左右交替排列，保持对称性
        row_start = row_idxs * agents_per_row
        local_idx_in_row = agent_idxs - row_start

        is_even = (local_idx_in_row % 2 == 0)
        pos_indices = torch.where(
            is_even,
            local_idx_in_row // 2,             # 偶数：0, 1, 2, ...
            -(local_idx_in_row + 1) // 2       # 奇数：-1, -2, -3, ...
        ).to(dtype)

        y_local = pos_indices * lat_spacing

        # --- 高度 (Z_local): 阶梯状上升
        z_local = base_altitude + row_idxs * row_height_diff

        # 4) 转换到世界坐标系 [N, M, 3]
        x_expand = x_local.view(1, self.M, 1)    # [1, M, 1]
        y_expand = y_local.view(1, self.M, 1)    # [1, M, 1]
        f_expand = f_hat.unsqueeze(1)            # [N, 1, 2]
        r_expand = r_hat.unsqueeze(1)            # [N, 1, 2]

        offsets_xy = x_expand * f_expand + y_expand * r_expand  # [N, M, 2]

        fr0 = torch.empty(N, self.M, 3, device=dev, dtype=self.fr_pos.dtype)
        fr0[..., :2] = origins[:, :2].unsqueeze(1) + offsets_xy
        fr0[..., 2]  = origins[:, 2].unsqueeze(1) + z_local.view(1, self.M)

        # 5) 初始化“面向敌团质心”的 yaw/pitch（沿用你原来的逻辑，用于 psi_v/theta 与初始四元数）
        centroid = self._enemy_centroid[env_ids]                 # [N,3]
        d = centroid.unsqueeze(1) - fr0                          # [N,M,3]

        self.prev_dist_centroid[env_ids] = torch.linalg.norm(d, dim=-1)

        psi0 = torch.atan2(d[..., 1], d[..., 0])
        psi0 = ((psi0 + math.pi) % (2.0 * math.pi)) - math.pi
        self.psi_v[env_ids] = psi0

        d_norm = d.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        sin_th = (d[..., 2] / d_norm.squeeze(-1)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta0 = torch.asin(sin_th)
        self.theta[env_ids] = theta0

        # 云台重置（你这里是 strapdown：直接等于 psi_v / theta）
        self._gimbal_yaw[env_ids]   = psi0
        self._gimbal_pitch[env_ids] = theta0

        # 6) 写入 PhysX：对每个 agent 的 Articulation 写 root pose/vel + joint
        #    同时重置控制器相关 buffer（p_desired/v_desired/prev_a.../delay队列等）
        for i, ag in enumerate(self.possible_agents):
            init_state = self.robots[ag].data.default_root_state.clone()

            # 位置：fr0 已经是世界坐标（含 env origin）
            init_state[env_ids, :3] = fr0[:, i, :]

            # 速度清零（lin+ang）
            init_state[env_ids, 7:] = 0.0

            # yaw/pitch -> quaternion (Z-Y-X: yaw->pitch->roll=0)，与 swarm_interception 一致
            yaw   = psi0[:, i]
            pitch = theta0[:, i]
            cy = torch.cos(yaw * 0.5)
            sy = torch.sin(yaw * 0.5)
            cp = torch.cos(pitch * 0.5)
            sp = torch.sin(pitch * 0.5)
            cr = torch.cos(torch.zeros_like(yaw) * 0.5)  # roll=0
            sr = torch.sin(torch.zeros_like(yaw) * 0.5)

            qw = cr * cp * cy + sr * sp * sy
            qx = sr * cp * cy - cr * sp * sy
            qy = cr * sp * cy + sr * cp * sy
            qz = cr * cp * sy - sr * sp * cy

            init_state[env_ids, 3] = qw
            init_state[env_ids, 4] = qx
            init_state[env_ids, 5] = qy
            init_state[env_ids, 6] = qz

            # 写入仿真
            self.robots[ag].write_root_pose_to_sim(init_state[env_ids, :7], env_ids)
            self.robots[ag].write_root_velocity_to_sim(init_state[env_ids, 7:], env_ids)
            self.robots[ag].write_joint_state_to_sim(
                self.robots[ag].data.default_joint_pos[env_ids],
                self.robots[ag].data.default_joint_vel[env_ids],
                None,
                env_ids,
            )

            # 控制器高层期望状态重置：从当前位置开始
            self.p_desired[ag][env_ids] = init_state[env_ids, :3].clone()
            self.v_desired[ag][env_ids] = 0.0
            self.a_desired[ag][env_ids] = 0.0
            self.j_desired[ag][env_ids] = 0.0

            self.prev_a_desired[ag][env_ids] = 0.0
            self.a_desired_smoothed[ag][env_ids] = 0.0

            # yaw 期望：对齐初始朝向（否则 controller 可能把 yaw 拉回 0）
            self.yaw_desired[ag][env_ids] = yaw.unsqueeze(-1)
            self.yaw_dot_desired[ag][env_ids] = 0.0

            # 控制器输出缓存清零
            self.a_desired_total[ag][env_ids] = 0.0
            self.thrust_desired[ag][env_ids]  = 0.0
            self.q_desired[ag][env_ids]       = 0.0
            self.w_desired[ag][env_ids]       = 0.0
            self.m_desired[ag][env_ids]       = 0.0

            # delay buffer 清零（只清 env_ids 对应行，别全清）
            for t in self.thrust_buffer[ag]:
                t[env_ids] = 0.0
            for m in self.m_buffer[ag]:
                m[env_ids] = 0.0

            # action buffer 清零
            self.a_xy_desired_normalized[ag][env_ids] = 0.0
            self.prev_a_xy_desired_normalized[ag][env_ids] = 0.0

        # 7) 同步你原有的“缓存张量”（给 obs/reward 立即用；后面你也会每步从 sim 同步）
        self.fr_pos[env_ids]   = fr0
        self.fr_vel_w[env_ids] = 0.0

        # 冻结时的“定身点”先设置为出生点（后面如果某些友机被禁用/冻结，会用到）
        self.friend_capture_pos[env_ids] = fr0

        # 8) 重置低级控制器内部状态 + 计数器
        self.controller.reset(self.env_ids_to_ctrl_ids(env_ids))
        self.control_counter[env_ids] = 0
        # --------------- 友方出生 结束 ---------------

        # 友机数一对一匹配到敌机数（便捷开关）
        if getattr(self.cfg, "friend_follow_enemy_num", False):
            # 当前这些 env 的敌机数：shape [len(env_ids)]
            enemy_cnt = self._enemy_count[env_ids]               # long

            # 每个环境启用的友机数 = min(敌机数, 最大友机数)
            active_friend = torch.clamp(enemy_cnt, max=self.M)   # [len(env_ids)]

            # 构造 [len(env_ids), M] 的 index -> mask
            idx_f = torch.arange(self.M, device=self.device).unsqueeze(0)  # [1, M]
            active_mask = idx_f < active_friend.unsqueeze(1)               # [len(env_ids), M]

            # 启用的为 False（不冻结），多余的设为 True（冻结）
            self.friend_frozen[env_ids] = ~active_mask

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self._sync_friend_state_from_sim()
        N, M, E = self.num_envs, self.M, self.E
        dev, dtype = self.device, self.fr_pos.dtype
        eps = 1e-9
        friend_alive = (~self.friend_frozen)  # [N,M]

        K_target  = self.cfg.obs_k_target
        K_friends = self.cfg.obs_k_friends
        # ====================== 1. 友机相对观测 (Top-K) ======================
        # 输出维度：K_friends * 3 位置 + K_friends * 3 速度
        top_k_friend_idx = None
        if M > 1:
            pos_i = self.fr_pos.unsqueeze(2)   # [N,M,1,3]
            pos_j = self.fr_pos.unsqueeze(1)   # [N,1,M,3]
            dist_ij_raw = torch.linalg.norm(pos_j - pos_i, dim=-1)  # [N,M,M]

            large = torch.full_like(dist_ij_raw, 1e6)
            eye = torch.eye(M, device=dev, dtype=torch.bool).unsqueeze(0)
            both_alive = friend_alive.unsqueeze(1) & friend_alive.unsqueeze(2)
            valid_pair = (~eye) & both_alive
            dist_ij = torch.where(valid_pair, dist_ij_raw, large)

            sorted_idx_all = dist_ij.argsort(dim=-1)

            valid_k_fr = min(M - 1, K_friends)
            top_k_friend_idx = sorted_idx_all[..., :valid_k_fr]  # [N, M, valid_k_fr]

            sel_valid = torch.gather(valid_pair, 2, top_k_friend_idx)          # [N,M,valid_k_fr] bool
            sel_valid_f = sel_valid.unsqueeze(-1).to(dtype)                    # [N,M,valid_k_fr,1]

            gather_idx3 = top_k_friend_idx.unsqueeze(-1).expand(-1, -1, -1, 3)

            closest_pos = torch.gather(self.fr_pos.unsqueeze(1).expand(N, M, M, 3), 2, gather_idx3)
            closest_vel = torch.gather(self.fr_vel_w.unsqueeze(1).expand(N, M, M, 3), 2, gather_idx3)

            rel_pos = (closest_pos - self.fr_pos.unsqueeze(2)) * sel_valid_f
            rel_vel = (closest_vel - self.fr_vel_w.unsqueeze(2)) * sel_valid_f

            out_pos = torch.zeros(N, M, K_friends, 3, device=dev, dtype=dtype)
            out_vel = torch.zeros(N, M, K_friends, 3, device=dev, dtype=dtype)
            if valid_k_fr > 0:
                out_pos[:, :, :valid_k_fr, :] = rel_pos
                out_vel[:, :, :valid_k_fr, :] = rel_vel

            topk_pos_flat = out_pos.reshape(N, M, -1)
            topk_vel_flat = out_vel.reshape(N, M, -1)
        else:
            valid_k_fr = 0
            topk_pos_flat = torch.zeros(N, M, K_friends * 3, device=dev, dtype=dtype)
            topk_vel_flat = torch.zeros(N, M, K_friends * 3, device=dev, dtype=dtype)

        # ====================== 2. 敌机观测 (Top-K) ======================
        # 每个友机在自己视野内，把敌机按与云台光轴夹角从小到大排序，取前 K 个；对每个槽位输出 [LOS方向(3), 是否有效(1)]
        # 输出维度：K_target * 4
        target_obs_container = torch.zeros(N, M, K_target, 4, device=dev, dtype=dtype)
        out_intent = torch.zeros(N, M, K_friends, 4, device=dev, dtype=dtype)
        if E > 0:
            vis_fe = self._gimbal_enemy_visible_mask()  # [N, M, E]
            rel_all  = self.enemy_pos.unsqueeze(1) - self.fr_pos.unsqueeze(2)
            dist_all = torch.linalg.norm(rel_all, dim=-1, keepdim=True).clamp_min(eps)
            dir_all  = rel_all / dist_all  # world LOS

            cam_dir = self._dir_from_yaw_pitch(self._gimbal_yaw, self._gimbal_pitch).unsqueeze(2)
            cos_ang = (cam_dir * dir_all).sum(dim=-1).clamp(-1.0+1e-6, 1.0-1e-6)
            angle   = torch.acos(cos_ang)

            large_angle = 100.0
            angle_masked = torch.where(vis_fe, angle, torch.full_like(angle, large_angle))
            sorted_enemy_idx = angle_masked.argsort(dim=-1, descending=False)

            valid_k_en = min(E, K_target)
            top_k_enemy_idx = sorted_enemy_idx[..., :valid_k_en]

            gather_idx3 = top_k_enemy_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
            best_vecs   = torch.gather(dir_all, 2, gather_idx3)
            best_angles = torch.gather(angle_masked, 2, top_k_enemy_idx)
            is_locked   = (best_angles < large_angle)

            # ====================== bearing noise (per-step, 2~3 deg) ======================
            noise_enable  = bool(getattr(self.cfg, "obs_bearing_noise_enable", False))
            noise_min_deg = float(getattr(self.cfg, "obs_bearing_noise_deg_min", 2.0))
            noise_max_deg = float(getattr(self.cfg, "obs_bearing_noise_deg_max", 3.0))
            if noise_enable and (noise_max_deg > 0.0) and (noise_max_deg >= noise_min_deg):
                # best_vecs: [N, M, valid_k_en, 3]  unit vectors
                # is_locked: [N, M, valid_k_en]     bool

                v = best_vecs
                lock_mask = is_locked.unsqueeze(-1).to(dtype)  # [N,M,K,1]

                # sample signed angle in radians: magnitude ~ U[min,max], random sign
                u = torch.rand(v.shape[:-1], device=dev, dtype=dtype)  # [N,M,K]
                ang_deg = noise_min_deg + (noise_max_deg - noise_min_deg) * u
                sign = torch.where(torch.rand_like(ang_deg) < 0.5,
                                torch.tensor(-1.0, device=dev, dtype=dtype),
                                torch.tensor( 1.0, device=dev, dtype=dtype))
                deg2rad = torch.tensor(torch.pi / 180.0, device=dev, dtype=dtype)
                ang = ang_deg * sign * deg2rad  # [N,M,K]

                # build a random axis perpendicular to v
                r = torch.randn_like(v)  # [N,M,K,3]
                proj = (r * v).sum(dim=-1, keepdim=True)       # [N,M,K,1]
                k = r - proj * v                                # remove parallel component
                k_norm = torch.linalg.norm(k, dim=-1, keepdim=True).clamp_min(1e-6)

                # fallback axis if k is near-zero (rare when r ~ parallel to v)
                ex = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=dtype).view(1, 1, 1, 3) # x axis' base vector
                ey = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=dtype).view(1, 1, 1, 3)
                use_ex = (v[..., 0:1].abs() < 0.9)  # [N,M,K,1] 检查 v 是否接近 x 轴方向
                base = torch.where(use_ex, ex, ey)  # [N,M,K,3]
                k_fb = torch.cross(v, base, dim=-1)
                k_fb = k_fb / torch.linalg.norm(k_fb, dim=-1, keepdim=True).clamp_min(1e-6)

                bad = (k_norm < 1e-5).to(dtype)  # [N,M,K,1]
                k_unit = k / k_norm
                k = (1.0 - bad) * k_unit + bad * k_fb  # unit rotation axis

                # Rodrigues' rotation formula
                ang_c = torch.cos(ang).unsqueeze(-1)  # [N,M,K,1]
                ang_s = torch.sin(ang).unsqueeze(-1)  # [N,M,K,1]
                kv = torch.cross(k, v, dim=-1)
                kk = (k * v).sum(dim=-1, keepdim=True)

                v_rot = v * ang_c + kv * ang_s + k * kk * (1.0 - ang_c) # 得到把 v 绕 k 旋转 ang 后的新方向
                v_rot = v_rot / torch.linalg.norm(v_rot, dim=-1, keepdim=True).clamp_min(1e-6)

                # apply only on locked slots
                best_vecs = lock_mask * v_rot + (1.0 - lock_mask) * best_vecs
            # ====================== bearing noise end ======================

            final_vecs  = best_vecs * is_locked.unsqueeze(-1).float()
            final_locks = is_locked.unsqueeze(-1).float()

            valid_part = torch.cat([final_vecs, final_locks], dim=-1)
            target_obs_container[:, :, :valid_k_en, :] = valid_part
            target_feat_flat = target_obs_container.reshape(N, M, -1)

            # ====================== 2.5 计算并“广播”队友 intent（Top-K friends） ======================
            # # 自己的 intent：slot0（光轴最近）世界系方向 + lock
            # self_intent_dir   = target_obs_container[:, :, 0, :3]          # [N,M,3]
            # self_intent_valid = target_obs_container[:, :, 0, 3:4]         # [N,M,1] float(0/1)
            # self_intent_valid = self_intent_valid * friend_alive.unsqueeze(-1).float()

            # # gather 邻居队友的 intent
            # if (top_k_friend_idx is not None) and (valid_k_fr > 0):
            #     g3 = top_k_friend_idx.unsqueeze(-1).expand(-1, -1, -1, 3)  # [N,M,k,3]
            #     g1 = top_k_friend_idx.unsqueeze(-1)                        # [N,M,k,1]

            #     intent_dir_all = self_intent_dir.unsqueeze(1).expand(N, M, M, 3)
            #     intent_val_all = self_intent_valid.unsqueeze(1).expand(N, M, M, 1)

            #     nb_dir = torch.gather(intent_dir_all, 2, g3)  # [N,M,k,3]
            #     nb_val = torch.gather(intent_val_all, 2, g1)  # [N,M,k,1]
                
            #     nb_mask = sel_valid.unsqueeze(-1).to(dtype)   # [N,M,k,1]
            #     nb_dir = nb_dir * nb_mask
            #     nb_val = nb_val * nb_mask

            #     out_intent[:, :, :valid_k_fr, :3] = nb_dir
            #     out_intent[:, :, :valid_k_fr, 3:] = nb_val

            # topk_intent_flat = out_intent.reshape(N, M, -1)  # [N,M,4*K_friends]

            bearing = target_obs_container[:, :, :, :3]    # [N,M,K_target,3]
            lock    = target_obs_container[:, :, :, 3:4]   # [N,M,K_target,1]
            speed = self.fr_vel_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)   # [N,M,1]
            moving = (speed.squeeze(-1) >= 0.2)                                 # [N,M] bool
            v_norm = self.fr_vel_w / speed                                      # [N,M,3]
            cam_dir = self._dir_from_yaw_pitch(self._gimbal_yaw, self._gimbal_pitch)  # [N,M,3]
            selector_dir = torch.where(moving.unsqueeze(-1), v_norm, cam_dir)         # [N,M,3]
            score = (selector_dir.unsqueeze(2) * bearing).sum(dim=-1)  # [N,M,K_target]
            NEG_BIG = torch.tensor(-1e9, device=dev, dtype=dtype)
            score_masked = torch.where(lock.squeeze(-1) > 0.5, score, NEG_BIG)  # [N,M,K_target]
            intent_slot = score_masked.argmax(dim=-1)  # [N,M]

            # --- gather self intent dir/valid ---
            g3 = intent_slot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 3)  # [N,M,1,3]
            self_intent_dir = torch.gather(bearing, 2, g3).squeeze(2)          # [N,M,3]

            g1 = intent_slot.unsqueeze(-1).unsqueeze(-1)                       # [N,M,1,1]
            self_intent_valid = torch.gather(lock, 2, g1).squeeze(2)           # [N,M,1]
            self_intent_valid = self_intent_valid * friend_alive.unsqueeze(-1).to(dtype)  # [N,M,1]

            # self_intent_dir_all: [N,1,M,3] -> expand 到 [N,M,M,3] 方便 gather
            self_intent_dir_all = self_intent_dir.unsqueeze(1).expand(N, M, M, 3)        # [N,M,M,3]
            self_intent_val_all = self_intent_valid.unsqueeze(1).expand(N, M, M, 1)      # [N,M,M,1]

            # top_k_friend_idx_ : [N,M,Kf]
            top_k_friend_idx_ = top_k_friend_idx
            while top_k_friend_idx_.dim() > 3:
                top_k_friend_idx_ = top_k_friend_idx_.squeeze(-1)
            top_k_friend_idx_ = top_k_friend_idx_.to(torch.long)

            gk3 = top_k_friend_idx_.unsqueeze(-1).expand(-1, -1, -1, 3)  # [N,M,Kf,3]
            gk1 = top_k_friend_idx_.unsqueeze(-1)                        # [N,M,Kf,1]

            nb_dir = torch.gather(self_intent_dir_all, 2, gk3)                           # [N,M,Kf,3]
            nb_val = torch.gather(self_intent_val_all, 2, gk1)                           # [N,M,Kf,1]

            # mask：只有 sel_valid 的邻居才有效
            nb_mask = sel_valid.unsqueeze(-1).to(dtype)                                  # [N,M,Kf,1]
            nb_dir = nb_dir * nb_mask
            nb_val = nb_val * nb_mask

            # 写入 out_intent（假设 out_intent: [N,M,K_friends,4]）
            out_intent[:, :, :valid_k_fr, :3] = nb_dir[:, :, :valid_k_fr, :]
            out_intent[:, :, :valid_k_fr, 3:4] = nb_val[:, :, :valid_k_fr, :]

            topk_intent_flat = out_intent.reshape(N, M, -1)  # [N,M,4*K_friends]
        else:
            target_feat_flat = torch.zeros((N, M, K_target * 4), device=dev, dtype=dtype)
            topk_intent_flat = torch.zeros((N, M, K_friends * 4), device=dev, dtype=dtype)

        # ====================== 3. 自身状态 ======================
        # 输出维度：3 位置 + 3 速度
        env_origins_expanded = self.terrain.env_origins.unsqueeze(1)  # [N, 1, 3]
        self_pos_abs = self.fr_pos - env_origins_expanded             # [N, M, 3]
        self_vel_abs = self.fr_vel_w                                  # [N, M, 3]

        self_mask = friend_alive.unsqueeze(-1).to(dtype)              # [N,M,1] float(0/1)
        self_pos_abs = self_pos_abs * self_mask
        self_vel_abs = self_vel_abs * self_mask

        # ====================== 4. 距离自己最近 Top-K_friends 队友的 Top-Y bearing ======================
        # 每个友机获得K_target的 Top-Y bearing（世界系单位方向向量）
        # 维度: [N, M, (M-1)*k_fixed*3]
        k_fixed = self.cfg.obs_k_friend_bearing
        valid_k = min(k_fixed, K_target)
        topk_bearing_flat = torch.zeros(N, M, K_friends * k_fixed * 3, device=dev, dtype=dtype)
        if (E > 0) and (M > 1) and (top_k_friend_idx is not None) and (valid_k_fr > 0) and (valid_k > 0):
            # 1) 取每个 src 友机自己的 Top-valid_k bearing，并用 lock 清零不可见目标
            bearing = target_obs_container[:, :, :valid_k, :3]   # [N, M, valid_k, 3]
            lock    = target_obs_container[:, :, :valid_k, 3:4]  # [N, M, valid_k, 1]
            bearing = bearing * lock
            bearing = bearing * friend_alive.to(dtype).unsqueeze(-1).unsqueeze(-1)  # [N,M,1,1]

            # 2) pad 到固定 Y 个: [N, M, Y, 3]
            bearing_pad = torch.zeros(N, M, k_fixed, 3, device=dev, dtype=dtype)
            bearing_pad[:, :, :valid_k, :] = bearing

            # 3) gather：对每个 observer，拿它 Top-K 最近队友的 bearing_pad
            inp = bearing_pad.unsqueeze(1).expand(N, M, M, k_fixed, 3)  # [N,M,M,Y,3]
            g = top_k_friend_idx.unsqueeze(-1).unsqueeze(-1).expand(N, M, valid_k_fr, k_fixed, 3)
            gathered = torch.gather(inp, 2, g)  # [N, M, valid_k_fr, Y, 3]
            gathered = gathered * sel_valid.to(dtype).unsqueeze(-1).unsqueeze(-1)  # [N,M,kfr,1,1]

            # 4) 写入固定 K_friends 槽位并展平
            out = torch.zeros(N, M, K_friends, k_fixed, 3, device=dev, dtype=dtype)
            out[:, :, :valid_k_fr, :, :] = gathered
            topk_bearing_flat = out.reshape(N, M, K_friends * k_fixed * 3)
            topk_bearing_flat = topk_bearing_flat * friend_alive.to(dtype).unsqueeze(-1)

        # ====================== 5. 拼接 ======================
        obs_each = torch.cat(
            [
                topk_pos_flat,        # 3*K_friends
                topk_vel_flat,        # 3*K_friends
                # topk_intent_flat,     # 4*K_friends
                self_pos_abs,         # 3
                self_vel_abs,         # 3
                target_feat_flat,     # 4*K_target
                topk_bearing_flat,    # (M-1)*5*3 - 其他友机bearing信息
            ],
            dim=-1,
        )

        return {ag: obs_each[:, i, :] for i, ag in enumerate(self.possible_agents)}

    def _get_states(self) -> torch.Tensor:
        self._sync_friend_state_from_sim()
        N, M, E = self.num_envs, self.M, self.E
        dev, dtype = self.device, self.fr_pos.dtype

        # ===== 1. 友机状态：位置、速度、姿态 =====
        env_origins_expanded = self.terrain.env_origins.unsqueeze(1)  # [N, 1, 3]
        friend_pos_local = self.fr_pos - env_origins_expanded         # [N, M, 3] - 相对位置

        # 获取友机姿态（四元数）
        friend_quats = self._friendly_world_quats_zup()  # [N, M, 4]

        # 给冻结的友机乘上冻结标志（位置、速度、姿态置为0）
        friend_frozen_mask = (~self.friend_frozen).float().unsqueeze(-1)    # [N, M, 1]
        friend_pos_masked = friend_pos_local * friend_frozen_mask           # [N, M, 3]
        friend_vel_masked = self.fr_vel_w * friend_frozen_mask              # [N, M, 3]
        friend_quat_masked = friend_quats * friend_frozen_mask              # [N, M, 4]

        # 按照id平铺：每个友机的[位置3, 速度3, 姿态4] -> [N, M*10]
        friend_states = torch.cat([
            friend_pos_masked,    # [N, M, 3] - 位置
            friend_vel_masked,    # [N, M, 3] - 速度
            friend_quat_masked,   # [N, M, 4] - 姿态
        ], dim=-1).reshape(N, -1)  # [N, M*10]

        # ===== 2. 敌机状态：位置、速度 =====
        enemy_pos_local = self.enemy_pos - env_origins_expanded  # [N, E, 3]

        # 给冻结的敌机乘上冻结标志（位置、速度置为0）
        enemy_frozen_mask = (~self.enemy_frozen).float().unsqueeze(-1)  # [N, E, 1]
        enemy_pos_masked = enemy_pos_local * enemy_frozen_mask  # [N, E, 3]
        enemy_vel_masked = self.enemy_vel * enemy_frozen_mask    # [N, E, 3]

        # 按照id平铺：每个敌机的[位置3, 速度3] -> [N, E*6]
        enemy_states = torch.cat([
            enemy_pos_masked,    # [N, E, 3] - 位置
            enemy_vel_masked,    # [N, E, 3] - 速度
        ], dim=-1).reshape(N, -1)  # [N, E*6]

        # ===== 3. 敌机团中心位置 =====
        enemy_centroid_relative = self._enemy_centroid - env_origins_expanded.squeeze(1)  # [N, 3] - 相对环境坐标

        # ===== 4. 组装最终状态 =====
        states = torch.cat([
            friend_states,           # [N, M*10] - 友机位置、速度、姿态
            enemy_states,            # [N, E*6]  - 敌机位置、速度
            enemy_centroid_relative, # [N, 3]    - 敌机团中心位置
        ], dim=-1)

        return states

        sim_time = self._sim_step_counter * self.physics_dt

        stamp = Time()
        stamp.sec = int(sim_time)
        stamp.nanosec = int((sim_time - stamp.sec) * 1e9)

        return stamp

# ---------------- Gym 注册 ----------------
from config import agents

gym.register(
    id="Swarm-Interception",
    entry_point=SwarmInterceptionEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SwarmInterceptionCfg,
        # "skrl_mappo_cfg_entry_point": f"{agents.__name__}:L_M_interception_swarm_skrl_mappo_cfg.yaml",
        # "skrl_ppo_cfg_entry_point": f"{agents.__name__}:L_M_interception_swarm_skrl_mappo_cfg.yaml",
        "skrl_ippo_cfg_entry_point":  f"{agents.__name__}:swarm_interception.yaml",
        # "skrl_ippo_cfg_entry_point":  f"{agents.__name__}:L_M_interception_swarm_ippo_old.yaml", # 一个agent一个policy
    },
)
