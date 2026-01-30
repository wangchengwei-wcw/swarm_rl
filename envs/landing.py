from __future__ import annotations

import gymnasium as gym
import math
import torch

from rclpy.node import Node
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped, Vector3Stamped

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.markers import CUBOID_MARKER_CFG  # isort: skip

from envs.quadcopter import CRAZYFLIE_CFG, DJI_FPV_CFG  # isort: skip
from utils.utils import quat_to_ang_between_z_body_and_z_world
from utils.controller import bodyrate_control_without_thrust
from isaaclab.utils.math import quat_rotate_inverse

@configclass
class QuadcopterBodyrateEnvCfg(DirectRLEnvCfg):
    # 相机视角高一点，便于观察降落
    viewer = ViewerCfg(eye=(6.0, -6.0, 12.0), lookat=(0.0, 0.0, 0.0))

    # ====== 奖励权重（可调）======
    # 主要驱动：靠近落点（XY）与向下接近顶面（Z），成功大额奖励，时间微罚
    approach_xy_reward_weight = 3.0
    approach_z_reward_weight = 2.0
    success_reward_weight = 300.0
    time_penalty_weight = 0.01
    tilt_penalty_weight = 0.0
    lateral_slowdown_weight = 0.5           # 靠近落点时减横向速度
    action_temporal_smoothness_weight = 0.1

    # 形状参数 / 阈值
    slow_zone_radius = 0.5                  # 进入该半径内，横向速度要慢
    pad_size_xyz = (0.50, 0.50, 0.05)       # 着陆方块（长宽高，米）
    land_xy_thresh = 0.05                   # 判定着陆：XY 误差阈值
    land_z_thresh = 0.03                    # 判定着陆：与顶面高度差阈值
    land_vz_thresh = 0.10                   # 判定着陆：竖直速度阈值
    land_tilt_thresh_deg = 10.0             # 判定着陆：机体倾角阈值
    crash_tilt_deg = 75.0                   # 认为“炸机”的倾角
    
    # 新增：稳定驻留时间要求 (秒)
    land_hold_time_s = 1.0

    # 随机化
    episode_length_s = 25.0
    physics_freq = 200.0
    control_freq = 100.0
    action_freq = 50.0
    gui_render_freq = 50.0
    control_decimation = physics_freq // control_freq
    decimation = math.ceil(physics_freq / action_freq)
    render_decimation = physics_freq // gui_render_freq

    observation_space = 13
    state_space = 0
    # action_space = 4                        # [thrust_scalar, wx, wy, wz]
    clip_action = 1.0

    action_space = 3  # 控制 vx, vy, vz
    # 可以考虑对速度做一些限制
    max_speed = 5.0  # 最大速度，单位：m/s
    min_speed = -5.0  # 最小速度，单位：m/s

    # 推力 / 角速率限幅（延续原工程）
    thrust_to_weight = 3.0
    w_max = 1.0

    # 仿真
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

    # 场景 / 机器人
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1024, env_spacing=5.0, replicate_physics=True)
    robot: ArticulationCfg = DJI_FPV_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # 可视化
    debug_vis = True
    debug_vis_pad = True

class QuadcopterBodyrateEnv(DirectRLEnv):
    cfg: QuadcopterBodyrateEnvCfg

    def __init__(self, cfg: QuadcopterBodyrateEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if self.cfg.decimation < 1 or self.cfg.control_decimation < 1:
            raise ValueError("Action and control decimation must be >= 1")

        # ====== 着陆点（方块中心）与计时 ======
        self.pad = torch.zeros(self.num_envs, 3, device=self.device)         # 方块中心
        self.pad_top_z = torch.zeros(self.num_envs, device=self.device)      # 顶面高度 z
        
        # [修改] 用于记录每个环境已经稳定停留在 pad 上的时间
        self.land_hold_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # 日志
        self.episode_sums = {k: torch.zeros(self.num_envs, dtype=torch.float, device=self.device) for k in [
            "approach_xy", "approach_z", "success", "time_penalty",
            "tilt_penalty", "lateral_slowdown", "action_temporal_smoothness"
        ]}

        # 机器人相关
        self.body_id = self.robot.find_bodies("body")[0]
        self.robot_mass = self.robot.root_physx_view.get_masses()[0, 0].to(self.device)
        self.robot_inertia = self.robot.root_physx_view.get_inertias()[0, 0].to(self.device)
        self.gravity = torch.tensor(self.sim.cfg.gravity, device=self.device)
        self.robot_weight = (self.robot_mass * self.gravity.norm()).item()
        
        # 控制器
        self.thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self.moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self.kPw = torch.tensor([0.05, 0.05, 0.05], device=self.device)
        self.control_counter = 0

        # 初始化速度和位置
        self.velocities = torch.zeros(self.num_envs, 3, device=self.device)  # vx, vy, vz

        # 可视化
        self.set_debug_vis(self.cfg.debug_vis)

        # ROS2 debug
        self.node = Node("quadcopter_bodyrate_env", namespace="quadcopter_landing_env")
        self.odom_pub = self.node.create_publisher(Odometry, "odom", 10)
        self.action_pub = self.node.create_publisher(TwistStamped, "action", 10)
        self.m_desired_pub = self.node.create_publisher(Vector3Stamped, "m_desired", 10)

    # ---------- 场景 ----------
    def _setup_scene(self):
        self.cfg.robot = self.cfg.robot.copy()
        self.cfg.robot.spawn = self.cfg.robot.spawn.copy()
        self.cfg.robot.spawn.usd_path = "/home/wcw/swarm_rl/assets/dji_fpv/v1/dji_fpv.usd"

        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        # 克隆环境
        self.scene.clone_environments(copy_from_source=False)

        # 光照
        light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85))
        light_cfg.func("/World/Light", light_cfg)
        self._first_vis_delay = 1

    # ---------- 控制 ----------
    def _pre_physics_step(self, actions: torch.Tensor):
        """接收网络输出的 vx, vy, vz，更新速度"""
        self.actions = actions.clone().clamp(self.cfg.min_speed, self.cfg.max_speed)  # 限制速度范围
        self.velocities[:, 0] = self.actions[:, 0]  # 控制 vx
        self.velocities[:, 1] = self.actions[:, 1]  # 控制 vy
        self.velocities[:, 2] = self.actions[:, 2]  # 控制 vz

    def _apply_action(self):
        # 直接使用速度更新位置，忽略角速度控制
        # 通过网络控制的线性速度来更新无人机位置
        self.robot.data.root_lin_vel_w[:, 0] = self.velocities[:, 0]
        self.robot.data.root_lin_vel_w[:, 1] = self.velocities[:, 1]
        self.robot.data.root_lin_vel_w[:, 2] = self.velocities[:, 2]

        # 直接应用更新的速度
        self.robot.set_external_force_and_torque(
            torch.zeros(self.num_envs, 1, 3, device=self.device),  # 不需要再施加力矩
            torch.zeros(self.num_envs, 1, 3, device=self.device),  # 不需要再施加外部力
            body_ids=self.body_id
        )

    # ---------- 奖励 (核心修改) ----------
    def _get_rewards(self) -> torch.Tensor:
        """奖励由以下部分组成：
            1. 接近目标点（XY）
            2. 向下接近顶面（Z）
            3. 成功着陆奖励 (修改：必须保持 1秒 后才给)
            4. 横向速度惩罚（进入减速区时）
        """
        pos = self.robot.data.root_pos_w
        vel = self.robot.data.root_lin_vel_w
        
        # 距离量
        delta_xy = torch.linalg.norm(pos[:, :2] - self.pad[:, :2], dim=1)
        delta_h = pos[:, 2] - self.pad_top_z  # 与顶面高度差（>0：在上方）
        delta_h_abs = torch.abs(delta_h)

        # 进步型奖励：上一时刻距离 − 现在距离（鼓励减少）
        approach_xy = torch.zeros_like(delta_xy)
        approach_z = torch.zeros_like(delta_h_abs)
        if hasattr(self, "prev_delta_xy"):
            approach_xy = self.prev_delta_xy - delta_xy
        if hasattr(self, "prev_delta_h_abs"):
            approach_z = self.prev_delta_h_abs - delta_h_abs
        self.prev_delta_xy = delta_xy
        self.prev_delta_h_abs = delta_h_abs

        # [修改] 成功奖励 & 计时逻辑
        # 1. 检查当前是否满足物理着陆条件
        is_physically_landed = self._landed_condition()
        
        # 2. 更新计时器：如果满足条件，累加时间；如果不满足，重置为 0
        self.land_hold_timer = torch.where(
            is_physically_landed, 
            self.land_hold_timer + self.step_dt, 
            torch.zeros_like(self.land_hold_timer)
        )

        # 3. 只有当保持时间 >= 阈值 (1.0s) 时，才算真正的 success
        success = (self.land_hold_timer >= self.cfg.land_hold_time_s).float()

        # 进入减速区的横向速度惩罚（越靠近越该慢）
        v_xy = torch.linalg.norm(vel[:, :2], dim=1)
        in_slow = delta_xy < self.cfg.slow_zone_radius
        lateral_slowdown = -v_xy * in_slow.float()

        # 行为平滑
        action_temporal_smoothness = torch.zeros(self.num_envs, device=self.device)
        if hasattr(self, "prev_actions"):
            da = torch.linalg.norm(self.actions - self.prev_actions, dim=1)
            action_temporal_smoothness = torch.exp(-da)
        self.prev_actions = self.actions.clone()

        reward_terms = {
            "approach_xy": approach_xy * self.cfg.approach_xy_reward_weight,
            "approach_z": approach_z * self.cfg.approach_z_reward_weight,
            "success": success * self.cfg.success_reward_weight,  # 只有在最后时刻才会给一次 300 分
            "lateral_slowdown": lateral_slowdown * self.cfg.lateral_slowdown_weight,
            "action_temporal_smoothness": action_temporal_smoothness * self.cfg.action_temporal_smoothness_weight,
        }

        # 记录并求和
        for k, v in reward_terms.items():
            self.episode_sums[k] += v
        return torch.sum(torch.stack(list(reward_terms.values())), dim=0)

    # ---------- 结束条件 (核心修改) ----------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        tilt_deg = torch.rad2deg(quat_to_ang_between_z_body_and_z_world(self.robot.data.root_quat_w))
        excessive_tilt = tilt_deg > self.cfg.crash_tilt_deg

        robot_z_low = self.robot.data.root_pos_w[:, 2] <= 0.0

        d_z = torch.abs(self.robot.data.root_pos_w[:, 2] - self.pad_top_z)
        robot_z_high = d_z > getattr(self.cfg, "robot_z_thresh", 5.0)

        d_xy = torch.linalg.norm(self.robot.data.root_pos_w[:, :2] - self.pad[:, :2], dim=1)
        robot_xy = d_xy > getattr(self.cfg, "robot_xy_thresh", 4.0)

        crashed = torch.stack([excessive_tilt, robot_z_low, robot_z_high, robot_xy], dim=0).any(dim=0)
        
        # [修改] 结束判定：使用计时器判断
        landed_confirmed = self.land_hold_timer >= self.cfg.land_hold_time_s
        
        if landed_confirmed.any():
            print(f"Landed successfully and held for {self.cfg.land_hold_time_s}s!")

        terminated = crashed | landed_confirmed
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    def _landed_condition(self) -> torch.Tensor:
        """判定是否物理上处于着陆状态"""
        pos = self.robot.data.root_pos_w
        vel = self.robot.data.root_lin_vel_w
        tilt_deg = torch.rad2deg(quat_to_ang_between_z_body_and_z_world(self.robot.data.root_quat_w))

        # XY 误差 & 顶面高度差（>0 表示在顶面上方）
        xy_error = torch.linalg.norm(pos[:, :2] - self.pad[:, :2], dim=1)
        z_error = pos[:, 2] - self.pad_top_z
        xy_satisfied = xy_error < self.cfg.land_xy_thresh
        z_satisfied = torch.abs(z_error) < self.cfg.land_z_thresh
        vz_satisfied = torch.abs(vel[:, 2]) < self.cfg.land_vz_thresh
        tilt_satisfied = tilt_deg < self.cfg.land_tilt_thresh_deg
        return xy_satisfied & z_satisfied & vz_satisfied & tilt_satisfied

    # ---------- 重置 ----------
    def _reset_idx(self, env_ids: torch.Tensor | None):
        # 统一 env_ids
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)

        if hasattr(self.scene, "enable_environments"):
            self.scene.enable_environments(env_ids, True)

        # 日志
        extras = {}
        for k in self.episode_sums.keys():
            extras["Episode_Reward/" + k] = torch.mean(self.episode_sums[k][env_ids])
            self.episode_sums[k][env_ids] = 0.0
        self.extras["log"] = {
            "Episode_Termination/died": int(torch.count_nonzero(self.reset_terminated[env_ids])),
            "Episode_Termination/time_out": int(torch.count_nonzero(self.reset_time_outs[env_ids])),
        }
        self.extras["log"].update(extras)

        # 4) 重新采样着陆方块
        pad_h = self.cfg.pad_size_xyz[2]
        self.pad[env_ids, :2] = self.terrain.env_origins[env_ids, :2] \
                                + torch.empty_like(self.pad[env_ids, :2]).uniform_(-1.5, 1.5)
        self.pad[env_ids, 2] = pad_h * 0.5
        self.pad_top_z[env_ids] = self.pad[env_ids, 2] + pad_h * 0.5
        
        # [修改] 重置计时器
        self.land_hold_timer[env_ids] = 0.0

        # 5) 采样无人机初始位姿
        radial_r = torch.empty(len(env_ids), device=self.device).uniform_(1.0, 2.0)  
        radial_th = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 2 * math.pi)
        offset_xy = torch.stack([radial_r * torch.cos(radial_th),
                                radial_r * torch.sin(radial_th)], dim=1)

        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, 0:2] = self.pad[env_ids, 0:2] + offset_xy
        default_root_state[:, 2] = 2.5
        default_root_state[:, 7:13] = 0.0  # 清速度

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)

        # Reset robot state
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # 7) 更新缓存
        if not hasattr(self, "prev_delta_xy"):
            self.prev_delta_xy = torch.zeros(self.num_envs, device=self.device)
            self.prev_delta_h_abs = torch.zeros(self.num_envs, device=self.device)

        self.prev_delta_xy[env_ids] = torch.linalg.norm(
            self.robot.data.root_pos_w[env_ids, :2] - self.pad[env_ids, :2], dim=1
        )
        self.prev_delta_h_abs[env_ids] = torch.abs(
            self.robot.data.root_pos_w[env_ids, 2] - self.pad_top_z[env_ids]
        )

        self.velocities[env_ids] = torch.zeros(self.num_envs, 3, device=self.device)  # 清空速度

    # ---------- 观测 ----------
    def _get_observations(self) -> dict:
        target_pos_w = torch.stack([self.pad[:, 0], self.pad[:, 1], self.pad_top_z], dim=1)
        robot_pos_w = self.robot.data.root_pos_w
        robot_vel_w = self.robot.data.root_lin_vel_w
        robot_quat_w = self.robot.data.root_quat_w

        # ✅ 机体系角速度
        robot_ang_vel_b = self.robot.data.root_ang_vel_b  # 或者 quat_rotate_inverse(robot_quat_w, root_ang_vel_w)

        # 相对位置转 body frame
        relative_pos_w = target_pos_w - robot_pos_w
        relative_pos_b = quat_rotate_inverse(robot_quat_w, relative_pos_w)
        robot_vel_b = quat_rotate_inverse(robot_quat_w, robot_vel_w)

        obs = torch.cat([
            relative_pos_b,       # 3
            robot_vel_b,          # 3
            robot_quat_w,         # 4（为了凑 13 维）
            robot_ang_vel_b,      # 3
        ], dim=1)

        return {"policy": obs, "odom": self.robot.data.root_state_w.clone()}

    # ---------- 可视化 ----------
    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and self.cfg.debug_vis_pad:
            if not hasattr(self, "pad_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.markers["cuboid"].size = self.cfg.pad_size_xyz
                marker_cfg.markers["cuboid"].visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0))
                marker_cfg.prim_path = "/World/Visuals/Landing/pad"
                self.pad_visualizer = VisualizationMarkers(marker_cfg)
                self.pad_visualizer.set_visibility(True)

    def _debug_vis_callback(self, event):
        if hasattr(self, "_first_vis_delay") and self._first_vis_delay > 0:
            self._first_vis_delay -= 1
            return
        if hasattr(self, "pad_visualizer"):
            self.pad_visualizer.visualize(translations=self.pad)

    # ---------- ROS debug ----------
    def _publish_debug_signals(self):
        t = self._get_ros_timestamp()
        env_id = 0
        state = self.robot.data.root_state_w[env_id]
        p_odom = state[:3].cpu().numpy()
        q_odom = state[3:7].cpu().numpy()
        v_odom = state[7:10].cpu().numpy()
        w_odom = state[10:13].cpu().numpy()

        odom_msg = Odometry()
        odom_msg.header.stamp = t
        odom_msg.header.frame_id = "world"
        odom_msg.child_frame_id = "base_link"
        odom_msg.pose.pose.position.x = float(p_odom[0])
        odom_msg.pose.pose.position.y = float(p_odom[1])
        odom_msg.pose.pose.position.z = float(p_odom[2])
        odom_msg.pose.pose.orientation.w = float(q_odom[0])
        odom_msg.pose.pose.orientation.x = float(q_odom[1])
        odom_msg.pose.pose.orientation.y = float(q_odom[2])
        odom_msg.pose.pose.orientation.z = float(q_odom[3])
        odom_msg.twist.twist.linear.x = float(v_odom[0])
        odom_msg.twist.twist.linear.y = float(v_odom[1])
        odom_msg.twist.twist.linear.z = float(v_odom[2])
        odom_msg.twist.twist.angular.x = float(w_odom[0])
        odom_msg.twist.twist.angular.y = float(w_odom[1])
        odom_msg.twist.twist.angular.z = float(w_odom[2])
        self.odom_pub.publish(odom_msg)

        thrust_desired = self.thrust[env_id, 0, 2].cpu().numpy()
        w_desired = self.w_desired[env_id].cpu().numpy()
        m_desired = self.moment[env_id, 0, :].cpu().numpy()

        action_msg = TwistStamped()
        action_msg.header.stamp = t
        action_msg.header.frame_id = "world"
        action_msg.twist.linear.x = float(thrust_desired)
        action_msg.twist.angular.x = float(w_desired[0])
        action_msg.twist.angular.y = float(w_desired[1])
        action_msg.twist.angular.z = float(w_desired[2])
        self.action_pub.publish(action_msg)

        m_desired_msg = Vector3Stamped()
        m_desired_msg.header.stamp = t
        m_desired_msg.vector.x = float(m_desired[0])
        m_desired_msg.vector.y = float(m_desired[1])
        m_desired_msg.vector.z = float(m_desired[2])
        self.m_desired_pub.publish(m_desired_msg)

    def _get_ros_timestamp(self) -> Time:
        sim_time = self._sim_step_counter * self.physics_dt
        stamp = Time()
        stamp.sec = int(sim_time)
        stamp.nanosec = int((sim_time - stamp.sec) * 1e9)
        return stamp

from config import agents

gym.register(
    id="Landing",
    entry_point=QuadcopterBodyrateEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": QuadcopterBodyrateEnvCfg,
        "skrl_ppo_cfg_entry_point": f"{agents.__name__}:Landing_skrl_ppo_cfg.yaml",
    },
)