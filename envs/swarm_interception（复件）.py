from __future__ import annotations

import gymnasium as gym
import math
import time
import torch
from collections import deque
from collections.abc import Sequence
from loguru import logger

from rclpy.node import Node
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from geometry_msgs.msg import AccelStamped, Vector3Stamped

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, ViewerCfg
from isaaclab.markers import VisualizationMarkersCfg, VisualizationMarkers
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.markers import CUBOID_MARKER_CFG, SPHERE_MARKER_CFG
from isaaclab.utils.math import quat_inv, quat_apply

from envs.quadcopter import CRAZYFLIE_CFG, DJI_FPV_CFG
from utils.utils import quat_to_ang_between_z_body_and_z_world
from utils.controller import Controller


@configclass
class SwarmInterceptionCfg(DirectMARLEnvCfg):
    # Change viewer settings
    viewer = ViewerCfg(eye=(3.0, -3.0, 10.0))

    # Reward weights
    to_live_reward_weight = 1.0
    death_penalty_weight = 0.0
    approaching_target_reward_weight = 2.5
    hit_reward_weight = 10.0
    # mutual_collision_avoidance_reward_weight = 0.1  # Stage 1
    mutual_collision_avoidance_reward_weight = 20.0  # Stage 2
    ang_vel_penalty_weight = 0.05
    action_norm_penalty_weight = 0.05
    action_norm_near_target_penalty_weight = 5.0
    action_diff_penalty_weight = 0.05
    # New reward weights from L_M_interception_swarm_distributed design
    centroid_approach_reward_weight = 1.0
    hit_reward_weight = 10.0

    # Exponential decay factors and tolerances
    mutual_collision_avoidance_reward_scale = 1.0
    max_lin_vel_penalty_scale = 2.0

    fix_range = False
    flight_range = 10.0
    flight_altitude = 3.0  # Desired flight altitude
    safe_dist = 1.0
    collide_dist = 0.6
    target_reset_delay = 1.0  # Delay for resetting target after reaching it
    mission_names = ["migration"]  # Only migration mission is used
    mission_prob = [1.0]  # Always use migration mission
    success_distance_threshold = 0.25  # Distance threshold for considering target reached
    max_sampling_tries = 100  # Maximum number of attempts to sample a valid initial state or target
    lowpass_filter_cutoff_freq = 10000.0
    torque_ctrl_delay_s = 0.0
    hit_radius = 0.1  # Hit radius for interception detection (from L_M_interception_swarm_distributed)

    # Drone formation parameters (similar to friendly formation in L_M_interception_swarm_distributed)
    agents_per_row = 10        # Number of agents per row in formation
    lat_spacing = 2.0         # Lateral spacing between agents in same row (m)
    row_spacing = 5.0         # Spacing between rows (m), need >4m to avoid horizontal FOV
    row_height_diff = 1.0     # Height difference between rows (m)
    base_altitude = 5.0       # Base flight altitude for drones (m)

    # Target (goal) generation parameters (similar to enemy generation in L_M_interception_swarm_distributed)
    target_cluster_ring_radius = 10.0  # Distance from origin to target cluster center
    target_min_separation = 1.0         # Minimum separation between targets
    target_vertical_separation = 1.0    # Vertical separation for 3D formations
    target_height_min = 3.0            # Minimum target height
    target_height_max = 3.0            # Maximum target height
    target_min_num = 5                  # Minimum number of targets
    target_max_num = 10                 # Maximum number of targets
    target_poisson_eta = 0.7            # Poisson disk eta parameter
    target_cluster_radius = 3.0        # Target cluster radius
    target_speed = 2.0                  # Target movement speed (m/s)

    max_visible_distance = 5.0
    max_angle_of_view = 40.0  # Maximum field of view of camera in tilt direction

    # Domain randomization
    enable_domain_randomization = True
    max_dist_noise_std = 0.5
    max_bearing_noise_std = 0.08
    drop_prob = 0.2

    # Env
    episode_length_s = 30.0
    physics_freq = 200.0
    control_freq = 100.0
    action_freq = 20.0
    gui_render_freq = 50.0
    control_decimation = physics_freq // control_freq
    num_drones = 5  # Number of drones per environment
    decimation = math.ceil(physics_freq / action_freq)  # Environment decimation
    render_decimation = physics_freq // gui_render_freq
    clip_action = 1.0
    possible_agents = None
    action_spaces = None
    history_length = 10
    history_buffer_interval = 0.1
    history_buffer_scroll_decimation = action_freq // (1 / history_buffer_interval)
    self_observation_dim = 6
    relative_observation_dim = 4
    transient_observasion_dim = self_observation_dim + relative_observation_dim * (num_drones - 1)
    # transient_observasion_dim = 8
    observation_spaces = None
    transient_state_dim = 16 * num_drones
    state_space = history_length * transient_state_dim

    def __post_init__(self):
        self.possible_agents = [f"drone_{i}" for i in range(self.num_drones)]
        self.action_spaces = {agent: 2 for agent in self.possible_agents}
        self.observation_spaces = {agent: self.history_length * self.transient_observasion_dim for agent in self.possible_agents}
        self.a_max = {agent: 6.0 for agent in self.possible_agents}
        self.v_max = {agent: 2.0 for agent in self.possible_agents}

    # Simulation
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

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1000, env_spacing=15, replicate_physics=True)

    # Robot
    drone_cfg: ArticulationCfg = DJI_FPV_CFG.copy()

    # Debug visualization
    debug_vis = True
    debug_vis_target = True
    debug_vis_collide_dist = False
    debug_vis_rel_pos = False


class SwarmInterceptionEnv(DirectMARLEnv):
    cfg: SwarmInterceptionCfg

    def __init__(self, cfg: SwarmInterceptionCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if self.cfg.decimation < 1 or self.cfg.control_decimation < 1:
            raise ValueError("Action and control decimation must be greater than or equal to 1 #^#")

        self.drone_targets = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.env_mission_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.reset_target_timer = {agent: torch.zeros(self.num_envs, device=self.device) for agent in self.cfg.possible_agents}
        self.success_dist_thr = torch.zeros(self.num_envs, device=self.device)

        # Mission migration params
        self.unified_target_xy = torch.zeros(self.num_envs, 2, device=self.device)

        # Target cluster parameters - similar to enemy generation
        self.target_center = torch.zeros(self.num_envs, 3, device=self.device)  # Target cluster center
        self.target_positions = torch.zeros(self.num_envs, self.cfg.num_drones, 3, device=self.device)  # Individual target positions
        self.target_velocities = torch.zeros(self.num_envs, self.cfg.num_drones, 3, device=self.device)  # Target velocities
        self.target_exists_mask = torch.ones(self.num_envs, self.cfg.num_drones, device=self.device, dtype=torch.bool)

        # Target center point (origin for targets, similar to enemy target)
        self._target_center = torch.zeros(self.num_envs, 3, device=self.device)

        self.body_ids = {agent: self.robots[agent].find_bodies("body")[0] for agent in self.cfg.possible_agents}  # Get specific body indices for each drone
        self.robot_masses = {agent: self.robots[agent].root_physx_view.get_masses()[0, 0].to(self.device) for agent in self.cfg.possible_agents}
        self.robot_inertias = {agent: self.robots[agent].root_physx_view.get_inertias()[0, 0].to(self.device) for agent in self.cfg.possible_agents}
        self.gravity = torch.tensor(self.sim.cfg.gravity, device=self.device)
        self.robot_weights = {agent: (self.robot_masses[agent] * self.gravity.norm()).item() for agent in self.cfg.possible_agents}

        # Denormalized actions
        self.p_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.v_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.a_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.j_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.yaw_desired = {agent: torch.zeros(self.num_envs, 1, device=self.device) for agent in self.cfg.possible_agents}
        self.yaw_dot_desired = {agent: torch.zeros(self.num_envs, 1, device=self.device) for agent in self.cfg.possible_agents}

        # Controller
        self.a_desired_total = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.thrust_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.q_desired = {agent: torch.zeros(self.num_envs, 4, device=self.device) for agent in self.cfg.possible_agents}
        self.w_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.m_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}

        self.controller = Controller(
            1 / self.cfg.control_freq,
            self.gravity,
            self.robot_masses["drone_0"].to(self.device),  # Assuming homogeneous swarm
            self.robot_inertias["drone_0"].to(self.device),
            self.num_envs * self.cfg.num_drones,
        )
        self.control_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.a_xy_desired_normalized = {agent: torch.zeros(self.num_envs, 2, device=self.device) for agent in self.cfg.possible_agents}
        self.prev_a_xy_desired_normalized = {agent: torch.zeros(self.num_envs, 2, device=self.device) for agent in self.cfg.possible_agents}

        # Low-pass filter for smoothing input signal
        self.lowpass_filter_alpha = (2 * math.pi * self.cfg.lowpass_filter_cutoff_freq * self.physics_dt) / (
            2 * math.pi * self.cfg.lowpass_filter_cutoff_freq * self.physics_dt + 1
        )
        self.a_desired_smoothed = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}
        self.prev_a_desired = {agent: torch.zeros(self.num_envs, 3, device=self.device) for agent in self.cfg.possible_agents}

        # Artificial delay for torque control
        self.delay_steps = max(math.ceil(cfg.torque_ctrl_delay_s / self.physics_dt), 1)
        self.thrust_buffer = {agent: deque([torch.zeros(self.num_envs, 3, device=self.device) for _ in range(self.delay_steps)]) for agent in self.cfg.possible_agents}
        self.m_buffer = {agent: deque([torch.zeros(self.num_envs, 3, device=self.device) for _ in range(self.delay_steps)]) for agent in self.cfg.possible_agents}

        self.prev_dist_to_targets = {agent: torch.zeros(self.num_envs, device=self.device) for agent in self.cfg.possible_agents}
        self.prev_dist_centroid = torch.zeros(self.num_envs, self.cfg.num_drones, device=self.device)  # For centroid approach reward

        # Freezing mechanism (from L_M_interception_swarm_distributed)
        self.drone_frozen = torch.zeros(self.num_envs, self.cfg.num_drones, device=self.device, dtype=torch.bool)
        self.target_frozen = torch.zeros(self.num_envs, self.cfg.num_drones, device=self.device, dtype=torch.bool)
        self._newly_frozen_drones = torch.zeros(self.num_envs, self.cfg.num_drones, device=self.device, dtype=torch.bool)
        self._newly_frozen_targets = torch.zeros(self.num_envs, self.cfg.num_drones, device=self.device, dtype=torch.bool)

        self.relative_positions_w = {
            i: {j: torch.zeros(self.num_envs, 3, device=self.device) for j in range(self.cfg.num_drones) if j != i} for i in range(self.cfg.num_drones)
        }
        self.relative_positions_with_observability = {}
        self.last_observable_relative_positions = {
            agent: torch.zeros(self.num_envs, self.cfg.relative_observation_dim * (self.cfg.num_drones - 1), device=self.device) for agent in self.cfg.possible_agents
        }

        self.died = {agent: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) for agent in self.cfg.possible_agents}
        self.reset_history_buffer = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.observation_buffer = {
            agent: torch.zeros(self.cfg.history_length, self.num_envs, self.cfg.transient_observasion_dim, device=self.device) for agent in self.cfg.possible_agents
        }
        self.state_buffer = torch.zeros(self.cfg.history_length, self.num_envs, self.cfg.transient_state_dim, device=self.device)
        self.scroll_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Logging
        self.episode_sums = {}

        # Add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.debug_vis)

        # ROS2
        self.node = Node("swarm_acc_env", namespace="swarm_acc_env")
        self.odom_pub = self.node.create_publisher(Odometry, "odom", 10)
        self.action_pub = self.node.create_publisher(Odometry, "action", 10)
        self.a_desired_pub = self.node.create_publisher(AccelStamped, "a_desired", 10)
        self.a_desired_total_pub = self.node.create_publisher(AccelStamped, "a_desired_total", 10)
        self.m_desired_pub = self.node.create_publisher(Vector3Stamped, "m_desired", 10)

    def env_ids_to_ctrl_ids(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        drone_offsets = torch.arange(self.cfg.num_drones, dtype=torch.long, device=self.device) * self.num_envs
        ctrl_ids = (drone_offsets[:, None] + env_ids[None, :]).reshape(-1)
        return ctrl_ids

    def _rebuild_target_center(self):
        """Rebuild target center point (origin for targets, similar to enemy goal)"""
        origins = self.terrain.env_origins
        # Targets aim toward origin (0, 0, flight_altitude)
        self._target_center = torch.stack([
            origins[:, 0],
            origins[:, 1],
            torch.full_like(origins[:, 2], self.cfg.flight_altitude)
        ], dim=-1)

    def _refresh_target_cache(self):
        """Refresh target cluster center and related cached quantities in real-time"""
        # Calculate active (not frozen) targets
        target_active = ~self.target_frozen  # [N, M]
        active_mask = target_active.unsqueeze(-1).float()  # [N, M, 1]

        # Calculate centroid of active targets
        sum_pos = (self.target_positions * active_mask).sum(dim=1)  # [N, 3]
        cnt = active_mask.sum(dim=1).clamp_min(1.0)  # [N, 1]
        centroid = sum_pos / cnt  # [N, 3]

        # Update target center
        self.target_center = centroid

    def _spawn_targets(self, env_ids: torch.Tensor):
        """Spawn targets using sophisticated formation system from L_M_interception_swarm_distributed"""
        dev = self.device
        dtype = torch.float32
        env_ids = env_ids.to(dtype=torch.long, device=dev)
        N = env_ids.shape[0]

        # Slot count (fixed, same as num_drones for compatibility)
        E_slots = int(self.cfg.num_drones)

        origins_all = self.terrain.env_origins
        if origins_all.device != dev:
            origins_all = origins_all.to(dev)
        origins = origins_all[env_ids]  # [N, 3]

        if torch.all(self._target_center == 0):
            self._rebuild_target_center()
        target_center = self._target_center[env_ids]  # [N, 3]

        # Enemy (target) count parameters
        E_min_cfg = int(self.cfg.target_min_num)
        E_max_cfg = int(self.cfg.target_max_num)
        E_min = max(1, min(E_slots, E_min_cfg))
        E_max = max(E_min, min(E_slots, E_max_cfg))

        # Formation parameters
        s_min = float(self.cfg.target_min_separation)
        sz_v = float(self.cfg.target_vertical_separation)
        hmin = float(self.cfg.target_height_min)
        hmax = float(self.cfg.target_height_max)
        R_center = float(self.cfg.target_cluster_ring_radius)

        # Poisson disk parameters
        eta_poisson = float(self.cfg.target_poisson_eta)
        r_small = float(self.cfg.target_cluster_radius)

        # ==================================================================
        #  Formation template functions (from L_M_interception_swarm_distributed)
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

        # Formation templates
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
            assert n ** 3 == E, f"Cube template only supports perfect cubes, got E={E}"
            xs = torch.arange(n, dtype=dtype, device=dev)
            ys = torch.arange(n, dtype=dtype, device=dev)
            zs = torch.arange(n, dtype=dtype, device=dev)
            X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
            Xf, Yf, Zf = X.reshape(-1), Y.reshape(-1), Z.reshape(-1)
            base_xyz = torch.stack([Xf * s, Yf * s, Zf * sz_], dim=-1)
            return _centerize(base_xyz)

        def _tmpl_poisson_3d(E: int, s: float, eta: float = 0.7) -> torch.Tensor:
            if E <= 0:
                return torch.zeros(0, 3, dtype=dtype, device=dev)

            two_pi = 2.0 * math.pi
            r_needed = 0.5 * s * math.sqrt(E / max(eta, 1e-6))
            r_env = max(r_small, r_needed * 1.02)

            BATCH = 128
            MAX_ROUNDS = 256
            STAGN_ROUNDS = 5
            GROW_FACTOR = 1.05

            pts = torch.zeros(E, 2, dtype=dtype, device=dev)
            filled = 0
            stagn = 0
            s2 = s * s

            # 2D Poisson Disk (XY)
            for _ in range(MAX_ROUNDS):
                if filled >= E:
                    break

                u = torch.rand(BATCH, device=dev, dtype=dtype)
                v = torch.rand(BATCH, device=dev, dtype=dtype)
                rr = r_env * torch.sqrt(u.clamp_min(1e-12))
                ang = two_pi * v
                cand = torch.stack([rr * torch.cos(ang), rr * torch.sin(ang)], dim=-1)

                if filled == 0:
                    pts[0] = cand[0]
                    filled = 1
                    stagn = 0
                    continue

                diff = cand.unsqueeze(1) - pts[:filled].unsqueeze(0)
                sq = (diff ** 2).sum(dim=-1)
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

            # Backup strategy
            if filled < E:
                EXTRA_GROW_STEPS = 8
                for _ in range(EXTRA_GROW_STEPS):
                    if filled >= E:
                        break
                    r_env *= GROW_FACTOR

                    u = torch.rand(BATCH, device=dev, dtype=dtype)
                    v = torch.rand(BATCH, device=dev, dtype=dtype)
                    rr = r_env * torch.sqrt(u.clamp_min(1e-12))
                    ang = two_pi * v
                    cand = torch.stack([rr * torch.cos(ang), rr * torch.sin(ang)], dim=-1)

                    if filled == 0:
                        pts[0] = cand[0]
                        filled = 1
                        continue

                    diff = cand.unsqueeze(1) - pts[:filled].unsqueeze(0)
                    sq = (diff ** 2).sum(dim=-1)
                    min_sq, _ = sq.min(dim=1)
                    ok = min_sq >= s2

                    if ok.any():
                        idx = torch.nonzero(ok, as_tuple=False)[0, 0]
                        pts[filled] = cand[idx]
                        filled += 1

            if filled < E:
                raise RuntimeError(f"Poisson template failed for E={E}, s_min={s}. Consider increasing target_cluster_radius or decreasing E/s_min.")

            # Random Z heights
            vertical_spread = (hmax - hmin) * 0.5
            z = (torch.rand(E, 1, dtype=dtype, device=dev) - 0.5) * (2.0 * vertical_spread)

            xyz = torch.cat([pts, z], dim=-1)
            return _centerize(xyz)

        # ==================================================================
        # 1) Generate valid target counts
        # ==================================================================
        def get_valid_counts(tmpl_id: int, min_n: int, max_n: int):
            valid = []
            if tmpl_id == 0:  # V-wedge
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
                    if sq > max_n: break
                    if sq >= min_n: valid.append(sq)
                    k += 1
            elif tmpl_id in [3, 5]:  # Rect 3D / Reverse
                for x in range(min_n, max_n + 1):
                    if x % 2 != 0: continue
                    cap = x // 2
                    r, c = _best_rc(cap, aspect_xy=2.0)
                    if r * c == cap: valid.append(x)
            elif tmpl_id == 4:  # Cube 3D
                k = 1
                while True:
                    cb = k ** 3
                    if cb > max_n: break
                    if cb >= min_n: valid.append(cb)
                    k += 1
            elif tmpl_id == 6:  # Poisson 3D
                for x in range(min_n, max_n + 1):
                    valid.append(x)
            return valid

        all_valid_counts = set()
        for t in range(7):  # Templates 0-6
            all_valid_counts.update(get_valid_counts(t, E_min, E_max))
        all_valid_counts = sorted(list(all_valid_counts))

        if not all_valid_counts:
            all_valid_counts = list(range(E_min, E_max + 1))

        counts_tensor = torch.tensor(all_valid_counts, device=dev, dtype=torch.long)
        rand_idx = torch.randint(0, len(all_valid_counts), (N,), device=dev)
        chosen_counts = counts_tensor[rand_idx]  # [N]

        # ==================================================================
        # 2) Select formation templates
        # ==================================================================
        def _valid_templates_for_E(Ei: int) -> list[int]:
            t_list = []
            for tid in range(7):
                vc = get_valid_counts(tid, Ei, Ei)
                if len(vc) > 0:
                    t_list.append(tid)
            if not t_list:
                return list(range(7))
            return t_list

        template_ids = torch.zeros(N, dtype=torch.long, device=dev)
        for i in range(N):
            Ei = int(chosen_counts[i].item())
            valid_tpl = _valid_templates_for_E(Ei)
            tid = valid_tpl[torch.randint(0, len(valid_tpl), (), device=dev).item()]
            template_ids[i] = tid

        # ==================================================================
        # 3) Generate local positions
        # ==================================================================
        local_pos_buffer = torch.zeros(N, E_slots, 3, device=dev, dtype=dtype)

        for t_id in range(7):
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
                    pts = _tmpl_rect_3d(count_val, s_min, sz_v, aspect_xy=2.0)  # Could reverse but keeping simple
                elif t_id == 6:
                    pts = _tmpl_poisson_3d(count_val, s_min, eta_poisson)
                else:
                    pts = _tmpl_rect_2d(count_val, s_min)

                pts = pts.clone()
                pts[..., 0] *= -1.0  # Flip X

                local_pos_buffer[final_indices, :count_val, :] = pts.unsqueeze(0)

        # ==================================================================
        # 4) Rotate and translate to world coordinates
        # ==================================================================
        theta = 2.0 * math.pi * torch.rand(N, device=dev, dtype=dtype)
        centers = torch.stack([
            origins[:, 0] + R_center * torch.cos(theta),
            origins[:, 1] + R_center * torch.sin(theta)
        ], dim=1)  # Keep as 2D for position calculations

        # Create 3D version for storage
        centers_3d = torch.cat([centers, origins[:, 2:3]], dim=1)

        head_vec = (target_center[:, :2] - centers)
        head = head_vec / head_vec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        c, s = head[:, 0], head[:, 1]

        Rm = torch.stack([
            torch.stack([c, -s], dim=-1),
            torch.stack([s,  c], dim=-1)
        ], dim=1)

        local_xy = local_pos_buffer[:, :, :2]
        xy_rot = torch.matmul(local_xy, Rm.transpose(1, 2))
        xy = centers.unsqueeze(1) + xy_rot

        # Height processing
        local_z = local_pos_buffer[:, :, 2:3]
        z_bottom = hmin + torch.rand(N, 1, 1, device=dev, dtype=dtype) * max(1e-6, (hmax - hmin))
        z_abs = origins[:, 2:3].unsqueeze(1) + z_bottom + local_z

        target_positions = torch.cat([xy, z_abs], dim=-1)

        # ==================================================================
        # 5) Set mask and store results
        # ==================================================================
        idx_e = torch.arange(E_slots, device=dev).unsqueeze(0)
        cnts = chosen_counts.unsqueeze(1)
        exists_mask = idx_e < cnts

        target_positions = torch.where(exists_mask.unsqueeze(-1), target_positions, torch.zeros_like(target_positions))

        # Store results
        self.target_positions[env_ids] = target_positions
        self.target_center[env_ids] = centers_3d
        self.target_exists_mask[env_ids] = exists_mask

    def _setup_scene(self):
        self.robots = {}
        # Formation positions will be set during reset, use default positions for setup
        for i, agent in enumerate(self.cfg.possible_agents):
            init_pos = (0.0, 0.0, 1.0)  # Default position, will be overridden in reset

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

        # Clone, filter, and replicate
        self.scene.clone_environments(copy_from_source=False)

        # Add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _hit_detection(self):
        """检测无人机是否到达其分配的目标点（goal），参考L_M_interception_swarm_distributed的命中检测逻辑"""
        # 重置本步新冻结标志
        self._newly_frozen_drones[:] = False
        self._newly_frozen_targets[:] = False

        # 检查每个无人机是否到达其分配的目标点（target）
        # 这类似于L_M_interception_swarm_distributed中无人机拦截敌机的逻辑
        for i, agent in enumerate(self.possible_agents):
            dist_to_target = torch.linalg.norm(self.drone_targets[agent] - self.robots[agent].data.root_pos_w, dim=1)
            hit_radius = getattr(self.cfg, 'hit_radius', self.success_dist_thr)
            hit_mask = (dist_to_target < hit_radius) & (~self.drone_frozen[:, i])

            if hit_mask.any():
                # 冻结无人机（类似于拦截成功的无人机）
                self.drone_frozen[:, i] |= hit_mask
                self._newly_frozen_drones[:, i] |= hit_mask

                # 同时冻结对应的目标（类似于被拦截的敌机）
                self.target_frozen[:, i] |= hit_mask
                self._newly_frozen_targets[:, i] |= hit_mask

    # -----------main control loop-----------
    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        # TODO: Where would it make more sense to place ⬇️?
        self.reset_history_buffer[:] = False

        for agent in self.possible_agents:
            self.a_xy_desired_normalized[agent] = actions[agent].clone().clamp(-self.cfg.clip_action, self.cfg.clip_action) / self.cfg.clip_action
            a_xy_desired = self.a_xy_desired_normalized[agent] * self.cfg.a_max[agent]
            norm_xy = torch.norm(a_xy_desired, dim=1, keepdim=True)
            clip_scale = torch.clamp(norm_xy / self.cfg.a_max[agent], min=1.0)
            self.a_desired[agent][:, :2] = a_xy_desired / clip_scale

    def _apply_action(self) -> None:
        prev_v_desired, a_after_v_clip = {}, {}
        for agent in self.possible_agents:
            # Low-pass filtering acceleration cmd
            self.a_desired_smoothed[agent] = self.lowpass_filter_alpha * self.a_desired[agent] + (1.0 - self.lowpass_filter_alpha) * self.prev_a_desired[agent]
            self.prev_a_desired[agent] = self.a_desired_smoothed[agent].clone()

            # Clip velocity cmd
            prev_v_desired[agent] = self.v_desired[agent].clone()
            self.v_desired[agent][:, :2] += self.a_desired_smoothed[agent][:, :2] * self.physics_dt
            speed_xy = torch.norm(self.v_desired[agent][:, :2], dim=1, keepdim=True)
            clip_scale = torch.clamp(speed_xy / self.cfg.v_max[agent], min=1.0)
            self.v_desired[agent][:, :2] /= clip_scale

            # Update acceleration cmd after velocity clipping
            a_after_v_clip[agent] = (self.v_desired[agent] - prev_v_desired[agent]) / self.physics_dt

            self.p_desired[agent][:, :2] += prev_v_desired[agent][:, :2] * self.physics_dt + 0.5 * a_after_v_clip[agent][:, :2] * self.physics_dt**2

        get_control_idx = (self.control_counter % self.cfg.control_decimation == 0).nonzero(as_tuple=False).squeeze(-1)
        if len(get_control_idx) > 0:
            start = time.perf_counter()

            # Parallel calculation of low-level control for all drones
            root_state_w_all = [self.robots[agent].data.root_state_w[get_control_idx] for agent in self.possible_agents]
            root_state_w_all = torch.cat(root_state_w_all, dim=0)
            state_desired_all = []
            for i, agent in enumerate(self.possible_agents):
                # 获取当前无人机状态用于悬停
                current_pos = self.robots[agent].data.root_pos_w[get_control_idx]
                current_vel = self.robots[agent].data.root_lin_vel_w[get_control_idx]
                current_yaw = self.yaw_desired[agent][get_control_idx]
                current_yaw_dot = self.yaw_dot_desired[agent][get_control_idx]

                # 冻结的无人机保持当前位置、零速度、零加速度、零角加速度
                frozen_mask = self.drone_frozen[get_control_idx, i]
                p_desired_frozen = torch.where(frozen_mask.unsqueeze(-1), current_pos, self.p_desired[agent][get_control_idx])
                v_desired_frozen = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(current_vel), self.v_desired[agent][get_control_idx])
                a_desired_frozen = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(a_after_v_clip[agent][get_control_idx]), a_after_v_clip[agent][get_control_idx])
                j_desired_frozen = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(self.j_desired[agent][get_control_idx]), self.j_desired[agent][get_control_idx])
                yaw_dot_desired_frozen = torch.where(frozen_mask, torch.zeros_like(current_yaw_dot), self.yaw_dot_desired[agent][get_control_idx])

                # Concatenate into full-state command
                state_desired = torch.cat(
                    (
                        p_desired_frozen,
                        v_desired_frozen,
                        a_desired_frozen,
                        j_desired_frozen,
                        current_yaw,  # 冻结时保持当前yaw
                        yaw_dot_desired_frozen,
                    ),
                    dim=1,
                )
                state_desired_all.append(state_desired)
            state_desired_all = torch.cat(state_desired_all, dim=0)

            # Compute low-level control
            a_desired_total_all, _thrust_desired_all, q_desired_all, w_desired_all, m_desired_all = self.controller.get_control(
                root_state_w_all, state_desired_all, self.env_ids_to_ctrl_ids(get_control_idx)
            )

            # Converting 1-dim thrust cmd to force cmd in 3-dim body frame
            num_get_ctrl_envs = len(get_control_idx)
            thrust_desired_all = torch.cat((torch.zeros(self.cfg.num_drones * num_get_ctrl_envs, 2, device=self.device), _thrust_desired_all.unsqueeze(1)), dim=1)

            # Split the parallel computing result among each drone
            a_chunks = torch.split(a_desired_total_all, num_get_ctrl_envs, dim=0)
            thrust_chunks = torch.split(thrust_desired_all, num_get_ctrl_envs, dim=0)
            q_chunks = torch.split(q_desired_all, num_get_ctrl_envs, dim=0)
            w_chunks = torch.split(w_desired_all, num_get_ctrl_envs, dim=0)
            m_chunks = torch.split(m_desired_all, num_get_ctrl_envs, dim=0)

            for i, agent in enumerate(self.possible_agents):
                self.a_desired_total[agent][get_control_idx] = a_chunks[i]
                self.thrust_desired[agent][get_control_idx] = thrust_chunks[i]
                self.q_desired[agent][get_control_idx] = q_chunks[i]
                self.w_desired[agent][get_control_idx] = w_chunks[i]
                self.m_desired[agent][get_control_idx] = m_chunks[i]

            end = time.perf_counter()
            logger.debug(f"get_control for all drones takes {end - start:.5f}s")

            self.control_counter[get_control_idx] = 0
        self.control_counter += 1

        # for ros debug
        # self._publish_debug_signals()

        for agent in self.possible_agents:
            # Artificial delay for ideal force and torque control
            delayed_thrust = self.thrust_buffer[agent].popleft()
            delayed_m = self.m_buffer[agent].popleft()
            self.thrust_buffer[agent].append(self.thrust_desired[agent].clone())
            self.m_buffer[agent].append(self.m_desired[agent].clone())
            self.robots[agent].set_external_force_and_torque(delayed_thrust.unsqueeze(1), delayed_m.unsqueeze(1), body_ids=self.body_ids[agent])

        # target velocities update (frozen targets don't move)
        frozen_target_mask = self.target_frozen.unsqueeze(-1).float()  # [N, M, 1]
        effective_velocities = self.target_velocities * (1.0 - frozen_target_mask)  # 冻结的目标速度为0
        self.target_positions = self.target_positions + effective_velocities * self.physics_dt

        # Update target cluster center based on moving targets
        self._refresh_target_cache()

        # Hit detection and freezing
        self._hit_detection()

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        rewards = {}

        mutual_collision_avoidance_reward = {agent: torch.zeros(self.num_envs, device=self.device) for agent in self.possible_agents}
        for i, agent in enumerate(self.possible_agents):
            for j, _ in enumerate(self.possible_agents):
                if i == j:
                    continue

                dist_btw_drones = torch.linalg.norm(self.relative_positions_w[i][j], dim=1)

                # collision_penalty = 1.0 / (1.0 + torch.exp(77.0 * (dist_btw_drones - self.cfg.safe_dist)))
                collision_penalty = torch.where(
                    dist_btw_drones < self.cfg.safe_dist,
                    torch.exp(self.cfg.mutual_collision_avoidance_reward_scale * (self.cfg.safe_dist - dist_btw_drones)) - 1.0,
                    torch.zeros(self.num_envs, device=self.device),
                )
                mutual_collision_avoidance_reward[agent] -= collision_penalty

        for agent in self.possible_agents:
            agent_idx = self.possible_agents.index(agent)
            drone_active = ~self.drone_frozen[:, agent_idx]  # 活跃的无人机才参与奖励计算

            dist_to_target = torch.linalg.norm(self.drone_targets[agent] - self.robots[agent].data.root_pos_w, dim=1)
            approaching_target_reward = self.prev_dist_to_targets[agent] - dist_to_target
            self.prev_dist_to_targets[agent] = dist_to_target

            success_i = self._newly_frozen_drones[:, agent_idx]  # 本步新命中的无人机
            # Additional reward when the drone intercepts its target
            hit_reward = torch.where(success_i, torch.ones(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device))

            # death penalty
            death_reward = -torch.where(self.died[agent], torch.ones(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device))

            # Centroid approach incremental reward
            dist_to_centroid_now = torch.linalg.norm(self.target_center - self.robots[agent].data.root_pos_w, dim=1)
            delta_dist_centroid = self.prev_dist_centroid[:, agent_idx] - dist_to_centroid_now
            self.prev_dist_centroid[:, agent_idx] = dist_to_centroid_now
            centroid_approach_reward = delta_dist_centroid

            # only apply rewards to active drones
            approaching_target_reward = torch.where(drone_active, approaching_target_reward, torch.zeros_like(approaching_target_reward))
            hit_reward = torch.where(drone_active, hit_reward, torch.zeros_like(hit_reward))
            death_reward = torch.where(drone_active, death_reward, torch.zeros_like(death_reward))
            centroid_approach_reward = torch.where(drone_active, centroid_approach_reward, torch.zeros_like(centroid_approach_reward))

            ### ============= Smoothing ============= ###
            ang_vel_reward = -torch.linalg.norm(self.robots[agent].data.root_ang_vel_w, dim=1)
            action_norm_reward = -torch.linalg.norm(self.a_xy_desired_normalized[agent], dim=1)
            action_norm_near_goal_reward = torch.where(
                success_i, -torch.linalg.norm(self.a_xy_desired_normalized[agent], dim=1), torch.zeros(self.num_envs, device=self.device)
            )
            action_diff_reward = -torch.linalg.norm(self.a_xy_desired_normalized[agent] - self.prev_a_xy_desired_normalized[agent], dim=1)
            self.prev_a_xy_desired_normalized[agent] = self.a_xy_desired_normalized[agent].clone()

            # only apply smoothing rewards to active drones
            ang_vel_reward = torch.where(drone_active, ang_vel_reward, torch.zeros_like(ang_vel_reward))
            action_norm_reward = torch.where(drone_active, action_norm_reward, torch.zeros_like(action_norm_reward))
            action_norm_near_goal_reward = torch.where(drone_active, action_norm_near_goal_reward, torch.zeros_like(action_norm_near_goal_reward))
            action_diff_reward = torch.where(drone_active, action_diff_reward, torch.zeros_like(action_diff_reward))

            reward = {
                "meaning_to_live": torch.ones(self.num_envs, device=self.device) * self.cfg.to_live_reward_weight * self.step_dt,
                "approaching_target": approaching_target_reward * self.cfg.approaching_target_reward_weight * self.step_dt,
                "death_penalty": death_reward * self.cfg.death_penalty_weight,
                "mutual_collision_avoidance": mutual_collision_avoidance_reward[agent] * self.cfg.mutual_collision_avoidance_reward_weight * self.step_dt,
                "centroid_approach": centroid_approach_reward * self.cfg.centroid_approach_reward_weight * self.step_dt,
                "hit": hit_reward * self.cfg.hit_reward_weight * self.step_dt,
                "ang_vel_penalty": ang_vel_reward * self.cfg.ang_vel_penalty_weight * self.step_dt,
                "action_norm_penalty": action_norm_reward * self.cfg.action_norm_penalty_weight * self.step_dt,
                "action_norm_near_target_penalty": action_norm_near_goal_reward * self.cfg.action_norm_near_target_penalty_weight * self.step_dt,
                "action_diff_penalty": action_diff_reward * self.cfg.action_diff_penalty_weight * self.step_dt,
            }

            # Logging
            for key, value in reward.items():
                if key in self.episode_sums:
                    self.episode_sums[key] += value / self.cfg.num_drones
                else:
                    self.episode_sums[key] = value / self.cfg.num_drones

            reward = torch.sum(torch.stack(list(reward.values())), dim=0)

            rewards[agent] = reward
        return rewards

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        died_unified = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for agent in self.possible_agents:

            z_exceed_bounds = torch.logical_or(self.robots[agent].data.root_link_pos_w[:, 2] < 0.9, self.robots[agent].data.root_link_pos_w[:, 2] > 3.5)
            ang_between_z_body_and_z_world = torch.rad2deg(quat_to_ang_between_z_body_and_z_world(self.robots[agent].data.root_link_quat_w))
            self.died[agent] = torch.logical_or(z_exceed_bounds, ang_between_z_body_and_z_world > 80.0)

            x_exceed_bounds = torch.logical_or(
                self.robots[agent].data.root_link_pos_w[:, 0] - self.terrain.env_origins[:, 0] < -self.cfg.flight_range,
                self.robots[agent].data.root_link_pos_w[:, 0] - self.terrain.env_origins[:, 0] > self.cfg.flight_range,
            )
            y_exceed_bounds = torch.logical_or(
                self.robots[agent].data.root_link_pos_w[:, 1] - self.terrain.env_origins[:, 1] < -self.cfg.flight_range,
                self.robots[agent].data.root_link_pos_w[:, 1] - self.terrain.env_origins[:, 1] > self.cfg.flight_range,
            )
            self.died[agent] = torch.logical_or(self.died[agent], torch.logical_or(x_exceed_bounds, y_exceed_bounds))

            died_unified = torch.logical_or(died_unified, self.died[agent])

        # Update relative positions, detecting collisions along the way
        for i, agent_i in enumerate(self.possible_agents):
            for j, agent_j in enumerate(self.possible_agents):
                if i == j:
                    continue
                self.relative_positions_w[i][j] = self.robots[agent_j].data.root_pos_w - self.robots[agent_i].data.root_pos_w

                collision = torch.linalg.norm(self.relative_positions_w[i][j], dim=1) < self.cfg.collide_dist
                self.died[agent_i] = torch.logical_or(self.died[agent_i], collision)
            died_unified = torch.logical_or(died_unified, self.died[agent_i])

        # Check if target center has reached origin
        target_center_at_origin = torch.linalg.norm(self.target_center, dim=1) < 0.1
        terminated = torch.logical_or(died_unified, target_center_at_origin)

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return {agent: terminated for agent in self.cfg.possible_agents}, {agent: time_out for agent in self.cfg.possible_agents}

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robots["drone_0"]._ALL_INDICES

        # Initialize target goal for new environments
        if not hasattr(self, '_target_center_initialized') or not self._target_center_initialized:
            self._rebuild_target_center()
            self._target_center_initialized = True

        # Logging
        extras = dict()
        for key in self.episode_sums.keys():
            episodic_sum_avg = torch.mean(self.episode_sums[key][env_ids])
            extras["Mean_Epi_Reward_of_Reset_Envs/" + key] = episodic_sum_avg
            self.episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)

        # Reset freezing states
        self.drone_frozen[env_ids] = False
        self.target_frozen[env_ids] = False
        self._newly_frozen_drones[env_ids] = False
        self._newly_frozen_targets[env_ids] = False

        for agent in self.possible_agents:
            self.robots[agent].reset(env_ids)

        super()._reset_idx(env_ids)
        if self.num_envs > 13 and len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

        # All envs use migration mission (mission_0)
        self.env_mission_ids[env_ids] = 0
        mission_0_ids = env_ids  # All envs are mission_0

        self.success_dist_thr[mission_0_ids] = self.cfg.success_distance_threshold * self.cfg.num_drones / 1.414

        ### ============= Reset robot state and specify goal ============= ###
        start = time.perf_counter()
        # Generate target cluster using dedicated function (similar to enemy generation)
        if len(mission_0_ids) > 0:
            # Spawn targets using dedicated function
            self._spawn_targets(mission_0_ids)

            # Update individual drone targets
            for i, agent in enumerate(self.possible_agents):
                self.drone_targets[agent][mission_0_ids] = self.target_positions[mission_0_ids, i]

            # Store for compatibility
            self.unified_target_xy[mission_0_ids] = self.target_center[mission_0_ids, :2]

        end = time.perf_counter()
        logger.debug(f"Random search for initial and goal positions takes {end - start:.5f}s")

        # Calculate drone formation positions (staggered 3D formation similar to L_M_interception_swarm_distributed)
        dev = self.device
        dtype = torch.float32
        N = len(env_ids)
        origins = self.terrain.env_origins[env_ids]

        # Calculate face direction toward target center (from origin to centroid)
        target_centers = self.target_center[env_ids]  # [N, 3]
        axis_xy = target_centers[:, :2] - origins[:, :2]  # [N, 2] from origin to centroid
        norm_xy = torch.linalg.norm(axis_xy, dim=-1, keepdim=True).clamp_min(1e-6)
        axis_xy_unit = axis_xy / norm_xy  # [N, 2] unit vector from origin to centroid
        f_hat = axis_xy_unit  # [N, 2] Forward direction (toward centroid)
        r_hat = torch.stack([-f_hat[..., 1], f_hat[..., 0]], dim=-1)  # [N, 2] Right direction

        # Formation parameters
        agents_per_row = self.cfg.agents_per_row
        lat_spacing = self.cfg.lat_spacing
        row_spacing = self.cfg.row_spacing
        row_height_diff = self.cfg.row_height_diff
        base_altitude = self.cfg.base_altitude

        # Calculate local positions for each drone
        agent_idxs = torch.arange(self.cfg.num_drones, device=dev, dtype=dtype)
        row_idxs = (agent_idxs // agents_per_row).to(dtype)  # [M] Which row (0, 1, 2...)

        # Longitudinal position (X_local): extend backward along -f_hat direction (toward origin)
        x_local = -row_idxs * row_spacing

        # Lateral position (Y_local): symmetric staggered arrangement
        row_start = row_idxs * agents_per_row  # [M] start index of each row
        local_idx_in_row = agent_idxs - row_start  # [M] local index within row (0,1,2,...)

        # For each row, arrange agents symmetrically: even indices positive, odd indices negative
        is_even = (local_idx_in_row % 2 == 0)
        pos_indices = torch.where(
            is_even,
            local_idx_in_row // 2,  # even: 0, 1, 2, ...
            -(local_idx_in_row + 1) // 2  # odd: -1, -2, -3, ...
        ).to(dtype)

        # Convert to actual lateral coordinates
        y_local = pos_indices * lat_spacing

        # Staggering: odd rows shifted by half lateral spacing for denser formation
        stagger_shift = (row_idxs % 2) * (lat_spacing / 2.0)
        y_local = y_local + stagger_shift

        # Height (Z_local): step up with each row for 3D formation
        z_local = base_altitude + row_idxs * row_height_diff

        # Convert to world coordinates [N, M, 3]
        x_expand = x_local.view(1, -1, 1)  # [1, M, 1]
        y_expand = y_local.view(1, -1, 1)  # [1, M, 1]
        f_expand = f_hat.unsqueeze(1)      # [N, 1, 2]
        r_expand = r_hat.unsqueeze(1)      # [N, 1, 2]

        # XY positions = origin + X_local * f_hat + Y_local * r_hat
        offsets_xy = x_expand * f_expand + y_expand * r_expand  # [N, M, 2]
        formation_xy = origins[:, :2].unsqueeze(1) + offsets_xy   # [N, M, 2]
        formation_z = origins[:, 2:3].unsqueeze(1) + z_local.view(1, -1, 1)  # [N, M, 1]

        formation_positions = torch.cat([formation_xy, formation_z], dim=-1)  # [N, M, 3]

        # Initialize drone orientations to face target centroid
        centroid = self.target_center[env_ids]  # [N, 3] target centroid

        for i, agent in enumerate(self.possible_agents):
            init_state = self.robots[agent].data.default_root_state.clone()

            # Use formation positions instead of simple line
            init_state[env_ids, :3] = formation_positions[:, i, :]  # [N, 3]

            # Update drone targets to match target positions (already set by _spawn_targets)
            # self.drone_targets[agent][env_ids] = self.target_positions[env_ids, i]

            init_state[env_ids, 2] = float(self.cfg.flight_altitude)
            init_state[env_ids, :3] += self.terrain.env_origins[env_ids]

            # Set orientation to face the target centroid (like in L_M_interception_swarm_distributed)
            drone_positions = init_state[env_ids, :3]  # [N, 3]

            # Calculate direction vector from drone to centroid
            direction_vec = centroid - drone_positions  # [N, 3]

            # Calculate yaw angle (angle in XY plane toward centroid)
            yaw = torch.atan2(direction_vec[:, 1], direction_vec[:, 0])  # [N]

            # Normalize yaw to [-pi, pi]
            yaw = ((yaw + math.pi) % (2.0 * math.pi)) - math.pi

            # Calculate pitch (elevation angle)
            d_norm = torch.linalg.norm(direction_vec, dim=-1, keepdim=True).clamp_min(1e-9)
            sin_pitch = (direction_vec[:, 2] / d_norm.squeeze(-1)).clamp(-1.0+1e-6, 1.0-1e-6)
            pitch = torch.asin(sin_pitch)

            # Convert yaw and pitch to quaternion (Z-Y-X order: yaw -> pitch -> roll=0)
            cy = torch.cos(yaw * 0.5)
            sy = torch.sin(yaw * 0.5)
            cp = torch.cos(pitch * 0.5)
            sp = torch.sin(pitch * 0.5)
            cr = torch.cos(torch.zeros_like(yaw) * 0.5)  # roll = 0
            sr = torch.sin(torch.zeros_like(yaw) * 0.5)

            qw = cr * cp * cy + sr * sp * sy
            qx = sr * cp * cy - cr * sp * sy
            qy = cr * sp * cy + sr * cp * sy
            qz = cr * cp * sy - sr * sp * cy

            # Set the quaternion in init_state
            init_state[env_ids, 3] = qw  # w
            init_state[env_ids, 4] = qx  # x
            init_state[env_ids, 5] = qy  # y
            init_state[env_ids, 6] = qz  # z

            self.robots[agent].write_root_pose_to_sim(init_state[env_ids, :7], env_ids)
            self.robots[agent].write_root_velocity_to_sim(init_state[env_ids, 7:], env_ids)
            self.robots[agent].write_joint_state_to_sim(
                self.robots[agent].data.default_joint_pos[env_ids], self.robots[agent].data.default_joint_vel[env_ids], None, env_ids
            )

            self.drone_targets[agent][env_ids, 2] = float(self.cfg.flight_altitude)
            self.drone_targets[agent][env_ids] += self.terrain.env_origins[env_ids]
            self.reset_target_timer[agent][env_ids] = 0.0

            self.p_desired[agent][env_ids] = self.robots[agent].data.root_pos_w[env_ids].clone()
            self.v_desired[agent][env_ids] = torch.zeros_like(self.v_desired[agent][env_ids])
            self.prev_a_desired[agent][env_ids] = torch.zeros_like(self.prev_a_desired[agent][env_ids])

            self.a_desired_total[agent][env_ids] = torch.zeros_like(self.a_desired_total[agent][env_ids])
            self.thrust_desired[agent][env_ids] = torch.zeros_like(self.thrust_desired[agent][env_ids])
            self.q_desired[agent][env_ids] = torch.zeros_like(self.q_desired[agent][env_ids])
            self.w_desired[agent][env_ids] = torch.zeros_like(self.w_desired[agent][env_ids])
            self.m_desired[agent][env_ids] = torch.zeros_like(self.m_desired[agent][env_ids])

            for t in self.thrust_buffer[agent]:
                t[env_ids] = torch.zeros_like(t[env_ids])
            for m in self.m_buffer[agent]:
                m[env_ids] = torch.zeros_like(m[env_ids])

            self.a_xy_desired_normalized[agent][env_ids] = torch.zeros_like(self.a_xy_desired_normalized[agent][env_ids])
            self.prev_a_xy_desired_normalized[agent][env_ids] = torch.zeros_like(self.prev_a_xy_desired_normalized[agent][env_ids])

            self.prev_dist_to_targets[agent][env_ids] = torch.linalg.norm(self.drone_targets[agent][env_ids] - self.robots[agent].data.root_pos_w[env_ids], dim=1)

        # Reset centroid distance tracking for new rewards
        for i, agent in enumerate(self.possible_agents):
            self.prev_dist_centroid[env_ids, i] = torch.linalg.norm(self.target_center[env_ids] - self.robots[agent].data.root_pos_w[env_ids], dim=1)

        # Set target initial velocities to move toward origin (similar to enemy initialization in L_M_interception_swarm_distributed)
        if len(env_ids) > 0:
            # Calculate direction from target center to origin
            origins = self.terrain.env_origins[env_ids]  # [N, 3]
            target_centers = self.target_center[env_ids]  # [N, 3]
            axis_xy = target_centers[:, :2] - origins[:, :2]  # [N, 2] from origin to centroid
            norm_xy = torch.linalg.norm(axis_xy, dim=-1, keepdim=True).clamp_min(1e-6)
            axis_xy_unit = axis_xy / norm_xy  # [N, 2] unit vector from origin to centroid

            # Create level flight direction (toward origin, Z=0)
            axis_level = torch.cat([axis_xy_unit, torch.zeros_like(target_centers[:, 2:3])], dim=-1)  # [N, 3]
            v_dir0 = (-axis_level).unsqueeze(1).expand(-1, self.cfg.num_drones, -1)  # [N, M, 3] toward origin
            target_vel0 = v_dir0 * float(self.cfg.target_speed)  # [N, M, 3]

            # Set target velocities (only for active targets)
            self.target_velocities[env_ids] = target_vel0 * self.target_exists_mask[env_ids].unsqueeze(-1).float()

        self.controller.reset(self.env_ids_to_ctrl_ids(env_ids))
        self.control_counter[env_ids] = 0
        # Most (but only most) of the time self.reset_history_buffer is equal to self.reset_buf
        self.reset_history_buffer[env_ids] = True
        self.scroll_counter[env_ids] = 0

        # Update relative positions
        for i, agent_i in enumerate(self.possible_agents):
            for j, agent_j in enumerate(self.possible_agents):
                if i == j:
                    continue
                self.relative_positions_w[i][j][env_ids] = self.robots[agent_j].data.root_pos_w[env_ids] - self.robots[agent_i].data.root_pos_w[env_ids]

            self.last_observable_relative_positions[agent_i][env_ids] = torch.zeros_like(self.last_observable_relative_positions[agent_i][env_ids])

    def _get_observations(self) -> dict[str, torch.Tensor]:
        start = time.perf_counter()
        curr_observations = {}
        for i, agent_i in enumerate(self.possible_agents):
            drone_active = ~self.drone_frozen[:, i]  # 活跃的无人机才有有效观测
            body2target_w = self.drone_targets[agent_i] - self.robots[agent_i].data.root_pos_w

            relative_positions_with_observability = []
            for j, _ in enumerate(self.possible_agents):
                if i == j:
                    continue

                relative_positions_w = self.relative_positions_w[i][j].clone()
                distances = torch.linalg.norm(relative_positions_w, dim=1)
                observability_mask = torch.ones_like(distances)

                # Discard relative observations exceeding maximum visible distance
                mask_far = distances > self.cfg.max_visible_distance
                relative_positions_w[mask_far] = 0.0
                observability_mask[mask_far] = 0.0

                # Discard relative observations exceeding maximum elevation field of view
                sin_max = math.sin(math.radians(self.cfg.max_angle_of_view))
                relative_positions_b = quat_apply(quat_inv(self.robots[agent_i].data.root_link_quat_w), relative_positions_w)
                abs_rel_pos_z_b = relative_positions_b[:, 2].abs()
                mask_invisible = (abs_rel_pos_z_b / distances) > sin_max
                relative_positions_w[mask_invisible] = 0.0
                observability_mask[mask_invisible] = 0.0

                # Domain randomization
                if self.cfg.enable_domain_randomization:
                    mask_observable = ~mask_far & ~mask_invisible
                    if mask_observable.any():
                        rel_pos = relative_positions_w[mask_observable]
                        dist = distances[mask_observable]

                        # Apply a gradually increasing noise to the distance as it grows
                        std_dist = (dist / self.cfg.max_visible_distance) * self.cfg.max_dist_noise_std
                        noise_dist = torch.randn_like(dist) * std_dist
                        dist_noisy = (dist + noise_dist).clamp_min(0.0)

                        # Similarly apply noise to the bearing in spherical coordinates
                        x, y, z = rel_pos[:, 0], rel_pos[:, 1], rel_pos[:, 2]
                        az = torch.atan2(y, x)  # Azimuth angle
                        el = torch.atan2(z, torch.sqrt(x**2 + y**2))  # Elevation angle
                        std_bearing = (dist / self.cfg.max_visible_distance) * self.cfg.max_bearing_noise_std
                        noise_az = torch.randn_like(az) * std_bearing
                        noise_el = torch.randn_like(el) * std_bearing
                        az_noisy = az + noise_az
                        el_noisy = el + noise_el

                        # Spherical to Cartesian coordinates
                        rel_pos_noisy = torch.stack(
                            [
                                dist_noisy * torch.cos(el_noisy) * torch.cos(az_noisy),
                                dist_noisy * torch.cos(el_noisy) * torch.sin(az_noisy),
                                dist_noisy * torch.sin(el_noisy),
                            ],
                            dim=1,
                        )

                        # Randomly drop relative observations
                        rand = torch.rand_like(dist)
                        keep_mask = rand > self.cfg.drop_prob
                        relative_positions_w[mask_observable] = torch.where(keep_mask.unsqueeze(-1), rel_pos_noisy, torch.zeros_like(rel_pos_noisy))
                        observability_mask[mask_observable] = keep_mask.float()

                relative_positions_with_observability.append(torch.cat([relative_positions_w, observability_mask.unsqueeze(-1)], dim=1))
            self.relative_positions_with_observability[agent_i] = torch.cat(relative_positions_with_observability, dim=1)

            # 冻结的无人机观测置为0
            obs_components = [
                self.a_xy_desired_normalized[agent_i].clone(),
                body2target_w[:, :2].clone(),
                self.robots[agent_i].data.root_lin_vel_w[:, :2].clone(),
                self.relative_positions_with_observability[agent_i].clone(),
            ]

            # 对每个观测组件应用冻结遮罩
            obs_components_masked = []
            for component in obs_components:
                masked_component = torch.where(drone_active.unsqueeze(-1).expand_as(component),
                                               component, torch.zeros_like(component))
                obs_components_masked.append(masked_component)

            obs = torch.cat(obs_components_masked, dim=1)
            curr_observations[agent_i] = obs
        end = time.perf_counter()
        logger.debug(f"Generating observations takes {end - start:.5f}s")

        # Scroll or reset (fill in the first frame) the observation buffer
        start = time.perf_counter()
        stacked_observations = {}
        reset_idx = self.reset_history_buffer
        dont_reset_idx = ~self.reset_history_buffer
        for agent in self.cfg.possible_agents:
            buf = self.observation_buffer[agent]

            if reset_idx.any():
                # Reset the buffer by filling in the first observation
                curr_observation = curr_observations[agent].unsqueeze(0)
                buf[:, reset_idx] = curr_observation[:, reset_idx].repeat(self.cfg.history_length, 1, 1)

            if dont_reset_idx.any():
                # Update the final frame of the buffer with the latest observation
                buf[-1, dont_reset_idx] = curr_observations[agent][dont_reset_idx]

            # Record the lateset observable relative positions since the previous scrolling of the buffer
            rel_pos = self.relative_positions_with_observability[agent]
            last_observable_rel_pos = self.last_observable_relative_positions[agent]
            for j in range(self.cfg.num_drones - 1):
                rel_pos_j = rel_pos[:, 4 * j : 4 * (j + 1)]
                last_observable_rel_pos_j = last_observable_rel_pos[:, 4 * j : 4 * (j + 1)]

                # Identify observable relative positions
                mask = rel_pos_j[:, -1] == 1.0
                last_observable_rel_pos_j[mask] = rel_pos_j[mask].clone()

        scroll_buffer_idx = (self.scroll_counter % self.cfg.history_buffer_scroll_decimation == 0) & dont_reset_idx
        self_obs_dim = int(self.cfg.self_observation_dim)
        if scroll_buffer_idx.any():

            for agent in self.cfg.possible_agents:
                buf = self.observation_buffer[agent]

                # Scroll the buffer
                buf[:-1, scroll_buffer_idx] = buf[1:, scroll_buffer_idx].clone()

                # Fill the penultimate frame of the buffer with the lateset observable relative positions since the previous scrolling
                # (Because the latest relative positions might not be observable and rel pos obs is precious
                buf[-2, scroll_buffer_idx, self_obs_dim:] = self.last_observable_relative_positions[agent][scroll_buffer_idx].clone()
                self.last_observable_relative_positions[agent][scroll_buffer_idx] = torch.zeros_like(self.last_observable_relative_positions[agent][scroll_buffer_idx])

            self.scroll_counter[scroll_buffer_idx] = 0
        self.scroll_counter += 1

        for agent in self.cfg.possible_agents:
            buf = self.observation_buffer[agent]
            stacked_observations[agent] = buf.permute(1, 0, 2).reshape(self.num_envs, -1)
        end = time.perf_counter()
        logger.debug(f"Scrolling observation buffer takes {end - start:.5f}s")
        return stacked_observations

    def _get_states(self):
        curr_state = []
        for agent in self.possible_agents:
            body2goal_w = self.drone_targets[agent] - self.robots[agent].data.root_pos_w
            curr_state.extend(
                [
                    self.robots[agent].data.root_pos_w - self.terrain.env_origins,
                    body2goal_w,
                    self.robots[agent].data.root_quat_w.clone(),
                    self.robots[agent].data.root_vel_w.clone(),
                ]
            )
        curr_state = torch.cat(curr_state, dim=1)

        # Scroll or reset (fill in the first frame) the state buffer
        buf = self.state_buffer
        if self.reset_history_buffer.any():
            curr_state_ = curr_state.unsqueeze(0)
            buf[:, self.reset_history_buffer] = curr_state_[:, self.reset_history_buffer].repeat(self.cfg.history_length, 1, 1)

        scroll_buffer = ~self.reset_history_buffer
        if scroll_buffer.any():
            buf[:-1, scroll_buffer] = buf[1:, scroll_buffer].clone()
            buf[-1, scroll_buffer] = curr_state[scroll_buffer]

        stacked_state = buf.permute(1, 0, 2).reshape(self.num_envs, -1)
        return stacked_state

    # -----------main control loop-----------

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if self.cfg.debug_vis_target:
                if not hasattr(self, "goal_visualizers"):
                    # Create visualizers for all target positions
                    marker_cfg = SPHERE_MARKER_CFG.copy()
                    # Set sphere radius to hit_radius
                    if hasattr(marker_cfg.markers["sphere"], "radius"):
                        marker_cfg.markers["sphere"].radius = float(self.cfg.hit_radius)
                    else:
                        s = 2.0 * float(self.cfg.hit_radius)
                        if hasattr(marker_cfg.markers["sphere"], "scale"):
                            marker_cfg.markers["sphere"].scale = (s, s, s)
                    marker_cfg.markers["sphere"].visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0))
                    marker_cfg.prim_path = "/Visuals/Command/goals"
                    self.goal_visualizers = VisualizationMarkers(marker_cfg)
                    self.goal_visualizers.set_visibility(True)

            if self.cfg.debug_vis_collide_dist:
                if not hasattr(self, "collide_dist_visualizers"):
                    self.collide_dist_visualizers = {}
                    for i, agent in enumerate(self.possible_agents):
                        marker_cfg = VisualizationMarkersCfg(
                            prim_path=f"/Visuals/collide_dist_{i}",
                            markers={
                                "cylinder": sim_utils.CylinderCfg(
                                    radius=self.cfg.collide_dist / 2,
                                    height=0.005,
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.01, 0.01), roughness=0.0),
                                )
                            },
                        )
                        self.collide_dist_visualizers[agent] = VisualizationMarkers(marker_cfg)
                        self.collide_dist_visualizers[agent].set_visibility(True)

            if self.cfg.debug_vis_rel_pos:
                if not hasattr(self, "rel_pos_visualizers"):
                    self.num_vis_point = 13
                    self.vis_reset_interval = 3.0
                    self.last_reset_time = 0.0

                    self.selected_vis_agent = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
                    num_neighbors = len(self.possible_agents) - 1

                    self.rel_pos_visualizers = {}
                    for j in range(num_neighbors):
                        self.rel_pos_visualizers[j] = []
                        for p in range(self.num_vis_point):
                            marker_cfg = VisualizationMarkersCfg(
                                prim_path=f"/Visuals/rel_loc_{j}_{p}",
                                markers={"sphere": sim_utils.SphereCfg(radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.01, 0.01, 1.0)))},
                            )
                            self.rel_pos_visualizers[j].append(VisualizationMarkers(marker_cfg))
                            self.rel_pos_visualizers[j][p].set_visibility(True)

    def _debug_vis_callback(self, event):
        if hasattr(self, "goal_visualizers"):
            # Visualize all target positions
            target_pos_flat = self.target_positions.reshape(-1, 3)
            exists_flat = self.target_exists_mask.reshape(-1)
            if exists_flat.any():
                self.goal_visualizers.visualize(translations=target_pos_flat[exists_flat])
            else:
                self.goal_visualizers.visualize(translations=torch.empty(0, 3, device=self.device))

        if hasattr(self, "collide_dist_visualizers"):
            for agent in self.possible_agents:
                t = self.robots[agent].data.root_pos_w.clone()
                t[:, 2] -= 0.077
                self.collide_dist_visualizers[agent].visualize(translations=t)

        if hasattr(self, "rel_pos_visualizers"):
            t = self.common_step_counter * self.step_dt

            if t - self.last_reset_time > self.vis_reset_interval:
                self.last_reset_time = t
                self.selected_vis_agent = torch.randint(0, len(self.possible_agents), (self.num_envs,), device=self.device)

            rel_obs_list = []
            for agent in self.possible_agents:
                # Plot the latest frame of relative positions
                rel_obs = self.relative_positions_with_observability[agent]

                # Plot older relative observations in the history buffer
                # self_obs_dim = int(self.cfg.self_observation_dim)
                # rel_obs = self.observation_buffer[agent][-2, :, self_obs_dim:]

                rel_obs = rel_obs.view(self.num_envs, -1, 4)  # [num_envs, num_drones - 1, 4]
                rel_obs_list.append(rel_obs)
            # Stack → [num_envs, num_drones, num_drones - 1, 4]
            stack_rel_obs = torch.stack(rel_obs_list, dim=1)

            sel_idx = self.selected_vis_agent
            # Select → [num_envs, num_drones - 1, 4]
            sel_rel_obs = stack_rel_obs.gather(dim=1, index=sel_idx.view(self.num_envs, 1, 1, 1).expand(self.num_envs, 1, stack_rel_obs.size(2), 4)).squeeze(1)

            orig_list = [self.robots[a].data.root_pos_w for a in self.possible_agents]
            stack_orig = torch.stack(orig_list, dim=1)
            orig = stack_orig.gather(dim=1, index=sel_idx.view(self.num_envs, 1, 1).expand(self.num_envs, 1, 3)).squeeze(1)

            for j in range(sel_rel_obs.size(1)):
                rel_pos = sel_rel_obs[:, j, :3]
                for p in range(self.num_vis_point):
                    frac = float(p + 1) / (self.num_vis_point + 1)
                    self.rel_pos_visualizers[j][p].visualize(translations=orig + rel_pos * frac)

    def _publish_debug_signals(self):

        t = self._get_ros_timestamp()
        agent = "drone_0"
        env_id = 0

        # Publish states
        state = self.robots[agent].data.root_state_w[env_id]
        p_odom = state[:3].cpu().numpy()
        q_odom = state[3:7].cpu().numpy()
        v_odom = state[7:10].cpu().numpy()
        w_odom_w = state[10:13]
        w_odom_b = quat_apply(quat_inv(self.robots[agent].data.root_quat_w[env_id]), w_odom_w)
        w_odom = w_odom_b.cpu().numpy()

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

        # Publish actions
        p_desired = self.p_desired[agent][env_id].cpu().numpy()
        v_desired = self.v_desired[agent][env_id].cpu().numpy()
        a_desired = self.a_desired[agent][env_id].cpu().numpy()
        a_desired_smoothed = self.a_desired_smoothed[agent][env_id].cpu().numpy()

        a_desired_total = self.a_desired_total[agent][env_id].cpu().numpy()
        q_desired = self.q_desired[agent][env_id].cpu().numpy()
        w_desired = self.w_desired[agent][env_id].cpu().numpy()
        m_desired = self.m_desired[agent][env_id].cpu().numpy()

        action_msg = Odometry()
        action_msg.header.stamp = t
        action_msg.header.frame_id = "world"
        action_msg.child_frame_id = "base_link"
        action_msg.pose.pose.position.x = float(p_desired[0])
        action_msg.pose.pose.position.y = float(p_desired[1])
        action_msg.pose.pose.position.z = float(p_desired[2])
        action_msg.pose.pose.orientation.w = float(q_desired[0])
        action_msg.pose.pose.orientation.x = float(q_desired[1])
        action_msg.pose.pose.orientation.y = float(q_desired[2])
        action_msg.pose.pose.orientation.z = float(q_desired[3])
        action_msg.twist.twist.linear.x = float(v_desired[0])
        action_msg.twist.twist.linear.y = float(v_desired[1])
        action_msg.twist.twist.linear.z = float(v_desired[2])
        action_msg.twist.twist.angular.x = float(w_desired[0])
        action_msg.twist.twist.angular.y = float(w_desired[1])
        action_msg.twist.twist.angular.z = float(w_desired[2])
        self.action_pub.publish(action_msg)

        a_desired_msg = AccelStamped()
        a_desired_msg.header.stamp = t
        a_desired_msg.accel.linear.x = float(a_desired[0])
        a_desired_msg.accel.linear.y = float(a_desired[1])
        a_desired_msg.accel.linear.z = float(a_desired[2])
        a_desired_msg.accel.angular.x = float(a_desired_smoothed[0])
        a_desired_msg.accel.angular.y = float(a_desired_smoothed[1])
        a_desired_msg.accel.angular.z = float(a_desired_smoothed[2])
        self.a_desired_pub.publish(a_desired_msg)

        a_desired_total_msg = AccelStamped()
        a_desired_total_msg.header.stamp = t
        a_desired_total_msg.accel.linear.x = float(a_desired_total[0])
        a_desired_total_msg.accel.linear.y = float(a_desired_total[1])
        a_desired_total_msg.accel.linear.z = float(a_desired_total[2])
        self.a_desired_total_pub.publish(a_desired_total_msg)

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
        "skrl_ippo_cfg_entry_point":  f"{agents.__name__}:swarm-interception-ippo.yaml",
        # "skrl_ippo_cfg_entry_point":  f"{agents.__name__}:L_M_interception_swarm_ippo_old.yaml", # 一个agent一个policy
    },
)
