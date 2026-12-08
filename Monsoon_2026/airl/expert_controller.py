"""
expert_controller.py
=====================
Hand-designed Lyapunov-style controller that acts as the "expert" for AIRL / GAIL.
It uses privileged simulator state (robot pose, goal, obstacle positions and velocities) and
is only used to generate demonstrations (collect_dataset.py) and as a reference in
evaluation. The learned policies never see this state.

Control law (v in [0, 4] m/s, omega in [-2.5, 2.5] rad/s):
  1. Lyapunov / potential-field command
       u = Kp*(goal - p) - Kd*v_robot                      goal attraction
         + sum_obstacles barrier(h) * (radial + tangential) dynamic-barrier repulsion + dodging
         + wall repulsion
     obstacles are evaluated at their position predicted t_pred seconds ahead;
     theta_des = atan2(u), omega = K_theta * (theta_des - yaw), v = |u| scaled down only when an
     obstacle is *in front* of the robot, and while the heading error is large ("turn, then drive").
  2. Predictive safety filter (control-barrier style): a grid of (v, omega) commands is rolled
     out for `horizon` seconds against predicted obstacle motion (pursuers are predicted to keep
     chasing the robot). The command closest to the Lyapunov command that keeps a clearance
     margin is applied.

The original, unfiltered controller is still available with safety_filter=False,
predictive=False (it reaches ~67% success on the randomized scenarios vs ~96% for this one).
"""

import numpy as np


class ExpertLyapunovController:
    def __init__(self, Kp=4.0, Kd=1.5, Kb=8.0, K_wall=8.0, K_theta=2.5, max_v=4.0, max_omega=2.5,
                 predictive=True, t_pred=0.5, slow_dist=2.0, min_speed_scale=0.2,
                 safety_filter=True, horizon=1.2, horizon_dt=0.05, margin=0.35, w_clear=0.5,
                 clear_soft=1.0, w_prev=0.1, collision_radius=0.64, arena_half=(16.0, 8.0), wall_threshold=0.6):
        self.Kp, self.Kd, self.Kb, self.K_wall, self.K_theta = Kp, Kd, Kb, K_wall, K_theta
        self.max_v, self.max_omega = max_v, max_omega
        self.predictive, self.t_pred = predictive, t_pred
        self.slow_dist, self.min_speed_scale = slow_dist, min_speed_scale
        self.safety_filter, self.horizon, self.horizon_dt = safety_filter, horizon, horizon_dt
        self.margin, self.w_clear, self.clear_soft, self.w_prev = margin, w_clear, clear_soft, w_prev
        self.collision_radius, self.arena_half, self.wall_threshold = collision_radius, arena_half, wall_threshold
        V, W = np.meshgrid(np.linspace(0.0, max_v, 5), np.linspace(-max_omega, max_omega, 11), indexing="ij")
        self.candidates = np.stack([V.ravel(), W.ravel()], 1)
        self.reset()

    def reset(self):
        self.prev = None

    # ------------------------------------------------------------------ Lyapunov command
    def lyapunov_command(self, current_pos, current_vel, current_yaw, target_pos, obstacles,
                         obs_velocities=None, arena_bounds=(15.6, 7.6)):
        pos_error = np.array(target_pos[:2], float) - np.array(current_pos[:2], float)
        dist_to_goal = float(np.linalg.norm(pos_error))
        if dist_to_goal < 0.2:
            return 0.0, 0.0, dist_to_goal
        goal_dir = pos_error / (dist_to_goal + 1e-5)
        vel = np.array(current_vel[:2], float)
        r_pos = np.array(current_pos[:2], float)
        heading = np.array([np.cos(current_yaw), np.sin(current_yaw)])

        # 1. goal attraction
        u_att = pos_error * self.Kp - vel * self.Kd

        # 2. dynamic obstacle barrier repulsion + lateral dodging
        u_barrier = np.zeros(2)
        min_front = np.inf
        for idx, obs in enumerate(obstacles):
            v_o = np.array(obs_velocities[idx][:2], float) if obs_velocities is not None else np.zeros(2)
            obs_pos = np.array(obs[:2], float) + (self.t_pred * v_o if self.predictive else 0.0)
            obs_vec = r_pos - obs_pos
            d_center = np.linalg.norm(obs_vec)
            if d_center < 1e-3:
                continue
            rep_dir = obs_vec / d_center
            v_closing = max(0.0, float(np.dot(v_o - vel, rep_dir)))
            clearance = d_center - 0.90
            if clearance < 6.0:
                h = max(clearance, 0.04)
                barrier_mag = (self.Kb * (1.0 + 3.5 * v_closing)) / ((h + 0.50) ** 2)
                t1 = np.array([-rep_dir[1], rep_dir[0]])
                tangent = t1 if np.dot(t1, goal_dir) >= np.dot(-t1, goal_dir) else -t1
                u_barrier += 1.2 * barrier_mag * rep_dir + 2.5 * barrier_mag * tangent
            d_now = np.linalg.norm(r_pos - np.array(obs[:2], float))
            if not self.predictive or np.dot(-rep_dir, heading) > 0.5:     # obstacle ahead of the robot
                min_front = min(min_front, d_now)

        # 3. arena wall repulsion
        u_wall = np.zeros(2)
        max_x, max_y = arena_bounds
        for d, axis, sign in ((r_pos[0] + max_x, 0, 1.0), (max_x - r_pos[0], 0, -1.0),
                              (r_pos[1] + max_y, 1, 1.0), (max_y - r_pos[1], 1, -1.0)):
            if d < 2.8:
                u_wall[axis] += sign * self.K_wall / max(d, 0.1) ** 2

        u_total = u_att + u_barrier + u_wall + np.array([0.0, 0.10])
        theta_des = np.arctan2(u_total[1], u_total[0])
        e_theta = np.arctan2(np.sin(theta_des - current_yaw), np.cos(theta_des - current_yaw))
        v_nominal = np.clip(np.linalg.norm(u_total), 0.0, self.max_v)
        scale = 1.0
        if min_front < self.slow_dist:
            scale = np.clip((min_front - 0.50) / (self.slow_dist - 0.50), self.min_speed_scale, 1.0)
        if self.predictive:
            scale *= max(0.25, np.cos(e_theta))
        omega = np.clip(self.K_theta * e_theta, -self.max_omega, self.max_omega)
        return float(v_nominal * scale), float(omega), dist_to_goal

    # ------------------------------------------------------------------ safety filter
    def compute_action(self, current_pos, current_vel, current_yaw, target_pos, obstacles, obs_velocities=None,
                       arena_bounds=(15.6, 7.6), obstacle_kinds=None, obstacle_speed=0.4):
        """Returns (v_E, omega_E, distance_to_goal)."""
        v0, w0, dist = self.lyapunov_command(current_pos, current_vel, current_yaw, target_pos, obstacles,
                                             obs_velocities, arena_bounds)
        if not self.safety_filter or dist < 0.2:
            return v0, w0, dist
        C = np.vstack([[v0, w0], self.candidates])
        N = len(C)
        O = np.asarray(obstacles, float)[:, :2]
        OV = np.asarray(obs_velocities, float)[:, :2] if obs_velocities is not None else np.zeros_like(O)
        pursuer = (np.array([k == "pursuit" for k in obstacle_kinds]) if obstacle_kinds is not None
                   else np.zeros(len(O), bool))
        n = int(round(self.horizon / self.horizon_dt))
        x = np.repeat(np.asarray(current_pos[:2], float)[None], N, 0)
        th = np.full(N, float(current_yaw))
        P = np.repeat(O[None], N, 0)
        Vo = np.repeat(OV[None], N, 0)
        min_clear = np.full(N, np.inf)
        wall = np.full(N, np.inf)
        smooth = 1.0 - 0.82 ** 3          # obstacle velocity low-pass (obstacle_manager) over ~3 physics steps
        L, W = self.arena_half
        for k in range(1, n + 1):
            th = th + C[:, 1] * self.horizon_dt
            x = x + C[:, :1] * self.horizon_dt * np.stack([np.cos(th), np.sin(th)], 1)
            if pursuer.any():
                dv = x[:, None] - P[:, pursuer]
                desired = obstacle_speed * dv / (np.linalg.norm(dv, axis=2, keepdims=True) + 1e-6)
                Vo[:, pursuer] = (1.0 - smooth) * Vo[:, pursuer] + smooth * desired
            P = P + Vo * self.horizon_dt
            gap = np.linalg.norm(x[:, None] - P, axis=2).min(1) - self.collision_radius
            min_clear = np.minimum(min_clear, gap / (1.0 - 0.5 * k / n))   # near-term gaps weigh more
            wall = np.minimum(wall, np.minimum(L - np.abs(x[:, 0]), W - np.abs(x[:, 1])) - self.wall_threshold)
        safe = (min_clear > self.margin) & (wall > 0.45)
        J = ((C[:, 0] - v0) / self.max_v) ** 2 + 0.5 * ((C[:, 1] - w0) / self.max_omega) ** 2
        J += self.w_clear * np.maximum(self.clear_soft - min_clear, 0.0) ** 2
        J[0] -= 1e-3
        if self.prev is not None:
            J += self.w_prev * ((C[:, 0] - self.prev[0]) / self.max_v) ** 2
        J = np.where(safe, J, np.inf) if safe.any() else -np.minimum(min_clear, wall)
        i = int(np.argmin(J))
        self.prev = C[i]
        return float(C[i, 0]), float(C[i, 1]), dist
