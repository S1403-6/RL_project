"""
airl_env.py
===========
PyBullet navigation environment shared by AIRL (this folder) and GAIL (gail/).

The world is the original one:
  * arena [-16, 16] x [-8, 8] m with walls, PyBullet DIRECT/GUI
  * blue box robot (kinematic unicycle, v in [0, 4] m/s, omega in [-2.5, 2.5] rad/s)
  * 15 dynamic red obstacles (5 pursuers, 5 goal defenders, 5 roamers; obstacle_manager.py)
  * green goal sphere, onboard camera 320x240 -> CNNFeatureExtractor -> 32-D observation
  * physics step DT = 1/60 s, collision / wall / goal thresholds unchanged

What is new:
  * Scenarios: every episode draws a new start pose and goal from a scenario family
    (left->right, right->left, vertical, diagonal, random), and the 15 obstacles are
    re-spawned around that start/goal (defenders always guard the episode's goal).
    "original" reproduces the old fixed episode: (-12, 0) -> (12, 0) with the original
    obstacle positions. Held-out families ("fast_obstacles", "crowded") are only used for
    evaluation.
  * Control at 20 Hz: one policy action is held for ACTION_REPEAT = 3 physics steps
    (collisions/goal are checked on every physics step). The camera is rendered once per
    control step. This shortens the decision horizon 3x and makes training ~3x faster.
  * A larger goal sphere resting on the floor (radius 0.6 m instead of a half-buried
    0.4 m one) so the camera features can detect the goal from ~20 m instead of ~9 m;
    with random goals the robot has to *see* the goal to find it.
  * The privileged Lyapunov expert is available as env.expert_action() (used only for
    collecting demonstrations and as a reference in evaluation, never by the policy).

The policy only ever sees the 32-D camera features. The hand-crafted env reward is kept
and reported in info["env_reward"] for logging, but AIRL/GAIL never train on it.
"""

import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per env worker (they run in parallel)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces

from expert_controller import ExpertLyapunovController
from feature_extractor import CNNFeatureExtractor
from obstacle_manager import ObstacleManager

cv2.setNumThreads(1)


ARENA_HALF_LENGTH = 16.0
ARENA_HALF_WIDTH = 8.0

# The original fixed episode (kept as the "original" scenario).
START_POS = np.array([-12.0, 0.0], dtype=np.float32)
TARGET_POS = np.array([12.0, 0.0], dtype=np.float32)

ROBOT_Z = 0.1

GOAL_THRESHOLD = 0.50
COLLISION_THRESHOLD = 0.64
WALL_THRESHOLD = 0.60

DT = 1.0 / 60.0
ACTION_REPEAT = 3                      # physics steps per policy action (20 Hz control)
MAX_STEPS = 400                        # control steps per episode (= 1200 physics steps = 20 s)

MAX_LINEAR_VELOCITY = 4.0
MAX_ANGULAR_VELOCITY = 2.5

OBSTACLE_SPEED = 0.40
OBSTACLE_SEPARATION = 1.30

GOAL_VISUAL_RADIUS = 0.6

# Hand-crafted reward (logging / diagnostics only).
PROGRESS_REWARD_SCALE = 5.0
GOAL_REWARD = 100.0
COLLISION_PENALTY = 50.0
WALL_PENALTY = 50.0
TIME_PENALTY = 0.01

CAM_WIDTH = 320
CAM_HEIGHT = 240
CAM_FOV = 90.0

from paths import OBS_STATS_PATH  # noqa: E402

TRAIN_SCENARIOS = ["left_right", "right_left", "vertical", "diagonal", "random"]
HELD_OUT_SCENARIOS = ["fast_obstacles", "crowded"]
EVAL_SCENARIOS = ["original"] + TRAIN_SCENARIOS + HELD_OUT_SCENARIOS


def get_15_obstacle_initial_positions():
    """Original obstacle layout for the original (-12,0) -> (12,0) episode."""
    pursuers = [[-7.0, 3.0, 0.4], [-7.0, -3.0, 0.4], [-3.6, 1.6, 0.4], [-3.6, -1.6, 0.4], [-1.0, 3.6, 0.4]]
    defenders = [[9.6, 2.4, 0.4], [9.6, -2.4, 0.4], [11.0, 1.0, 0.4], [11.0, -1.0, 0.4], [12.4, 3.0, 0.4]]
    roamers = [[1.6, 4.4, 0.4], [1.6, -4.4, 0.4], [5.0, 3.6, 0.4], [5.0, -3.6, 0.4], [7.6, 0.0, 0.4]]
    return pursuers + defenders + roamers


# ----------------------------------------------------------------------------- scenarios
def _inside(p_, margin):
    return abs(p_[0]) < ARENA_HALF_LENGTH - margin and abs(p_[1]) < ARENA_HALF_WIDTH - margin


def _sample_start_goal(rng, family):
    L, W = ARENA_HALF_LENGTH, ARENA_HALF_WIDTH
    for _ in range(1000):
        if family in ("left_right", "right_left"):
            s = np.array([rng.uniform(-14.0, -9.0), rng.uniform(-6.0, 6.0)])
            g = np.array([rng.uniform(9.0, 14.0), rng.uniform(-6.0, 6.0)])
            if family == "right_left":
                s, g = -s, -g
        elif family == "vertical":
            x = rng.uniform(-12.0, 12.0)
            s = np.array([x, rng.uniform(-6.5, -5.0)])
            g = np.array([x + rng.uniform(-4.0, 4.0), rng.uniform(5.0, 6.5)])
            if rng.random() < 0.5:
                s, g = g, s
        elif family == "diagonal":
            sx, sy = rng.choice([-1.0, 1.0]), rng.choice([-1.0, 1.0])
            s = np.array([sx * rng.uniform(9.0, 14.0), sy * rng.uniform(3.5, 6.5)])
            g = np.array([-sx * rng.uniform(5.0, 14.0), -sy * rng.uniform(3.5, 6.5)])
        else:  # random / held-out families
            s = rng.uniform([-L + 2.0, -W + 2.0], [L - 2.0, W - 2.0])
            g = rng.uniform([-L + 2.0, -W + 2.0], [L - 2.0, W - 2.0])
        if np.linalg.norm(g - s) >= 10.0 and _inside(s, 1.8) and _inside(g, 1.8):
            return s.astype(np.float32), g.astype(np.float32)
    raise RuntimeError("could not sample start/goal")


def _sample_obstacles(rng, start, goal, n_pursuers=5, n_defenders=5, n_roamers=5):
    """Pursuers in the middle part of the route, defenders around the goal, roamers anywhere."""
    placed = []

    def ok(q, min_start, min_goal):
        if not _inside(q, 1.2):
            return False
        if np.linalg.norm(q - start) < min_start or np.linalg.norm(q - goal) < min_goal:
            return False
        return all(np.linalg.norm(q - np.asarray(o[:2])) > 1.4 for o in placed)

    route = goal - start
    normal = np.array([-route[1], route[0]]) / (np.linalg.norm(route) + 1e-9)
    for kind, n in (("pursuer", n_pursuers), ("defender", n_defenders), ("roamer", n_roamers)):
        for _ in range(n):
            for _t in range(500):
                if kind == "pursuer":
                    q = start + rng.uniform(0.25, 0.65) * route + rng.uniform(-5.0, 5.0) * normal
                    good = ok(q, 5.0, 4.0)
                elif kind == "defender":
                    ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(2.2, 4.0)
                    q = goal + rad * np.array([np.cos(ang), np.sin(ang)])
                    good = ok(q, 5.0, 2.0)
                else:
                    q = rng.uniform([-ARENA_HALF_LENGTH + 1.5, -ARENA_HALF_WIDTH + 1.5],
                                    [ARENA_HALF_LENGTH - 1.5, ARENA_HALF_WIDTH - 1.5])
                    good = ok(q, 4.0, 2.0)
                if good:
                    placed.append([float(q[0]), float(q[1]), 0.4])
                    break
            else:
                raise RuntimeError("could not place obstacle")
    return placed


def make_scenario(rng, family):
    """Returns dict(start(3), goal(2), obstacles(15x3), speed, family)."""
    kinds = ["pursuit"] * 5 + ["goal_cluster"] * 5 + ["random_roam"] * 5
    if family == "original":
        return dict(start=np.array([START_POS[0], START_POS[1], 0.0], np.float32), goal=TARGET_POS.copy(),
                    obstacles=get_15_obstacle_initial_positions(), speed=OBSTACLE_SPEED, family=family,
                    roam_seed=42, kinds=kinds)
    s, g = _sample_start_goal(rng, family)
    heading = math.atan2(g[1] - s[1], g[0] - s[0])
    yaw = heading + rng.uniform(-0.6, 0.6)
    speed = OBSTACLE_SPEED
    if family == "fast_obstacles":
        speed = 2.0 * OBSTACLE_SPEED
    obstacles = _sample_obstacles(rng, s, g)
    if family == "crowded":
        # up to 5 extra pursuers on top of the standard 15 (~20 obstacles in total)
        extra = [q for q in _sample_obstacles(rng, s, g, 5, 0, 0)
                 if all(np.linalg.norm(np.subtract(q[:2], o[:2])) > 1.4 for o in obstacles)]
        obstacles = obstacles + extra
        kinds = kinds + ["pursuit"] * len(extra)
    return dict(start=np.array([s[0], s[1], yaw], np.float32), goal=g, obstacles=obstacles, speed=speed,
                family=family, roam_seed=int(rng.integers(1 << 30)), kinds=kinds)


# ----------------------------------------------------------------------------- environment
class AirlNavEnv(gym.Env):
    """Camera-feature navigation environment (see module docstring)."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, scenario="mixed", render_gui=False, normalize_obs=True, seed=0,
                 max_steps=MAX_STEPS, stats_path=OBS_STATS_PATH, use_camera=True):
        super().__init__()
        self.use_camera = use_camera
        self.scenario = scenario
        self.render_gui = render_gui
        self.normalize_obs = normalize_obs
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(32,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.cid = p.connect(p.GUI if render_gui else p.DIRECT)
        if render_gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.cid)
        self.proj = p.computeProjectionMatrixFOV(CAM_FOV, CAM_WIDTH / CAM_HEIGHT, 0.02, 40.0)

        self.extractor = CNNFeatureExtractor(img_width=CAM_WIDTH, img_height=CAM_HEIGHT, fov_deg=90, stack_frames=2)
        self.expert = ExpertLyapunovController(Kp=4.0, Kd=1.5, Kb=8.0, K_wall=8.0, K_theta=2.5, max_v=4.0, max_omega=2.5)

        self.obs_mean = self.obs_std = None
        if normalize_obs:
            self._load_stats(stats_path)

        self.robot_id = None
        self.obstacle_ids = []
        self.obs_mgr = None
        self.sc = None

    # ------------------------------------------------------------------ setup
    def _load_stats(self, path):
        try:
            d = np.load(path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{path} not found: run collect_dataset.py first "
                                    "(or create the env with normalize_obs=False)") from exc
        self.obs_mean = d["mean"].astype(np.float32)
        self.obs_std = d["std"].astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        family = options.get("scenario", self.scenario)
        if family == "mixed":
            family = TRAIN_SCENARIOS[int(self.rng.integers(len(TRAIN_SCENARIOS)))]
        self.sc = sc = make_scenario(self.rng, family)
        if options.get("start") is not None and options.get("goal") is not None:
            # user-chosen start / goal (x, y); obstacles are re-sampled around them
            s = np.asarray(options["start"][:2], np.float32)
            g = np.asarray(options["goal"][:2], np.float32)
            yaw = float(options["start"][2]) if len(options["start"]) > 2 else math.atan2(g[1] - s[1], g[0] - s[0])
            sc.update(start=np.array([s[0], s[1], yaw], np.float32), goal=g,
                      obstacles=_sample_obstacles(self.rng, s, g))
            sc["kinds"] = sc["kinds"][:len(sc["obstacles"])]
        self.goal = np.asarray(sc["goal"], np.float32)

        c = self.cid
        p.resetSimulation(physicsClientId=c)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=c)
        p.setGravity(0, 0, -9.8, physicsClientId=c)
        p.loadURDF("plane.urdf", physicsClientId=c)
        self._create_arena_walls()
        self._create_robot()
        self._create_goal()
        self._create_obstacles(sc["obstacles"])
        self.obs_mgr = ObstacleManager(sc["obstacles"], speed=sc["speed"], separation_dist=OBSTACLE_SEPARATION,
                                       arena_bounds=(ARENA_HALF_LENGTH - 1.0, ARENA_HALF_WIDTH - 1.0),
                                       target_pos=self.goal, seed=sc["roam_seed"], behaviors=sc["kinds"])
        self.expert.reset()
        self.obstacles = [list(o) for o in sc["obstacles"]]

        self.robot_pos = np.array(sc["start"][:2], dtype=np.float32)
        self.robot_yaw = float(sc["start"][2])
        self.robot_vel = np.zeros(2, np.float32)
        self.step_count = 0
        self.physics_step = 0
        self.path_length = 0.0
        self.previous_distance = float(np.linalg.norm(self.robot_pos - self.goal))
        self.start_distance = self.previous_distance
        self.min_clearance = np.inf

        self._update_robot_in_pybullet()
        self.extractor.reset()
        obs = self._get_observation()
        return obs, {"scenario": family, "distance_to_goal": self.previous_distance}

    def _create_robot(self):
        c = self.cid
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.2], rgbaColor=[0, 0, 1, 1], physicsClientId=c)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.2], physicsClientId=c)
        self.robot_id = p.createMultiBody(0, col, vis, [0, 0, ROBOT_Z], physicsClientId=c)

    def _create_goal(self):
        c = self.cid
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=GOAL_VISUAL_RADIUS, rgbaColor=[0, 1, 0, 1], physicsClientId=c)
        p.createMultiBody(0, -1, vis, [float(self.goal[0]), float(self.goal[1]), GOAL_VISUAL_RADIUS], physicsClientId=c)

    def _create_obstacles(self, positions):
        c = self.cid
        self.obstacle_ids = []
        for pos in positions:
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.24, 0.24, 0.4], rgbaColor=[1, 0, 0, 1], physicsClientId=c)
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.24, 0.24, 0.4], physicsClientId=c)
            self.obstacle_ids.append(p.createMultiBody(0, col, vis, pos, physicsClientId=c))

    def _create_arena_walls(self, wall_height=1.0, wall_thickness=0.2):
        c = self.cid
        z = wall_height / 2.0
        L, W, t = ARENA_HALF_LENGTH, ARENA_HALF_WIDTH, wall_thickness / 2.0
        for he, pos in (([L, t, z], [0, W, z]), ([L, t, z], [0, -W, z]), ([t, W, z], [L, 0, z]), ([t, W, z], [-L, 0, z])):
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=[0.6, 0.6, 0.6, 1], physicsClientId=c)
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he, physicsClientId=c)
            p.createMultiBody(0, col, vis, pos, physicsClientId=c)

    # ------------------------------------------------------------------ dynamics
    @staticmethod
    def normalized_to_physical_action(action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        return 0.5 * (float(a[0]) + 1.0) * MAX_LINEAR_VELOCITY, float(a[1]) * MAX_ANGULAR_VELOCITY

    @staticmethod
    def physical_to_normalized_action(v, omega):
        return np.clip(np.array([2.0 * v / MAX_LINEAR_VELOCITY - 1.0, omega / MAX_ANGULAR_VELOCITY], np.float32), -1, 1)

    def step(self, action):
        self.step_count += 1
        v, omega = self.normalized_to_physical_action(action)
        env_reward = 0.0
        goal_reached = collision = wall_hit = False
        for _ in range(ACTION_REPEAT):
            self.physics_step += 1
            self.obstacles = self.obs_mgr.update(self.robot_pos, step_count=self.physics_step, dt=DT)
            direction = np.array([math.cos(self.robot_yaw), math.sin(self.robot_yaw)], np.float32)
            new_pos = self.robot_pos + v * direction * DT
            self.path_length += float(np.linalg.norm(new_pos - self.robot_pos))
            self.robot_pos = new_pos.astype(np.float32)
            self.robot_vel = (v * direction).astype(np.float32)
            self.robot_yaw = math.atan2(math.sin(self.robot_yaw + omega * DT), math.cos(self.robot_yaw + omega * DT))

            distance = float(np.linalg.norm(self.robot_pos - self.goal))
            min_obs = self._min_obstacle_distance()
            self.min_clearance = min(self.min_clearance, min_obs - COLLISION_THRESHOLD)
            goal_reached = distance < GOAL_THRESHOLD
            collision = min_obs < COLLISION_THRESHOLD
            wall_hit = (abs(self.robot_pos[0]) > ARENA_HALF_LENGTH - WALL_THRESHOLD
                        or abs(self.robot_pos[1]) > ARENA_HALF_WIDTH - WALL_THRESHOLD)
            env_reward += PROGRESS_REWARD_SCALE * (self.previous_distance - distance) - TIME_PENALTY
            self.previous_distance = distance
            if goal_reached or collision or wall_hit:
                break
        collision = collision and not goal_reached
        if goal_reached:
            env_reward += GOAL_REWARD
        if collision:
            env_reward -= COLLISION_PENALTY
        if wall_hit:
            env_reward -= WALL_PENALTY

        self._update_robot_in_pybullet()
        self._update_obstacles_in_pybullet()
        obs = self._get_observation()

        terminated = bool(goal_reached or collision or wall_hit)
        truncated = bool(not terminated and self.step_count >= self.max_steps)
        info = {
            "goal_reached": bool(goal_reached), "collision": bool(collision), "wall_hit": bool(wall_hit),
            "dist": self.previous_distance, "min_obstacle_distance": float(min_obs),
            "min_clearance": float(self.min_clearance), "path_length": self.path_length,
            "start_distance": self.start_distance, "env_reward": float(env_reward),
            "robot_pos": self.robot_pos.copy(), "robot_yaw": float(self.robot_yaw), "v": v, "omega": omega,
            "scenario": self.sc["family"], "t": self.step_count,
        }
        return obs, float(env_reward), terminated, truncated, info

    def _min_obstacle_distance(self):
        o = np.asarray(self.obstacles, np.float32)[:, :2]
        return float(np.min(np.linalg.norm(o - self.robot_pos[None], axis=1)))

    def expert_action(self):
        """Privileged Lyapunov expert action (normalized, in [-1, 1]^2)."""
        v, w, _ = self.expert.compute_action(self.robot_pos, self.robot_vel, self.robot_yaw, self.goal,
                                             self.obstacles, obs_velocities=self.obs_mgr.get_velocities(),
                                             obstacle_kinds=self.obs_mgr.behaviors, obstacle_speed=self.sc["speed"])
        return self.physical_to_normalized_action(v, w)

    def _update_robot_in_pybullet(self):
        q = p.getQuaternionFromEuler([0.0, 0.0, self.robot_yaw])
        p.resetBasePositionAndOrientation(self.robot_id, [float(self.robot_pos[0]), float(self.robot_pos[1]), ROBOT_Z],
                                          q, physicsClientId=self.cid)

    def _update_obstacles_in_pybullet(self):
        for oid, pos in zip(self.obstacle_ids, self.obstacles):
            p.resetBasePositionAndOrientation(oid, [float(pos[0]), float(pos[1]), 0.4], [0, 0, 0, 1],
                                              physicsClientId=self.cid)

    # ------------------------------------------------------------------ observation
    def camera_image(self):
        cam = np.array([self.robot_pos[0], self.robot_pos[1], ROBOT_Z + 0.35])
        tgt = cam + np.array([math.cos(self.robot_yaw), math.sin(self.robot_yaw), 0.0])
        view = p.computeViewMatrix(cam.tolist(), tgt.tolist(), [0, 0, 1], physicsClientId=self.cid)
        img = p.getCameraImage(CAM_WIDTH, CAM_HEIGHT, viewMatrix=view, projectionMatrix=self.proj,
                               renderer=p.ER_TINY_RENDERER, flags=p.ER_NO_SEGMENTATION_MASK, shadow=0,
                               physicsClientId=self.cid)
        return np.asarray(img[2], dtype=np.uint8).reshape(CAM_HEIGHT, CAM_WIDTH, 4)

    def raw_features(self):
        if not self.use_camera:
            return np.zeros(32, np.float32)
        return np.asarray(self.extractor.extract_observation(self.camera_image()), np.float32)

    def _get_observation(self):
        self.last_raw_obs = self.raw_features()
        obs = self.last_raw_obs
        if self.obs_mean is not None:
            obs = (obs - self.obs_mean) / self.obs_std
        return obs.astype(np.float32)

    def close(self):
        if self.cid is not None and p.isConnected(self.cid):
            p.disconnect(self.cid)
        self.cid = None


def env_factory(seed, scenario="mixed", **kwargs):
    """Picklable-free factory for vectorized envs (keeps torch out of the worker processes)."""
    def _make():
        return AirlNavEnv(scenario=scenario, seed=seed, **kwargs)
    return _make
