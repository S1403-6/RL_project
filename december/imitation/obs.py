"""What the model sees and does. Used by both training and testing."""
import numpy as np

DATASET = "static_samesize_lyapunov_edge"
OBSTACLES = 12
OBS_DIM = 7 + OBSTACLES * 6
ACT_DIM = 2
V_MIN, V_MAX, W_MAX = -0.3, 0.8, 2.0


def vector(features):
    """policy_input dict -> fixed-length vector, roughly in [-1, 1]."""
    out = np.zeros(OBS_DIM, dtype=np.float32)
    rho, bearing = features["goal"]
    x, y, yaw = features["pose"]
    out[:7] = rho / 10, np.sin(bearing), np.cos(bearing), x / 5, y / 4, np.sin(yaw), np.cos(yaw)
    for i, (ahead, left, va, vl, r) in enumerate(features["obstacles"][:OBSTACLES]):
        out[7 + 6 * i:13 + 6 * i] = ahead / 5, left / 5, va, vl, r, 1.0
    return out


def to_command(a):
    """action in [-1, 1]^2 -> (v, w)"""
    a = np.clip(a, -1.0, 1.0)
    return float(V_MIN + (a[0] + 1) / 2 * (V_MAX - V_MIN)), float(a[1] * W_MAX)


def to_action(v, w):
    return np.array([(v - V_MIN) / (V_MAX - V_MIN) * 2 - 1, w / W_MAX], dtype=np.float32)
