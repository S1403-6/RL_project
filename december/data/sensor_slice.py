"""Slice an episode down to a 1-, 2- or 3-sensor setup.

Every episode stores all sensors (setup "all"), so any setup in sensor_setups.SETUPS is
a column subset: the policy sees goal + previous action + the chosen sensors (odometry
pose only if the encoder is in the setup).

    from data.sensor_slice import episode_rows
    for row in episode_rows("static_vfh/all/vfh/crowded_0003.jsonl.gz", "lidar_imu_encoder"):
        obs, action = row["input"], row["output"]        # obs has goal, prev_action, lidar, imu, encoder, odom_pose

    1 sensor : lidar | camera
    2 sensors: lidar_encoder
    3 sensors: lidar_imu_encoder | camera_imu_encoder
"""
import gzip
import json
from data.sensor_setups import SETUPS

KEEP = {"lidar": ["lidar"], "imu": ["imu"], "encoder": ["encoder", "odom_pose"],
        "camera": ["camera", "depth", "segmentation"]}


def slice_input(inp, setup):
    keys = ["goal", "prev_action"] + [k for g in SETUPS[setup] for k in KEEP[g]]
    return {k: inp[k] for k in keys if k in inp}


def episode_rows(path, setup):
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            row["input"] = slice_input(row["input"], setup)
            if "next_input" in row:
                row["next_input"] = slice_input(row["next_input"], setup)
            yield row
