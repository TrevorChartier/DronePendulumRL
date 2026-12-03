"""Reject whole trajectories outside twice the configured starting state range."""

import numpy as np

from models.SimpleModel.state_bounds import (
    BODY_RATE_BOUNDS_DEG_S, INITIAL_HEIGHT_M, INITIAL_XY_BOUNDS_M, JOINT_ANGLE_LOWER_DEG,
    JOINT_ANGLE_UPPER_DEG, JOINT_RATE_BOUNDS_DEG_S, LINEAR_VELOCITY_BOUNDS_M_S,
    MIN_ALTITUDE_M, ROLL_PITCH_BOUNDS_DEG, STATE_NAMES,
)

# cos(yaw), sin(yaw) encode an unrestricted orientation.
# Pendulum joint rates naturally reach 8-18 rad/s for a 100 mm / 75 mm CAD pendulum
# released within the starting angle bounds, so cap them at 20 rad/s (matching
# DronePendulumEnv.max_angular_velocity) rather than 2x the reset rate bound.
MAX_JOINT_RATE_RAD_S = 20.0
STATE_LIMITS = np.array([
    *[2 * np.deg2rad(max(map(abs, ROLL_PITCH_BOUNDS_DEG)))] * 2, 1, 1,
    *[2 * max(map(abs, LINEAR_VELOCITY_BOUNDS_M_S))] * 3,
    *[2 * np.deg2rad(max(map(abs, BODY_RATE_BOUNDS_DEG_S)))] * 3,
    *np.deg2rad(2 * np.maximum(np.abs(JOINT_ANGLE_LOWER_DEG), JOINT_ANGLE_UPPER_DEG)),
    MAX_JOINT_RATE_RAD_S, MAX_JOINT_RATE_RAD_S,
], dtype=np.float32)
XY_LIMIT = 2 * max(map(abs, INITIAL_XY_BOUNDS_M))


def within_bounds(sim):
    from models.SimpleModel.generate_data import observation

    x, y, z = sim.drone_model.get_drone_position()
    return (abs(x) <= XY_LIMIT and abs(y) <= XY_LIMIT and MIN_ALTITUDE_M <= z <= 2 * INITIAL_HEIGHT_M
            and np.all(np.abs(observation(sim)) <= STATE_LIMITS))


def load_episodes(dataset, device):
    import torch

    if tuple(dataset["state_names"]) != STATE_NAMES:
        raise ValueError("Unexpected AdvancedModel2 state fields.")
    episodes = {}
    for split in ("train", "validation", "test"):
        states = dataset[f"{split}_states"]
        keep = (np.abs(states) <= STATE_LIMITS).all(axis=(1, 2))
        if not keep.any():
            raise ValueError(f"All {len(states)} {split} episodes exceed the state limits. Generate bounded episodes.")
        if not bool(dataset.get("checked_physics_step_bounds_v1", False)):
            raise ValueError("Regenerate this archive with models.AdvancedModel2.generate_data to verify positions and intermediate physics steps.")
        episodes[split] = tuple(torch.from_numpy(values[keep]).to(device)
                                for values in (states, dataset[f"{split}_actions"]))
    return episodes
