"""State and command ranges for the Starling simulation datasets."""

import numpy as np


CONTROL_DT = 0.02
INITIAL_XY_BOUNDS_M = (-1.0, 1.0)
INITIAL_HEIGHT_M = 5.0
MIN_ALTITUDE_M = 0.7
ROLL_PITCH_BOUNDS_DEG = (-30.0, 30.0)
YAW_BOUNDS_RAD = (0.0, 2 * np.pi)
LINEAR_VELOCITY_BOUNDS_M_S = (-1.0, 1.0)
BODY_RATE_BOUNDS_DEG_S = (-60.0, 60.0)
JOINT_ANGLE_LOWER_DEG = (-50.0, -120.0)
JOINT_ANGLE_UPPER_DEG = (50.0, 120.0)
JOINT_RATE_BOUNDS_DEG_S = (-60.0, 60.0)
ACTION_LOWER = (0.0, *np.deg2rad((-100.0, -100.0, -60.0)))
ACTION_UPPER = (15.0, *np.deg2rad((100.0, 100.0, 60.0)))

DRONE_STATE_NAMES = (
    "roll", "pitch", "cos_yaw", "sin_yaw",
    "vx", "vy", "vz",
    "p", "q", "r",
)
PENDULUM_STATE_NAMES = (
    "theta1", "theta2", "omega1", "omega2",
)
STATE_NAMES = (*DRONE_STATE_NAMES, *PENDULUM_STATE_NAMES)
DRONE_STATE_SIZE = len(DRONE_STATE_NAMES)
FULL_STATE_SIZE = len(STATE_NAMES)
