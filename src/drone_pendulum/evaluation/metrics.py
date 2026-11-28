"""Evaluation metrics from the proposal. All take a Trajectory (see rollout.py).

TODO(you): implement these. Decide on (and write down!) precise definitions, e.g. what
"settled" means, so that every controller is scored the same way.
"""

import numpy as np

from drone_pendulum.evaluation.rollout import Trajectory


def absolute_link_angles(traj: Trajectory) -> np.ndarray:
    """Compute world-frame angles from the legacy state layout by adding roll and relative
    joint angles.

    Parameters
    ----------
    traj : Trajectory
        State history with T samples and roll and joint angles in columns 2–4.

    Returns
    -------
    numpy.ndarray, shape (T, 2)
        Absolute upper and lower link angles in rad.
    """
    roll, q1, q2 = traj.states[:, 2], traj.states[:, 3], traj.states[:, 4]
    return np.stack([roll + q1, roll + q1 + q2], axis=1)


def settling_time(traj: Trajectory, angle_tol: float = np.deg2rad(2.0),
                  pos_tol: float = 0.05) -> float:
    """Reserve a metric for the earliest time the state enters and stays within both
    tolerances. This function currently raises NotImplementedError.

    Parameters
    ----------
    traj : Trajectory
        Episode history to evaluate.
    angle_tol : float
        Proposed angular tolerance in rad.
    pos_tol : float
        Proposed position tolerance in m.

    Returns
    -------
    float
        Planned settling time in s, or infinity if the state never settles.
    """
    raise NotImplementedError


def rms_position_error(traj: Trajectory) -> float:
    """Reserve a metric for root-mean-square position error. This function currently raises
    NotImplementedError.

    Parameters
    ----------
    traj : Trajectory
        Episode history to evaluate.

    Returns
    -------
    float
        Planned RMS position error in m.
    """
    raise NotImplementedError


def max_and_rms_swing(traj: Trajectory) -> tuple[float, float]:
    """Reserve a metric for peak and RMS pendulum swing. This function currently raises
    NotImplementedError.

    Parameters
    ----------
    traj : Trajectory
        Episode history to evaluate.

    Returns
    -------
    tuple[float, float]
        Planned maximum and RMS swing angle in rad.
    """
    raise NotImplementedError


def control_effort(traj: Trajectory) -> float:
    """Reserve a scalar metric for how much control the trajectory uses. This function
    currently raises NotImplementedError.

    Parameters
    ----------
    traj : Trajectory
        Episode history containing the actions.

    Returns
    -------
    float
        Planned control-effort score.
    """
    raise NotImplementedError
