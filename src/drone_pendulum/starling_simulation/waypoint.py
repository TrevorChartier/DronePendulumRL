import numpy as np


def compute_abs_waypoints(drone_positions, actions):
    """Add horizontal offsets to current positions and use the requested absolute altitude.

    Parameters
    ----------
    drone_positions : array-like, shape (N, 3)
        Current world positions in m.
    actions : array-like, shape (N, 3)
        Horizontal offsets and target altitude in m.

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Absolute world waypoints in m.
    """
    drone_positions = np.asarray(drone_positions, dtype=float)
    actions = np.asarray(actions, dtype=float)
    return np.stack(
        [
            drone_positions[:, 0] + actions[:, 0],
            drone_positions[:, 1] + actions[:, 1],
            actions[:, 2],
        ],
        axis=-1,
    )
