"""Compare the mocap rigid body's tilt with PX4's IMU attitude (Python 3.6+).

PX4's attitude comes from its calibrated accelerometer, so it knows where level is.
If the mocap rigid body was created while the drone was tilted, its frame carries a
fixed tilt error. Comparing the "up" direction seen in the body frame by both sources
measures that error in any pose, without needing a level surface. Heading is ignored
(PX4's yaw has no common reference with mocap).

    up_mocap = R_mocap^T e_z                 (world up, in the mocap body frame, FLU)
    up_px4   = flu(R_px4^T (-e_z_ned))       (world up, in PX4's body frame, as FLU)
    error    = rotation taking up_mocap to up_px4: roll about body x, pitch about body y

A fixed frame error gives the same roll/pitch error in every pose; a timing mismatch
or a moving drone gives a spread.

`fit_body_offset` goes further: from several different tilts it finds the whole fixed
rotation between the two body frames, heading included, so the rigid body can be created
in any orientation.
"""

import numpy as np


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rpy_ned_to_mat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def up_in_body_mocap(quat_wxyz):
    return _quat_to_mat(quat_wxyz).T @ np.array([0.0, 0.0, 1.0])


def up_in_body_px4(rpy_frd):
    up_frd = _rpy_ned_to_mat(*rpy_frd).T @ np.array([0.0, 0.0, -1.0])
    return np.array([up_frd[0], -up_frd[1], -up_frd[2]])   # FRD -> FLU


def tilt_error(quat_wxyz, rpy_frd):
    """(roll_err, pitch_err) in radians: the rotation (about body x, y) that takes the
    mocap body's 'up' onto PX4's. Positive roll_err means mocap's frame needs rolling
    by +roll_err about body x to match the IMU."""
    um, up = up_in_body_mocap(quat_wxyz), up_in_body_px4(rpy_frd)
    axis = np.cross(up, um)                 # rotation of the vector is opposite the frame's
    s, c = np.linalg.norm(axis), float(um @ up)
    if s < 1e-12:
        return 0.0, 0.0
    rv = axis / s * np.arctan2(s, c)
    return float(rv[0]), float(rv[1])


def fit_body_offset(quats_wxyz, rpys_frd):
    """Fixed rotation O with R_true = R_mocap O, from samples taken at several tilts.

    Both sources see the same world-up direction in their own body frame, so
    up_mocap = O up_px4 for every sample; O is the least-squares fit (Wahba, by SVD).
    Returns (O as a 3x3 matrix, rms residual [rad], excitation). Excitation is the mean
    sin^2 of the tilt spread about the worst-observed axis: 0 if every sample has the
    same tilt direction, when the rotation about that direction can't be found.
    """
    um = np.array([up_in_body_mocap(q) for q in quats_wxyz])
    up = np.array([up_in_body_px4(r) for r in rpys_frd])
    U, _, Vt = np.linalg.svd(um.T @ up)
    O = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    res = np.arccos(np.clip(np.sum(um * (up @ O.T), axis=1), -1.0, 1.0))
    excitation = float(np.linalg.eigvalsh(np.eye(3) - up.T @ up / len(up))[0])
    return O, float(np.sqrt(np.mean(res ** 2))), excitation
