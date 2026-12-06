"""Geometric (SE(3)) tracking controller, numpy only (Python 3.6+).

Port of drone_pendulum.controllers.tracking_3d.TrackingController3D.act without the
simulator: same law, same gains, same clipping. tests/test_deploy.py checks that both
give identical actions for identical inputs.

Frames (as in the simulator): world z up; body x forward, y left, z up (FLU).
Inputs:  position and velocity in world frame, attitude quaternion (w, x, y, z),
         body angular velocity (FLU).
Outputs: collective thrust T [N] along body z and commanded body rates [rad/s] (FLU).
"""

import numpy as np

E3 = np.array([0.0, 0.0, 1.0])


def quat_to_rotmat(q):
    """Rotation matrix of a unit quaternion (w, x, y, z), body -> world."""
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n if n > 0 else 0.0
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def _vee(W):
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


class GeometricController(object):
    """Body-rate-level geometric tracker (Lee / Mellinger), see tracking_3d.py.

    Parameters mirror TrackingController3D. For hardware keep
    compensate_rate_loop=False: PX4's own rate controller replaces the simulator's
    proportional rate loop that the compensation inverts.
    """

    def __init__(self, mass, max_thrust, max_body_rate, dt, g=9.81,
                 kp=(4.0, 4.0, 6.0), kd=(3.0, 3.0, 4.0), k_att=(6.0, 6.0, 3.0),
                 k_rate=15.0, max_tilt=np.deg2rad(35.0), use_feedforward=True,
                 compensate_rate_loop=False, inertia=None, rate_loop_gain=None,
                 ki=(0.0, 0.0, 0.0), max_integral_acc=3.0):
        self.mass = float(mass)
        self.max_thrust = float(max_thrust)
        self.max_body_rate = float(max_body_rate)
        self.dt = float(dt)
        self.g = float(g)
        self.kp = np.asarray(kp, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.k_att = np.asarray(k_att, dtype=float)
        self.k_rate = float(k_rate)
        self.max_tilt = float(max_tilt)
        self.use_feedforward = bool(use_feedforward)
        self.compensate_rate_loop = bool(compensate_rate_loop)
        if self.compensate_rate_loop and (inertia is None or rate_loop_gain is None):
            raise ValueError("compensate_rate_loop needs inertia and rate_loop_gain")
        self.inertia = None if inertia is None else np.asarray(inertia, dtype=float)
        self.rate_loop_gain = None if rate_loop_gain is None else float(rate_loop_gain)
        self.ki = np.asarray(ki, dtype=float)
        self.max_integral_acc = float(max_integral_acc)
        self.reset()

    def reset(self):
        self.integral_acc = np.zeros(3)
        self.last_debug = {}

    def compute(self, pos, vel, quat_wxyz, omega, ref):
        """One control step. `ref` has .pos .vel .acc .jerk .yaw .yaw_rate.

        Returns (thrust [N], omega_cmd [rad/s, FLU]); also fills last_debug.
        """
        pos = np.asarray(pos, dtype=float)
        vel = np.asarray(vel, dtype=float)
        omega = np.asarray(omega, dtype=float)
        R = quat_to_rotmat(quat_wxyz)
        a_ref = ref.acc if self.use_feedforward else np.zeros(3)
        j_ref = ref.jerk if self.use_feedforward else np.zeros(3)
        yaw_rate_ref = ref.yaw_rate if self.use_feedforward else 0.0

        # 1. desired force, tilt-limited
        self.integral_acc = np.clip(self.integral_acc - self.ki * (pos - ref.pos) * self.dt,
                                    -self.max_integral_acc, self.max_integral_acc)
        a_cmd = (a_ref - self.kp * (pos - ref.pos) - self.kd * (vel - ref.vel)
                 + self.integral_acc)
        F = self.mass * (a_cmd + self.g * E3)
        F[2] = max(F[2], 0.1 * self.mass * self.g)
        horiz = np.linalg.norm(F[:2])
        max_horiz = F[2] * np.tan(self.max_tilt)
        tilt_clamped = horiz > max_horiz
        if tilt_clamped:
            F[:2] *= max_horiz / horiz
        F_norm = float(np.linalg.norm(F))

        # 2. thrust along the current body z
        thrust = float(np.clip(F @ R[:, 2], 0.0, self.max_thrust))

        # 3. desired attitude
        b3_d = F / F_norm
        b1_c = np.array([np.cos(ref.yaw), np.sin(ref.yaw), 0.0])
        b2_d = np.cross(b3_d, b1_c)
        b2_d /= np.linalg.norm(b2_d)
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack([b1_d, b2_d, b3_d])

        # 4. attitude error (body frame)
        e_R = 0.5 * _vee(R_d.T @ R - R.T @ R_d)

        # 5. desired body rates: flatness feedforward + attitude feedback
        if tilt_clamped:
            w_d = np.array([0.0, 0.0, yaw_rate_ref * b3_d[2]])
        else:
            h = (self.mass / F_norm) * (j_ref - (b3_d @ j_ref) * b3_d)
            w_d = np.array([-h @ b2_d, h @ b1_d, yaw_rate_ref * b3_d[2]])
        omega_des = R.T @ R_d @ w_d - self.k_att * e_R

        # 6. optional rate-loop compensation (simulator only)
        if self.compensate_rate_loop:
            J = self.inertia
            torque = J @ (self.k_rate * (omega_des - omega)) + np.cross(omega, J @ omega)
            omega_cmd = omega + torque / self.rate_loop_gain
        else:
            omega_cmd = omega_des

        omega_cmd = np.clip(omega_cmd, -self.max_body_rate, self.max_body_rate)
        self.last_debug = {"R_d": R_d, "thrust": thrust, "omega_cmd": omega_cmd,
                           "e_R": e_R, "tilt_clamped": bool(tilt_clamped)}
        return thrust, omega_cmd

    def action(self, thrust, omega_cmd):
        """The simulator's normalized action for (thrust, omega_cmd)."""
        a = np.concatenate([[2.0 * thrust / self.max_thrust - 1.0],
                            np.asarray(omega_cmd) / self.max_body_rate])
        return np.clip(a, -1.0, 1.0)
