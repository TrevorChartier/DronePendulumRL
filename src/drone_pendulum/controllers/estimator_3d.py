"""Kalman filter for the 3D drone + double pendulum from drone-only measurements.

On the real drone the link angles are not measured: only the drone's pose and velocity
(motion capture) and body rates (gyro) are. The pendulum still shows up in those
signals, because its swing pushes back on the drone, so the joint states are observable
through the model. This filter recovers them, so the payload-aware controllers (the
linear MPC) can run without joint sensors.

Model: the same one-step linear model as the MPC (mpc_3d.linearize_3d), augmented with a
6-dim disturbance d on the velocity and body-rate states (offset-free estimation):

    x_{k+1} = A x_k + B (u_k - u_hover) + c + E d_k
    d_{k+1} = d_k
    y_k     = C x_k + noise,   y = [p, theta, v, omega]   (12 of the 16 states)

d absorbs steady model errors (a wrong mass, off-axis centres of mass, actuation
mismatch) so they don't bias the joint estimates. The filter uses its steady-state
gain, computed once from the Riccati equation, so each step is two small matrix
products.

Limits: the estimate is only as good as the model. The CAD payload is light, so its
swing moves the drone ~10x less than on the original model, and the joint estimates are
correspondingly more sensitive to unmodelled actuation dynamics. Identify the real
rate loop and thrust map before relying on it in flight.
"""

from __future__ import annotations

import numpy as np

from drone_pendulum.controllers.lqr_2d import solve_dare
from drone_pendulum.controllers.mpc_3d import NU, NX, linearize_3d

# Measured states: position, attitude (rotation vector), velocity, body rates.
MEASURED = np.r_[0:6, 8:14]
NY = len(MEASURED)
# Disturbance enters the velocity and body-rate rows.
DIST_ROWS = np.r_[8:14]
ND = len(DIST_ROWS)


def default_noise():
    """Process and measurement noise (std devs) for the filter.

    Measurement: mocap ~1 mm and ~0.3 deg, velocity from mocap ~1 cm/s, gyro ~0.6 deg/s.
    Process: small on kinematics, larger on accelerations (unmodelled forces) and on the
    joint rates (unmodelled bearing friction), slow random walk on the disturbance.
    """
    q = np.r_[np.full(3, 1e-4), np.full(3, 1e-4), np.full(2, 1e-4),   # p, theta, q
              np.full(3, 1e-2), np.full(3, 2e-2), np.full(2, 5e-2)]   # v, omega, q_dot
    qd = np.full(ND, 2e-3)
    r = np.r_[np.full(3, 1e-3), np.full(3, 5e-3), np.full(3, 1e-2), np.full(3, 1e-2)]
    return q, qd, r


class PendulumKalmanFilter:
    """Steady-state Kalman filter on the augmented model [x (16); d (6)].

    Call reset(), then update(y_or_obs, u_prev) once per control step with the
    measurement taken AFTER u_prev was applied. x_hat and d_hat hold the estimates.
    """

    def __init__(self, A, B, c, u_eq=None, process_std=None, dist_std=None, meas_std=None):
        q, qd, r = default_noise()
        q = np.asarray(process_std if process_std is not None else q, float)
        qd = np.asarray(dist_std if dist_std is not None else qd, float)
        r = np.asarray(meas_std if meas_std is not None else r, float)
        self.u_eq = np.zeros(NU) if u_eq is None else np.asarray(u_eq, float)

        n = NX + ND
        E = np.zeros((NX, ND))
        E[DIST_ROWS, np.arange(ND)] = 1.0
        self.Aa = np.block([[A, E], [np.zeros((ND, NX)), np.eye(ND)]])
        self.Ba = np.vstack([B, np.zeros((ND, NU))])
        self.ca = np.r_[c, np.zeros(ND)]
        self.Ca = np.zeros((NY, n))
        self.Ca[np.arange(NY), MEASURED] = 1.0

        Qn = np.diag(np.r_[q, qd] ** 2)
        Rn = np.diag(r ** 2)
        # Filter Riccati equation = control Riccati equation of the dual (A', C').
        P = solve_dare(self.Aa.T, self.Ca.T, Qn, Rn)      # prior covariance
        self.P_prior = P
        self.M = P @ self.Ca.T @ np.linalg.inv(self.Ca @ P @ self.Ca.T + Rn)  # update gain
        self.P_post = P - self.M @ self.Ca @ P
        self.reset()

    @classmethod
    def from_env(cls, env, **kw):
        A, B, c = linearize_3d(env)
        return cls(A, B, c, **kw)

    def reset(self):
        self.z = None

    @property
    def x_hat(self) -> np.ndarray:
        return self.z[:NX].copy()

    @property
    def d_hat(self) -> np.ndarray:
        """Disturbance estimate as a 16-vector (nonzero on the velocity and rate rows)."""
        d = np.zeros(NX)
        d[DIST_ROWS] = self.z[NX:]
        return d

    def std(self) -> np.ndarray:
        """Steady-state posterior standard deviation of each of the 16 states."""
        return np.sqrt(np.diag(self.P_post)[:NX])

    def update(self, y, u_prev=None) -> np.ndarray:
        """Fuse one measurement y (12-vector, ordered as MEASURED). Returns x_hat."""
        y = np.asarray(y, float)
        if self.z is None:
            # Start from the measured drone state, pendulum hanging still, no disturbance.
            self.z = np.zeros(NX + ND)
            self.z[MEASURED] = y
            return self.x_hat
        u = self.u_eq if u_prev is None else np.asarray(u_prev, float)
        z_prior = self.Aa @ self.z + self.Ba @ (u - self.u_eq) + self.ca
        self.z = z_prior + self.M @ (y - self.Ca @ z_prior)
        return self.x_hat


SENSOR_NOISE = dict(pos=1e-3, att=5e-3, vel=1e-2, gyro=1e-2)  # std devs, as in default_noise


def add_sensor_noise(obs, rng: np.random.Generator, scale: float = 1.0) -> dict:
    """Copy of the observation with mocap/IMU-like Gaussian noise on the drone states.

    Position 1 mm, attitude 0.3 deg (a random small rotation), velocity 1 cm/s, gyro
    0.6 deg/s, all times `scale`. The joint entries are left untouched; a controller
    running on the filter never reads them.
    """
    import mujoco

    o = {k: np.array(v, dtype=float) for k, v in obs.items()}
    n = {k: v * scale for k, v in SENSOR_NOISE.items()}
    o["drone_position_delta"] += rng.normal(0.0, n["pos"], 3)
    o["drone_linear_velocity"] += rng.normal(0.0, n["vel"], 3)
    o["drone_angular_velocity"] += rng.normal(0.0, n["gyro"], 3)
    r = rng.normal(0.0, n["att"], 3)
    angle = np.linalg.norm(r)
    if angle > 0:
        dq, q = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, r / angle, angle)
        mujoco.mju_mulQuat(q, o["drone_orientation"], dq)
        o["drone_orientation"] = q
    return o


def measurement_from_obs(obs) -> np.ndarray:
    """The 12 drone-only measurements from DronePendulumEnv's observation."""
    from drone_pendulum.controllers.mpc_3d import state_from_obs
    return state_from_obs(obs)[MEASURED]
