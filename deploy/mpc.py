"""Linear MPC with a Kalman filter for the drone + double pendulum (Python 3.6+, numpy only).

The flight version of drone_pendulum.controllers.mpc_3d. Its matrices come from
scripts/build_deploy_mpc.py (see there for the model). Each 20 ms step:
  1. The Kalman filter updates the state from position, attitude and gyro. It also infers
     what isn't measured: velocity, link angles, motor speeds, and a steady disturbance
     (off-centre battery, trim, wrong hover throttle).
  2. The MPC picks the inputs that best follow the next second of the trajectory, within
     limits on throttle and body rates, and the first one is sent.
Everything is in the heading frame: world axes turned to the heading at engagement, which
the MPC holds. The model is linear about hover, so core.py hands over to the geometric
controller if the drone gets far from that (see `leaving_model`).
"""

import os

import numpy as np

from deploy.state import _quat_mul

NR, NX, NU = 16, 27, 4
MEAS = np.r_[0:6, 11:14]


def _rotvec(q):
    q = np.asarray(q, float) * (1.0 if q[0] >= 0 else -1.0)
    s = np.linalg.norm(q[1:])
    return 2.0 * q[1:] if s < 1e-9 else q[1:] / s * 2.0 * np.arctan2(s, q[0])


def solve_box_qp(H, f, lo, hi, x0, step, iters=80):
    """min 1/2 x'Hx + f'x, lo <= x <= hi, by accelerated projected gradient (step = 1/L)."""
    x = y = np.clip(x0, lo, hi)
    t = 1.0
    for _ in range(iters):
        xn = np.clip(y - step * (H @ y + f), lo, hi)
        if (y - xn) @ (xn - x) > 0:          # overshooting: restart the momentum
            t = 1.0
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = xn + (t - 1) / tn * (xn - x)
        done = np.max(np.abs(xn - x)) < 1e-6
        x, t = xn, tn
        if done:
            break
    return x


class FlightMPC(object):
    MAX_ERROR = 0.25                          # m: the reference is pulled to within this
    LIMITS = np.array([0.3, 0.4, 0.4, 0.3])   # throttle +-30 % of hover, rates +-1.2 (yaw 0.9) rad/s

    MAX_DIST = np.array([0.06] * 3 + [0.4] * 3)     # per step: 3 m/s^2, 20 rad/s^2

    def __init__(self, model_path, hover_throttle, g=9.81):
        if not os.path.exists(model_path):
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), model_path)
        z = np.load(model_path)
        self.A, self.B, self.c, self.M = z["A"], z["B"], z["c"], z["M"]
        self.H, self.Fx, self.Fd, self.Fc = z["H"], z["Fx"], z["Fd"], z["Fc"]
        self.Fr, self.Fu, self.Fp = z["Fr"], z["Fu"], z["Fp"]
        self.N, self.dt, self.rate_unit = int(z["N"]), float(z["dt"]), float(z["rate_unit"])
        self.Hinv = np.linalg.inv(self.H)
        # Scale the variables so the gradient steps converge quickly.
        self._s = 1.0 / np.sqrt(np.diag(self.H))
        self._Hs = self.H * self._s[:, None] * self._s[None, :]
        self._step = 1.0 / np.linalg.eigvalsh(self._Hs)[-1]
        self._hi = np.tile(self.LIMITS, self.H.shape[0] // NU)
        self.hover_throttle, self.g = float(hover_throttle), float(g)
        self.reset()

    def reset(self, yaw0=0.0):
        self.yaw0 = float(yaw0)
        c, s = np.cos(yaw0), np.sin(yaw0)
        self.Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])     # world -> heading frame
        self.qz = np.array([np.cos(yaw0 / 2), 0.0, 0.0, -np.sin(yaw0 / 2)])
        self.x = None
        self.d = np.zeros(6)
        self.u = np.zeros(NU)
        self.constrained = False
        self._grid = {}                       # path points already worked out, by time step

    # ------------------------------------------------------------------ estimate
    def _estimate(self, pos, vel, quat, omega):
        y = np.r_[self.Rz @ pos, _rotvec(_quat_mul(self.qz, quat)), omega]
        if self.x is None:                    # links hanging still, motors at hover
            self.x = np.zeros(NX)
            self.x[MEAS] = y
            self.x[8:11] = self.Rz @ vel
            return
        x = self.A @ self.x + self.B @ self.u + self.c
        x[8:14] += self.d
        z = np.r_[x, self.d] + self.M @ (y - x[MEAS])
        self.x, self.d = z[:NX], np.clip(z[NX:], -self.MAX_DIST, self.MAX_DIST)
        # PX4's rate integrator is limited; without this its estimate winds up.
        self.x[20:23] = np.clip(self.x[20:23], -0.3, 0.3)

    # ----------------------------------------------------------------- reference
    def _reference(self, traj, t):
        """Stacked references for states 1..N and inputs 0..N-1, from differential flatness.
        Interpolated between points every dt, so each step only works out one or two new ones."""
        i0 = int(np.floor(t / self.dt))
        frac = t / self.dt - i0
        idx = range(i0 + 1, i0 + self.N + 2)
        self._grid = {i: self._grid[i] if i in self._grid else self._point(traj(i * self.dt)) for i in idx}
        G = np.array([self._grid[i] for i in idx])
        Xr = (1 - frac) * G[:-1] + frac * G[1:]
        Ur = np.zeros((self.N, NU))
        Ur[:, 1:] = Xr[:, 11:14] / self.rate_unit
        e = self.x[:3] - Xr[0, :3]
        n = np.linalg.norm(e)
        if n > self.MAX_ERROR:                # far off: come back gently
            Xr[:, :3] += e * (1 - self.MAX_ERROR / n)
        return Xr.ravel(), Ur.ravel()

    def _point(self, r):
        x = np.zeros(NR)
        a, j = self.Rz @ r.acc, self.Rz @ r.jerk
        x[0:3], x[8:11] = self.Rz @ r.pos, self.Rz @ r.vel
        x[3:6] = -a[1] / self.g, a[0] / self.g, r.yaw
        x[11:14] = -j[1] / self.g, j[0] / self.g, r.yaw_rate
        return x

    def compute(self, pos, vel, quat_wxyz, omega, traj, t):
        """traj(t) -> RefPoint (position relative to the engage point, yaw to the engage
        heading). Returns (throttle, body rates [rad/s, FLU])."""
        self._estimate(pos, vel, quat_wxyz, omega)
        Xr, Ur = self._reference(traj, t)
        f = self.Fx @ self.x + self.Fd @ self.d + self.Fc - self.Fr @ Xr - self.Fu @ Ur - self.Fp @ self.u
        U = -self.Hinv @ f
        self.constrained = bool(np.any(np.abs(U) > self._hi))
        if self.constrained:
            U = self._s * solve_box_qp(self._Hs, self._s * f, -self._hi / self._s, self._hi / self._s,
                                       U / self._s, self._step)
        self.u = U[:NU].copy()
        return self.hover_throttle * (1.0 + self.u[0]), self.rate_unit * self.u[1:]

    # -------------------------------------------------------------------- checks
    def leaving_model(self, pos, quat_wxyz, ref_pos):
        """Why the linear model can't be trusted any more, or None."""
        if self.x is not None and not (np.all(np.isfinite(self.x)) and np.all(np.isfinite(self.u))):
            return "the MPC's numbers are not finite"
        rv = _rotvec(_quat_mul(self.qz, quat_wxyz))
        tilt, yaw = np.degrees(np.linalg.norm(rv[:2])), np.degrees(abs(rv[2]))
        err = np.linalg.norm(np.asarray(pos) - ref_pos)
        if tilt > 20.0:
            return "tilt is %.0f deg (MPC limit 20)" % tilt
        if yaw > 25.0:
            return "heading is %.0f deg off (MPC limit 25)" % yaw
        if err > 0.4:
            return "%.2f m from the path (MPC limit 0.40)" % err
        return None

    @property
    def disturbance_acc(self):
        """Estimated steady acceleration from unmodelled forces, world frame [m/s^2]."""
        return self.Rz.T @ self.d[:3] / self.dt

    @property
    def link_angles(self):
        return np.full(2, np.nan) if self.x is None else self.x[6:8]
