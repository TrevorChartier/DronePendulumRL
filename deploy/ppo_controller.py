"""Drone-only (observable) residual PPO controller for VOXL 2 deployment (Python 3.6+, NumPy only).

Matches `ppo_3d/dp/obs_env.py` (`ObservableDronePendulumEnv`) and `obs_v2_asym_ppo`:
  - 15-step (0.30 s @ 50 Hz) yaw-invariant body-FLU history buffer:
      [v_body(3), g_body(3), gyro_flu(3), acc_flu(3), a_prev(4)]  -> 240 dims
  - 19-dim body-FLU tracking context:
      [pos_err_b(3), vel_err_b(3), ref_acc_b(3), ahead_025_b(3), ahead_050_b(3), a_pd(4)]
  - Residual command: a = clip(a_pd + residual * policy(obs), -1, 1)
  - Action mapping: thrust_N = 7.5 * (a[0] + 1) in [0, 15] N,
                    rates_flu = a[1:] * [100, 100, 60] deg/s
  - Calibrated PX4 thrust conversion: THR_MDL_FAC=0.90, VOXL_ESC_RPM 2000..12000, kT=4.262e-6
"""

from collections import deque
import os

import numpy as np

THRUST_MAX = 15.0
MAX_RATE4 = np.radians([100.0, 100.0, 60.0])


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def px4_rpm_thrust_to_throttle(thrust_n, kt=4.262052e-6, thr_mdl_fac=0.90,
                               rpm_min=2000.0, rpm_max=12000.0,
                               min_throttle=0.05, max_throttle=0.60):
    """Calibrated mapping: physical collective thrust (N) -> PX4 thrust_sp [0, 1]."""
    omega_max = rpm_max * (2.0 * np.pi / 60.0)
    t_max = 4.0 * kt * (omega_max * omega_max)
    t = float(np.clip(thrust_n, 0.0, t_max))
    rpm = (60.0 / (2.0 * np.pi)) * np.sqrt(t / (4.0 * kt))
    u = float(np.clip((rpm - rpm_min) / (rpm_max - rpm_min), 0.0, 1.0))
    thr = (1.0 - thr_mdl_fac) * u + thr_mdl_fac * (u * u)
    return float(np.clip(thr, min_throttle, max_throttle))


class ObservablePPOController(object):
    """Pure-NumPy 50 Hz observable residual PPO controller."""

    def __init__(self, policy_path, nominal_mass=0.937, dtype=np.float32):
        if not os.path.isabs(policy_path) and not os.path.exists(policy_path):
            # Also check relative to repo root (parent of deploy/)
            cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), policy_path)
            if os.path.exists(cand):
                policy_path = cand
        z = np.load(policy_path)
        n_layers = int(z["n_layers"])
        self.W = [np.ascontiguousarray(z["W%d" % i], dtype=dtype) for i in range(n_layers)]
        self.b = [np.ascontiguousarray(z["b%d" % i], dtype=dtype) for i in range(n_layers)]
        self.mean = np.ascontiguousarray(z["obs_mean"], dtype=dtype)
        self.inv_std = np.ascontiguousarray(1.0 / np.sqrt(z["obs_var"].astype(np.float64) + 1e-8), dtype=dtype)
        self.clip = dtype(float(z["clip_obs"]))
        self.residual = float(z["residual"])
        self.hist_len = int(z["hist_len"]) if "hist_len" in z else 15
        self.nominal_mass = float(nominal_mass)
        self.dtype = dtype

        self.frame_dim = 16
        self.obs_dim = self.hist_len * self.frame_dim + 19
        self._obs_buf = np.empty(self.obs_dim, dtype=dtype)
        self._hist = deque(maxlen=self.hist_len)
        self._last_action = np.zeros(4, dtype=np.float64)
        self._initialized = False
        self.acc_source = None

    def reset(self):
        self._hist.clear()
        self._last_action.fill(0.0)
        self._initialized = False
        self.acc_source = None

    def pd_action(self, pos, vel, R, ref_pos, ref_vel, ref_acc):
        ax = -2.5 * (pos[0] - ref_pos[0]) - 2.5 * (vel[0] - ref_vel[0]) + ref_acc[0]
        ay = -2.5 * (pos[1] - ref_pos[1]) - 2.5 * (vel[1] - ref_vel[1]) + ref_acc[1]
        az = -2.5 * (pos[2] - ref_pos[2]) - 2.5 * (vel[2] - ref_vel[2]) + ref_acc[2] + 9.81
        r02, r12, r22 = R[0, 2], R[1, 2], R[2, 2]
        T = self.nominal_mass * (ax * r02 + ay * r12 + az * r22)
        an = (ax * ax + ay * ay + az * az) ** 0.5
        inv_an = 1.0 / an if an > 1e-9 else 0.0
        zx, zy, zz = ax * inv_an, ay * inv_an, az * inv_an
        cx = r12 * zz - r22 * zy
        cy = r22 * zx - r02 * zz
        cz = r02 * zy - r12 * zx
        ex = R[0, 0] * cx + R[1, 0] * cy + R[2, 0] * cz
        ey = R[0, 1] * cx + R[1, 1] * cy + R[2, 1] * cz
        a0 = 2.0 * min(max(T, 0.0), THRUST_MAX) / THRUST_MAX - 1.0
        a1 = min(max(6.0 * ex / MAX_RATE4[0], -1.0), 1.0)
        a2 = min(max(6.0 * ey / MAX_RATE4[1], -1.0), 1.0)
        return np.array([a0, a1, a2, 0.0], dtype=np.float64)

    def compute(self, pos, vel, quat_wxyz, omega_flu, ref, acc_flu=None,
                ref_ahead_025=None, ref_ahead_050=None):
        """Return (thrust_n, omega_cmd_flu) matching GeometricController.compute()."""
        R = _quat_to_mat(quat_wxyz)
        RT = R.T
        ref_pos = np.asarray(ref.pos, dtype=np.float64)
        ref_vel = np.asarray(ref.vel, dtype=np.float64)
        ref_acc = np.asarray(ref.acc, dtype=np.float64)
        a1_pos = ref_pos if ref_ahead_025 is None else np.asarray(ref_ahead_025, dtype=np.float64)
        a2_pos = ref_pos if ref_ahead_050 is None else np.asarray(ref_ahead_050, dtype=np.float64)

        if acc_flu is not None:
            acc = np.asarray(acc_flu, dtype=np.float64)
            self.acc_source = "px4_imu"
        else:
            # Fallback to gravity specific force in body FLU (+9.81 along world +z)
            acc = 9.81 * R[2, :]
            self.acc_source = "gravity_fallback"

        a_pd = self.pd_action(pos, vel, R, ref_pos, ref_vel, ref_acc)
        prev_a = a_pd if not self._initialized else self._last_action

        frame = np.empty(self.frame_dim, dtype=self.dtype)
        frame[0:3] = RT @ vel
        frame[3:6] = -R[2, :]
        frame[6:9] = omega_flu
        frame[9:12] = acc
        frame[12:16] = prev_a

        if not self._initialized:
            for _ in range(self.hist_len):
                self._hist.append(frame)
            self._initialized = True
        else:
            self._hist.append(frame)

        buf = self._obs_buf
        for i, fr in enumerate(self._hist):
            buf[i * 16:(i + 1) * 16] = fr

        e = pos - ref_pos
        en = float((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) ** 0.5)
        if en > 2.0:
            e = e * (2.0 / en)
        base = self.hist_len * 16
        buf[base:base + 3] = RT @ e
        buf[base + 3:base + 6] = RT @ (vel - ref_vel)
        buf[base + 6:base + 9] = RT @ ref_acc
        buf[base + 9:base + 12] = RT @ (a1_pos - ref_pos)
        buf[base + 12:base + 15] = RT @ (a2_pos - ref_pos)
        buf[base + 15:base + 19] = a_pd

        x = np.clip((buf - self.mean) * self.inv_std, -self.clip, self.clip)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        a_rl = np.clip(x, -1.0, 1.0).astype(np.float64)

        a = np.clip(a_pd + self.residual * a_rl, -1.0, 1.0)
        self._last_action[:] = a

        thrust_n = 0.5 * THRUST_MAX * (a[0] + 1.0)
        omega_flu_cmd = a[1:] * MAX_RATE4
        return float(thrust_n), omega_flu_cmd
