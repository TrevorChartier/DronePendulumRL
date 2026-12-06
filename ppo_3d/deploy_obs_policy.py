"""Self-contained pure-NumPy runtime for the drone-only (observable) residual PPO policy on VOXL 2.

Zero PyTorch / MuJoCo / Gymnasium dependencies — requires only `numpy`.
Run on VOXL 2 with:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 7 python3 deploy_obs_policy.py --bench

Inputs required at 50 Hz (all world ENU / body FLU):
  - pos_enu (3):     drone position in world ENU (m)
  - vel_enu (3):     drone velocity in world ENU (m/s)
  - R_b2w (3, 3):    rotation matrix body-FLU -> world-ENU
  - gyro_flu (3):    body angular velocity (p, q, r) in FLU (rad/s)
  - acc_flu (3):     body specific force in FLU (m/s^2; [0, 0, +9.81] at level hover;
                     from PX4 FRD vehicle_acceleration: [ax, -ay, -az])
  - ref_pos/vel/acc (3 each) + ref_ahead_025s, ref_ahead_050s (3 each, world ENU)

Outputs ready for PX4 SET_ATTITUDE_TARGET:
  - thrust_sp:       calibrated normalized collective thrust [0, 1] (THR_MDL_FAC=0.90, 2000..12000 RPM)
  - rates_frd (3):   desired body angular rates [p, -q, -r] in PX4 FRD (rad/s)
  - thrust_n:        desired physical collective thrust (N, in [0, 15])
"""

import argparse
import platform
import time
from collections import deque

import numpy as np

THRUST_MAX = 15.0
MAX_RATE4 = np.radians([100.0, 100.0, 60.0])
NOMINAL_MASS_HW = 0.937  # kg (675 g drone+battery + 238 g links + 24 g m2)
KT_REAL = 4.262052e-6    # N / (rad/s)^2 calibrated from Dec 3 PX4 ULog (01_35_28.ulg)
T_MAX_REAL = 4.0 * KT_REAL * (12000.0 * 2.0 * np.pi / 60.0) ** 2  # ~26.92 N


def hw_thrust_to_px4(thrust_n: float) -> float:
    """Calibrated mapping: physical thrust (N) -> PX4 thrust_sp [0, 1]."""
    t = float(np.clip(thrust_n, 0.0, T_MAX_REAL))
    rpm = (60.0 / (2.0 * np.pi)) * np.sqrt(t / (4.0 * KT_REAL))
    u = float(np.clip((rpm - 2000.0) / 10000.0, 0.0, 1.0))
    return 0.1 * u + 0.9 * (u * u)


class ObservableResidualController:
    """Fast, pure-NumPy 50 Hz drone-only residual controller for VOXL 2."""

    def __init__(self, policy_npz, nominal_mass=NOMINAL_MASS_HW, dtype=np.float32):
        z = np.load(policy_npz)
        n_layers = int(z["n_layers"])
        self.W = [np.ascontiguousarray(z[f"W{i}"], dtype=dtype) for i in range(n_layers)]
        self.b = [np.ascontiguousarray(z[f"b{i}"], dtype=dtype) for i in range(n_layers)]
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

    def reset(self):
        self._hist.clear()
        self._last_action.fill(0.0)
        self._initialized = False

    def pd_action(self, pos_enu, vel_enu, R_b2w, ref_pos, ref_vel, ref_acc) -> np.ndarray:
        ax = -2.5 * (pos_enu[0] - ref_pos[0]) - 2.5 * (vel_enu[0] - ref_vel[0]) + ref_acc[0]
        ay = -2.5 * (pos_enu[1] - ref_pos[1]) - 2.5 * (vel_enu[1] - ref_vel[1]) + ref_acc[1]
        az = -2.5 * (pos_enu[2] - ref_pos[2]) - 2.5 * (vel_enu[2] - ref_vel[2]) + ref_acc[2] + 9.81
        r02, r12, r22 = R_b2w[0, 2], R_b2w[1, 2], R_b2w[2, 2]
        T = self.nominal_mass * (ax * r02 + ay * r12 + az * r22)
        an = (ax * ax + ay * ay + az * az) ** 0.5
        inv_an = 1.0 / an if an > 1e-9 else 0.0
        zx, zy, zz = ax * inv_an, ay * inv_an, az * inv_an
        # cross(R[:, 2], z_des)
        cx = r12 * zz - r22 * zy
        cy = r22 * zx - r02 * zz
        cz = r02 * zy - r12 * zx
        # R.T @ c
        ex = R_b2w[0, 0] * cx + R_b2w[1, 0] * cy + R_b2w[2, 0] * cz
        ey = R_b2w[0, 1] * cx + R_b2w[1, 1] * cy + R_b2w[2, 1] * cz
        a0 = 2.0 * min(max(T, 0.0), THRUST_MAX) / THRUST_MAX - 1.0
        a1 = min(max(6.0 * ex / MAX_RATE4[0], -1.0), 1.0)
        a2 = min(max(6.0 * ey / MAX_RATE4[1], -1.0), 1.0)
        return np.array([a0, a1, a2, 0.0], dtype=np.float64)

    def step(
        self,
        pos_enu,
        vel_enu,
        R_b2w,
        gyro_flu,
        acc_flu,
        ref_pos,
        ref_vel=None,
        ref_acc=None,
        ref_ahead_025s=None,
        ref_ahead_050s=None,
    ):
        """Compute one 50 Hz control step -> (thrust_sp_px4, rates_frd, thrust_n, a_final)."""
        if ref_vel is None:
            ref_vel = np.zeros(3)
        if ref_acc is None:
            ref_acc = np.zeros(3)
        if ref_ahead_025s is None:
            ref_ahead_025s = ref_pos
        if ref_ahead_050s is None:
            ref_ahead_050s = ref_pos

        a_pd = self.pd_action(pos_enu, vel_enu, R_b2w, ref_pos, ref_vel, ref_acc)
        prev_a = a_pd if not self._initialized else self._last_action

        RT = R_b2w.T
        frame = np.empty(self.frame_dim, dtype=self.dtype)
        frame[0:3] = RT @ vel_enu
        frame[3:6] = -R_b2w[2, :]
        frame[6:9] = gyro_flu
        frame[9:12] = acc_flu
        frame[12:16] = prev_a

        if not self._initialized:
            for _ in range(self.hist_len):
                self._hist.append(frame)
            self._initialized = True
        else:
            self._hist.append(frame)

        # Fill preallocated obs vector (avoids allocation overhead on VOXL 2)
        buf = self._obs_buf
        for i, fr in enumerate(self._hist):
            buf[i * 16:(i + 1) * 16] = fr

        e = pos_enu - ref_pos
        en = float((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) ** 0.5)
        if en > 2.0:
            e = e * (2.0 / en)
        base = self.hist_len * 16
        buf[base:base + 3] = RT @ e
        buf[base + 3:base + 6] = RT @ (vel_enu - ref_vel)
        buf[base + 6:base + 9] = RT @ ref_acc
        buf[base + 9:base + 12] = RT @ (ref_ahead_025s - ref_pos)
        buf[base + 12:base + 15] = RT @ (ref_ahead_050s - ref_pos)
        buf[base + 15:base + 19] = a_pd

        # MLP forward pass
        x = np.clip((buf - self.mean) * self.inv_std, -self.clip, self.clip)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        a_rl = np.clip(x, -1.0, 1.0).astype(np.float64)

        a = np.clip(a_pd + self.residual * a_rl, -1.0, 1.0)
        self._last_action[:] = a

        thrust_n = 0.5 * THRUST_MAX * (a[0] + 1.0)
        thrust_sp = hw_thrust_to_px4(thrust_n)
        rates_frd = np.array([a[1] * MAX_RATE4[0], -a[2] * MAX_RATE4[1], -a[3] * MAX_RATE4[2]], dtype=np.float64)
        return thrust_sp, rates_frd, thrust_n, a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--iters", type=int, default=5000)
    args = p.parse_args()

    ctrl = ObservableResidualController(args.policy, dtype=np.float32)
    pos = np.array([0.05, -0.02, 5.01])
    vel = np.array([0.1, -0.05, 0.02])
    R = np.eye(3)
    gyro = np.array([0.01, -0.02, 0.0])
    acc = np.array([0.1, -0.05, 9.81])
    ref = np.array([0.0, 0.0, 5.0])

    for _ in range(200):
        ctrl.step(pos, vel, R, gyro, acc, ref)
    dts = np.empty(args.iters, dtype=np.float64)
    for i in range(args.iters):
        t0 = time.perf_counter()
        ctrl.step(pos, vel, R, gyro, acc, ref)
        dts[i] = (time.perf_counter() - t0) * 1e3
    print(
        f"Python {platform.python_version()} | NumPy {np.__version__} | arch={platform.machine()} | "
        f"full step (f32, obs+hist+PD+MLP+px4_thrust): "
        f"mean={dts.mean():.3f}ms ({1000/dts.mean():.0f} Hz) | med={np.median(dts):.3f}ms | "
        f"p95={np.percentile(dts, 95):.3f}ms | p99={np.percentile(dts, 99):.3f}ms | max={dts.max():.3f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
