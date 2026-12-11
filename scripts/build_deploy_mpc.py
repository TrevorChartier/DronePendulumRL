"""Build the flight MPC's matrices (deploy/models/mpc_hw.npz). Run on a laptop, not the drone:

    python scripts/build_deploy_mpc.py

deploy/mpc.py only needs numpy at run time; everything heavy happens here. The model is
the calibrated hardware model (deploy/models/drone_pendulum_hw.xml, Percy's
drone_pendulum_hw_lr.xml without meshes) plus what lies between a PX4 setpoint and the
drone's motion: one step of delay, PX4's rate loop, motor lag and air drag. With these the
simulated command-to-gyro lag matches the flights of 2026-12-06 (110-140 ms).

State (27) = [p, theta, q, v, omega, q_dot (16, as in mpc_3d.py),
              motor speeds / hover (4), rate-loop integrals (3), last command (4)]
Input (4)  = [throttle / hover throttle - 1, body rates (FLU) / RATE_UNIT]
A 6-dim constant disturbance on v and omega (off-centre battery, trim, wrong hover
throttle) is estimated by the Kalman filter and included in the prediction.
"""

import argparse
import os

import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "deploy", "models", "drone_pendulum_hw.xml")
OUT = os.path.join(ROOT, "deploy", "models", "mpc_hw.npz")

DT, SUB = 0.02, 10
KT = 4.262052e-6                                   # N / (rad/s)^2, from a PX4 log
RPM_MIN, RPM_MAX, MDL_FAC = 2000.0, 12000.0, 0.9   # VOXL ESC limits and THR_MDL_FAC
BW, KI = np.array([20.0, 20.0, 10.0]), np.array([10.0, 10.0, 4.0])     # PX4 rate loop
INERTIA = np.array([0.00241, 0.00424, 0.00612])
TAU_UP, TAU_DOWN = 0.055, 0.085                    # motor time constants, s
DRAG = 0.17                                        # 1/s, fitted on the geometric figure-8
RATE_UNIT = 3.0                                    # rad/s per unit input
HOVER_THROTTLE = 0.285                             # only the ratio to hover enters the model
NR, NX, NU, ND = 16, 27, 4, 6
DIST = np.r_[8:14]                                 # v and omega rows
MEAS = np.r_[0:6, 11:14]                           # p, theta, omega (velocity is inferred)


def _rads(rpm):
    return rpm * 2 * np.pi / 60


def curve(throttle):
    """Collective thrust [N] of PX4's throttle curve before scaling to the hover throttle."""
    c = max(float(throttle), 0.0)
    u = (-(1 - MDL_FAC) + np.sqrt((1 - MDL_FAC) ** 2 + 4 * MDL_FAC * c)) / (2 * MDL_FAC)
    return 4 * KT * _rads(RPM_MIN + (RPM_MAX - RPM_MIN) * u) ** 2


class Plant:
    """Drone + pendulum + motors + PX4 rate loop, driven by (throttle, rates in FLU)."""

    def __init__(self, xml=XML, linear=False, bw=1.0, kt=1.0, drag=DRAG, push=(0.0, 0.0), friction=0.65):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        self.linear, self.bw, self.kt, self.drag, self.push = linear, bw, kt, drag, np.array(push, float)
        self.m.dof_damping[6:8] = 3e-4 * friction
        self.m.dof_frictionloss[6:8] = 0.0 if linear else np.array([1e-3, 5e-4]) * friction
        self.body = self.m.body("drone").id
        self.mass = float(self.m.body_subtreemass[self.body])
        pos = np.array([self.m.site_pos[self.m.actuator_trnid[i, 0]] for i in range(4)])
        self.mix = np.linalg.inv(np.vstack([np.ones(4), pos[:, 1], -pos[:, 0], self.m.actuator_gear[:, 5]]))
        self.gain = self.mass * 9.81 / curve(HOVER_THROTTLE)
        self.w0 = np.sqrt(self.mass * 9.81 / 4 / KT)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.w = np.full(4, self.w0)
        self.ri = np.zeros(3)
        mujoco.mj_forward(self.m, self.d)

    def step(self, throttle, rates):
        d = self.d
        for _ in range(SUB):
            e = rates - d.qvel[3:6]
            self.ri = np.clip(self.ri + e * 0.002, -0.3, 0.3)
            tau = INERTIA * (BW * self.bw * e + KI * self.ri)
            f = np.clip(self.mix @ np.r_[self.gain * curve(throttle), tau],
                        KT * _rads(RPM_MIN) ** 2, KT * _rads(RPM_MAX) ** 2)
            wc = np.sqrt(f / KT)
            lag = 0.5 * (TAU_UP + TAU_DOWN) if self.linear else np.where(wc > self.w, TAU_UP, TAU_DOWN)
            self.w = self.w + (wc - self.w) * (1 - np.exp(-0.002 / lag))
            d.ctrl[:] = self.kt * KT * self.w ** 2
            d.xfrc_applied[self.body, :3] = np.r_[self.mass * (self.push - self.drag * d.qvel[:2]), 0.0]
            mujoco.mj_step(self.m, d)


def _f(pl, x, u):
    """One control step; the plant receives the previous command (one step of delay)."""
    pl.reset()
    d = pl.d
    d.qpos[:3] = x[:3] + [0, 0, 1.0]
    mujoco.mju_axisAngle2Quat(d.qpos[3:7], x[3:6] / max(np.linalg.norm(x[3:6]), 1e-12), np.linalg.norm(x[3:6]))
    d.qpos[7:9], d.qvel[:3], d.qvel[3:6], d.qvel[6:8] = x[6:8], x[8:11], x[11:14], x[14:16]
    pl.w, pl.ri = pl.w0 * (1 + x[16:20]), x[20:23].copy()
    pl.step(HOVER_THROTTLE * (1 + x[23]), RATE_UNIT * x[24:27])
    th = np.zeros(3)
    mujoco.mju_quat2Vel(th, d.qpos[3:7], 1.0)
    return np.r_[d.qpos[:3] - [0, 0, 1.0], th, d.qpos[7:9], d.qvel[:8], pl.w / pl.w0 - 1, pl.ri, u]


def linearize(eps=1e-5):
    pl = Plant(linear=True)
    x0, u0 = np.zeros(NX), np.zeros(NU)
    A = np.column_stack([(_f(pl, x0 + eps * e, u0) - _f(pl, x0 - eps * e, u0)) / (2 * eps) for e in np.eye(NX)])
    B = np.column_stack([(_f(pl, x0, u0 + eps * e) - _f(pl, x0, u0 - eps * e)) / (2 * eps) for e in np.eye(NU)])
    return A, B, _f(pl, x0, u0)


def kalman(A, qd_v=1.5e-4, qd_w=1e-3, q_w=2e-2, q_link=1e-5, q_linkrate=1e-3):
    """Steady-state filter on [x; d]: posterior gain M. Process noise per 20 ms step."""
    n = NX + ND
    Aa = np.eye(n)
    Aa[:NX, :NX] = A
    Aa[DIST, NX + np.arange(ND)] = 1.0
    Ca = np.zeros((len(MEAS), n))
    Ca[np.arange(len(MEAS)), MEAS] = 1.0
    q = np.r_[np.full(3, 5e-4), np.full(3, 5e-4), np.full(2, q_link), np.full(3, 5e-3), np.full(3, q_w),
              np.full(2, q_linkrate), np.full(4, 3e-3), np.full(3, 1e-4), np.full(4, 1e-6),
              np.full(3, qd_v), np.full(3, qd_w)]
    r = np.r_[np.full(3, 2e-3), np.full(3, 5e-3), np.full(3, 3e-2)]
    P = solve_discrete_are(Aa.T, Ca.T, np.diag(q ** 2), np.diag(r ** 2))
    return P @ Ca.T @ np.linalg.inv(Ca @ P @ Ca.T + np.diag(r ** 2))


def blocks_for(N):
    out, size = [], 1
    while sum(out) < N:
        out += [min(size, N - sum(out))] * 1 if size == 8 else [size] * 4
        size = min(2 * size, 8)
    while sum(out) > N:
        out[-1] -= sum(out) - N
    return out


def build(N=50, pos=0.2, vel=0.4, att=0.3, yaw=0.2, q=0.3, qd=2.0, omega=1.5,
          r=(1.0, 30.0, 30.0, 10.0), s=(24.0, 120.0, 120.0, 60.0), **kf):
    """Condensed MPC. Weights are 1 / (acceptable deviation)^2; r, s weight u and its change.

    The defaults are deliberately gentle (feedback gains like the geometric controller's).
    Tighter ones track no better in simulation, tip over with less extra delay, and lean on
    the link-angle estimates, which didn't match mocap in the flights of 2026-12-06.
    """
    A, B, c = linearize()
    dev = np.r_[np.full(3, pos), att, att, yaw, np.full(2, q), np.full(3, vel), np.full(3, omega), np.full(2, qd)]
    Q = np.zeros((NX, NX))
    Q[:NR, :NR] = np.diag(1 / dev ** 2)
    R, S = np.diag(np.array(r, float)), np.diag(np.array(s, float))
    P = solve_discrete_are(A, B, Q + 1e-9 * np.eye(NX), R)
    C = np.zeros((NX, ND))
    C[DIST, np.arange(ND)] = 1.0
    Sx, Sd, Sc, Su = np.zeros((N * NX, NX)), np.zeros((N * NX, ND)), np.zeros(N * NX), np.zeros((N * NX, N * NU))
    X, D, k0, U = np.eye(NX), np.zeros((NX, ND)), np.zeros(NX), np.zeros((NX, N * NU))
    for k in range(N):
        X, D, k0, U = A @ X, A @ D + C, A @ k0 + c, A @ U
        U[:, k * NU:(k + 1) * NU] += B
        row = slice(k * NX, (k + 1) * NX)
        Sx[row], Sd[row], Sc[row], Su[row] = X, D, k0, U
    Qb = np.kron(np.eye(N), Q)
    Qb[-NX:, -NX:] = P
    Rb, Sb = np.kron(np.eye(N), R), np.kron(np.eye(N), S)
    Df = np.eye(N * NU) - np.eye(N * NU, k=-NU)
    bl = blocks_for(N)
    T = np.kron(np.repeat(np.eye(len(bl)), bl, axis=0), np.eye(NU))
    H = T.T @ (Su.T @ Qb @ Su + Rb + Df.T @ Sb @ Df) @ T
    G = T.T @ Su.T @ Qb
    keep = (np.arange(N)[:, None] * NX + np.arange(NR)).ravel()      # reference: rigid states only
    return dict(A=A, B=B, c=c, M=kalman(A, **kf), H=0.5 * (H + H.T), Fx=G @ Sx, Fd=G @ Sd, Fc=G @ Sc,
                Fr=G[:, keep], Fu=T.T @ Rb, Fp=T.T @ (Df.T @ Sb)[:, :NU], N=N, dt=DT, rate_unit=RATE_UNIT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    out = build()
    np.savez_compressed(ap.parse_args().out, **out)
    print("wrote %s: %d decision variables, %d steps" % (OUT, out["H"].shape[0], out["N"]))
