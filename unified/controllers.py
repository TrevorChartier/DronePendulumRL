"""Unified controller implementations sharing the canonical HW-LR simulator interface.

Every controller implements:
    reset(sim, origin, traj) -> None
    act(sim, origin, traj, t) -> np.ndarray shape (4,) normalized action in [-1, 1]^4
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are

from unified.sim import (
    CONTROL_DT,
    KT_HW,
    MAX_RATES,
    NOM_M2,
    THRUST_MAX,
    UnifiedHWLRSim,
    phys_to_norm,
    norm_to_phys,
)
from unified.trajectories import RefPoint, Trajectory

E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


# --------------------------------------------------------------------------- PD baseline
def pd_action_norm(
    pos: np.ndarray,
    vel: np.ndarray,
    R: np.ndarray,
    origin: np.ndarray,
    ref: RefPoint,
    nominal_mass: float,
    use_ff: bool = True,
) -> np.ndarray:
    """Cascaded pendulum-unaware PD tracker (exact match to obs_env.py / env4.py)."""
    rp = origin + ref.pos
    rv = ref.vel if use_ff else np.zeros(3)
    ra = ref.acc if use_ff else np.zeros(3)
    acc = -2.5 * (pos - rp) - 2.5 * (vel - rv) + ra + np.array([0.0, 0.0, 9.81])
    T = nominal_mass * float(acc @ R[:, 2])
    z_des = acc / np.linalg.norm(acc)
    err_body = R.T @ np.cross(R[:, 2], z_des)
    w_des = np.array([6.0 * err_body[0], 6.0 * err_body[1], 0.0], dtype=np.float64)
    return np.array([
        2.0 * np.clip(T, 0.0, THRUST_MAX) / THRUST_MAX - 1.0,
        np.clip(w_des[0] / MAX_RATES[0], -1.0, 1.0),
        np.clip(w_des[1] / MAX_RATES[1], -1.0, 1.0),
        np.clip(w_des[2] / MAX_RATES[2], -1.0, 1.0),
    ], dtype=np.float64)


class PDController:
    def __init__(self, nominal_mass: float = 0.937):
        self.nominal_mass = float(nominal_mass)

    def reset(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory) -> None:
        self.nominal_mass = sim.nominal_mass

    def act(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory, t: float) -> np.ndarray:
        st = sim.get_state()
        return pd_action_norm(st["pos"], st["vel"], st["R"], origin, traj(t), self.nominal_mass)


# ------------------------------------------------------------------ Geometric SE(3) tracker
def _vee(W: np.ndarray) -> np.ndarray:
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=np.float64)


class GeometricTracker:
    """Exact port of deploy/geometric.py (SE(3) tracker, compensate_rate_loop=False)."""

    def __init__(
        self,
        kp=(4.0, 4.0, 6.0),
        kd=(3.0, 3.0, 4.0),
        k_att=(6.0, 6.0, 3.0),
        max_tilt_deg: float = 35.0,
        ki=(0.0, 0.0, 0.0),
        max_integral_acc: float = 3.0,
        hold_initial_yaw: bool = True,
    ):
        self.kp = np.asarray(kp, dtype=np.float64)
        self.kd = np.asarray(kd, dtype=np.float64)
        self.k_att = np.asarray(k_att, dtype=np.float64)
        self.max_tilt = np.deg2rad(max_tilt_deg)
        self.ki = np.asarray(ki, dtype=np.float64)
        self.max_integral_acc = float(max_integral_acc)
        self.hold_initial_yaw = bool(hold_initial_yaw)
        self.mass = 0.937
        self.yaw0 = 0.0
        self.integral_acc = np.zeros(3, dtype=np.float64)

    def reset(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory) -> None:
        self.mass = sim.nominal_mass
        self.integral_acc = np.zeros(3, dtype=np.float64)
        self.yaw0 = float(sim.get_state()["euler"][2]) if self.hold_initial_yaw else 0.0

    def act(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory, t: float) -> np.ndarray:
        st = sim.get_state()
        ref = traj(t)
        pos, vel, R = st["pos"], st["vel"], st["R"]
        rp = origin + ref.pos
        self.integral_acc = np.clip(
            self.integral_acc - self.ki * (pos - rp) * CONTROL_DT,
            -self.max_integral_acc, self.max_integral_acc,
        )
        a_cmd = ref.acc - self.kp * (pos - rp) - self.kd * (vel - ref.vel) + self.integral_acc
        F = self.mass * (a_cmd + 9.81 * E3)
        F[2] = max(F[2], 0.1 * self.mass * 9.81)
        horiz = float(np.linalg.norm(F[:2]))
        max_horiz = F[2] * np.tan(self.max_tilt)
        tilt_clamped = horiz > max_horiz
        if tilt_clamped:
            F[:2] *= max_horiz / horiz
        F_norm = float(np.linalg.norm(F))

        thrust = float(np.clip(F @ R[:, 2], 0.0, THRUST_MAX))
        b3_d = F / F_norm
        yaw_ref = self.yaw0 + ref.yaw
        b1_c = np.array([np.cos(yaw_ref), np.sin(yaw_ref), 0.0])
        b2_d = np.cross(b3_d, b1_c)
        b2_d /= np.linalg.norm(b2_d)
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack([b1_d, b2_d, b3_d])

        e_R = 0.5 * _vee(R_d.T @ R - R.T @ R_d)
        if tilt_clamped:
            w_d = np.array([0.0, 0.0, ref.yaw_rate * b3_d[2]])
        else:
            h = (self.mass / F_norm) * (ref.jerk - (b3_d @ ref.jerk) * b3_d)
            w_d = np.array([-h @ b2_d, h @ b1_d, ref.yaw_rate * b3_d[2]])
        omega_cmd = R.T @ R_d @ w_d - self.k_att * e_R
        return phys_to_norm(np.array([thrust, omega_cmd[0], omega_cmd[1], omega_cmd[2]]))


# --------------------------------------------------------------- Linear MPC (27-state HW-LR)
MPC_NR, MPC_NX, MPC_NU, MPC_ND = 16, 27, 4, 6
MPC_DIST = np.r_[8:14]
MPC_MEAS_KF = np.r_[0:6, 11:14]          # drone-only: p(3), rotvec(3), omega(3)
MPC_MEAS_FULL = np.r_[0:16]              # full-state: p, rotvec, q, v, omega, qd


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def _rotvec(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64) * (1.0 if q[0] >= 0 else -1.0)
    s = float(np.linalg.norm(q[1:]))
    return 2.0 * q[1:] if s < 1e-9 else q[1:] / s * 2.0 * np.arctan2(s, q[0])


def _solve_box_qp(H, f, lo, hi, x0, step, iters=120):
    x = y = np.clip(x0, lo, hi)
    t = 1.0
    for _ in range(iters):
        xn = np.clip(y - step * (H @ y + f), lo, hi)
        if float((y - xn) @ (xn - x)) > 0:
            t = 1.0
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = xn + (t - 1.0) / tn * (xn - x)
        done = float(np.max(np.abs(xn - x))) < 1e-6
        x, t = xn, tn
        if done:
            break
    return x


def _blocks_for(N: int) -> list[int]:
    out, size = [], 1
    while sum(out) < N:
        out += [min(size, N - sum(out))] * 1 if size == 8 else [size] * 4
        size = min(2 * size, 8)
    while sum(out) > N:
        out[-1] -= sum(out) - N
    return out


def _mpc_plant_step(sim: UnifiedHWLRSim, x: np.ndarray, u_delta: np.ndarray, u_eq_norm: np.ndarray) -> np.ndarray:
    """One 20 ms step of the 27-state HW-LR plant for finite-difference linearization.

    State (27):
      [p(3), rotvec(3), q(2), v(3), omega(3), qd(2),
       motor_omega/w0 - 1 (4), rate_int(3), prev_u_delta(4)]
    Input (4): u_delta = a_norm - u_eq_norm (where a_norm in [-1, 1]^4).
    """
    sim.reset_state(pos=(0.0, 0.0, 5.0), m2_kg=NOM_M2)
    d = sim.data
    w0 = np.sqrt(sim.nominal_mass * 9.81 / 4.0 / KT_HW)
    d.qpos[:3] = x[:3] + np.array([0.0, 0.0, 5.0])
    ang = float(np.linalg.norm(x[3:6]))
    if ang > 1e-12:
        mujoco.mju_axisAngle2Quat(d.qpos[3:7], x[3:6] / ang, ang)
    else:
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[sim.jq:sim.jq + 2] = x[6:8]
    d.qvel[:3] = x[8:11]
    d.qvel[3:6] = x[11:14]
    d.qvel[sim.jv:sim.jv + 2] = x[14:16]
    sim.omega = w0 * (1.0 + x[16:20])
    sim.rate_int = x[20:23].copy()
    # Apply the PREVIOUS delayed command x[23:27] during this step
    sim.pending = deque([u_eq_norm + x[23:27]])
    mujoco.mj_forward(sim.model, d)
    sim.step_norm(u_eq_norm + u_delta)
    th = np.zeros(3, dtype=np.float64)
    mujoco.mju_quat2Vel(th, d.qpos[3:7], 1.0)
    return np.r_[
        d.qpos[:3] - np.array([0.0, 0.0, 5.0]),
        th,
        d.qpos[sim.jq:sim.jq + 2],
        d.qvel[:3],
        d.qvel[3:6],
        d.qvel[sim.jv:sim.jv + 2],
        sim.omega / w0 - 1.0,
        sim.rate_int,
        u_delta,
    ]


def build_hw_mpc_matrices(
    N: int = 45,
    pos: float = 0.16,
    vel: float = 0.45,
    att: float = 0.30,
    yaw: float = 0.35,
    q: float = 0.25,
    qd: float = 1.8,
    omega: float = 1.5,
    r=(0.6, 2.5, 2.5, 2.5),
    s=(4.0, 12.0, 12.0, 8.0),
    eps: float = 1e-5,
) -> dict[str, np.ndarray]:
    """Linearize UnifiedHWLRSim(linear_mode=True) about hover and condense QP + KFs."""
    sim = UnifiedHWLRSim(latency_steps=1, linear_mode=True)
    u_eq_norm = phys_to_norm(np.array([sim.hover_thrust, 0.0, 0.0, 0.0]))
    x0 = np.zeros(MPC_NX, dtype=np.float64)
    u0 = np.zeros(MPC_NU, dtype=np.float64)
    A = np.column_stack([
        (_mpc_plant_step(sim, x0 + eps * e, u0, u_eq_norm) - _mpc_plant_step(sim, x0 - eps * e, u0, u_eq_norm)) / (2 * eps)
        for e in np.eye(MPC_NX)
    ])
    B = np.column_stack([
        (_mpc_plant_step(sim, x0, u0 + eps * e, u_eq_norm) - _mpc_plant_step(sim, x0, u0 - eps * e, u_eq_norm)) / (2 * eps)
        for e in np.eye(MPC_NU)
    ])
    c = _mpc_plant_step(sim, x0, u0, u_eq_norm)

    dev = np.r_[np.full(3, pos), att, att, yaw, np.full(2, q), np.full(3, vel), np.full(3, omega), np.full(2, qd)]
    Q = np.zeros((MPC_NX, MPC_NX))
    Q[:MPC_NR, :MPC_NR] = np.diag(1.0 / (dev ** 2))
    R = np.diag(np.asarray(r, dtype=np.float64))
    S = np.diag(np.asarray(s, dtype=np.float64))
    P = solve_discrete_are(A, B, Q + 1e-9 * np.eye(MPC_NX), R)

    C = np.zeros((MPC_NX, MPC_ND))
    C[MPC_DIST, np.arange(MPC_ND)] = 1.0
    Sx = np.zeros((N * MPC_NX, MPC_NX))
    Sd = np.zeros((N * MPC_NX, MPC_ND))
    Sc = np.zeros(N * MPC_NX)
    Su = np.zeros((N * MPC_NX, N * MPC_NU))
    X, D, k0, U = np.eye(MPC_NX), np.zeros((MPC_NX, MPC_ND)), np.zeros(MPC_NX), np.zeros((MPC_NX, N * MPC_NU))
    for k in range(N):
        X = A @ X
        D = A @ D + C
        k0 = A @ k0 + c
        U = A @ U
        U[:, k * MPC_NU:(k + 1) * MPC_NU] += B
        row = slice(k * MPC_NX, (k + 1) * MPC_NX)
        Sx[row], Sd[row], Sc[row], Su[row] = X, D, k0, U

    Qb = np.kron(np.eye(N), Q)
    Qb[-MPC_NX:, -MPC_NX:] = P
    Rb = np.kron(np.eye(N), R)
    Sb = np.kron(np.eye(N), S)
    Df = np.eye(N * MPC_NU) - np.eye(N * MPC_NU, k=-MPC_NU)
    bl = _blocks_for(N)
    T = np.kron(np.repeat(np.eye(len(bl)), bl, axis=0), np.eye(MPC_NU))
    H = T.T @ (Su.T @ Qb @ Su + Rb + Df.T @ Sb @ Df) @ T
    G = T.T @ Su.T @ Qb
    keep = (np.arange(N)[:, None] * MPC_NX + np.arange(MPC_NR)).ravel()

    # Build steady-state Kalman gains for both drone-only KF and full-state observer
    def make_kf(meas_idx, r_std):
        n = MPC_NX + MPC_ND
        Aa = np.eye(n)
        Aa[:MPC_NX, :MPC_NX] = A
        Aa[MPC_DIST, MPC_NX + np.arange(MPC_ND)] = 1.0
        Ca = np.zeros((len(meas_idx), n))
        Ca[np.arange(len(meas_idx)), meas_idx] = 1.0
        q_proc = np.r_[
            np.full(3, 5e-4), np.full(3, 5e-4), np.full(2, 1e-4),
            np.full(3, 5e-3), np.full(3, 2e-2), np.full(2, 5e-3),
            np.full(4, 3e-3), np.full(3, 1e-4), np.full(4, 1e-6),
            np.full(3, 2e-4), np.full(3, 1e-3),
        ]
        Pk = solve_discrete_are(Aa.T, Ca.T, np.diag(q_proc ** 2), np.diag(r_std ** 2))
        return Pk @ Ca.T @ np.linalg.inv(Ca @ Pk @ Ca.T + np.diag(r_std ** 2))

    M_kf = make_kf(MPC_MEAS_KF, np.r_[np.full(3, 1e-3), np.full(3, 3e-3), np.full(3, 1e-2)])
    M_full = make_kf(
        MPC_MEAS_FULL,
        np.r_[np.full(3, 5e-4), np.full(3, 1e-3), np.full(2, 1e-3),
              np.full(3, 2e-3), np.full(3, 5e-3), np.full(2, 5e-3)],
    )
    return dict(
        A=A, B=B, c=c, M_kf=M_kf, M_full=M_full,
        H=0.5 * (H + H.T), Fx=G @ Sx, Fd=G @ Sd, Fc=G @ Sc,
        Fr=G[:, keep], Fu=T.T @ Rb, Fp=T.T @ (Df.T @ Sb)[:, :MPC_NU],
        N=np.array(N), dt=np.array(CONTROL_DT), u_eq_norm=u_eq_norm,
    )


class LinearMPCController:
    """27-state HW-LR Linear MPC supporting full-state or drone-only KF modes."""

    MAX_ERROR = 0.45
    MAX_DIST = np.array([0.08] * 3 + [0.5] * 3, dtype=np.float64)

    def __init__(self, matrices: dict[str, np.ndarray], full_state: bool = True, align_yaw: bool = True):
        self.z = matrices
        self.full_state = bool(full_state)
        self.align_yaw = bool(align_yaw)
        self.A, self.B, self.c = matrices["A"], matrices["B"], matrices["c"]
        self.M = matrices["M_full"] if full_state else matrices["M_kf"]
        self.meas_idx = MPC_MEAS_FULL if full_state else MPC_MEAS_KF
        self.H = matrices["H"]
        self.Fx, self.Fd, self.Fc = matrices["Fx"], matrices["Fd"], matrices["Fc"]
        self.Fr, self.Fu, self.Fp = matrices["Fr"], matrices["Fu"], matrices["Fp"]
        self.N = int(matrices["N"])
        self.dt = float(matrices["dt"])
        self.u_eq = matrices["u_eq_norm"].astype(np.float64)
        self.Hinv = np.linalg.inv(self.H)
        self._s = 1.0 / np.sqrt(np.diag(self.H))
        self._Hs = self.H * self._s[:, None] * self._s[None, :]
        self._step = 1.0 / float(np.linalg.eigvalsh(self._Hs)[-1])
        n_blocks = self.H.shape[0] // MPC_NU
        self._lo = np.tile(-1.0 - self.u_eq, n_blocks)
        self._hi = np.tile(1.0 - self.u_eq, n_blocks)

        self.yaw0 = 0.0
        self.Rz = np.eye(3)
        self.qz = np.array([1.0, 0.0, 0.0, 0.0])
        self.x = None
        self.d = np.zeros(MPC_ND)
        self.u = np.zeros(MPC_NU)
        self._grid: dict[int, np.ndarray] = {}

    def reset(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory) -> None:
        st = sim.get_state()
        self.yaw0 = float(st["euler"][2]) if self.align_yaw else 0.0
        c, s = np.cos(self.yaw0), np.sin(self.yaw0)
        self.Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        self.qz = np.array([np.cos(0.5 * self.yaw0), 0.0, 0.0, -np.sin(0.5 * self.yaw0)])
        self.x = None
        self.d = np.zeros(MPC_ND)
        self.u = -self.u_eq.copy()  # matches initial pending=zeros(4) -> u_delta = 0 - u_eq
        self._grid = {}

    def _estimate(self, st: dict[str, np.ndarray], origin: np.ndarray) -> None:
        pos_rel = self.Rz @ (st["pos"] - origin)
        rv = _rotvec(_quat_mul(self.qz, st["quat"]))
        vel_rel = self.Rz @ st["vel"]
        if self.full_state:
            y = np.r_[pos_rel, rv, st["q"], vel_rel, st["omega"], st["qd"]]
        else:
            y = np.r_[pos_rel, rv, st["omega"]]

        if self.x is None:
            self.x = np.zeros(MPC_NX, dtype=np.float64)
            self.x[self.meas_idx] = y
            if not self.full_state:
                self.x[8:11] = vel_rel
            self.x[23:27] = self.u
            return

        x_pred = self.A @ self.x + self.B @ self.u + self.c
        x_pred[MPC_DIST] += self.d
        z = np.r_[x_pred, self.d] + self.M @ (y - x_pred[self.meas_idx])
        self.x = z[:MPC_NX]
        self.d = np.clip(z[MPC_NX:], -self.MAX_DIST, self.MAX_DIST)
        if self.full_state:
            # Anchor measured rigid-body + pendulum states cleanly to true readings
            self.x[:16] = y
        self.x[20:23] = np.clip(self.x[20:23], -0.3, 0.3)

    def _point(self, r: RefPoint) -> np.ndarray:
        x = np.zeros(MPC_NR, dtype=np.float64)
        a, j = self.Rz @ r.acc, self.Rz @ r.jerk
        x[0:3] = self.Rz @ r.pos
        x[8:11] = self.Rz @ r.vel
        x[3:6] = [-a[1] / 9.81, a[0] / 9.81, r.yaw]
        x[11:14] = [-j[1] / 9.81, j[0] / 9.81, r.yaw_rate]
        return x

    def _reference(self, traj: Trajectory, t: float) -> tuple[np.ndarray, np.ndarray]:
        i0 = int(np.floor(t / self.dt))
        frac = t / self.dt - i0
        idx = range(i0 + 1, i0 + self.N + 2)
        self._grid = {i: self._grid[i] if i in self._grid else self._point(traj(i * self.dt)) for i in idx}
        G = np.array([self._grid[i] for i in idx])
        Xr = (1.0 - frac) * G[:-1] + frac * G[1:]
        Ur = np.zeros((self.N, MPC_NU), dtype=np.float64)
        Ur[:, 1:] = Xr[:, 11:14] / MAX_RATES
        e = self.x[:3] - Xr[0, :3]
        n = float(np.linalg.norm(e))
        if n > self.MAX_ERROR:
            Xr[:, :3] += e * (1.0 - self.MAX_ERROR / n)
        return Xr.ravel(), Ur.ravel()

    def act(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory, t: float) -> np.ndarray:
        st = sim.get_state()
        self._estimate(st, origin)
        Xr, Ur = self._reference(traj, t)
        f = self.Fx @ self.x + self.Fd @ self.d + self.Fc - self.Fr @ Xr - self.Fu @ Ur - self.Fp @ self.u
        U = -self.Hinv @ f
        if np.any(U < self._lo) or np.any(U > self._hi):
            U = self._s * _solve_box_qp(
                self._Hs, self._s * f, self._lo / self._s, self._hi / self._s, U / self._s, self._step
            )
        self.u = U[:MPC_NU].copy()
        return np.clip(self.u_eq + self.u, -1.0, 1.0)


# ------------------------------------------------------------------ Pure-NumPy PPO Policies
class NumpyPolicy:
    """Pure-NumPy 2x256 tanh MLP with VecNormalize obs stats (matches SB3 to <1e-6)."""

    def __init__(self, npz_path: str | Path):
        z = np.load(str(npz_path))
        self.obs_mean = z["obs_mean"].astype(np.float64)
        self.obs_inv_std = 1.0 / np.sqrt(z["obs_var"].astype(np.float64) + float(z.get("eps", 1e-8)))
        self.clip_obs = float(z.get("clip_obs", 10.0))
        n = int(z["n_layers"])
        self.layers = [(z[f"W{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(n)]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((np.asarray(obs, dtype=np.float64) - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        for W, b in self.layers[:-1]:
            x = np.tanh(W @ x + b)
        W, b = self.layers[-1]
        return np.clip(W @ x + b, -1.0, 1.0)


class ObsV3LRController:
    """Exact deployed drone-only observable residual PPO (obs_v3_lr, 259-D obs)."""

    HIST_LEN = 15

    def __init__(self, npz_path: str | Path, residual_scale: float = 0.5):
        self.policy = NumpyPolicy(npz_path)
        self.residual_scale = float(residual_scale)
        self.hist: deque[np.ndarray] = deque(maxlen=self.HIST_LEN)
        self.last_a = np.zeros(4, dtype=np.float64)
        self.nominal_mass = 0.937

    def reset(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory) -> None:
        self.nominal_mass = sim.nominal_mass
        self.hist.clear()
        st = sim.get_state()
        ref0 = traj(0.0)
        a_pd = pd_action_norm(st["pos"], st["vel"], st["R"], origin, ref0, self.nominal_mass)
        self.last_a = a_pd.copy()
        frame = self._frame(st, a_pd)
        for _ in range(self.HIST_LEN):
            self.hist.append(frame)

    @staticmethod
    def _frame(st: dict[str, np.ndarray], prev_a: np.ndarray) -> np.ndarray:
        R = st["R"]
        v_body = R.T @ st["vel"]
        g_body = -R[2, :]
        return np.concatenate([v_body, g_body, st["omega"], st["acc_flu"], prev_a]).astype(np.float32)

    def act(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory, t: float) -> np.ndarray:
        st = sim.get_state()
        ref = traj(t)
        R = st["R"]
        a_pd = pd_action_norm(st["pos"], st["vel"], R, origin, ref, self.nominal_mass)
        if sim.steps > 0:
            self.hist.append(self._frame(st, self.last_a))

        e = st["pos"] - (origin + ref.pos)
        en = float(np.linalg.norm(e))
        if en > 2.0:
            e = e * (2.0 / en)
        now = ref.pos
        ahead1 = traj(t + 0.25).pos - now
        ahead2 = traj(t + 0.50).pos - now
        ctx = np.concatenate([
            R.T @ e,
            R.T @ (st["vel"] - ref.vel),
            R.T @ ref.acc,
            R.T @ ahead1,
            R.T @ ahead2,
            a_pd,
        ]).astype(np.float32)
        obs = np.concatenate([np.asarray(self.hist, dtype=np.float32).reshape(-1), ctx])
        raw = self.policy(obs)
        applied = np.clip(a_pd + self.residual_scale * raw, -1.0, 1.0)
        self.last_a = applied.copy()
        return applied


class FullStatePPOController:
    """Full-state PPO policy (Direct 35-D or Residual+Preview 45-D) in HW-LR."""

    def __init__(
        self,
        npz_path: str | Path,
        preview: bool = True,
        residual_scale: float = 0.5,
        rot90_adapter: bool = False,
    ):
        self.policy = NumpyPolicy(npz_path)
        self.preview = bool(preview)
        self.residual_scale = float(residual_scale)
        self.rot90_adapter = bool(rot90_adapter)
        self.action_hist: deque[np.ndarray] = deque(maxlen=2)
        self.nominal_mass = 0.937

    def reset(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory) -> None:
        self.nominal_mass = sim.nominal_mass
        self.action_hist = deque([np.zeros(4, dtype=np.float64), np.zeros(4, dtype=np.float64)], maxlen=2)

    @staticmethod
    def _rot90_action_to_fb(a: np.ndarray) -> np.ndarray:
        # Q = Rz(+90 deg): [p_fb, q_fb, r_fb] = [-q_hw, +p_hw, r_hw]
        return np.array([a[0], -a[2], a[1], a[3]], dtype=np.float64)

    @staticmethod
    def _rot90_action_to_hw(a_fb: np.ndarray) -> np.ndarray:
        # Inverse Q^T: [p_hw, q_hw, r_hw] = [+q_fb, -p_fb, r_fb]
        return np.array([a_fb[0], a_fb[2], -a_fb[1], a_fb[3]], dtype=np.float64)

    def act(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory, t: float) -> np.ndarray:
        st = sim.get_state()
        ref = traj(t)
        R = st["R"]
        e = st["pos"] - (origin + ref.pos)
        en = float(np.linalg.norm(e))
        if en > 2.0:
            e = e * (2.0 / en)
        a_pd = pd_action_norm(st["pos"], st["vel"], R, origin, ref, self.nominal_mass)

        if self.rot90_adapter:
            # Map HW-LR (+X hinge) to CAD-FB (+Y hinge) via Q = Rz(+90 deg):
            # R_fb = R_hw @ Q^T, w_fb = Q @ w_hw, theta/qd IDENTICAL!
            Q_T = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            R_obs = R @ Q_T
            w_obs = np.array([-st["omega"][1], st["omega"][0], st["omega"][2]])
            hist_obs = [self._rot90_action_to_fb(a) for a in self.action_hist]
            pd_obs = self._rot90_action_to_fb(a_pd)
        else:
            R_obs = R
            w_obs = st["omega"]
            hist_obs = list(self.action_hist)
            pd_obs = a_pd

        parts = [
            e, st["vel"] - ref.vel, ref.acc, R_obs.reshape(-1), w_obs,
            np.sin(st["q"]), np.cos(st["q"]), st["qd"], np.asarray(hist_obs).reshape(-1),
        ]
        if self.preview:
            now = ref.pos
            parts.extend([traj(t + 0.25).pos - now, traj(t + 0.50).pos - now])
        if self.residual_scale > 0.0:
            parts.append(pd_obs)
        obs = np.concatenate(parts).astype(np.float32)

        raw = self.policy(obs)
        if self.rot90_adapter:
            raw = self._rot90_action_to_hw(raw)
        applied = np.clip(a_pd + self.residual_scale * raw, -1.0, 1.0) if self.residual_scale > 0.0 else raw
        self.action_hist.append(applied.copy())
        return applied
