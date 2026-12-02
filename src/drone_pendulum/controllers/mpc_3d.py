"""Linear MPC for trajectory tracking with the 3D drone + double pendulum.

Unlike the geometric tracker (tracking_3d.py), this controller is payload-AWARE: its
prediction model contains the pendulum, so it knows the effective inertia about the
rigid axis, the swing modes about the hinge axis, and how a manoeuvre will excite them.
It also previews the reference over the whole horizon, so it starts turning before a
corner instead of reacting to the error afterwards.

Model (16 states, 4 inputs, one env step = control_dt):

    x = [p (3), theta (3), q (2), v (3), omega (3), q_dot (2)]
        p      position relative to spawn, world frame        [m]
        theta  attitude as a rotation vector (~roll, pitch, yaw for small angles)
        q      pendulum joint angles (relative, 0 = hanging)   [rad]
        v      linear velocity, world frame                    [m/s]
        omega  body angular velocity                           [rad/s]
        q_dot  joint rates                                     [rad/s]
    u = env action [thrust, roll_rate, pitch_rate, yaw_rate], normalized to [-1, 1]

    x_{k+1} = A x_k + B (u_k - u_hover) + c + d

A, B and c come from central finite differences through the env's own simulator
(including its inner P rate loop) about hover. c is the one-step drift at hover (the CAD
model's slightly off-axis centres of mass make it nonzero). d is a disturbance estimate
(offset-free MPC): the filtered one-step prediction error, which removes steady offsets
from model mismatch such as a wrong mass.

Optimal control problem, solved every step (condensed, inputs only):

    min_U  sum_{k=1..N} |x_k - xr_k|^2_Q + |x_N - xr_N|^2_P + sum_{k=0..N-1} |u_k - ur_k|^2_R
           + sum_k |u_k - u_{k-1}|^2_S
    s.t.   -1 <= u_k <= 1   (the env's hard action limits)

P is the LQR terminal cost (DARE). The reference xr comes from the trajectory and
differential flatness: position and velocity directly, roll/pitch from the reference
acceleration, body rates from the jerk, and zero joint angles and rates (in steady
acceleration the pendulum hangs along the thrust axis, so its RELATIVE angles are zero).

The QP 1/2 U'HU + f'U with box bounds is rewritten as a bounded least-squares problem
||L'U + L^-1 f||^2 (H = LL') and solved exactly by scipy.optimize.lsq_linear. When the
unconstrained optimum is already inside the bounds it is used directly (the usual case).

Limits: the model is linearized at hover with yaw = 0. It is accurate for tilts up to
~20-25 deg and yaw near zero, which covers the default trajectories. For aggressive
manoeuvres, re-linearize along the reference (LTV-MPC) or use the nonlinear tracker.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import lsq_linear

from drone_pendulum.controllers.base import Controller
from drone_pendulum.controllers.lqr_2d import solve_dare
from drone_pendulum.controllers.trajectories import Hover, Trajectory
from drone_pendulum.simulation.friction import without_frictionloss

NX, NU = 16, 4
STATE_NAMES = ("x", "y", "z", "th_x", "th_y", "th_z", "q1", "q2",
               "vx", "vy", "vz", "w_x", "w_y", "w_z", "q1_dot", "q2_dot")
P_, TH, Q_, V, W, QD = (slice(0, 3), slice(3, 6), slice(6, 8),
                        slice(8, 11), slice(11, 14), slice(14, 16))


def _quat_to_rotvec(q_wxyz) -> np.ndarray:
    r = np.zeros(3)
    mujoco.mju_quat2Vel(r, np.asarray(q_wxyz, dtype=float), 1.0)
    return r


def _rotvec_to_quat(r) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    angle = np.linalg.norm(r)
    q = np.zeros(4)
    if angle < 1e-12:
        q[0] = 1.0
    else:
        mujoco.mju_axisAngle2Quat(q, r / angle, angle)
    return q


def state_from_obs(obs) -> np.ndarray:
    """16-dim MPC state from DronePendulumEnv's Dict observation."""
    jp = np.asarray(obs["pendulum_joint_pos"], dtype=float)  # [s1, c1, s2, c2]
    return np.concatenate([
        np.asarray(obs["drone_position_delta"], dtype=float),
        _quat_to_rotvec(obs["drone_orientation"]),
        [np.arctan2(jp[0], jp[1]), np.arctan2(jp[2], jp[3])],
        np.asarray(obs["drone_linear_velocity"], dtype=float),
        np.asarray(obs["drone_angular_velocity"], dtype=float),
        np.asarray(obs["pendulum_joint_angular_velocities"], dtype=float),
    ])


def _read_state(sim, spawn) -> np.ndarray:
    # Read the pose from qpos, not xpos/xquat: after mj_step the latter still hold the
    # kinematics computed BEFORE the last physics substep. Differencing fresh-in /
    # stale-out states gives a model that moves 9/10 as far per step (A[p, v] = 0.018
    # instead of 0.020 s), and an MPC built on it runs ~2 steps ahead of the reference.
    # (The env's observation has the same one-substep (2 ms) lag on pose; as a pure
    # measurement delay it is harmless.)
    dm, d = sim.drone_model, sim.data
    adr = sim.model.jnt_qposadr[dm.drone_free_id]
    return np.concatenate([
        d.qpos[adr:adr + 3] - spawn,
        _quat_to_rotvec(d.qpos[adr + 3:adr + 7]),
        dm.get_joint_positions(),
        dm.get_drone_linear_velocity(),
        dm.get_drone_angular_velocity(frame="body"),
        dm.get_joint_velocities(),
    ])


def _write_state(sim, x, spawn) -> None:
    dm, m, d = sim.drone_model, sim.model, sim.data
    mujoco.mj_resetData(m, d)
    adr = m.jnt_qposadr[dm.drone_free_id]
    d.qpos[adr:adr + 3] = spawn + x[P_]
    d.qpos[adr + 3:adr + 7] = _rotvec_to_quat(x[TH])
    d.qpos[dm.joint1_qpos_adr], d.qpos[dm.joint2_qpos_adr] = x[Q_]
    dof = dm.drone_dof_adr
    d.qvel[dof:dof + 3] = x[V]
    d.qvel[dof + 3:dof + 6] = x[W]
    d.qvel[dm.joint1_dof_adr], d.qvel[dm.joint2_dof_adr] = x[QD]
    mujoco.mj_forward(m, d)


def linearize_3d(env, u_eq=None, eps: float = 1e-5):
    """One-env-step linear model about hover: x+ ~= A x + B (u - u_eq) + c.

    Uses the env's simulator and restores its state afterwards. Coulomb joint friction
    is switched off while differencing (it is not differentiable at rest; see
    simulation/friction.py).
    """
    env = env.unwrapped
    sim, n_sub = env.simulator, env.n_substeps
    m, d = sim.model, sim.data
    u_eq = np.zeros(NU) if u_eq is None else np.asarray(u_eq, dtype=float)
    spawn = m.qpos0[m.jnt_qposadr[sim.drone_model.drone_free_id]:][:3].copy()

    saved = (d.time, d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(),
             d.xfrc_applied.copy())

    def f(x, u):
        _write_state(sim, x, spawn)
        sim.step(u, n_substeps=n_sub)
        return _read_state(sim, spawn)

    x0 = np.zeros(NX)
    try:
        with without_frictionloss(m):
            c = f(x0, u_eq)
            A = np.zeros((NX, NX))
            for i in range(NX):
                e = np.zeros(NX)
                e[i] = eps
                A[:, i] = (f(x0 + e, u_eq) - f(x0 - e, u_eq)) / (2 * eps)
            B = np.zeros((NX, NU))
            for j in range(NU):
                e = np.zeros(NU)
                e[j] = eps
                B[:, j] = (f(x0, u_eq + e) - f(x0, u_eq - e)) / (2 * eps)
    finally:
        d.time, d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.xfrc_applied[:] = saved
        mujoco.mj_forward(m, d)
    return A, B, c


def _default_weights():
    # Bryson's rule: 1 / (acceptable deviation)^2.
    dev = np.array([0.02, 0.02, 0.02,      # position [m]
                    0.3, 0.3, 0.3,         # attitude [rad]  (loose: a means, not a goal)
                    0.15, 0.15,            # joint angles [rad]
                    0.2, 0.2, 0.2,         # velocity [m/s]
                    2.0, 2.0, 2.0,         # body rates [rad/s]
                    1.0, 1.0])             # joint rates [rad/s]
    return np.diag(1.0 / dev**2), np.diag([1.0, 3.0, 3.0, 3.0]), np.diag([1.0, 1.0, 1.0, 1.0])


def hinge_axis(model: mujoco.MjModel) -> np.ndarray:
    """Unit hinge axis of joint1 in the drone body frame (world frame at level hover)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    a = data.xaxis[model.joint("joint1").id].copy()
    return a / np.linalg.norm(a)


def _damping_weights(axis: np.ndarray):
    """Weights for swing damping: penalize ABSOLUTE link angles, looser position.

    The absolute angle of link 1 about the hinge is (axis . theta) + q1, and of link 2
    that plus q2. Penalizing these (as the planar LQR does) makes the controller use
    the drone's motion to damp the swing; a 5 cm / 0.1 rad budget settles a 3 N push
    on the original model in ~2.6 s, at ~3x the tracking error of the default weights.
    """
    W = np.eye(NX)
    W[6, 3:6] = axis
    W[7, 3:6] = axis
    W[7, 6] = 1.0
    W[14, 11:14] = axis
    W[15, 11:14] = axis
    W[15, 14] = 1.0
    dev = np.array([0.05, 0.05, 0.05, 0.3, 0.3, 0.3, 0.1, 0.1,
                    0.2, 0.2, 0.2, 2.0, 2.0, 2.0, 0.5, 0.5])
    _, R, S = _default_weights()
    return W.T @ np.diag(1.0 / dev**2) @ W, R, S


def _default_blocks(N: int) -> list[int]:
    """[1, 1, 1, 1, 2, 2, 4, 4, 8, 8, ...], the last block trimmed to fill N exactly."""
    blocks, size, k = [], 1, 0
    while k < N:
        for _ in range(4 if size == 1 else 2):
            n = min(size, N - k)
            if n > 0:
                blocks.append(n)
                k += n
        size = min(size * 2, 8)
    return blocks


class LinearMPC3D(Controller):
    """Linear MPC tracking a Trajectory with DronePendulumEnv (Dict observation).

    Keeps its own clock like TrackingController3D: the k-th act() after reset() is at
    t = k * env.control_dt, and the horizon previews t + dt ... t + N dt.
    """

    def __init__(self, env, trajectory: Trajectory | None = None, horizon: int = 40,
                 Q=None, R=None, S=None, disturbance_gain: float = 0.1,
                 use_reference_attitude: bool = True, move_blocks=None,
                 estimate_pendulum: bool = False, estimator_kwargs: dict | None = None,
                 objective: str = "tracking"):
        """
        env : DronePendulumEnv (its simulator is used to linearize, then restored).
        horizon : steps N (default 40 = 0.8 s at 50 Hz, longer than the slowest
            pendulum swing period of the CAD model and ~half of the original model's).
        Q, R, S : (16x16), (4x4), (4x4) weights on state error, input error and input
            change. Defaults: Bryson's rule, see _default_weights().
        disturbance_gain : filter gain in (0, 1] for the offset-free disturbance
            estimate; 0 disables it.
        use_reference_attitude : include flatness attitude/rate references (otherwise
            they are tracked to zero and only position/velocity carry the reference).
        move_blocks : lengths of the blocks over which each input is held constant
            (must sum to horizon). Default: the first 4 steps free, then blocks of
            2, 4 and 8 steps, i.e. 44 decision variables instead of 160 for N = 40.
            Pass [1] * horizon for a fully free input sequence.
        estimate_pendulum : if True, never read the joint angles or rates from the
            observation (they are not measured on the real drone). A Kalman filter
            (estimator_3d.PendulumKalmanFilter) estimates them, and a disturbance, from
            the drone's pose, velocity and body rates; its disturbance estimate replaces
            disturbance_gain's.
        estimator_kwargs : passed to PendulumKalmanFilter (noise std devs).
        objective : default weights when Q/R/S are not given. "tracking" (Bryson on
            relative joint angles, 2 cm position) tracks tightly but barely damps a
            large swing on the original model; "damping" (absolute link angles, 5 cm
            position, see _damping_weights) damps pushes quickly and tracks ~3x looser.
        """
        u = env.unwrapped
        self.dt = u.control_dt
        self.g = float(-u.simulator.model.opt.gravity[2])
        self.max_body_rate = u.simulator.actuation.max_body_rate
        self.trajectory = trajectory or Hover()
        self.N = int(horizon)
        self.blocks = (list(move_blocks) if move_blocks is not None
                       else _default_blocks(self.N))
        if sum(self.blocks) != self.N:
            raise ValueError(f"move_blocks must sum to the horizon ({self.N})")
        self.disturbance_gain = float(disturbance_gain)
        self.use_reference_attitude = use_reference_attitude

        if objective == "tracking":
            Qd, Rd, Sd = _default_weights()
        elif objective == "damping":
            Qd, Rd, Sd = _damping_weights(hinge_axis(u.simulator.model))
        else:
            raise ValueError(f"objective must be 'tracking' or 'damping', not {objective!r}")
        self.Q = np.asarray(Q if Q is not None else Qd, dtype=float)
        self.R = np.asarray(R if R is not None else Rd, dtype=float)
        self.S = np.asarray(S if S is not None else Sd, dtype=float)

        self.u_eq = np.zeros(NU)  # a = 0 is hover thrust in this env
        self.A, self.B, self.c = linearize_3d(env, self.u_eq)
        self.P = solve_dare(self.A, self.B, self.Q, self.R)
        self.estimator = None
        if estimate_pendulum:
            from drone_pendulum.controllers.estimator_3d import PendulumKalmanFilter
            self.estimator = PendulumKalmanFilter(self.A, self.B, self.c, self.u_eq,
                                                  **(estimator_kwargs or {}))
        self._build()
        self.reset()

    # ------------------------------------------------------------------ setup
    def _build(self):
        N, A, B = self.N, self.A, self.B
        # Stacked prediction X = Sx x0 + Su dU + Sw w, X = [x_1 .. x_N], dU = U - u_eq.
        Apow = [np.eye(NX)]
        for _ in range(N):
            Apow.append(A @ Apow[-1])
        Sx = np.vstack(Apow[1:])
        Su = np.zeros((N * NX, N * NU))
        Sw = np.zeros((N * NX, NX))
        for k in range(N):            # row block: x_{k+1}
            for j in range(k + 1):    # input u_j
                Su[k * NX:(k + 1) * NX, j * NU:(j + 1) * NU] = Apow[k - j] @ B
            Sw[k * NX:(k + 1) * NX] = sum(Apow[: k + 1])
        Qbar = np.kron(np.eye(N), self.Q)
        Qbar[-NX:, -NX:] = self.P
        Rbar = np.kron(np.eye(N), self.R)
        # Input-change penalty: D U - e0 u_prev with D the first-difference operator.
        D = np.eye(N * NU) - np.eye(N * NU, k=-NU)
        Sbar = np.kron(np.eye(N), self.S)

        # Move blocking: U = T Ub, the input is held constant within each block.
        T = np.zeros((N, len(self.blocks)))
        k = 0
        for b, n in enumerate(self.blocks):
            T[k:k + n, b] = 1.0
            k += n
        T = np.kron(T, np.eye(NU))
        self._T = T

        H = T.T @ (Su.T @ Qbar @ Su + Rbar + D.T @ Sbar @ D) @ T
        self.H = 0.5 * (H + H.T)
        self._cho = cho_factor(self.H, lower=True)
        self._L = np.tril(self._cho[0])
        self._SuQ = T.T @ Su.T @ Qbar
        self._Sx, self._Sw = Sx, Sw
        self._Rbar = T.T @ Rbar
        self._DtS0 = T.T @ (D.T @ Sbar)[:, :NU]  # multiplies u_prev (first block of D U)

    def reset(self) -> None:
        self.t = 0.0
        self.d_hat = np.zeros(NX)
        self._x_pred = None
        self._u_prev = self.u_eq.copy()
        self._first = True
        if self.estimator is not None:
            self.estimator.reset()
        self.last_debug: dict = {}

    # -------------------------------------------------------------- reference
    def _reference(self, t0):
        """Stacked state reference for x_1..x_N and input reference for u_0..u_{N-1}."""
        Xr = np.zeros((self.N, NX))
        Ur = np.tile(self.u_eq, (self.N, 1))
        g = self.g
        for k in range(self.N):
            r = self.trajectory(t0 + (k + 1) * self.dt)
            Xr[k, P_], Xr[k, V] = r.pos, r.vel
            if self.use_reference_attitude:
                # small-angle flatness: b3 ~ (th_y, -th_x, 1) parallel to a + g e3
                Xr[k, TH] = [-r.acc[1] / g, r.acc[0] / g, r.yaw]
                Xr[k, W] = [-r.jerk[1] / g, r.jerk[0] / g, r.yaw_rate]
            ru = self.trajectory(t0 + k * self.dt)
            Ur[k, 0] = ru.acc[2] / g  # thrust a = T / (m g) - 1
            if self.use_reference_attitude:
                Ur[k, 1:] = np.array([-ru.jerk[1] / g, ru.jerk[0] / g, ru.yaw_rate]) / self.max_body_rate
        return Xr.ravel(), Ur.ravel()

    # ------------------------------------------------------------------- act
    def act(self, obs, info=None):
        if self.estimator is not None:
            # drone-only measurements; joint states and disturbance from the filter
            from drone_pendulum.controllers.estimator_3d import measurement_from_obs
            x = self.estimator.update(measurement_from_obs(obs),
                                      None if self._first else self._u_prev)
            self.d_hat = self.estimator.d_hat
        else:
            x = state_from_obs(obs)
            # offset-free disturbance estimate from the last one-step prediction error
            if self._x_pred is not None and self.disturbance_gain > 0:
                err = x - self._x_pred
                err[P_] = 0.0; err[TH] = 0.0; err[Q_] = 0.0   # attribute it to the rates only
                # x_pred already contains d_hat, so this integrates the residual error
                self.d_hat = np.clip(self.d_hat + self.disturbance_gain * err, -0.2, 0.2)
        self._first = False
        w = self.c + self.d_hat

        Xr, Ur = self._reference(self.t)
        self.t += self.dt

        dUr = Ur - np.tile(self.u_eq, self.N)
        f = (self._SuQ @ (self._Sx @ x + self._Sw @ w - Xr)
             - self._Rbar @ dUr - self._DtS0 @ (self._u_prev - self.u_eq))
        nb = len(self.blocks)
        lb = np.tile(-1.0 - self.u_eq, nb)
        ub = np.tile(1.0 - self.u_eq, nb)

        dU = -cho_solve(self._cho, f)
        constrained = bool(np.any(dU < lb) or np.any(dU > ub))
        if constrained:
            # 1/2 dU'H dU + f'dU = 1/2 |L' dU + L^-1 f|^2 + const
            b = -solve_triangular(self._L, f, lower=True)
            dU = lsq_linear(self._L.T, b, bounds=(lb, ub), method="bvls").x

        u = np.clip(self.u_eq + dU[:NU], -1.0, 1.0)
        self._x_pred = self.A @ x + self.B @ (u - self.u_eq) + w
        self._u_prev = u
        self.last_debug = {"constrained": constrained, "d_hat": self.d_hat.copy(),
                           "x": x, "x_ref": Xr[:NX]}
        return u.astype(np.float32)
