"""Hardware-targeted, drone-only (observable) residual environment for ObservableResidualPPO.

Subclasses `DronePendulumEnv4` using the weighed hardware model (`assets/drone_pendulum_hw.xml`:
675 g drone+battery, 238 g links, nominal 24 g m2 -> 937 g total) and calibrated Starling D0012
propulsion (`KT_HW = 4.262e-6` fitted from Dec 3 PX4 ULog `01_35_28.ulg`).

Observation (`259` dims, 100% yaw-invariant & drone-only, no pendulum sensors):
  - History buffer (`H = 15` steps = 0.30 s, oldest -> newest, `15 * 16 = 240` dims):
      Each frame in body FLU:
        v_body (3)    = R^T @ vel_world
        g_body (3)    = R^T @ [0, 0, -1]
        gyro (3)      = body angular velocity (p, q, r)
        acc_body (3)  = body specific force (FLU; [0, 0, +9.81] at level hover;
                        from PX4 FRD vehicle_acceleration: [ax, -ay, -az])
        a_prev (4)    = applied action in [-1, 1]^4
  - Current tracking context (`19` dims, body FLU):
        pos_err_body (3)  = R^T @ clip_norm(pos - ref_pos, 2.0)
        vel_err_body (3)  = R^T @ (vel - ref_vel)
        ref_acc_body (3)  = R^T @ ref_acc
        preview1_body (3) = R^T @ (ref(t + 0.25 s) - ref(t))
        preview2_body (3) = R^T @ (ref(t + 0.50 s) - ref(t))
        a_pd (4)          = current cascaded PD action

Also exposes:
  - `teacher_obs()` -> 45-dim privileged v7 observation (for DAgger teacher queries)
  - `privileged_obs()` -> 6-dim pendulum state [sin(q1), sin(q2), cos(q1), cos(q2), qd1, qd2]
  - `hw_thrust_to_px4(thrust_n)` -> calibrated PX4 `thrust_sp` (THR_MDL_FAC=0.90, 2000..12000 RPM)
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from dp.env import OMEGA_MAX, OMEGA_MIN, RATE_I_LIMIT, RATE_KI
from dp.env4 import MAX_RATE4, THRUST_MAX, DronePendulumEnv4

HW_MODEL_PATH = Path(__file__).resolve().parent.parent / "assets" / "drone_pendulum_hw.xml"
HW_LR_MODEL_PATH = Path(__file__).resolve().parent.parent / "assets" / "drone_pendulum_hw_lr.xml"

# Calibrated from 2026-12-03 PX4 ULog (01_35_28.ulg, 935 g rig, 22,076 airborne samples):
KT_HW = 4.262052e-6  # N / (rad/s)^2
F_MAX_HW = KT_HW * OMEGA_MAX ** 2  # ~6.73 N per rotor (~26.92 N total)
ROTOR_CAP_HW = 0.6 * F_MAX_HW  # ~4.04 N per rotor (PX4 MPC_THR_MAX=0.60 gives ~17.3 N total)

HIST_LEN = 15  # 0.30 s at 50 Hz
FRAME_DIM = 16  # v_body(3) + g_body(3) + gyro(3) + acc_body(3) + a_prev(4)
CTX_DIM = 19    # pos_e_b(3) + vel_e_b(3) + ra_b(3) + prev1_b(3) + prev2_b(3) + a_pd(4)
OBS_DIM = HIST_LEN * FRAME_DIM + CTX_DIM  # 259
PRIV_DIM = 6    # sin(q)(2) + cos(q)(2) + qd(2)

# Sensor noise matched to mocap + measured VOXL 2 in-flight IMU (01_35_28.ulg: [0.72, 0.22, 0.33] m/s^2)
HW_NOISE = dict(pos=0.005, vel=0.03, att=0.008, gyro=0.025, q=0.008, qd=0.08)


def hw_thrust_to_px4(thrust_n: float) -> float:
    """Calibrated mapping from physical thrust (N) to PX4 normalized thrust_sp [0, 1].

    Matches PX4 THR_MDL_FAC=0.90 and VOXL_ESC_RPM_MIN/MAX = 2000..12000 RPM.
    """
    t = float(np.clip(thrust_n, 0.0, 4.0 * F_MAX_HW))
    rpm = (60.0 / (2.0 * np.pi)) * np.sqrt(t / (4.0 * KT_HW))
    u = float(np.clip((rpm - 2000.0) / 10000.0, 0.0, 1.0))
    return 0.1 * u + 0.9 * (u * u)


def build_history_frame(R: np.ndarray, vel_world: np.ndarray, gyro_flu: np.ndarray,
                        acc_flu: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
    """One 16-dim yaw-invariant body-FLU history frame (shared by sim and VOXL 2)."""
    v_body = R.T @ vel_world
    g_body = -R[2, :]  # R.T @ [0, 0, -1]
    return np.concatenate([v_body, g_body, gyro_flu, acc_flu, prev_action]).astype(np.float32)


def build_student_obs(hist_frames, R: np.ndarray, pos_err_world: np.ndarray,
                      vel_err_world: np.ndarray, ref_acc_world: np.ndarray,
                      ahead1_world: np.ndarray, ahead2_world: np.ndarray,
                      a_pd: np.ndarray, obs_pos_clip: float = 2.0) -> np.ndarray:
    """Assemble the 259-dim yaw-invariant drone-only observation (shared by sim and VOXL 2)."""
    e = pos_err_world
    en = float(np.linalg.norm(e))
    if obs_pos_clip is not None and en > obs_pos_clip:
        e = e * (obs_pos_clip / en)
    ctx = np.concatenate([
        R.T @ e,
        R.T @ vel_err_world,
        R.T @ ref_acc_world,
        R.T @ ahead1_world,
        R.T @ ahead2_world,
        a_pd,
    ]).astype(np.float32)
    return np.concatenate([np.asarray(hist_frames, dtype=np.float32).reshape(-1), ctx])


class ObservableDronePendulumEnv(DronePendulumEnv4):
    """Hardware-targeted drone-only residual env with body accelerometer + 15-step history."""

    def __init__(
        self,
        traj_prob: float = 0.5,
        eval_mode: bool = False,
        max_latency_steps: int = 3,
        boundary: float = 10.0,
        obs_pos_clip: float = 2.0,
        recover_reward: bool = True,
        w_vel: float = 0.5,
        preview: bool = True,
        swing_ref_acc: bool = True,
        path_rest_prob: float = 0.5,
        residual: float = 0.5,
        m2_range: tuple[float, float] = (0.0, 0.100),
        hist_len: int = HIST_LEN,
        asymmetric_obs: bool = False,
        model_path: str | Path | None = None,
        low_friction: bool = False,
        **kw,
    ):
        import dp.env as _base_env
        prev_model = _base_env.MODEL_PATH
        _base_env.MODEL_PATH = Path(model_path) if model_path is not None else HW_MODEL_PATH
        self.low_friction = low_friction
        try:
            super().__init__(
                traj_prob=traj_prob,
                eval_mode=eval_mode,
                max_latency_steps=max_latency_steps,
                boundary=boundary,
                obs_pos_clip=obs_pos_clip,
                recover_reward=recover_reward,
                w_vel=w_vel,
                preview=preview,
                swing_ref_acc=swing_ref_acc,
                path_rest_prob=path_rest_prob,
                residual=residual,
                m2_range=m2_range,
                **kw,
            )
        finally:
            _base_env.MODEL_PATH = prev_model

        self.hist_len = hist_len
        self.asymmetric_obs = asymmetric_obs
        self.student_dim = hist_len * FRAME_DIM + CTX_DIM
        total_dim = self.student_dim + (PRIV_DIM if asymmetric_obs else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (total_dim,), np.float32)

        self.accel_adr = int(self.model.sensor_adr[self.model.sensor("imu_accel").id])
        self.hover_thrust_norm = self.nominal_mass * 9.81 / (4.0 * F_MAX_HW)
        self.acc_noise_std = np.array([0.45, 0.25, 0.30], dtype=np.float64)
        self.acc_bias = np.zeros(3, dtype=np.float64)
        self.last_acc_flu = np.array([0.0, 0.0, 9.81], dtype=np.float64)
        self.hist_buf: deque[np.ndarray] = deque(maxlen=hist_len)
        self._cached_R = np.eye(3)
        self._cached_pos_n = np.zeros(3)
        self._cached_vel_n = np.zeros(3)
        self._cached_gyro_n = np.zeros(3)

    def _episode_params(self):
        super()._episode_params()
        r = self.np_random
        if self.randomize:
            if self.low_friction:
                # Calibrated from 25s free-swing drop test (45 deg -> <1 deg): nominal ~0.65x CAD
                sl = slice(self.jv, self.jv + 2)
                self.model.dof_damping[sl] = r.uniform(0.6e-4, 3.6e-4, 2)
                self.model.dof_frictionloss[sl] = r.uniform(0.2, 1.2, 2) * np.array([1e-3, 5e-4])
            # Match measured VOXL 2 in-flight accel noise ([0.72, 0.22, 0.33] m/s^2) + bias DR
            self.acc_noise_std = np.array([
                r.uniform(0.15, 0.80),
                r.uniform(0.10, 0.40),
                r.uniform(0.15, 0.45),
            ])
            self.acc_bias = r.uniform(-0.25, 0.25, 3)
        else:
            if self.low_friction:
                sl = slice(self.jv, self.jv + 2)
                self.model.dof_damping[sl] = 1.95e-4
                self.model.dof_frictionloss[sl] = [6.5e-4, 3.25e-4]
            self.acc_noise_std = np.zeros(3)
            self.acc_bias = np.zeros(3)

    def _rate_control(self, thrust_n, w_des):
        w = self.data.qvel[3:6]
        err = w_des - w
        tau = self.k_omega * err + np.cross(w, self.drone_I * w)
        dt = self.model.opt.timestep
        self.rate_int = np.clip(self.rate_int + err * dt, -RATE_I_LIMIT, RATE_I_LIMIT)
        tau += self.drone_I * RATE_KI * self.rate_int
        f = self.mix_inv @ np.concatenate([[thrust_n], tau])
        f_min = KT_HW * OMEGA_MIN ** 2
        if f.max() > ROTOR_CAP_HW:
            f -= f.max() - ROTOR_CAP_HW
        if f.min() < f_min:
            f += f_min - f.min()
        f = np.clip(f, f_min, ROTOR_CAP_HW)
        omega_cmd = np.sqrt(f / KT_HW)
        tau_m = np.where(omega_cmd > self.omega, self.tau_up, self.tau_down)
        self.omega += (omega_cmd - self.omega) * (1.0 - np.exp(-dt / tau_m))
        return self.thrust_scale * KT_HW * self.omega ** 2

    def _read_acc_flu(self) -> np.ndarray:
        return self.data.sensordata[self.accel_adr:self.accel_adr + 3].copy()

    def _sample_noisy_sensors(self):
        d, r, k = self.data, self.np_random, self.noise_scale
        R = d.xmat[self.drone_id].reshape(3, 3).copy()
        if k:
            dR = np.zeros(9)
            mujoco.mju_quat2Mat(dR, self._rotvec_quat(r.normal(0.0, HW_NOISE["att"] * k, 3)))
            R = R @ dR.reshape(3, 3)
            pos_n = d.qpos[:3] + r.normal(0.0, HW_NOISE["pos"] * k, 3)
            vel_n = d.qvel[:3] + r.normal(0.0, HW_NOISE["vel"] * k, 3)
            gyro_n = d.qvel[3:6] + r.normal(0.0, HW_NOISE["gyro"] * k, 3)
            acc_n = self.last_acc_flu + self.acc_bias + r.normal(0.0, self.acc_noise_std * k, 3)
        else:
            pos_n = d.qpos[:3].copy()
            vel_n = d.qvel[:3].copy()
            gyro_n = d.qvel[3:6].copy()
            acc_n = self.last_acc_flu.copy()
        self._cached_R = R
        self._cached_pos_n = pos_n
        self._cached_vel_n = vel_n
        self._cached_gyro_n = gyro_n
        return R, pos_n, vel_n, gyro_n, acc_n

    def _current_pd_from_noisy(self, R, pos, vel):
        rp, rv, ra = self._refpoint()
        if not self.ref_feedforward:
            rv, ra = np.zeros(3), np.zeros(3)
        acc = -2.5 * (pos - rp) - 2.5 * (vel - rv) + ra + np.array([0.0, 0.0, 9.81])
        T = self.nominal_mass * (acc @ R[:, 2])
        z_des = acc / np.linalg.norm(acc)
        err_body = R.T @ np.cross(R[:, 2], z_des)
        w_des = np.array([6.0 * err_body[0], 6.0 * err_body[1], 0.0])
        return np.concatenate([
            [2.0 * np.clip(T, 0.0, THRUST_MAX) / THRUST_MAX - 1.0],
            np.clip(w_des / MAX_RATE4, -1.0, 1.0),
        ])

    def _build_obs_and_push(self, init: bool = False) -> np.ndarray:
        R, pos_n, vel_n, gyro_n, acc_n = self._sample_noisy_sensors()
        a_pd = self._current_pd_from_noisy(R, pos_n, vel_n)
        prev_a = a_pd if init else np.asarray(self.action_hist[-1], dtype=np.float64)
        frame = build_history_frame(R, vel_n, gyro_n, acc_n, prev_a)
        if init:
            self.hist_buf.clear()
            for _ in range(self.hist_len):
                self.hist_buf.append(frame)
        else:
            self.hist_buf.append(frame)

        rp, rv, ra = self._refpoint()
        if not self.ref_feedforward:
            rv, ra = np.zeros(3), np.zeros(3)
        t = self.steps * 0.02
        now = self.ref(t).pos
        if self.ref_feedforward:
            ahead1 = self.ref(t + 0.25).pos - now
            ahead2 = self.ref(t + 0.50).pos - now
        else:
            ahead1 = np.zeros(3)
            ahead2 = np.zeros(3)

        student = build_student_obs(
            self.hist_buf, R, pos_n - rp, vel_n - rv, ra, ahead1, ahead2, a_pd, self.obs_pos_clip
        )
        if self.asymmetric_obs:
            return np.concatenate([student, self.privileged_obs()]).astype(np.float32)
        return student

    def privileged_obs(self) -> np.ndarray:
        """True pendulum state [sin(q1), sin(q2), cos(q1), cos(q2), qd1, qd2] (6 dims)."""
        q = self.data.qpos[self.jq:self.jq + 2]
        qd = self.data.qvel[self.jv:self.jv + 2]
        return np.concatenate([np.sin(q), np.cos(q), qd]).astype(np.float32)

    def teacher_obs(self) -> np.ndarray:
        """Exact 45-dim privileged observation expected by v7 teacher (clean true state)."""
        old_noise = self.noise_scale
        self.noise_scale = 0.0
        try:
            return DronePendulumEnv4._obs(self)
        finally:
            self.noise_scale = old_noise

    def reset(self, seed=None, options=None):
        obs_unused, info = super().reset(seed=seed, options=options)
        # Re-initialize hover rotor speed with KT_HW and read clean initial specific force
        hover = min(self.model.body_mass[self.drone_id:].sum() * 9.81 / 4.0, ROTOR_CAP_HW)
        self.omega = np.full(4, np.sqrt(hover / KT_HW))
        self.data.ctrl[:] = self.thrust_scale * KT_HW * self.omega ** 2
        mujoco.mj_forward(self.model, self.data)
        self.last_acc_flu = self._read_acc_flu()
        obs = self._build_obs_and_push(init=True)
        return obs, info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.residual > 0:
            # Use the same noisy-sensor PD action the student observed
            a_pd = self._current_pd_from_noisy(self._cached_R, self._cached_pos_n, self._cached_vel_n)
            a = np.clip(a_pd + self.residual * a, -1.0, 1.0)
        self.pending.append(a)
        applied = self.pending.popleft()
        thrust_n, thrust_norm, w_des = self.action_to_setpoint(applied)
        acc_sum = np.zeros(3, dtype=np.float64)
        for _ in range(self.n_sub):
            self.data.ctrl[:] = self._rate_control(thrust_n, w_des)
            mujoco.mj_step(self.model, self.data)
            acc_sum += self._read_acc_flu()
        self.last_acc_flu = acc_sum / self.n_sub
        self.steps += 1

        d = self.data
        rp, rv, _ = self._refpoint()
        pos_err = np.linalg.norm(d.qpos[:3] - rp)
        vel_err = np.linalg.norm(d.qvel[:3] - rv)
        dirs = self._link_dirs()
        if self.swing_ref_acc:
            hang = np.array([0.0, 0.0, -9.81]) - self._refpoint()[2]
            swing = 1.0 - dirs @ (hang / np.linalg.norm(hang))
        else:
            swing = 1.0 + dirs[:, 2]
        swing_rate = np.sum(d.cvel[self.link_ids, :2] ** 2)
        w = d.qvel[3:6]
        up_z = d.xmat[self.drone_id][8]
        da = np.sum((a - self.action_hist[-1]) ** 2)

        pos_term = (1.5 * min(pos_err, 2.0) + 0.3 * max(0.0, pos_err - 2.0)) if self.recover_reward else 1.5 * pos_err
        reward = (
            2.0
            - pos_term
            - self.w_vel * vel_err
            - 1.0 * swing.sum()
            - 0.03 * swing_rate
            - 0.02 * (w[0] ** 2 + w[1] ** 2)
            - 0.1 * w[2] ** 2
            - 0.5 * (1.0 - up_z)
            - 0.3 * da
        )
        self.action_hist.append(a)

        floor = self._floor_contact()
        bad = not np.all(np.isfinite(d.qpos))
        if self.eval_mode:
            terminated = bool(floor or bad)
        else:
            terminated = bool(floor or bad or pos_err > self.boundary or up_z < 0.0)
        if terminated:
            reward -= 50.0
        truncated = self.steps >= self.max_steps
        info = {
            "pos_err": pos_err,
            "m2": self.m2,
            "thrust_n": thrust_n,
            "floor": floor,
            "swing_deg": np.degrees(np.arccos(np.clip(-dirs[:, 2], -1, 1))),
            "joint_deg": np.degrees(d.qpos[self.jq:self.jq + 2].copy()),
            "joint_rate_deg": np.degrees(d.qvel[self.jv:self.jv + 2].copy()),
        }
        return self._build_obs_and_push(init=False), float(reward), terminated, truncated, info
