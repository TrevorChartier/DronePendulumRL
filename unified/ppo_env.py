"""Gymnasium training environment for full-state PPO on the canonical HW-LR simulator.

Matches UnifiedHWLRSim physics (drone_pendulum_hw_lr.xml, calibrated KT_HW, 0.65x nominal
friction, PX4 PI rate loop, 55/85 ms motor lag, 15 N cap, +/- [100, 100, 60] deg/s) with
domain randomization matching ObservableDronePendulumEnv (obs_v3_lr).
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

from unified.controllers import pd_action_norm
from unified.sim import (
    CONTROL_DT,
    KT_HW,
    MAX_RATES,
    NOM_M2,
    RATE_BW,
    ROTOR_CAP_HW,
    TAU_DOWN,
    TAU_UP,
    UnifiedHWLRSim,
    euler_zyx_to_quat,
)
from unified.trajectories import Circle, Figure8, Hover, MinJerkWaypoints

HW_NOISE = dict(pos=0.005, vel=0.03, att=0.008, gyro=0.025, q=0.008, qd=0.08)


class FullStateHWLREnv(gym.Env):
    """Full-state HW-LR training env supporting Direct PPO (35-D) and Residual PPO (45-D)."""

    def __init__(
        self,
        preview: bool = True,
        residual: float = 0.5,
        traj_prob: float = 0.5,
        path_rest_prob: float = 0.5,
        episode_seconds: float = 10.0,
        randomize: bool = True,
        m2_range: tuple[float, float] = (0.0, 0.060),
        max_latency_steps: int = 3,
        boundary: float = 10.0,
        obs_pos_clip: float = 2.0,
        w_vel: float = 0.5,
        swing_ref_acc: bool = True,
        eval_mode: bool = False,
    ):
        super().__init__()
        self.sim = UnifiedHWLRSim(latency_steps=1)
        self.preview = bool(preview)
        self.residual = float(residual)
        self.traj_prob = float(traj_prob)
        self.path_rest_prob = float(path_rest_prob)
        self.max_steps = int(round(episode_seconds / CONTROL_DT))
        self.randomize = bool(randomize)
        self.m2_range = tuple(m2_range)
        self.max_latency_steps = int(max_latency_steps)
        self.boundary = float(boundary)
        self.obs_pos_clip = float(obs_pos_clip)
        self.w_vel = float(w_vel)
        self.swing_ref_acc = bool(swing_ref_acc)
        self.eval_mode = bool(eval_mode)

        n_obs = (41 if self.preview else 35) + (4 if self.residual > 0.0 else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)

        self.origin = np.array([0.0, 0.0, 5.0], dtype=np.float64)
        self.ref = Hover()
        self.action_hist: deque[np.ndarray] = deque(maxlen=2)
        self.noise_scale = 0.0

    def _apply_episode_dr(self) -> float:
        r = self.np_random
        s = self.sim
        m = s.model
        m.body_mass[:] = s.nom_mass
        m.body_inertia[:] = s.nom_inertia
        if self.randomize:
            for b in [s.drone_id, *s.link_ids]:
                sc = float(r.uniform(0.9, 1.1))
                m.body_mass[b] *= sc
                m.body_inertia[b] *= sc
            s.thrust_scale = r.uniform(0.90, 1.08, 4)
            s.tau_up = float(r.uniform(0.04, 0.07))
            s.tau_down = float(r.uniform(0.07, 0.10))
            s.k_omega = s.drone_I * RATE_BW * r.uniform(0.7, 1.3, 3)
            s.latency_steps = int(r.integers(0, self.max_latency_steps + 1))
            sl = slice(s.jv, s.jv + 2)
            m.dof_damping[sl] = r.uniform(0.6e-4, 3.6e-4, 2)
            m.dof_frictionloss[sl] = r.uniform(0.2, 1.2, 2) * np.array([1e-3, 5e-4])
            self.noise_scale = 1.0
            return float(r.uniform(*self.m2_range))
        else:
            s.thrust_scale = np.ones(4, dtype=np.float64)
            s.tau_up = TAU_UP
            s.tau_down = TAU_DOWN
            s.k_omega = s.drone_I * RATE_BW
            s.latency_steps = 1
            s.set_friction(1.0, coulomb=True)
            self.noise_scale = 0.0
            return NOM_M2

    def _random_ref(self):
        r = self.np_random
        if r.uniform() >= self.traj_prob:
            return Hover()
        rot = float(r.uniform(0.0, np.pi))
        period = float(r.uniform(4.0, 10.0))
        kind = float(r.uniform())
        if kind < 0.25:
            n = int(r.integers(2, 5))
            wps = [np.array([*r.uniform(-0.8, 0.8, 2), r.uniform(-0.4, 0.4)]) for _ in range(n)]
            return MinJerkWaypoints(wps, segment_time=float(r.uniform(1.5, 3.0)))
        if kind < 0.70:
            tr = Figure8(width=float(r.uniform(0.4, 1.5)), height=float(r.uniform(0.2, 0.8)), period=period)
        else:
            tr = Circle(radius=float(r.uniform(0.2, 0.7)), period=period)
        c, s = np.cos(rot), np.sin(rot)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        tr.e1, tr.e2 = Rz @ tr.e1, Rz @ tr.e2
        return tr

    @staticmethod
    def _rotvec_quat(v: np.ndarray) -> np.ndarray:
        q = np.zeros(4)
        ang = float(np.linalg.norm(v))
        mujoco.mju_axisAngle2Quat(q, v / ang if ang > 1e-12 else np.array([1.0, 0.0, 0.0]), ang)
        return q

    def _build_obs(self) -> np.ndarray:
        r = self.np_random
        k = self.noise_scale
        st = self.sim.get_state()
        t = self.sim.steps * CONTROL_DT
        ref = self.ref(t)
        R = st["R"]
        if k > 0.0:
            dR = np.zeros(9)
            mujoco.mju_quat2Mat(dR, self._rotvec_quat(r.normal(0.0, HW_NOISE["att"] * k, 3)))
            R = R @ dR.reshape(3, 3)
            pos = st["pos"] + r.normal(0.0, HW_NOISE["pos"] * k, 3)
            vel = st["vel"] + r.normal(0.0, HW_NOISE["vel"] * k, 3)
            gyro = st["omega"] + r.normal(0.0, HW_NOISE["gyro"] * k, 3)
            q = st["q"] + r.normal(0.0, HW_NOISE["q"] * k, 2)
            qd = st["qd"] + r.normal(0.0, HW_NOISE["qd"] * k, 2)
        else:
            pos, vel, gyro, q, qd = st["pos"], st["vel"], st["omega"], st["q"], st["qd"]

        e = pos - (self.origin + ref.pos)
        en = float(np.linalg.norm(e))
        if en > self.obs_pos_clip:
            e = e * (self.obs_pos_clip / en)
        parts = [
            e, vel - ref.vel, ref.acc, R.reshape(-1), gyro,
            np.sin(q), np.cos(q), qd, np.asarray(list(self.action_hist)).reshape(-1),
        ]
        if self.preview:
            now = ref.pos
            parts.extend([self.ref(t + 0.25).pos - now, self.ref(t + 0.50).pos - now])
        if self.residual > 0.0:
            a_pd = pd_action_norm(pos, vel, R, self.origin, ref, self.sim.nominal_mass)
            parts.append(a_pd)
        return np.concatenate(parts).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        r = self.np_random
        m2 = float(options.get("m2", self._apply_episode_dr()))
        self.ref = options.get("ref", self._random_ref())
        st = options.get("state")

        if st is None and not isinstance(self.ref, Hover) and r.uniform() < self.path_rest_prob:
            pos = (float(r.uniform(-1, 1)), float(r.uniform(-1, 1)), 5.0)
            euler = (float(r.normal(0, 0.03)), float(r.normal(0, 0.03)), float(r.uniform(0, 2 * np.pi)))
            vel = r.normal(0, 0.05, 3)
            theta = r.normal(0, 0.12, 2)
            theta_dot = r.normal(0, 0.15, 2)
            omega = np.zeros(3)
        elif st is None:
            pos = (float(r.uniform(-1, 1)), float(r.uniform(-1, 1)), 5.0)
            euler = (
                float(r.uniform(*np.radians([-30, 30]))),
                float(r.uniform(*np.radians([-30, 30]))),
                float(r.uniform(0, 2 * np.pi)),
            )
            vel = r.uniform(-1.0, 1.0, 3)
            theta = (
                float(r.uniform(*np.radians([-50, 50]))),
                float(r.uniform(*np.radians([-120, 120]))),
            )
            theta_dot = r.uniform(*np.radians([-60, 60]), 2)
            omega = np.zeros(3)
        else:
            yaw = float(st["yaw"]) if "yaw" in st else float(np.arctan2(st["sin_yaw"], st["cos_yaw"]))
            pos = (st["x_m"], st["y_m"], st["z_m"])
            euler = (st["roll_rad"], st["pitch_rad"], yaw)
            vel = (st["vx_m_s"], st["vy_m_s"], st["vz_m_s"])
            omega = (st.get("p_rad_s", 0.0), st.get("q_rad_s", 0.0), st.get("r_rad_s", 0.0))
            theta = (st["theta1_rad"], st["theta2_rad"])
            theta_dot = (st["omega1_rad_s"], st["omega2_rad_s"])

        self.sim.reset_state(pos=pos, euler_zyx=euler, vel=vel, omega_body=omega, theta=theta, theta_dot=theta_dot, m2_kg=m2)
        self.origin = np.array(pos, dtype=np.float64)
        self.action_hist = deque([np.zeros(4, dtype=np.float64), np.zeros(4, dtype=np.float64)], maxlen=2)
        return self._build_obs(), {"m2": m2}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.residual > 0.0:
            st0 = self.sim.get_state()
            ref0 = self.ref(self.sim.steps * CONTROL_DT)
            a_pd = pd_action_norm(st0["pos"], st0["vel"], st0["R"], self.origin, ref0, self.sim.nominal_mass)
            a = np.clip(a_pd + self.residual * a, -1.0, 1.0)

        self.sim.step_norm(a)
        d = self.sim.data
        t_now = self.sim.steps * CONTROL_DT
        ref = self.ref(t_now)
        rp = self.origin + ref.pos
        pos_err = float(np.linalg.norm(d.qpos[:3] - rp))
        vel_err = float(np.linalg.norm(d.qvel[:3] - ref.vel))

        dirs = self.sim.link_dirs()
        if self.swing_ref_acc:
            hang = np.array([0.0, 0.0, -9.81]) - ref.acc
            swing = 1.0 - dirs @ (hang / np.linalg.norm(hang))
        else:
            swing = 1.0 + dirs[:, 2]
        swing_rate = float(np.sum(d.cvel[self.sim.link_ids, :2] ** 2))
        w = d.qvel[3:6]
        up_z = float(d.xmat[self.sim.drone_id][8])
        da = float(np.sum((a - self.action_hist[-1]) ** 2))

        pos_term = 1.5 * min(pos_err, 2.0) + 0.3 * max(0.0, pos_err - 2.0)
        reward = (
            2.0
            - pos_term
            - self.w_vel * vel_err
            - 1.0 * float(swing.sum())
            - 0.03 * swing_rate
            - 0.02 * float(w[0] ** 2 + w[1] ** 2)
            - 0.1 * float(w[2] ** 2)
            - 0.5 * (1.0 - up_z)
            - 0.3 * da
        )
        self.action_hist.append(a.copy())

        floor = self.sim.floor_contact()
        bad = not self.sim.is_finite()
        if self.eval_mode:
            terminated = bool(floor or bad)
        else:
            terminated = bool(floor or bad or pos_err > self.boundary or up_z < 0.0)
        if terminated:
            reward -= 50.0
        truncated = self.sim.steps >= self.max_steps
        return self._build_obs(), float(reward), terminated, truncated, {"pos_err": pos_err, "floor": floor}
