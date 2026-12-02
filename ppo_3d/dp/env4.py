"""v4 env: team spec for starts and actions, the 15 N thrust cap, and trajectory tracking.

Differences from `DronePendulumEnv` (v1-v3), per Shayaan's 2026-12-02 spec (the same
bounds as the `startingConfigs` branch README):

Start state (uniform):
    position x, y in [-1, 1] m, z = 5 m. The target is the start position.
    roll, pitch in [-30, 30] deg, yaw in [0, 360) deg. Body rates are 0, as in Percy's configs.
    vx, vy, vz in [-1, 1] m/s.
    theta1 in [-50, 50] deg (relative to the drone), theta2 in [-120, 120] deg (relative
    to link 1), omega1 and omega2 in [-60, 60] deg/s.
Action (policy output in [-1, 1]^4):
    collective thrust 0 to 15 N, p and q +/-100 deg/s, r +/-60 deg/s.
    Each rotor is capped at 0.6 of its 6.26 N maximum (3.76 N, 15 N total). The mixer
    shifts the collective down to keep the torque command when a rotor saturates, as PX4 does.
Tracking:
    In half the episodes the reference is a random figure 8 or circle starting at the
    start position (Rian's trajectory classes, random size, period and orientation).
    Otherwise it is a fixed hover point. The observation carries the reference-relative
    position and velocity plus the reference acceleration, so one policy can both hover
    and follow a path.
Yaw:
    The observation has the full body rotation matrix. Its first column contains
    cos(yaw)cos(pitch) and sin(yaw)cos(pitch), so yaw is encoded continuously and has
    no 359 -> 0 jump. This is the same idea as cos/sin(yaw), and it also stays
    well defined at large tilt.
Pendulum friction:
    Uses Rian's cad-model estimates as nominal values (viscous 3e-4 N m s/rad, Coulomb
    1e-3 / 5e-4 N m), randomized from 0 to 2x.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from dp.env import F_MAX, KT, OMEGA_MIN, RATE_I_LIMIT, RATE_KI, DronePendulumEnv
from dp.trajectories import Circle, Figure8, Hover, MinJerkWaypoints

ROTOR_CAP = 0.6 * F_MAX  # 3.76 N
THRUST_MAX = 15.0  # N, collective command range is [0, THRUST_MAX]
MAX_RATE4 = np.radians([100.0, 100.0, 60.0])
START_Z = 5.0


def euler_zyx_to_quat(roll, pitch, yaw):
    """R = Rz(yaw) Ry(pitch) Rx(roll), the convention Percy's generate_data.py uses."""
    q, t = np.zeros(4), np.zeros(4)
    qz, qy, qx = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(qz, np.array([0, 0, 1.0]), yaw)
    mujoco.mju_axisAngle2Quat(qy, np.array([0, 1.0, 0]), pitch)
    mujoco.mju_axisAngle2Quat(qx, np.array([1.0, 0, 0]), roll)
    mujoco.mju_mulQuat(t, qz, qy)
    mujoco.mju_mulQuat(q, t, qx)
    return q


class DronePendulumEnv4(DronePendulumEnv):
    def __init__(self, traj_prob: float = 0.5, eval_mode: bool = False,
                 max_latency_steps: int = 3, boundary: float = 3.0,
                 obs_pos_clip: float | None = None, recover_reward: bool = False,
                 w_vel: float = 0.3, preview: bool = False, swing_ref_acc: bool = False,
                 path_rest_prob: float = 0.0, residual: float = 0.0, **kw):
        super().__init__(max_latency_steps=max_latency_steps, boundary=boundary, **kw)
        self.traj_prob = traj_prob
        # v5+: saturate the position error the policy sees (far away looks like "2 m that
        # way"), and use a reward that keeps a gradient back home from large excursions.
        self.obs_pos_clip = obs_pos_clip
        self.recover_reward = recover_reward
        self.w_vel = w_vel
        # v6+: preview of the reference 0.25 s and 0.5 s ahead (MPC-like lookahead);
        # swing measured against the quasi-static hang direction (g - a_ref) instead of
        # vertical, so following a path isn't penalized for the tilt it physically needs;
        # some path episodes start near rest, like the figure-8 test.
        self.preview = preview
        self.swing_ref_acc = swing_ref_acc
        self.path_rest_prob = path_rest_prob
        # v7+: residual RL. The applied action is PD(tracking) + residual * policy, so the
        # policy starts from the PD tracker's behavior and learns corrections (pendulum damping).
        # The PD action is appended to the observation.
        self.residual = residual
        # False = "setpoint only": the policy sees the moving target position but zero
        # reference velocity/acceleration (as if it were a series of hover setpoints).
        self.ref_feedforward = True
        self.eval_mode = eval_mode  # eval: end only on floor contact (Percy's criterion)
        self.observation_space.shape  # noqa: B018
        import gymnasium as gym
        n_obs = (41 if preview else 35) + (4 if residual > 0 else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.drone_geom = self.model.geom("drone_mesh").id
        self.ref = Hover()
        self.origin = np.array([0, 0, START_Z])

    # ------------------------------------------------------------ deployment API
    def action_to_setpoint(self, action):
        """Policy action -> (collective thrust N, PX4 normalized thrust, body rates FLU rad/s).

        PX4 normalized thrust here is T / (4 * 6.26 N), so the 15 N cap is 0.6.
        """
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        thrust_n = 0.5 * THRUST_MAX * (a[0] + 1.0)
        return thrust_n, thrust_n / (4 * F_MAX), a[1:] * MAX_RATE4

    @staticmethod
    def build_obs4(pos_err, vel_err, ref_acc, R, gyro, q, qd, prev_actions):
        """Observation layout (35), world ENU / body FLU.

        pos - ref_pos (3), vel - ref_vel (3), ref_acc (3), R body->world row-major (9),
        gyro (3), sin/cos joint angles (4), joint rates (2), last two actions (8).
        """
        return np.concatenate([
            pos_err, vel_err, ref_acc, np.asarray(R).reshape(-1), gyro,
            np.sin(q), np.cos(q), qd, np.asarray(prev_actions).reshape(-1),
        ]).astype(np.float32)

    # ----------------------------------------------------------------- internals
    def _episode_params(self):
        super()._episode_params()
        m, r = self.model, self.np_random
        sl = slice(self.jv, self.jv + 2)
        if self.randomize:
            m.dof_damping[sl] = r.uniform(0.0, 6e-4, 2)
            m.dof_frictionloss[sl] = r.uniform(0.0, 2.0, 2) * np.array([1e-3, 5e-4])
        else:
            m.dof_damping[sl] = 3e-4
            m.dof_frictionloss[sl] = [1e-3, 5e-4]

    def _rate_control(self, thrust_n, w_des):
        w = self.data.qvel[3:6]
        err = w_des - w
        tau = self.k_omega * err + np.cross(w, self.drone_I * w)
        dt = self.model.opt.timestep
        self.rate_int = np.clip(self.rate_int + err * dt, -RATE_I_LIMIT, RATE_I_LIMIT)
        tau += self.drone_I * RATE_KI * self.rate_int
        f = self.mix_inv @ np.concatenate([[thrust_n], tau])
        f_min = KT * OMEGA_MIN ** 2
        # Desaturate like PX4: keep the torque, give up collective thrust first.
        if f.max() > ROTOR_CAP:
            f -= f.max() - ROTOR_CAP
        if f.min() < f_min:
            f += f_min - f.min()
        f = np.clip(f, f_min, ROTOR_CAP)
        omega_cmd = np.sqrt(f / KT)
        tau_m = np.where(omega_cmd > self.omega, self.tau_up, self.tau_down)
        self.omega += (omega_cmd - self.omega) * (1.0 - np.exp(-dt / tau_m))
        return self.thrust_scale * KT * self.omega ** 2

    def _refpoint(self):
        p = self.ref(self.steps * 0.02)
        return self.origin + p.pos, p.vel, p.acc

    def _obs(self):
        d, r, k = self.data, self.np_random, self.noise_scale

        def n(key, size):
            from dp.env import NOISE
            return r.normal(0.0, NOISE[key] * k, size)

        R = d.xmat[self.drone_id].reshape(3, 3)
        if k:
            dR = np.zeros(9)
            mujoco.mju_quat2Mat(dR, self._rotvec_quat(n("att", 3)))
            R = R @ dR.reshape(3, 3)
        rp, rv, ra = self._refpoint()
        if not self.ref_feedforward:
            rv, ra = np.zeros(3), np.zeros(3)
        e = d.qpos[:3] - rp + n("pos", 3)
        if self.obs_pos_clip is not None:
            e = e * min(1.0, self.obs_pos_clip / max(np.linalg.norm(e), 1e-9))
        obs = self.build_obs4(
            e, d.qvel[:3] - rv + n("vel", 3), ra, R,
            d.qvel[3:6] + n("gyro", 3),
            d.qpos[self.jq:self.jq + 2] + n("q", 2),
            d.qvel[self.jv:self.jv + 2] + n("qd", 2),
            list(self.action_hist),
        )
        if self.preview:
            t = self.steps * 0.02
            now = self.ref(t).pos
            if self.ref_feedforward:
                ahead = [self.ref(t + h).pos - now for h in (0.25, 0.5)]
            else:
                ahead = [np.zeros(3), np.zeros(3)]
            obs = np.concatenate([obs, *ahead]).astype(np.float32)
        if self.residual > 0:
            obs = np.concatenate([obs, self._pd_action()]).astype(np.float32)
        return obs

    def pd_action(self, ff=None, true_mass=False):
        """Cascaded PD position/attitude tracker that ignores the pendulum (also the eval baseline)."""
        d = self.data
        rp, rv, ra = self._refpoint()
        if not (self.ref_feedforward if ff is None else ff):
            rv, ra = np.zeros(3), np.zeros(3)
        acc = -2.5 * (d.qpos[:3] - rp) - 2.5 * (d.qvel[:3] - rv) + ra + np.array([0, 0, 9.81])
        R = d.xmat[self.drone_id].reshape(3, 3)
        m = float(self.model.body_mass[self.drone_id:].sum()) if true_mass else self.nominal_mass
        T = m * acc @ R[:, 2]
        z_des = acc / np.linalg.norm(acc)
        err_body = R.T @ np.cross(R[:, 2], z_des)
        w_des = np.array([6.0 * err_body[0], 6.0 * err_body[1], 0.0])
        return np.concatenate([[2 * np.clip(T, 0, THRUST_MAX) / THRUST_MAX - 1],
                               np.clip(w_des / MAX_RATE4, -1, 1)])

    _pd_action = pd_action

    def _random_ref(self):
        r = self.np_random
        if r.uniform() >= self.traj_prob:
            return Hover()
        rot = r.uniform(0, np.pi)
        period = r.uniform(4.0, 10.0)
        kind = r.uniform()
        if kind < 0.2:  # point-to-point moves
            n = int(r.integers(2, 5))
            wps = [np.array([*r.uniform(-1.0, 1.0, 2), r.uniform(-0.5, 0.5)]) for _ in range(n)]
            return MinJerkWaypoints(wps, segment_time=r.uniform(1.5, 3.0))
        if kind < 0.65:
            tr = Figure8(width=r.uniform(0.4, 1.6), height=r.uniform(0.2, 0.8), period=period)
            ax = tr.e1, tr.e2
        else:
            tr = Circle(radius=r.uniform(0.2, 0.7), period=period)
            ax = tr.e1, tr.e2
        c, s = np.cos(rot), np.sin(rot)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        tr.e1, tr.e2 = Rz @ ax[0], Rz @ ax[1]
        return tr

    # --------------------------------------------------------------------- API
    def reset(self, seed=None, options=None):
        """options: m2 (kg), ref (a Trajectory, positions relative to the start),
        state (dict with Percy's starting_configs.csv column names)."""
        import gymnasium as gym
        gym.Env.reset(self, seed=seed)
        r = self.np_random
        options = options or {}
        self._episode_params()
        self._set_m2(options.get("m2", r.uniform(*self.m2_range)))
        mujoco.mj_resetData(self.model, self.data)
        d = self.data
        self.ref = options.get("ref", self._random_ref())
        st = options.get("state")
        if st is None and not isinstance(self.ref, Hover) and r.uniform() < self.path_rest_prob:
            st = dict(x_m=r.uniform(-1, 1), y_m=r.uniform(-1, 1), z_m=START_Z,
                      roll_rad=r.normal(0, 0.03), pitch_rad=r.normal(0, 0.03), yaw=r.uniform(0, 2 * np.pi),
                      vx_m_s=r.normal(0, 0.05), vy_m_s=r.normal(0, 0.05), vz_m_s=r.normal(0, 0.05),
                      theta1_rad=r.normal(0, 0.05), theta2_rad=r.normal(0, 0.05),
                      omega1_rad_s=r.normal(0, 0.05), omega2_rad_s=r.normal(0, 0.05))
        if st is None:
            st = dict(
                x_m=r.uniform(-1, 1), y_m=r.uniform(-1, 1), z_m=START_Z,
                roll_rad=r.uniform(*np.radians([-30, 30])), pitch_rad=r.uniform(*np.radians([-30, 30])),
                yaw=r.uniform(0, 2 * np.pi),
                vx_m_s=r.uniform(-1, 1), vy_m_s=r.uniform(-1, 1), vz_m_s=r.uniform(-1, 1),
                theta1_rad=r.uniform(*np.radians([-50, 50])), theta2_rad=r.uniform(*np.radians([-120, 120])),
                omega1_rad_s=r.uniform(*np.radians([-60, 60])), omega2_rad_s=r.uniform(*np.radians([-60, 60])),
            )
        yaw = st["yaw"] if "yaw" in st else np.arctan2(st["sin_yaw"], st["cos_yaw"])
        d.qpos[:3] = [st["x_m"], st["y_m"], st["z_m"]]
        d.qpos[3:7] = euler_zyx_to_quat(st["roll_rad"], st["pitch_rad"], yaw)
        d.qvel[:3] = [st["vx_m_s"], st["vy_m_s"], st["vz_m_s"]]
        d.qvel[3:6] = [st.get("p_rad_s", 0.0), st.get("q_rad_s", 0.0), st.get("r_rad_s", 0.0)]
        d.qpos[self.jq:self.jq + 2] = [st["theta1_rad"], st["theta2_rad"]]
        d.qvel[self.jv:self.jv + 2] = [st["omega1_rad_s"], st["omega2_rad_s"]]
        mujoco.mj_forward(self.model, d)

        self.origin = d.qpos[:3].copy()
        self.target = self.origin  # kept for code that reads env.target
        hover = min(self.model.body_mass[self.drone_id:].sum() * 9.81 / 4, ROTOR_CAP)
        self.omega = np.full(4, np.sqrt(hover / KT))
        self.rate_int = np.zeros(3)
        self.action_hist = deque([np.zeros(4), np.zeros(4)], maxlen=2)
        self.pending = deque([np.zeros(4)] * self.latency)
        self.steps = 0
        return self._obs(), {"m2": self.m2}

    def _floor_contact(self):
        d = self.data
        low = min(d.site_xpos[self.site_ids][:, 2].min(), d.qpos[2] - 0.07)
        return low <= 0.0

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.residual > 0:
            a = np.clip(self._pd_action() + self.residual * a, -1.0, 1.0)
        self.pending.append(a)
        applied = self.pending.popleft()
        thrust_n, thrust_norm, w_des = self.action_to_setpoint(applied)
        for _ in range(self.n_sub):
            self.data.ctrl[:] = self._rate_control(thrust_n, w_des)
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        d = self.data
        rp, rv, _ = self._refpoint()
        pos_err = np.linalg.norm(d.qpos[:3] - rp)
        vel_err = np.linalg.norm(d.qvel[:3] - rv)
        dirs = self._link_dirs()
        if self.swing_ref_acc:
            hang = np.array([0, 0, -9.81]) - self._refpoint()[2]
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
        return self._obs(), float(reward), terminated, truncated, info
