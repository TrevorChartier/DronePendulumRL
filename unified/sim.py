"""Canonical Hardware-Calibrated Left-Right (HW-LR) MuJoCo simulator.

Single source of truth shared by EVERY controller in the unified benchmark:
  - PD tracker, Geometric tracker, Linear MPC (full-state & KF),
    MBRL + CEM (full-state & drone-only), Direct PPO, Residual PPO (full-state),
    and deployed Drone-only Residual PPO (obs_v3_lr).

Physics (calibrated to ModalAI Starling 2 Max, Sec. 5 of report):
  - XML: unified/assets/drone_pendulum_hw_lr.xml
      675 g airframe+battery, 169.15 g link1 (100 mm), 68.85 g link2 (75 mm),
      24.0 g nominal m2 tip mass -> 937 g total takeoff mass.
      Pendulum hinges parallel to body +X (swings left-right in body Y-Z).
  - Bearing friction (0.65x CAD drop-test calibrated):
      dof_damping = 1.95e-4 N m s/rad, dof_frictionloss = [6.5e-4, 3.25e-4] N m.
  - Actuation pipeline (50 Hz control, 500 Hz MuJoCo implicitfast physics):
      command [T, p, q, r] clipped to T in [0, 15] N, rates in +/- [100, 100, 60] deg/s
      -> 1-step (20 ms) command latency queue
      -> PX4-like body-rate PI loop (BW=[20, 20, 10], KI=[10, 10, 4], I_lim=0.3)
      -> rotor mixer with torque-preserving desaturation (ROTOR_CAP_HW = 4.038 N/rotor)
      -> Starling D0012 asymmetric motor lag (tau_up=55 ms, tau_down=85 ms, 2000-12000 RPM)
      -> calibrated thrust constant KT_HW = 4.262052e-6 N/(rad/s)^2
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
HW_LR_XML = ASSETS_DIR / "drone_pendulum_hw_lr.xml"
STARTING_CONFIGS_CSV = ASSETS_DIR / "starting_configs.csv"

CONTROL_DT = 0.02
PHYSICS_DT = 0.002
N_SUBSTEPS = 10

# Propulsion & flight-stack constants (calibrated from PX4 ULog 01_35_28.ulg)
KT_HW = 4.262052e-6
OMEGA_MIN = 2000.0 * 2.0 * np.pi / 60.0
OMEGA_MAX = 12000.0 * 2.0 * np.pi / 60.0
F_MAX_HW = KT_HW * OMEGA_MAX ** 2          # ~6.73 N/rotor
F_MIN_HW = KT_HW * OMEGA_MIN ** 2          # ~0.187 N/rotor
ROTOR_CAP_HW = 0.6 * F_MAX_HW              # ~4.038 N/rotor

TAU_UP = 0.055
TAU_DOWN = 0.085
RATE_BW = np.array([20.0, 20.0, 10.0], dtype=np.float64)
RATE_KI = np.array([10.0, 10.0, 4.0], dtype=np.float64)
RATE_I_LIMIT = 0.3

# Calibrated bearing friction (0.65x CAD nominal, drop-test identified)
NOM_DAMPING = np.array([1.95e-4, 1.95e-4], dtype=np.float64)
NOM_FRICTIONLOSS = np.array([6.5e-4, 3.25e-4], dtype=np.float64)
NOM_M2 = 0.024

# Command bounds (shared by every controller)
THRUST_MAX = 15.0
MAX_RATES = np.radians([100.0, 100.0, 60.0]).astype(np.float64)
ACTION_LOWER = np.array([0.0, -MAX_RATES[0], -MAX_RATES[1], -MAX_RATES[2]], dtype=np.float64)
ACTION_UPPER = np.array([THRUST_MAX, MAX_RATES[0], MAX_RATES[1], MAX_RATES[2]], dtype=np.float64)


def euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll) -> unit quaternion (w, x, y, z)."""
    r, p, y = 0.5 * roll, 0.5 * pitch, 0.5 * yaw
    cr, cp, cy = np.cos([r, p, y])
    sr, sp, sy = np.sin([r, p, y])
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def rotmat_to_euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """Body->world rotation matrix R = Rz(yaw) Ry(pitch) Rx(roll) -> (roll, pitch, yaw)."""
    pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


def norm_to_phys(action_norm: np.ndarray) -> np.ndarray:
    """Normalized action in [-1, 1]^4 -> physical [thrust_N, p, q, r]."""
    a = np.clip(np.asarray(action_norm, dtype=np.float64), -1.0, 1.0)
    return np.array([
        0.5 * THRUST_MAX * (a[0] + 1.0),
        a[1] * MAX_RATES[0],
        a[2] * MAX_RATES[1],
        a[3] * MAX_RATES[2],
    ], dtype=np.float64)


def phys_to_norm(cmd_phys: np.ndarray) -> np.ndarray:
    """Physical [thrust_N, p, q, r] -> normalized action in [-1, 1]^4."""
    u = np.asarray(cmd_phys, dtype=np.float64)
    return np.clip(np.array([
        2.0 * u[0] / THRUST_MAX - 1.0,
        u[1] / MAX_RATES[0],
        u[2] / MAX_RATES[1],
        u[3] / MAX_RATES[2],
    ], dtype=np.float64), -1.0, 1.0)


class UnifiedHWLRSim:
    """Canonical hardware-calibrated left-right drone + double-pendulum simulator."""

    def __init__(
        self,
        xml_path: str | Path = HW_LR_XML,
        latency_steps: int = 1,
        friction_scale: float = 1.0,
        linear_mode: bool = False,
        thrust_scale: float = 1.0,
    ):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.latency_steps = int(latency_steps)
        self.linear_mode = bool(linear_mode)
        self.thrust_scale = np.full(4, float(thrust_scale), dtype=np.float64)

        m = self.model
        self.drone_id = m.body("drone").id
        self.link_ids = [m.body("link1").id, m.body("link2").id]
        self.m2_id = m.body("m2").id
        self.site_ids = [m.site(n).id for n in ("pivot1", "pivot2", "tip")]
        self.jq = int(m.jnt_qposadr[m.joint("joint1").id])
        self.jv = int(m.jnt_dofadr[m.joint("joint1").id])
        self.accel_adr = int(m.sensor_adr[m.sensor("imu_accel").id])

        # Exact match to obs_env.py / env.py body inertia and mixer
        self.nom_mass = m.body_mass.copy()
        self.nom_inertia = m.body_inertia.copy()
        self.drone_I = self.nom_inertia[self.drone_id].copy()
        pos = np.array([m.site_pos[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        A = np.vstack([np.ones(m.nu), pos[:, 1], -pos[:, 0], m.actuator_gear[:, 5]])
        self.mix_inv = np.linalg.inv(A)

        self.k_omega = self.drone_I * RATE_BW
        self.tau_up = TAU_UP
        self.tau_down = TAU_DOWN

        # Set calibrated 0.65x bearing friction
        self.set_friction(friction_scale, coulomb=not self.linear_mode)
        self.nominal_mass = float(m.body_mass[self.drone_id:].sum())
        self.hover_thrust = self.nominal_mass * 9.81

        # Dynamic actuator state
        self.omega = np.zeros(4, dtype=np.float64)
        self.rate_int = np.zeros(3, dtype=np.float64)
        self.pending: deque[np.ndarray] = deque()
        self.last_acc_flu = np.array([0.0, 0.0, 9.81], dtype=np.float64)
        self.last_cmd_norm = np.zeros(4, dtype=np.float64)
        self.steps = 0

    def set_friction(self, scale: float = 1.0, coulomb: bool = True) -> None:
        sl = slice(self.jv, self.jv + 2)
        self.model.dof_damping[sl] = NOM_DAMPING * float(scale)
        self.model.dof_frictionloss[sl] = (NOM_FRICTIONLOSS * float(scale)) if coulomb else 0.0

    def set_m2(self, m2_kg: float) -> None:
        self.model.body_mass[self.m2_id] = float(m2_kg)
        self.model.body_inertia[self.m2_id] = 0.4 * float(m2_kg) * 0.012 ** 2

    def reset_state(
        self,
        pos=(0.0, 0.0, 5.0),
        euler_zyx=(0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0),
        omega_body=(0.0, 0.0, 0.0),
        theta=(0.0, 0.0),
        theta_dot=(0.0, 0.0),
        m2_kg: float = NOM_M2,
        init_pending_norm: np.ndarray | None = None,
    ) -> None:
        self.set_m2(m2_kg)
        mujoco.mj_resetData(self.model, self.data)
        d = self.data
        d.qpos[:3] = pos
        d.qpos[3:7] = euler_zyx_to_quat(*euler_zyx)
        d.qpos[self.jq:self.jq + 2] = theta
        d.qvel[:3] = vel
        d.qvel[3:6] = omega_body
        d.qvel[self.jv:self.jv + 2] = theta_dot

        total_mass = float(self.model.body_mass[self.drone_id:].sum())
        hover_f = min(total_mass * 9.81 / 4.0, ROTOR_CAP_HW)
        self.omega = np.full(4, np.sqrt(hover_f / KT_HW), dtype=np.float64)
        self.rate_int = np.zeros(3, dtype=np.float64)
        d.ctrl[:] = self.thrust_scale * KT_HW * self.omega ** 2
        mujoco.mj_forward(self.model, d)

        # Match obs_env.py reset: pending queue initialized with zeros (7.5 N, 0 rates) by default
        init_cmd = np.zeros(4, dtype=np.float64) if init_pending_norm is None else np.asarray(init_pending_norm, dtype=np.float64).copy()
        self.pending = deque([init_cmd.copy() for _ in range(self.latency_steps)])
        self.last_acc_flu = d.sensordata[self.accel_adr:self.accel_adr + 3].copy()
        self.last_cmd_norm = init_cmd.copy()
        self.steps = 0

    def reset_from_case(self, row: dict[str, float], m2_kg: float = NOM_M2) -> None:
        yaw = float(row["yaw"]) if "yaw" in row else float(np.arctan2(row["sin_yaw"], row["cos_yaw"]))
        self.reset_state(
            pos=(row["x_m"], row["y_m"], row["z_m"]),
            euler_zyx=(row["roll_rad"], row["pitch_rad"], yaw),
            vel=(row["vx_m_s"], row["vy_m_s"], row["vz_m_s"]),
            omega_body=(row.get("p_rad_s", 0.0), row.get("q_rad_s", 0.0), row.get("r_rad_s", 0.0)),
            theta=(row["theta1_rad"], row["theta2_rad"]),
            theta_dot=(row["omega1_rad_s"], row["omega2_rad_s"]),
            m2_kg=m2_kg,
        )

    def _rate_control(self, thrust_n: float, w_des: np.ndarray) -> np.ndarray:
        w = self.data.qvel[3:6]
        err = w_des - w
        tau = self.k_omega * err + np.cross(w, self.drone_I * w)
        dt = self.model.opt.timestep
        self.rate_int = np.clip(self.rate_int + err * dt, -RATE_I_LIMIT, RATE_I_LIMIT)
        tau += self.drone_I * RATE_KI * self.rate_int
        f = self.mix_inv @ np.concatenate([[thrust_n], tau])
        if not self.linear_mode:
            if f.max() > ROTOR_CAP_HW:
                f -= f.max() - ROTOR_CAP_HW
            if f.min() < F_MIN_HW:
                f += F_MIN_HW - f.min()
        f = np.clip(f, F_MIN_HW, ROTOR_CAP_HW)
        omega_cmd = np.sqrt(f / KT_HW)
        if self.linear_mode:
            tau_m = 0.5 * (self.tau_up + self.tau_down)
        else:
            tau_m = np.where(omega_cmd > self.omega, self.tau_up, self.tau_down)
        self.omega = self.omega + (omega_cmd - self.omega) * (1.0 - np.exp(-dt / tau_m))
        return self.thrust_scale * KT_HW * self.omega ** 2

    def step_norm(self, action_norm: np.ndarray) -> None:
        a = np.clip(np.asarray(action_norm, dtype=np.float64), -1.0, 1.0)
        self.pending.append(a)
        applied = self.pending.popleft()
        self.last_cmd_norm = a.copy()
        cmd = norm_to_phys(applied)
        thrust_n, w_des = cmd[0], cmd[1:]
        acc_sum = np.zeros(3, dtype=np.float64)
        for _ in range(N_SUBSTEPS):
            self.data.ctrl[:] = self._rate_control(thrust_n, w_des)
            mujoco.mj_step(self.model, self.data)
            acc_sum += self.data.sensordata[self.accel_adr:self.accel_adr + 3]
        self.last_acc_flu = acc_sum / N_SUBSTEPS
        self.steps += 1

    def step_phys(self, cmd_phys: np.ndarray) -> None:
        self.step_norm(phys_to_norm(cmd_phys))

    def floor_contact(self) -> bool:
        d = self.data
        low = min(float(d.site_xpos[self.site_ids][:, 2].min()), float(d.qpos[2]) - 0.07)
        return low <= 0.0

    def is_finite(self) -> bool:
        return bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))

    def get_state(self) -> dict[str, np.ndarray]:
        d = self.data
        R = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R, d.qpos[3:7])
        R = R.reshape(3, 3)
        roll, pitch, yaw = rotmat_to_euler_zyx(R)
        return {
            "pos": d.qpos[:3].copy(),
            "quat": d.qpos[3:7].copy(),
            "R": R,
            "euler": np.array([roll, pitch, yaw], dtype=np.float64),
            "vel": d.qvel[:3].copy(),
            "omega": d.qvel[3:6].copy(),
            "q": d.qpos[self.jq:self.jq + 2].copy(),
            "qd": d.qvel[self.jv:self.jv + 2].copy(),
            "acc_flu": self.last_acc_flu.copy(),
        }

    def mbrl_obs(self) -> np.ndarray:
        """14-D MBRL state: [roll, pitch, cos_yaw, sin_yaw, vx, vy, vz, p, q, r, theta1, theta2, omega1, omega2]."""
        st = self.get_state()
        roll, pitch, yaw = st["euler"]
        return np.array([
            roll, pitch, np.cos(yaw), np.sin(yaw),
            st["vel"][0], st["vel"][1], st["vel"][2],
            st["omega"][0], st["omega"][1], st["omega"][2],
            st["q"][0], st["q"][1], st["qd"][0], st["qd"][1],
        ], dtype=np.float32)

    def link_dirs(self) -> np.ndarray:
        p = self.data.site_xpos[self.site_ids]
        diff = np.diff(p, axis=0)
        return diff / np.linalg.norm(diff, axis=1, keepdims=True)
