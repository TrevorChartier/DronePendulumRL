"""One control step, with no hardware: state + engage flag -> PX4 setpoint.

Engagement follows the pilot: the controller engages when PX4 is armed and in OFFBOARD
(the pilot flips the RC switch) and disengages when it leaves. On engaging, the current
position becomes the origin; the trajectory starts after `hold_s` of hover. Before
engaging it still produces a hover setpoint at the current position, because PX4 only
accepts OFFBOARD while setpoints are already streaming.
"""

import numpy as np

from deploy import safety as S
from deploy.geometric import GeometricController
from deploy.ppo_controller import ObservablePPOController, px4_rpm_thrust_to_throttle
from deploy.px4_link import flu_to_frd, frd_to_flu
from deploy.state import StateEstimator
from deploy.trajectories import Hover, RefPoint, make


def _rpy_frd_from_quat(q):
    """Roll and pitch in PX4's convention from an FLU/z-up quaternion (w, x, y, z)."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch_flu = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return roll, -pitch_flu      # FLU pitch is nose-down positive; FRD nose-up


class DeployCore(object):
    def __init__(self, cfg):
        v, c, sf = cfg["vehicle"], cfg["controller"], cfg["safety"]
        self.m, self.g = float(v["mass_kg"]), float(v["g"])
        self.hover_throttle = float(v["hover_throttle"])
        self.min_throttle, self.max_throttle = float(v["min_throttle"]), float(v["max_throttle"])
        self.dt = 1.0 / float(c["rate_hz"])
        self.ctrl_type = str(c.get("type", "geometric")).lower()
        self.imu_timeout_s = float(c.get("imu_timeout_s", 0.1))
        tm = str(v.get("thrust_model", "auto")).lower()
        self.thrust_model = ("px4_rpm" if self.ctrl_type == "ppo" else "linear") if tm == "auto" else tm
        self.kt_real = float(v.get("kt_real", 4.262052e-6))
        self.thr_mdl_fac = float(v.get("thr_mdl_fac", 0.90))
        self.rpm_min = float(v.get("rpm_min", 2000.0))
        self.rpm_max = float(v.get("rpm_max", 12000.0))

        if self.ctrl_type == "ppo":
            self.ctrl = ObservablePPOController(c["policy_path"], nominal_mass=self.m)
        else:
            # Thrust at full throttle, assuming PX4's thrust curve is linearised (THR_MDL_FAC).
            max_thrust = self.m * self.g / self.hover_throttle
            self.ctrl = GeometricController(
                self.m, max_thrust, float(v["max_body_rate"]), self.dt, g=self.g,
                kp=c["kp"], kd=c["kd"], k_att=c["k_att"], ki=c["ki"],
                max_integral_acc=c["max_integral_acc"], max_tilt=np.deg2rad(c["max_tilt_deg"]),
                use_feedforward=c["use_feedforward"], compensate_rate_loop=False)
        self.traj = make(cfg["trajectory"])
        self.hold_s = float(cfg["trajectory"].get("hold_s", 3.0))
        self.safety = S.Safety(sf["fence_min"], sf["fence_max"], sf["abort_tilt_deg"],
                               sf["mocap_timeout_s"], sf["abort_grace_s"])
        self.level_gain = float(sf["level_gain"])
        self.est = StateEstimator()
        self.engaged = False
        self.origin = None
        self.t_engage = None

    def thrust_to_throttle(self, thrust):
        if self.thrust_model == "px4_rpm":
            return px4_rpm_thrust_to_throttle(
                thrust, kt=self.kt_real, thr_mdl_fac=self.thr_mdl_fac,
                rpm_min=self.rpm_min, rpm_max=self.rpm_max,
                min_throttle=self.min_throttle, max_throttle=self.max_throttle,
            )
        return float(np.clip(self.hover_throttle * thrust / (self.m * self.g),
                             self.min_throttle, self.max_throttle))

    def step(self, now, sample, attitude=None, engage=False, imu=None):
        """sample: NatNetClient.get(...) or None. attitude: PX4Link.get_attitude() or None.
        imu: PX4Link.get_imu() or None (for PPO body accelerometer).

        Returns dict: send (bool), throttle, rates_frd, status, reason, engaged,
        rel_pos, ref_pos, state.
        """
        gyro, gyro_t = (None, None)
        if attitude is not None:
            gyro, gyro_t = flu_to_frd(attitude["rates_frd"]), attitude["t"]
        state = self.est.update(sample, gyro, gyro_t, now)

        if engage and not self.engaged and state is not None:
            self.engaged, self.origin, self.t_engage = True, state["pos"].copy(), now
            if self.ctrl_type != "ppo":
                self.ctrl.reset()
            self.safety.reset()
        elif not engage and self.engaged:
            self.engaged = False
            self.ctrl.reset()
            self.safety.reset()

        out = {"send": False, "throttle": None, "rates_frd": None, "status": S.OK,
               "reason": "", "detail": "", "engaged": self.engaged, "rel_pos": None,
               "ref_pos": None, "state": state, "levelling": False}
        if state is None:
            reason, detail = self.safety.mocap_problem(now, None)
            out.update(status=S.ABORT, reason=reason, detail=detail)
            return out

        ref_ahead_025, ref_ahead_050 = None, None
        if not self.engaged:
            # Hover setpoint at the current position. For geometric, keep integrator at zero;
            # for PPO, keep the 15-step history buffer warm so engaging has no cold-start jump.
            if self.ctrl_type != "ppo":
                self.ctrl.reset()
            ref = Hover()(0.0)
            rel = np.zeros(3)
            status = S.OK
            problem = self.safety.mocap_problem(now, sample)
            if problem:
                out.update(status=S.ABORT, reason=problem[0], detail=problem[1])
                return out
        else:
            rel = state["pos"] - self.origin
            status = self.safety.check(now, sample, rel)
            out.update(status=status, reason=self.safety.reason, detail=self.safety.detail,
                       rel_pos=rel)
            if status == S.ABORT:
                if not self.safety.stream_allowed(now):
                    return out
                out["levelling"] = True
                if attitude is not None:
                    roll, pitch = attitude["rpy_frd"][0], attitude["rpy_frd"][1]
                else:
                    roll, pitch = _rpy_frd_from_quat(state["quat"])
                out.update(send=True, throttle=self.hover_throttle,
                           rates_frd=np.array([-self.level_gain * roll, -self.level_gain * pitch, 0.0]))
                return out
            t_traj = max(0.0, now - self.t_engage - self.hold_s)
            ref = self.traj(t_traj)
            if status == S.HOLD:
                ref = RefPoint(self.safety.clamp_to_fence(rel), np.zeros(3), np.zeros(3),
                               np.zeros(3), ref.yaw, 0.0)
            else:
                ref_ahead_025 = self.traj(t_traj + 0.25).pos
                ref_ahead_050 = self.traj(t_traj + 0.50).pos

        if self.ctrl_type == "ppo":
            acc_flu = None
            if imu is not None and (now - imu["t"]) < self.imu_timeout_s:
                acc_flu = frd_to_flu(imu["acc_frd"])
            thrust, omega_cmd = self.ctrl.compute(
                rel, state["vel"], state["quat"], state["omega"], ref,
                acc_flu=acc_flu, ref_ahead_025=ref_ahead_025, ref_ahead_050=ref_ahead_050,
            )
            out["acc_src"] = self.ctrl.acc_source
        else:
            thrust, omega_cmd = self.ctrl.compute(rel, state["vel"], state["quat"], state["omega"], ref)
        out.update(send=True, throttle=self.thrust_to_throttle(thrust),
                   rates_frd=flu_to_frd(omega_cmd), rel_pos=rel, ref_pos=np.asarray(ref.pos),
                   status=status, thrust_n=thrust)
        return out
