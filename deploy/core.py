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
from deploy.mpc import FlightMPC
from deploy.ppo_controller import ObservablePPOController, px4_rpm_thrust_to_throttle
from deploy.px4_link import flu_to_frd
from deploy.state import StateEstimator
from deploy.trajectories import Hover, RefPoint, make


def _rpy_frd_from_quat(q):
    """Roll and pitch in PX4's convention from an FLU/z-up quaternion (w, x, y, z)."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch_flu = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return roll, -pitch_flu      # FLU pitch is nose-down positive; FRD nose-up


def _yaw_from_quat(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class DeployCore(object):
    def __init__(self, cfg):
        v, c, sf = cfg["vehicle"], cfg["controller"], cfg["safety"]
        self.m, self.g = float(v["mass_kg"]), float(v["g"])
        self.hover_throttle = float(v["hover_throttle"])
        self.min_throttle, self.max_throttle = float(v["min_throttle"]), float(v["max_throttle"])
        self.dt = 1.0 / float(c["rate_hz"])
        self.ctrl_type = c["type"]
        self.imu_timeout_s = float(c["imu_timeout_s"])
        if self.ctrl_type == "ppo":
            self.ctrl = ObservablePPOController(c["policy_path"], nominal_mass=self.m)
        elif self.ctrl_type in ("geometric", "mpc"):     # the MPC's backup is the geometric one
            # Thrust at full throttle, assuming PX4's thrust curve is linearised (THR_MDL_FAC).
            max_thrust = self.m * self.g / self.hover_throttle
            self.ctrl = GeometricController(
                self.m, max_thrust, float(v["max_body_rate"]), self.dt, g=self.g,
                kp=c["kp"], kd=c["kd"], k_att=c["k_att"], ki=c["ki"],
                max_integral_acc=c["max_integral_acc"], max_tilt=np.deg2rad(c["max_tilt_deg"]),
                use_feedforward=c["use_feedforward"], compensate_rate_loop=False)
        else:
            raise ValueError("controller.type must be geometric, ppo or mpc, not %r" % (c["type"],))
        self.mpc = FlightMPC(c["mpc_model"], self.hover_throttle, self.g) if self.ctrl_type == "mpc" else None
        if self.mpc is not None and abs(self.mpc.dt - self.dt) > 1e-9:
            raise ValueError("the MPC model is for %.0f Hz; set controller.rate_hz to match" % (1 / self.mpc.dt))
        self.mpc_off = None            # why the MPC handed over to the geometric controller
        self.traj = make(cfg["trajectory"])
        self.hold_s = float(cfg["trajectory"].get("hold_s", 3.0))
        self.safety = S.Safety(sf["fence_min"], sf["fence_max"], sf["abort_tilt_deg"],
                               sf["mocap_timeout_s"], sf["abort_grace_s"], sf["px4_timeout_s"])
        self.px4_required = False      # run.py sets this when connected to PX4
        self.level_gain = float(sf["level_gain"])
        self.est = StateEstimator()
        self.engaged = False
        self.origin = None
        self.yaw0 = 0.0                # heading when engaged; the trajectory's yaw adds to it
        self.t_engage = None

    def thrust_to_throttle(self, thrust):
        if self.ctrl_type == "ppo":
            # As Percy flew it (height within 3 cm). Not scaled to hover_throttle: the policy
            # pushes up a little, which makes up for this curve's slightly low hover value.
            return px4_rpm_thrust_to_throttle(thrust, min_throttle=self.min_throttle,
                                              max_throttle=self.max_throttle)
        return float(np.clip(self.hover_throttle * thrust / (self.m * self.g),
                             self.min_throttle, self.max_throttle))

    def step(self, now, sample, attitude=None, engage=False, imu=None):
        """sample: NatNetClient.get(...) or None. attitude: PX4Link.get_attitude() or None.
        imu: PX4Link.get_imu() or None (only the PPO policy uses it).

        Returns dict: send (bool), throttle, rates_frd, status, reason, engaged,
        rel_pos, ref_pos, state.
        """
        gyro, gyro_t = (None, None)
        if attitude is not None:
            gyro, gyro_t = flu_to_frd(attitude["rates_frd"]), attitude["t"]
        state = self.est.update(sample, gyro, gyro_t, now)

        if engage and not self.engaged and state is not None:
            self.engaged, self.origin, self.t_engage = True, state["pos"].copy(), now
            self.yaw0 = _yaw_from_quat(state["quat"])
            if self.ctrl_type != "ppo":      # the policy keeps its 0.3 s history, already filled
                self.ctrl.reset()
            if self.mpc is not None:
                self.mpc.reset(self.yaw0)
                self.mpc_off = None
            self.safety.reset()
        elif not engage and self.engaged:
            self.engaged = False
            self.mpc_off = None
            self.ctrl.reset()
            self.safety.reset()

        out = {"send": False, "throttle": None, "rates_frd": None, "status": S.OK,
               "reason": "", "detail": "", "engaged": self.engaged, "rel_pos": None,
               "ref_pos": None, "state": state, "levelling": False}
        if state is None:
            reason, detail = self.safety.mocap_problem(now, None)
            out.update(status=S.ABORT, reason=reason, detail=detail)
            return out

        imu_problem = (self.safety.imu_problem(now, imu)
                       if self.ctrl_type == "ppo" and self.px4_required else None)
        if not self.engaged:
            # Hover setpoint at the current position, integrator held at zero. Not
            # streamed while mocap or PX4 data is unusable (PX4 then won't accept OFFBOARD).
            if self.ctrl_type != "ppo":
                self.ctrl.reset()
            ref = Hover()(0.0)
            ahead = [ref.pos, ref.pos]
            rel = np.zeros(3)
            status = S.OK
            problem = (self.safety.mocap_problem(now, sample)
                       or self.safety.px4_problem(now, attitude, self.px4_required) or imu_problem)
            if problem:
                out.update(status=S.ABORT, reason=problem[0], detail=problem[1])
                return out
        else:
            rel = state["pos"] - self.origin
            status = self.safety.check(now, sample, rel, attitude, self.px4_required, imu_problem)
            out.update(status=status, reason=self.safety.reason, detail=self.safety.detail,
                       rel_pos=rel)
            if status == S.ABORT:
                if not self.safety.stream_allowed(now):
                    return out
                out["levelling"] = True
                if attitude is not None and self.safety.px4_problem(now, attitude) is None:
                    roll, pitch = attitude["rpy_frd"][0], attitude["rpy_frd"][1]
                elif self.safety.mocap_problem(now, sample) is None:
                    roll, pitch = _rpy_frd_from_quat(state["quat"])
                else:
                    roll = pitch = 0.0       # no current attitude: just stop rotating
                out.update(send=True, throttle=self.hover_throttle,
                           rates_frd=np.array([-self.level_gain * roll, -self.level_gain * pitch, 0.0]))
                return out
            t_traj = max(0.0, now - self.t_engage - self.hold_s)
            ref = self.traj(t_traj)
            # What the path does next, as the policy saw it in training.
            t_path = now - self.t_engage - self.hold_s
            ahead = [self.traj(max(0.0, t_path + s)).pos for s in (0.25, 0.5)]
            if status == S.HOLD:
                ref = RefPoint(self.safety.hold_point(rel, ref.pos), np.zeros(3), np.zeros(3),
                               np.zeros(3), ref.yaw, 0.0)
                ahead = [ref.pos, ref.pos]

        if self.mpc is not None and self.engaged and self.mpc_off is None:
            path = lambda t: self.traj(max(0.0, t))
            throttle, omega_cmd = self.mpc.compute(rel, state["vel"], state["quat"], state["omega"], path, t_path)
            self.mpc_off = ("outside the fence" if status == S.HOLD
                            else self.mpc.leaving_model(rel, state["quat"], ref.pos))
            if self.mpc_off is None:
                out.update(send=True, throttle=float(np.clip(throttle, self.min_throttle, self.max_throttle)),
                           rates_frd=flu_to_frd(omega_cmd), rel_pos=rel, ref_pos=np.asarray(ref.pos),
                           status=status, mpc=True)
                return out
            # Latched until the pilot disengages. Start from the push the MPC had found.
            push = self.mpc.disturbance_acc
            if np.all(np.isfinite(push)):
                self.ctrl.integral_acc = np.clip(-push, -1.0, 1.0)
        out["mpc_off"] = self.mpc_off

        # Hold the heading, don't turn to yaw 0: the control law's levelling gain scales with
        # (1 + cos(yaw error)) / 2, so a large yaw error leaves almost no roll/pitch control.
        yaw0 = self.yaw0 if self.engaged else _yaw_from_quat(state["quat"])
        ref = RefPoint(ref.pos, ref.vel, ref.acc, ref.jerk, yaw0 + ref.yaw, ref.yaw_rate)
        if self.ctrl_type == "ppo":
            fresh = imu is not None and now - imu["t"] < self.imu_timeout_s
            thrust, omega_cmd = self.ctrl.compute(
                rel, state["vel"], state["quat"], state["omega"], ref,
                acc_flu=flu_to_frd(imu["acc_frd"]) if fresh else None,       # its own inverse
                ref_ahead_025=ahead[0], ref_ahead_050=ahead[1])
            out["acc_src"] = self.ctrl.acc_source
        else:
            thrust, omega_cmd = self.ctrl.compute(rel, state["vel"], state["quat"], state["omega"], ref)
        out.update(send=True, throttle=self.thrust_to_throttle(thrust),
                   rates_frd=flu_to_frd(omega_cmd), rel_pos=rel, ref_pos=np.asarray(ref.pos),
                   status=status, thrust_n=thrust)
        return out
