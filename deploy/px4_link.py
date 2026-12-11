"""MAVLink link to PX4 with pymavlink (Python 3.6+).

Reads: HEARTBEAT (armed, OFFBOARD), ATTITUDE (attitude and gyro body rates, FRD),
       LOCAL_POSITION_NED (PX4's own position estimate, for monitoring).
Sends: SET_ATTITUDE_TARGET in its rates-only form (type_mask 128): normalized collective
       thrust (0..1) and body rates in PX4's FRD body frame;
       ODOMETRY: the mocap pose for PX4's EKF2, so PX4's own position mode and failsafes have a position source.

It never arms the drone or changes its flight mode: the pilot does both from the RC
transmitter, so a human can always take control back.

Frames: the controllers use FLU body axes (x forward, y left, z up); PX4 uses FRD
(x forward, y right, z down). Rates convert as (p, q, r)_FRD = (p, -q, -r)_FLU, and
the same holds for roll/pitch/yaw angles.
"""

import os
import threading
import time

import numpy as np

# PX4 speaks MAVLink 2; pymavlink defaults to MAVLink 1, which drops extension fields
# (e.g. ODOMETRY.quality). Must be set before pymavlink is imported.
os.environ.setdefault("MAVLINK20", "1")

PX4_MAIN_MODE_OFFBOARD = 6
MAV_MODE_FLAG_SAFETY_ARMED = 128
TYPEMASK_RATES_AND_THRUST = 128   # ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE
MSG_ID_ATTITUDE = 30
MSG_ID_LOCAL_POSITION_NED = 32
MSG_ID_RC_CHANNELS = 65
MSG_ID_ATTITUDE_TARGET = 83
MSG_ID_HIGHRES_IMU = 105
MAV_CMD_SET_MESSAGE_INTERVAL = 511
MAV_FRAME_BODY_FRD = 12
MAV_FRAME_LOCAL_FRD = 20
MAV_ESTIMATOR_TYPE_VISION = 2     # PX4 sends type MOCAP to a topic EKF2 doesn't read
_T = np.diag([1.0, -1.0, -1.0])   # z-up/FLU <-> NED/FRD (same matrix both ways)


def flu_to_frd(v):
    v = np.asarray(v, dtype=float)
    return np.array([v[0], -v[1], -v[2]])


frd_to_flu = flu_to_frd   # the conversion is its own inverse


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world_to_ned_pose(pos, quat_wxyz):
    """Mocap pose (z-up world, FLU body) -> (x, y, z) NED and (roll, pitch, yaw) of FRD.

    The mocap world's +x (Motive +X) becomes North, its +y (left) becomes West, so
    heading 0 means nose along Motive +X. PX4 only needs a consistent local frame.
    """
    p = _T @ np.asarray(pos, dtype=float)
    R = _T @ _quat_to_mat(np.asarray(quat_wxyz, dtype=float)) @ _T
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return p, np.array([roll, pitch, yaw])


class BootClock(object):
    """Maps PX4's boot timestamps (time_boot_ms) to this computer's time.monotonic().

    Arrival times can't show that a message was held up on the way: on 2026-12-06
    ATTITUDE reached us up to 2 s late while looking fresh. The smallest (arrival - boot
    time) seen is the clock offset plus the quickest trip, so a message's sample time is
    boot time + that offset, and anything held up shows its real age. The offset may
    creep up by `drift` s/s to follow clock drift. A delay present in every message since
    connecting can't be seen this way.
    """

    def __init__(self, drift=2e-4):
        self.drift = float(drift)
        self.offset = None
        self._last_rx = None
        self._last_boot = None

    def sample_time(self, time_boot_ms, t_rx):
        boot = 1e-3 * time_boot_ms
        if boot <= 0.0:                         # sender gives no timestamp
            return t_rx
        if self._last_boot is not None and boot < self._last_boot - 10.0:
            self.offset = None                  # PX4 rebooted: its clock restarted
        if self.offset is None:
            self.offset = t_rx - boot
        else:
            self.offset = min(self.offset + self.drift * max(0.0, t_rx - self._last_rx), t_rx - boot)
        self._last_rx, self._last_boot = t_rx, boot
        return boot + self.offset


class PX4Link(object):
    """Background MAVLink reader plus a setpoint sender.

    url examples:
        "udpin:127.0.0.1:14551" on the VOXL, with voxl-vision-hub's local MAVLink on
        "udpout:<voxl-ip>:14550" from a laptop, through voxl-mavlink-server
    """

    def __init__(self, url, source_system=1, source_component=191, telemetry_hz=100.0,
                 expect_system=1, expect_component=1):
        self.url = url
        self.source_system = int(source_system)
        self.source_component = int(source_component)
        # Only a PX4 heartbeat from exactly this system/component is accepted.
        self.expect_system = int(expect_system)
        self.expect_component = int(expect_component)
        self.telemetry_hz = float(telemetry_hz)
        self.master = None
        self.target_system = None
        self.target_component = None
        self.armed = False
        self.offboard = False
        self.last_heartbeat = None
        # In these dicts t is when PX4 took the sample (see BootClock), not when it arrived.
        self.clock = BootClock()
        self.max_attitude_delay = 0.0
        self.attitude = None      # dict(t, rpy_frd, rates_frd)
        self.imu = None           # dict(t, acc_frd): specific force, -9.81 on z at rest
        self.local_position = None   # dict(t, pos_ned, vel_ned) from PX4's EKF2
        self.attitude_target = None  # dict(t, thrust, rates_frd): PX4's own setpoint
        self.rc = None               # dict(t, chancount, rssi, chan[18] in us)
        self.main_mode = None
        self.vision_sent = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._t0 = time.monotonic()
        self.sent = 0

    def connect(self, timeout=10.0):
        from pymavlink import mavutil   # imported here so tests can run without it
        self._mavutil = mavutil
        self.master = mavutil.mavlink_connection(self.url, source_system=self.source_system,
                                                 source_component=self.source_component)
        if self.url.startswith("udpout"):
            # let the server learn our address before it sends anything
            self.master.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                                           mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            msg = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if (msg is not None and msg.autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4
                    and msg.get_srcSystem() == self.expect_system
                    and msg.get_srcComponent() == self.expect_component):
                self.target_system = msg.get_srcSystem()
                self.target_component = msg.get_srcComponent()
                self._on_heartbeat(msg)
                break
        if self.target_system is None:
            raise RuntimeError("no PX4 heartbeat on %s within %.0f s" % (self.url, timeout))
        self._request_interval(MSG_ID_ATTITUDE, self.telemetry_hz)
        self._request_interval(MSG_ID_HIGHRES_IMU, self.telemetry_hz)
        self._request_interval(MSG_ID_LOCAL_POSITION_NED, 10.0)
        self._request_interval(MSG_ID_ATTITUDE_TARGET, 50.0)
        self._request_interval(MSG_ID_RC_CHANNELS, 10.0)
        self._thread = threading.Thread(target=self._rx, daemon=True)
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.master is not None:
            self.master.close()

    # ------------------------------------------------------------------ send
    def send_rates_thrust(self, thrust_norm, rates_frd):
        """Stream one rates-only SET_ATTITUDE_TARGET (call at a steady rate)."""
        p, q, r = (float(x) for x in rates_frd)
        t_ms = int((time.monotonic() - self._t0) * 1000) & 0xFFFFFFFF
        self.master.mav.set_attitude_target_send(
            t_ms, self.target_system, self.target_component, TYPEMASK_RATES_AND_THRUST,
            [1.0, 0.0, 0.0, 0.0], p, q, r, float(np.clip(thrust_norm, 0.0, 1.0)))
        self.sent += 1

    def send_vision(self, pos_world, quat_wxyz, t_sample):
        """Forward one tracked mocap pose to PX4's EKF2 as ODOMETRY (call only if tracked).

        Not VISION_POSITION_ESTIMATE: it has no quality field, PX4 reads that as 0, and the
        VOXL's EKF2_EV_QMIN = 1 then makes EKF2 drop every pose without an error.
        The frame is LOCAL_FRD, not NED, because Motive's +X isn't north: EKF2 then takes
        its heading from mocap instead of the magnetometer.
        Velocity and covariances are NaN (unknown), so EKF2 uses its EKF2_EVP_NOISE /
        EKF2_EVA_NOISE parameters. The timestamp is the pose's arrival time.
        """
        p = flu_to_frd(pos_world)
        w, x, y, z = (float(v) for v in quat_wxyz)
        nan = float("nan")
        self.master.mav.odometry_send(
            int(t_sample * 1e6), MAV_FRAME_LOCAL_FRD, MAV_FRAME_BODY_FRD,
            float(p[0]), float(p[1]), float(p[2]), [w, x, -y, -z],
            nan, nan, nan, nan, nan, nan, [nan] * 21, [nan] * 21,
            0, MAV_ESTIMATOR_TYPE_VISION, 100)
        self.vision_sent += 1

    # ------------------------------------------------------------------- rx
    def get_attitude(self):
        with self._lock:
            return None if self.attitude is None else dict(self.attitude)

    def get_imu(self):
        with self._lock:
            return None if self.imu is None else dict(self.imu)

    def get_local_position(self):
        with self._lock:
            return None if self.local_position is None else dict(self.local_position)

    def get_attitude_target(self):
        with self._lock:
            return None if self.attitude_target is None else dict(self.attitude_target)

    def get_rc(self):
        with self._lock:
            return None if self.rc is None else dict(self.rc)

    def heartbeat_age(self):
        return None if self.last_heartbeat is None else time.monotonic() - self.last_heartbeat

    def _request_interval(self, msg_id, hz):
        self.master.mav.command_long_send(
            self.target_system, self.target_component, MAV_CMD_SET_MESSAGE_INTERVAL, 0,
            msg_id, 1e6 / hz, 0, 0, 0, 0, 0)

    def _on_heartbeat(self, msg):
        if msg.get_srcSystem() != self.target_system or msg.get_srcComponent() != self.target_component:
            return
        self.armed = bool(msg.base_mode & MAV_MODE_FLAG_SAFETY_ARMED)
        self.main_mode = (msg.custom_mode >> 16) & 0xFF
        self.offboard = self.main_mode == PX4_MAIN_MODE_OFFBOARD
        self.last_heartbeat = time.monotonic()

    def _rx(self):
        while not self._stop.is_set():
            msg = self.master.recv_match(type=["HEARTBEAT", "ATTITUDE", "HIGHRES_IMU", "LOCAL_POSITION_NED",
                                               "ATTITUDE_TARGET", "RC_CHANNELS"],
                                         blocking=True, timeout=0.2)
            if msg is None:
                continue
            t_rx = time.monotonic()
            if msg.get_type() == "HEARTBEAT":
                self._on_heartbeat(msg)
                continue
            if (msg.get_srcSystem(), msg.get_srcComponent()) != (self.target_system, self.target_component):
                continue
            if msg.get_type() == "HIGHRES_IMU":         # time_usec is also time since boot
                t = self.clock.sample_time(1e-3 * msg.time_usec, t_rx)
                with self._lock:
                    self.imu = {"t": t, "acc_frd": np.array([msg.xacc, msg.yacc, msg.zacc])}
                continue
            t = self.clock.sample_time(msg.time_boot_ms, t_rx)
            if msg.get_type() == "LOCAL_POSITION_NED":
                with self._lock:
                    self.local_position = {"t": t,
                                           "pos_ned": np.array([msg.x, msg.y, msg.z]),
                                           "vel_ned": np.array([msg.vx, msg.vy, msg.vz])}
            elif msg.get_type() == "ATTITUDE_TARGET":
                with self._lock:
                    self.attitude_target = {"t": t, "thrust": float(msg.thrust),
                                            "rates_frd": np.array([msg.body_roll_rate,
                                                                   msg.body_pitch_rate,
                                                                   msg.body_yaw_rate])}
            elif msg.get_type() == "RC_CHANNELS":
                chans = [getattr(msg, "chan%d_raw" % i) for i in range(1, 19)]
                with self._lock:
                    self.rc = {"t": t, "chancount": int(msg.chancount),
                               "rssi": int(msg.rssi), "chan": chans}
            else:
                with self._lock:
                    self.max_attitude_delay = max(self.max_attitude_delay, t_rx - t)
                    self.attitude = {"t": t,
                                     "rpy_frd": np.array([msg.roll, msg.pitch, msg.yaw]),
                                     "rates_frd": np.array([msg.rollspeed, msg.pitchspeed, msg.yawspeed])}
