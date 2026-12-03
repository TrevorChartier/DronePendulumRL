"""Tests for the hardware deployment package (deploy/), run on a dev machine.

They check the Python 3.6 port against the original controller, the NatNet parser on
synthetic packets, frames, state estimation, safety, and a software-in-the-loop flight:
the real DeployCore flying the MuJoCo drone with simulated mocap and a PX4 stand-in.
"""

import struct
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import drone_pendulum  # noqa: F401,E402  (registers envs)
from deploy import config as C  # noqa: E402
from deploy import natnet, safety as S, trajectories as T1  # noqa: E402
from deploy.core import DeployCore  # noqa: E402
from deploy.geometric import GeometricController  # noqa: E402
from deploy.px4_link import flu_to_frd, frd_to_flu  # noqa: E402
from deploy.state import StateEstimator, body_rates_from_quats  # noqa: E402
from drone_pendulum.controllers import trajectories as T0  # noqa: E402
from drone_pendulum.controllers.tracking_3d import (  # noqa: E402
    TrackingController3D, effective_rotational_inertia)
from drone_pendulum.envs.registration import CAD_MODEL_PATH, ENV_ID  # noqa: E402


# ------------------------------------------------------------- the port matches
@pytest.mark.parametrize("comp", [True, False])
def test_geometric_port_matches_tracking_controller(comp):
    env = gym.make(ENV_ID, episode_limit=10)
    u, sim = env.unwrapped, env.unwrapped.simulator
    traj0 = T0.make_trajectory("figure8", planar=False)
    a = TrackingController3D(env, traj0, compensate_rate_loop=comp, ki=(1, 1, 3))
    b = GeometricController(sim.drone_model.total_mass, sim.actuation.max_thrust,
                            sim.actuation.max_body_rate, u.control_dt, compensate_rate_loop=comp,
                            inertia=effective_rotational_inertia(sim.model),
                            rate_loop_gain=sim.actuation.rate_gain, ki=(1, 1, 3))
    env.close()
    a.reset()
    traj1 = T1.Figure8()
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4); q[0] += 4; q /= np.linalg.norm(q)
        obs = {"drone_position_delta": rng.normal(0, 0.3, 3), "drone_linear_velocity": rng.normal(0, 0.5, 3),
               "drone_angular_velocity": rng.normal(0, 1, 3), "drone_orientation": q}
        ref = traj1(a.t)
        act_a = a.act(obs)
        th, w = b.compute(obs["drone_position_delta"], obs["drone_linear_velocity"], q,
                          obs["drone_angular_velocity"], ref)
        np.testing.assert_allclose(b.action(th, w), act_a, atol=1e-6)


@pytest.mark.parametrize("name", ["circle", "figure8", "waypoints"])
def test_trajectories_match_originals(name):
    t0 = T0.make_trajectory(name, planar=False)
    t1 = {"circle": T1.Circle(), "figure8": T1.Figure8(),
          "waypoints": T1.MinJerkWaypoints([(0.5, 0, 0), (0.5, 0.5, 0.3), (0, 0, 0)])}[name]
    for t in np.linspace(0, 12, 97):
        r0, r1 = t0(t), t1(t)
        for k in ("pos", "vel", "acc", "jerk"):
            np.testing.assert_allclose(getattr(r1, k), getattr(r0, k), atol=1e-12)


# ----------------------------------------------------------------- NatNet parse
def _frame_packet(version, bodies, frame=42):
    sized = tuple(version) >= (4, 1)
    body = struct.pack("<i", frame)
    ms = struct.pack("<i", 1) + (struct.pack("<i", 0) if sized else b"")
    ms += b"drone\0" + struct.pack("<i", 2) + struct.pack("<6f", *range(6))
    body += ms
    body += struct.pack("<i", 1) + (struct.pack("<i", 0) if sized else b"") + struct.pack("<3f", 9, 9, 9)
    body += struct.pack("<i", len(bodies)) + (struct.pack("<i", 0) if sized else b"")
    for rb_id, pos, q_xyzw, valid in bodies:
        body += struct.pack("<i7f", rb_id, *pos, *q_xyzw) + struct.pack("<f", 0.001)
        body += struct.pack("<h", 1 if valid else 0)
    body += b"\x00" * 32  # skeletons etc. (ignored)
    return struct.pack("<HH", natnet.NAT_FRAMEOFDATA, len(body)) + body


@pytest.mark.parametrize("version", [(3, 0), (4, 0), (4, 1)])
def test_natnet_frame_parse(version):
    pkt = _frame_packet(version, [(7, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0), True),
                                  (9, (-1.0, 0.5, 0.2), (0.1, 0.2, 0.3, 0.927), False)])
    frame, bodies = natnet.parse_frame(pkt, version)
    assert frame == 42 and [b[0] for b in bodies] == [7, 9]
    np.testing.assert_allclose(bodies[0][1], [1, 2, 3])
    np.testing.assert_allclose(bodies[0][2], [1, 0, 0, 0])          # (w, x, y, z)
    np.testing.assert_allclose(bodies[1][2], [0.927, 0.1, 0.2, 0.3], rtol=1e-6)
    assert bodies[0][4] and not bodies[1][4]


@pytest.mark.parametrize("bad", [-1, 10**6])
def test_natnet_rejects_implausible_counts(bad):
    body = struct.pack("<i", 1) + struct.pack("<i", bad) + b"\0" * 64
    pkt = struct.pack("<HH", natnet.NAT_FRAMEOFDATA, len(body)) + body
    with pytest.raises(ValueError):
        natnet.parse_frame(pkt, (4, 0))


def test_natnet_client_ignores_other_senders():
    """Frames from an address other than server_ip are dropped."""
    import socket
    import time
    cli = natnet.NatNetClient("127.0.0.2", "127.0.0.1", multicast=False, command_port=9).start()
    port = cli.cmd.getsockname()[1]
    rogue = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rogue.bind(("127.0.0.1", 0))           # 127.0.0.1 != configured 127.0.0.2
    for k in range(5):
        rogue.sendto(_frame_packet((4, 0), [(3, (9.0, 9.0, 9.0), (0, 0, 0, 1), True)], frame=k),
                     ("127.0.0.1", port))
    time.sleep(0.3)
    got, rejected = cli.get(3), cli.rejected
    cli.stop(); rogue.close()
    assert got is None and rejected >= 5


def test_natnet_server_info():
    payload = b"Motive".ljust(256, b"\0") + bytes([3, 0, 1, 0]) + bytes([4, 0, 0, 0])
    pkt = struct.pack("<HH", natnet.NAT_SERVERINFO, len(payload)) + payload
    name, app, nn = natnet.parse_server_info(pkt)
    assert name == "Motive" and app[:2] == (3, 0) and nn[:2] == (4, 0)


def test_y_up_conversion():
    # Y-up: drone 1 m up, pitched nose-up 10 deg about Motive's z (horizontal, sideways)
    a = np.deg2rad(10)
    q_yup = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
    p, q = natnet.to_z_up([0.2, 1.0, 0.3], q_yup, up_axis="y")
    np.testing.assert_allclose(p, [0.2, -0.3, 1.0])
    R = natnet._quat_to_mat(q)
    # Motive z (out of screen) maps to world -y, so the rotation is about -y in z-up.
    np.testing.assert_allclose(R @ [1, 0, 0], [np.cos(a), 0, np.sin(a)], atol=1e-9)
    p2, q2 = natnet.to_z_up([1, 2, 3], [1, 0, 0, 0], up_axis="z")
    np.testing.assert_allclose(p2, [1, 2, 3]); np.testing.assert_allclose(q2, [1, 0, 0, 0])


def test_flu_frd_rates():
    np.testing.assert_allclose(flu_to_frd([0.1, 0.2, 0.3]), [0.1, -0.2, -0.3])
    np.testing.assert_allclose(frd_to_flu(flu_to_frd([0.4, -0.5, 0.6])), [0.4, -0.5, 0.6])


def test_natnet_client_over_real_sockets():
    """Fake Motive on localhost: answers NAT_CONNECT with server info, then streams
    frames to the client's command socket (how unicast delivery arrives)."""
    import socket
    import threading
    import time
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    stop = threading.Event()

    def motive():
        srv.settimeout(2.0)
        data, addr = srv.recvfrom(4096)
        assert struct.unpack_from("<H", data)[0] == natnet.NAT_CONNECT
        info = b"Motive".ljust(256, b"\0") + bytes([3, 0, 1, 0]) + bytes([4, 0, 0, 0])
        srv.sendto(struct.pack("<HH", natnet.NAT_SERVERINFO, len(info)) + info, addr)
        k = 0
        while not stop.is_set():
            srv.sendto(_frame_packet((4, 0), [(3, (0.1 * k, 0.0, 1.0), (0, 0, 0, 1), True)], frame=k), addr)
            k += 1
            time.sleep(0.01)

    th = threading.Thread(target=motive, daemon=True)
    th.start()
    cli = natnet.NatNetClient("127.0.0.1", "127.0.0.1", multicast=False, command_port=port).start()
    time.sleep(0.4)
    s = cli.get(3)
    stop.set(); cli.stop(); th.join(1.0); srv.close()
    assert cli.version == (4, 0) and cli.server_name == "Motive"
    assert cli.frames > 10 and cli.errors == 0
    assert s is not None and s["valid"] and abs(s["pos"][2] - 1.0) < 1e-6


def test_px4_link_over_real_mavlink():
    """Fake PX4 on localhost (pymavlink): heartbeats in OFFBOARD + ATTITUDE out, and
    the link's SET_ATTITUDE_TARGET must arrive with type_mask 128 and our values."""
    import threading
    import time
    pytest.importorskip("pymavlink")
    from pymavlink import mavutil
    from deploy.px4_link import PX4Link
    port = 14600 + np.random.default_rng().integers(0, 300)
    got, stop = [], threading.Event()

    def px4():
        fc = mavutil.mavlink_connection("udpout:127.0.0.1:%d" % port, source_system=1, source_component=1)
        mode = (6 << 16)   # PX4 main mode OFFBOARD
        while not stop.is_set():
            fc.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_PX4,
                                  128 | 1, mode, 4)
            fc.mav.attitude_send(0, 0.1, -0.2, 0.3, 0.01, 0.02, 0.03)
            msg = fc.recv_match(type="SET_ATTITUDE_TARGET", blocking=True, timeout=0.05)
            if msg is not None:
                got.append(msg)
        fc.close()

    th = threading.Thread(target=px4, daemon=True)
    th.start()
    link = PX4Link("udpin:127.0.0.1:%d" % port).connect(timeout=5)
    for _ in range(20):
        link.send_rates_thrust(0.42, [0.5, -0.25, 0.1])
        time.sleep(0.02)
    att = link.get_attitude()
    armed, offboard = link.armed, link.offboard
    stop.set(); th.join(2.0); link.close()
    assert armed and offboard
    assert att is not None and np.allclose(att["rates_frd"], [0.01, 0.02, 0.03], atol=1e-6)
    assert got, "no SET_ATTITUDE_TARGET received"
    m = got[-1]
    assert m.type_mask == 128 and abs(m.thrust - 0.42) < 1e-6
    assert np.allclose([m.body_roll_rate, m.body_pitch_rate, m.body_yaw_rate], [0.5, -0.25, 0.1], atol=1e-6)


def test_world_to_ned_pose():
    from deploy.px4_link import world_to_ned_pose
    # 1 m forward (+x), 0.5 m left (+y), 2 m up; yawed 30 deg to the left (CCW from above)
    a = np.deg2rad(30)
    p, rpy = world_to_ned_pose([1.0, 0.5, 2.0], [np.cos(a / 2), 0, 0, np.sin(a / 2)])
    np.testing.assert_allclose(p, [1.0, -0.5, -2.0])           # N, E, D
    np.testing.assert_allclose(rpy, [0, 0, -a], atol=1e-12)     # NED yaw is clockwise
    # right side down (roll right) by 10 deg: +10 deg about +x in FLU, positive NED roll
    b = np.deg2rad(10)
    _, rpy = world_to_ned_pose([0, 0, 0], [np.cos(b / 2), np.sin(b / 2), 0, 0])
    np.testing.assert_allclose(rpy, [b, 0, 0], atol=1e-12)
    # nose up by 10 deg: positive pitch in NED/FRD
    _, rpy = world_to_ned_pose([0, 0, 0], [np.cos(-b / 2), 0, np.sin(-b / 2), 0])
    np.testing.assert_allclose(rpy, [0, b, 0], atol=1e-12)


def test_mocap_forwarding_is_on_by_default():
    import argparse
    from deploy.run import _forwarding
    cfg = C.load()
    assert _forwarding(cfg, argparse.Namespace(no_forward_mocap=False, forward_mocap=False))
    assert not _forwarding(cfg, argparse.Namespace(no_forward_mocap=True, forward_mocap=False))
    off = C.load(overrides={"px4": {"forward_mocap": False}})
    assert not _forwarding(off, argparse.Namespace(no_forward_mocap=False, forward_mocap=False))


def test_mocap_forwarder_rate_limit_and_staleness():
    from deploy.run import MocapForwarder

    class Link(object):
        def __init__(self):
            self.sent = []

        def send_vision(self, pos, quat, t):
            self.sent.append(t)

    link = Link()
    fwd = MocapForwarder(link, hz=50.0, timeout_s=0.3)
    for k in range(240):                       # 240 Hz mocap for 1 s
        t = k / 240.0
        fwd.step(t, {"t": t, "frame": k, "pos": np.zeros(3), "quat": np.array([1.0, 0, 0, 0]), "valid": True})
    assert 45 <= len(link.sent) <= 51          # ~50 Hz
    n = len(link.sent)
    stale = {"t": 0.0, "frame": 999, "pos": np.zeros(3), "quat": np.array([1.0, 0, 0, 0]), "valid": True}
    assert not fwd.step(2.0, stale)            # 2 s old: never forwarded
    assert not fwd.step(2.0, dict(stale, t=2.0, valid=False))   # untracked: never forwarded
    assert len(link.sent) == n


def test_vision_and_telemetry_over_real_mavlink():
    """VISION_POSITION_ESTIMATE reaches a fake PX4 in NED; ATTITUDE_TARGET and
    RC_CHANNELS from it are parsed."""
    import threading
    import time
    pytest.importorskip("pymavlink")
    from pymavlink import mavutil
    from deploy.px4_link import PX4Link
    port = 14900 + np.random.default_rng().integers(0, 300)
    got, stop = [], threading.Event()

    def px4():
        fc = mavutil.mavlink_connection("udpout:127.0.0.1:%d" % port, source_system=1, source_component=1)
        while not stop.is_set():
            fc.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_PX4,
                                  128 | 1, (1 << 16), 4)   # main mode 1 = MANUAL
            fc.mav.attitude_target_send(0, 128, [1, 0, 0, 0], 0.1, 0.2, 0.3, 0.55)
            fc.mav.rc_channels_send(0, 8, *([1500] * 4 + [1900, 1100] + [1500] * 12), 200)
            msg = fc.recv_match(type="VISION_POSITION_ESTIMATE", blocking=True, timeout=0.05)
            if msg is not None:
                got.append(msg)
        fc.close()

    th = threading.Thread(target=px4, daemon=True)
    th.start()
    link = PX4Link("udpin:127.0.0.1:%d" % port).connect(timeout=5)
    for k in range(20):
        link.send_vision([1.0, 0.5, 2.0], [1.0, 0, 0, 0], 100.0 + k * 0.02)
        time.sleep(0.02)
    sp, rc, mode = link.get_attitude_target(), link.get_rc(), link.main_mode
    stop.set(); th.join(2.0); link.close()
    assert got, "no VISION_POSITION_ESTIMATE received"
    m = got[-1]
    np.testing.assert_allclose([m.x, m.y, m.z], [1.0, -0.5, -2.0], atol=1e-6)
    assert np.isnan(m.covariance[0])
    assert sp is not None and abs(sp["thrust"] - 0.55) < 1e-6
    assert rc is not None and rc["chancount"] == 8 and rc["chan"][4] == 1900 and rc["chan"][5] == 1100
    assert mode == 1


# ------------------------------------------------------------- state and safety
def test_state_velocity_and_mocap_rates():
    est = StateEstimator(velocity_window=6)
    v_true, w_true = np.array([0.3, -0.2, 0.1]), 0.5   # yaw rate rad/s
    out = None
    for k in range(20):
        t = k / 120.0
        q = np.array([np.cos(w_true * t / 2), 0, 0, np.sin(w_true * t / 2)])
        out = est.update({"t": t, "frame": k, "pos": v_true * t, "quat": q}, now=t)
    np.testing.assert_allclose(out["vel"], v_true, atol=1e-9)
    np.testing.assert_allclose(out["omega"], [0, 0, w_true], atol=1e-6)
    assert est.rate_source == "mocap"
    np.testing.assert_allclose(body_rates_from_quats([1, 0, 0, 0], [1, 0, 0, 0], 0.01), 0)


def test_safety_states():
    sf = S.Safety(fence_min=[-1, -1, -0.3], fence_max=[1, 1, 0.8], abort_tilt_deg=30,
                  mocap_timeout_s=0.1, abort_grace_s=0.5)
    good = {"t": 10.0, "quat": np.array([1.0, 0, 0, 0]), "valid": True}
    assert sf.check(10.05, good, np.zeros(3)) == S.OK
    assert sf.check(10.05, good, np.array([1.5, 0, 0])) == S.HOLD
    np.testing.assert_allclose(sf.clamp_to_fence(np.array([1.5, 0, 0])), [1, 0, 0])
    assert sf.check(10.3, good, np.zeros(3)) == S.ABORT and sf.reason == "mocap stale"
    assert sf.check(10.31, good, np.zeros(3)) == S.ABORT          # latched
    assert sf.stream_allowed(10.6) and not sf.stream_allowed(10.9)
    sf.reset()
    tilted = dict(good, quat=np.array([np.cos(0.3), np.sin(0.3), 0, 0]))   # 34 deg
    assert sf.check(10.05, tilted, np.zeros(3)) == S.ABORT


def test_config_requires_vehicle_numbers():
    cfg = C.load()
    assert set(C.missing(cfg)) == {"mocap.rigid_body_id", "vehicle.mass_kg", "vehicle.hover_throttle"}
    cfg = C.load(overrides={"mocap": {"rigid_body_id": 1}, "vehicle": {"mass_kg": 0.8, "hover_throttle": 0.4}})
    assert C.missing(cfg) == []


# ---------------------------------------------------- software-in-the-loop flight
class FakePX4(object):
    """Stand-in for PX4 on the MuJoCo drone: turns (throttle, FRD rates) into the env's
    action through an ideal rate loop of bandwidth k (what a tuned PX4 rate PID does)."""

    def __init__(self, env, hover_throttle, k=20.0):
        u = env.unwrapped
        self.sim = u.simulator
        self.J = effective_rotational_inertia(self.sim.model)
        self.m = self.sim.drone_model.total_mass
        self.hover_throttle, self.k = hover_throttle, k

    def action(self, throttle, rates_frd, omega_flu):
        a = self.sim.actuation
        T = throttle / self.hover_throttle * self.m * 9.81
        w_cmd = frd_to_flu(rates_frd)
        tau = self.J @ (self.k * (w_cmd - omega_flu)) + np.cross(omega_flu, self.J @ omega_flu)
        a_w = (omega_flu + tau / a.rate_gain) / a.max_body_rate
        return np.clip(np.r_[2 * T / a.max_thrust - 1, a_w], -1, 1).astype(np.float32)


def _fly(traj, seconds=12.0, dropout_at=None, seed=0):
    env = gym.make(ENV_ID, episode_limit=int(seconds / 0.02), model_path=str(CAD_MODEL_PATH))
    m = env.unwrapped.simulator.drone_model.total_mass
    cfg = C.load(overrides={"mocap": {"rigid_body_id": 1},
                            "vehicle": {"mass_kg": m, "hover_throttle": 0.5},
                            "trajectory": dict(traj, hold_s=1.0)})
    core, px4 = DeployCore(cfg), FakePX4(env, 0.5)
    obs, _ = env.reset(seed=seed)
    errs, statuses, sent = [], [], []
    for k in range(int(seconds / 0.02)):
        now = k * 0.02
        if dropout_at is None or now < dropout_at:
            sample = {"t": now, "frame": k, "pos": np.asarray(obs["drone_position_delta"], float),
                      "quat": np.asarray(obs["drone_orientation"], float), "valid": True}
        att = {"t": now, "rates_frd": flu_to_frd(obs["drone_angular_velocity"]),
               "rpy_frd": np.zeros(3)}
        out = core.step(now, sample, att, engage=now >= 0.5)
        statuses.append(out["status"]); sent.append(out["send"])
        if not out["send"]:
            break
        obs, _, term, trunc, _ = env.step(px4.action(out["throttle"], out["rates_frd"],
                                                     np.asarray(obs["drone_angular_velocity"], float)))
        if out["engaged"] and out["ref_pos"] is not None:
            errs.append(np.linalg.norm(out["rel_pos"] - out["ref_pos"]))
        if term or trunc:
            break
    env.close()
    return np.array(errs), statuses, sent, term


def test_sil_hover():
    errs, statuses, _, term = _fly({"name": "hover"}, seconds=8.0)
    assert not term
    assert np.sqrt(np.mean(errs[len(errs) // 2:] ** 2)) < 0.02


def test_sil_circle():
    errs, _, _, term = _fly({"name": "circle", "radius": 0.3, "period": 8.0, "ramp_time": 3.0}, seconds=14.0)
    assert not term
    assert np.sqrt(np.mean(errs[len(errs) // 2:] ** 2)) < 0.05


def test_sil_mocap_dropout_aborts_then_stops_streaming():
    _, statuses, sent, _ = _fly({"name": "hover"}, seconds=6.0, dropout_at=3.0)
    assert S.ABORT in statuses
    assert sent[-1] is False           # streaming stopped after the grace period
    first_abort = statuses.index(S.ABORT)
    last_sample_t = 2.98                         # last pose before the dropout at 3.0 s
    assert 0.30 <= first_abort * 0.02 - last_sample_t <= 0.32   # default timeout: 300 ms


def test_safety_details_name_the_cause_and_numbers():
    sf = S.Safety(fence_min=[-1, -1, -0.3], fence_max=[1, 1, 0.8], abort_tilt_deg=30)
    assert sf.mocap_timeout_s == 0.3
    good = {"t": 10.0, "quat": np.array([1.0, 0, 0, 0]), "valid": True}
    assert sf.check(10.2, good, np.zeros(3)) == S.OK                 # 200 ms is fine now
    sf.check(10.0, good, np.array([0.0, 1.4, 0.0]))
    assert sf.status == S.HOLD and "y = +1.40 m, beyond +1.00 m" in sf.detail
    sf.check(10.45, good, np.zeros(3))
    assert sf.status == S.ABORT and sf.reason == "mocap stale"
    assert "450 ms old (limit 300 ms)" in sf.detail
    sf.reset()
    sf.check(10.0, dict(good, valid=False), np.zeros(3))
    assert sf.reason == "rigid body lost" and "not tracked" in sf.detail
    sf.reset()
    sf.check(10.0, dict(good, quat=np.array([np.cos(0.3), np.sin(0.3), 0, 0])), np.zeros(3))
    assert sf.reason == "tilt limit" and "tilt is 34.4 deg (limit 30.0 deg)" in sf.detail


def test_event_reporter_announces_each_change_once():
    import io
    from deploy.run import EventReporter
    buf = io.StringIO()
    rep = EventReporter(stream=buf, color=False, sending=True)
    base = {"engaged": False, "status": S.OK, "reason": "", "detail": "", "levelling": False}
    seq = [base,
           dict(base, engaged=True),
           dict(base, engaged=True),                                   # no change: silent
           dict(base, engaged=True, status=S.HOLD, reason="outside fence", detail="x = +1.20 m"),
           dict(base, engaged=True),
           dict(base, engaged=True, status=S.ABORT, reason="mocap stale",
                detail="newest mocap pose is 450 ms old (limit 300 ms)", levelling=True),
           dict(base, engaged=True, status=S.ABORT, reason="mocap stale",
                detail="newest mocap pose is 450 ms old (limit 300 ms)", levelling=False),
           base]
    titles = []
    for i, out in enumerate(seq):
        ev = rep.update(i * 0.02, out)
        if ev:
            titles.append(ev[1])
    assert titles == ["READY", "ENGAGED: controller in control", "SAFETY HOLD: outside fence",
                      "BACK INSIDE THE FENCE", "SAFETY ABORT: MOCAP STALE", "SETPOINTS STOPPED",
                      "DISENGAGED"]
    text = buf.getvalue()
    assert "450 ms old (limit 300 ms)" in text and "TAKE OVER NOW" in text and "\a" in text
    assert rep.counts == {"ABORT": 1, "HOLD": 1}
