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


def _rot_quat(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * a]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_link_angles_from_rigid_bodies(seed):
    """Drone in a random attitude, links with arbitrary rigid-body frames (calibrated),
    swinging about body y: the angles come back exactly, with no wobble."""
    from deploy import links as L
    rng = np.random.default_rng(seed)
    qd = L.quat_normalize(rng.normal(size=4))
    off1 = L.quat_normalize(rng.normal(size=4))      # LINK1 frame vs drone at q1 = 0
    off2 = _rot_quat([0, 0, 1], np.deg2rad(100))     # LINK2 turned about its long axis
    def poses(qdrone, q1, q2):
        l1 = L.quat_mul(L.quat_mul(qdrone, _rot_quat([0, 1, 0], q1)), off1)
        l1_hinge = L.quat_mul(qdrone, _rot_quat([0, 1, 0], q1))
        l2 = L.quat_mul(L.quat_mul(l1, L.quat_conj(off1)), L.quat_mul(_rot_quat([0, 1, 0], q2), off2))
        return l1, l2
    # zero pose -> calibration
    z1, z2 = L.calibrate(*zip(*[(qd,) + poses(qd, 0.0, 0.0) for _ in range(3)]))
    la = L.LinkAngles([0, 1, 0], z1, z2)
    for q1, q2 in [(0.3, -0.5), (-0.8, 1.2), (0.0, 0.0)]:
        l1, l2 = poses(qd, q1, q2)
        a1, a2, w1, w2 = la.angles(qd, l1, l2)
        assert abs(a1 - q1) < 1e-9 and abs(a2 - q2) < 1e-9
        assert w1 < 1e-6 and w2 < 1e-6
    # an off-axis tilt of link 1 shows up as wobble, not as angle
    l1, l2 = poses(qd, 0.2, 0.0)
    l1 = L.quat_mul(L.quat_mul(qd, L.quat_mul(_rot_quat([1, 0, 0], np.deg2rad(5)), _rot_quat([0, 1, 0], 0.2))), off1)
    _, _, w1, _ = la.angles(qd, l1, l2)
    assert abs(np.degrees(w1) - 5.0) < 0.5


def test_link_rates():
    from deploy import links as L
    la = L.LinkAngles([0, 1, 0])
    qd = np.array([1.0, 0, 0, 0])
    out = None
    for k in range(10):
        t = k / 100.0
        q1, q2 = 0.5 * t, -1.0 * t
        l1 = _rot_quat([0, 1, 0], q1)
        out = la.update(t, qd, l1, L.quat_mul(l1, _rot_quat([0, 1, 0], q2)))
    np.testing.assert_allclose(out["q_dot"], [0.5, -1.0], atol=1e-9)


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
    """ODOMETRY reaches a fake PX4 in FRD with a nonzero quality; ATTITUDE_TARGET and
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
            msg = fc.recv_match(type="ODOMETRY", blocking=True, timeout=0.05)
            if msg is not None:
                got.append(msg)
        fc.close()

    th = threading.Thread(target=px4, daemon=True)
    th.start()
    link = PX4Link("udpin:127.0.0.1:%d" % port).connect(timeout=5)
    for k in range(20):
        link.send_vision([1.0, 0.5, 2.0], [0.5, 0.1, 0.7, 0.5], 100.0 + k * 0.02)
        time.sleep(0.02)
    sp, rc, mode = link.get_attitude_target(), link.get_rc(), link.main_mode
    stop.set(); th.join(2.0); link.close()
    assert got, "no ODOMETRY received"
    m = got[-1]
    np.testing.assert_allclose([m.x, m.y, m.z], [1.0, -0.5, -2.0], atol=1e-6)
    np.testing.assert_allclose(m.q, [0.5, 0.1, -0.7, -0.5], atol=1e-6)
    assert (m.frame_id, m.child_frame_id, m.estimator_type) == (20, 12, 2)
    assert m.quality == 100                    # 0 is dropped by EKF2 (EKF2_EV_QMIN = 1)
    assert np.isnan(m.pose_covariance[0]) and np.isnan(m.vx)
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
    # boundary on the axis that is outside, the reference (not the drone's position) elsewhere
    np.testing.assert_allclose(sf.hold_point(np.array([1.5, 0.4, 0]), np.array([0.1, 0.2, 0])), [1, 0.2, 0])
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


@pytest.mark.parametrize("yaw_deg", [0.0, 90.0, -169.0, 180.0])
@pytest.mark.parametrize("engage", [False, True])
def test_levels_at_any_heading_and_keeps_it(yaw_deg, engage):
    """Tilted 6 deg at any heading: full levelling rate, no yaw rate."""
    cfg = C.load(overrides={"mocap": {"rigid_body_id": 1}, "vehicle": {"mass_kg": 0.9, "hover_throttle": 0.3}})
    core, a, b = DeployCore(cfg), np.deg2rad(yaw_deg), np.deg2rad(6.0)
    qz, qx = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]), np.array([np.cos(b / 2), np.sin(b / 2), 0, 0])
    quat = np.array([qz[0] * qx[0], qz[0] * qx[1], qz[3] * qx[1], qz[3] * qx[0]])      # yaw, then roll
    out = core.step(0.0, {"t": 0.0, "frame": 1, "pos": np.zeros(3), "quat": quat, "valid": True}, None, engage)
    k = cfg["controller"]["k_att"][0]
    np.testing.assert_allclose(out["rates_frd"], [-k * np.sin(b), 0, 0], atol=1e-6)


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
    assert rep.counts == {"ABORT": 1, "HOLD": 1, "MPC": 0}


def _rpy_flu_mat(rpy_frd):
    """World (z up) <- body (FLU) attitude for a PX4 FRD roll/pitch/yaw."""
    from deploy.attitude_check import _rpy_ned_to_mat
    F = np.diag([1.0, -1.0, -1.0])
    return F @ _rpy_ned_to_mat(*rpy_frd) @ F


@pytest.mark.parametrize("seed", range(4))
def test_calibrate_body_recovers_a_tilted_rigid_body(seed, tmp_path, monkeypatch):
    """A rigid body created tilted and misheaded is corrected from PX4's attitude alone,
    although PX4's heading has no common reference with mocap."""
    import json
    import types
    from deploy import run as R
    rng = np.random.default_rng(seed)
    raw = natnet._quat_to_mat(_rot_quat(rng.normal(size=3), rng.uniform(0.1, 2.5)))   # true -> Motive body
    px4_yaw0 = rng.uniform(-3, 3)
    clock = {"t": 0.0}
    monkeypatch.setattr(R, "time", types.SimpleNamespace(
        monotonic=lambda: clock["t"], sleep=lambda s: clock.__setitem__("t", clock["t"] + s)))

    def rpy():
        t = clock["t"]
        return np.array([0.45 * np.sin(0.5 * t), 0.4 * np.sin(0.33 * t + 1.0), 0.2 * np.sin(0.1 * t)])

    class Mocap(object):
        def get(self, _):
            q = natnet._mat_to_quat(_rpy_flu_mat(rpy()) @ raw)
            return {"t": clock["t"], "valid": True, "quat": q, "pos": np.zeros(3)}

        def stop(self):
            pass

    class Link(object):
        def get_attitude(self):
            noisy = rpy() + [0, 0, px4_yaw0] + rng.normal(scale=0.003, size=3)
            return {"t": clock["t"], "rpy_frd": noisy, "rates_frd": np.zeros(3), "rates_flu": np.zeros(3)}

        def close(self):
            pass

    monkeypatch.setattr(R, "_make_mocap", lambda cfg: Mocap())
    monkeypatch.setattr(R, "_make_link", lambda cfg: Link())
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"mocap": {"rigid_body_id": 3, "link1_zero": [1, 0, 0, 0]}}))
    assert R.main(["calibrate-body", "--config", str(path), "--write"]) == 0
    saved = json.loads(path.read_text())["mocap"]
    assert "link1_zero" not in saved
    err = raw @ natnet._quat_to_mat(np.array(saved["drone_offset"]))       # identity if exact
    assert np.degrees(np.arccos(np.clip((np.trace(err) - 1) / 2, -1, 1))) < 0.5


def test_body_offset_fit_needs_different_tilts():
    from deploy.attitude_check import fit_body_offset
    rpys = np.zeros((50, 3))
    quats = [natnet._mat_to_quat(_rpy_flu_mat(r)) for r in rpys]
    assert fit_body_offset(quats, rpys)[2] < 1e-6


def test_drone_offset_applies_only_to_the_drone():
    import socket
    import time
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(2.0)
    off = _rot_quat([0.0, 0.0, 1.0], 0.5)
    cli = natnet.NatNetClient("127.0.0.1", "127.0.0.1", multicast=False, natnet_version=(4, 0),
                              command_port=srv.getsockname()[1], body_offsets={3: off}).start()
    try:
        _, addr = srv.recvfrom(1024)
        q = (0.0, 0.0, 0.0, 1.0)         # identity, as (x, y, z, w) on the wire
        srv.sendto(_frame_packet((4, 0), [(3, (0, 0, 1), q, True), (2, (0, 0, 1), q, True)]), addr)
        t0 = time.monotonic()
        while cli.get(2) is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        np.testing.assert_allclose(cli.get(3)["quat"], off, atol=1e-6)
        np.testing.assert_allclose(cli.get(2)["quat"], [1, 0, 0, 0], atol=1e-6)
    finally:
        cli.stop()
        srv.close()


# ------------------------------------------------------------------ late PX4 data
def test_boot_clock_shows_the_real_age_of_held_up_messages():
    from deploy.px4_link import BootClock
    clk, drift = BootClock(), 5e-5
    rng = np.random.default_rng(0)
    for k in range(1, 6001):                                  # 60 s at 100 Hz
        true = 1000.0 + k * 0.01
        boot_ms = int((50.0 + (true - 1000.0) * (1 - drift)) * 1000)
        late = 2.0 * (true - 1030.0) / 5 if 1030 < true < 1035 else 0.0   # builds up to 2 s
        rx = true + late + rng.uniform(0.002, 0.02)
        age = rx - clk.sample_time(boot_ms, rx)
        assert -1e-9 <= age and abs(age - late) < 0.03
    assert abs(5000.0 - clk.sample_time(1000, 5000.0)) < 1e-9       # PX4 rebooted
    assert clk.sample_time(0, 5001.0) == 5001.0                     # no timestamp


def _core_at_hover():
    cfg = C.load(overrides={"mocap": {"rigid_body_id": 1},
                            "vehicle": {"mass_kg": 0.8, "hover_throttle": 0.5}})
    core = DeployCore(cfg)
    core.px4_required = True
    q = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])            # rolled 0.1 rad right
    mocap = lambda t: {"t": t, "frame": int(round(t * 50)), "pos": np.zeros(3), "quat": q, "valid": True}
    att = lambda t, roll=0.1: {"t": t, "rpy_frd": np.array([roll, 0.0, 0.0]), "rates_frd": np.zeros(3)}
    return core, mocap, att


def test_late_px4_data_aborts_and_levels_with_mocap():
    core, mocap, att = _core_at_hover()
    for k in range(10):
        assert core.step(k * 0.02, mocap(k * 0.02), att(k * 0.02), engage=True)["status"] == S.OK
    out = core.step(0.4, mocap(0.4), att(0.18, roll=-0.5), engage=True)     # 220 ms: rates from mocap
    assert out["status"] == S.OK and core.est.rate_source == "mocap"
    out = core.step(0.6, mocap(0.6), att(0.18, roll=-0.5), engage=True)
    assert out["status"] == S.ABORT and out["reason"] == "PX4 data late"
    assert "420 ms old (limit 300 ms)" in out["detail"]
    assert out["levelling"] and np.isclose(out["rates_frd"][0], -core.level_gain * 0.1)   # not the old roll
    out = core.step(1.0, mocap(0.6), att(0.18, roll=-0.5), engage=True)     # mocap gone as well
    assert out["levelling"] and np.allclose(out["rates_frd"], 0.0)
    assert not core.step(1.2, mocap(1.2), att(1.2), engage=True)["send"]    # latched, grace over


def test_no_offboard_stream_while_px4_data_is_late_or_missing():
    core, mocap, att = _core_at_hover()
    assert core.step(0.0, mocap(0.0), None)["reason"] == "no PX4 attitude"
    out = core.step(1.0, mocap(1.0), att(0.5))
    assert not out["send"] and out["reason"] == "PX4 data late"
    assert core.step(1.02, mocap(1.02), att(1.02))["send"]


def test_px4_link_reports_held_up_attitude_over_real_mavlink():
    """The fake PX4 sends ATTITUDE promptly, then 1 s late: the link must show the age."""
    import threading
    import time
    pytest.importorskip("pymavlink")
    from pymavlink import mavutil
    from deploy.px4_link import PX4Link
    port = 15300 + np.random.default_rng().integers(0, 300)
    stop, late = threading.Event(), threading.Event()

    def px4():
        fc = mavutil.mavlink_connection("udpout:127.0.0.1:%d" % port, source_system=1, source_component=1)
        t0 = time.monotonic() - 20.0
        while not stop.is_set():
            fc.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_PX4,
                                  0, (1 << 16), 4)
            t = time.monotonic() - t0 - (1.0 if late.is_set() else 0.0)
            fc.mav.attitude_send(int(t * 1000), 0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
            time.sleep(0.01)
        fc.close()

    th = threading.Thread(target=px4, daemon=True)
    th.start()
    link = PX4Link("udpin:127.0.0.1:%d" % port).connect(timeout=5)
    try:
        time.sleep(0.5)
        fresh = time.monotonic() - link.get_attitude()["t"]
        late.set()
        time.sleep(0.3)
        held = time.monotonic() - link.get_attitude()["t"]
    finally:
        stop.set(); th.join(2.0); link.close()
    assert fresh < 0.15 and 0.9 < held < 1.2


@pytest.mark.parametrize("freqs,expected", [([1800, 1800, 2400, 2800], [2, 3]), ([2400, 2400], None)])
def test_use_fast_cores_picks_only_the_faster_ones(tmp_path, monkeypatch, freqs, expected):
    from deploy import run as R
    for i, hz in enumerate(freqs):
        d = tmp_path / ("cpu%d" % i) / "cpufreq"
        d.mkdir(parents=True)
        (d / "cpuinfo_max_freq").write_text(str(hz))
    chosen = []
    monkeypatch.setattr(R.os, "sched_getaffinity", lambda pid: set(range(len(freqs))), raising=False)
    monkeypatch.setattr(R.os, "sched_setaffinity", lambda pid, c: chosen.append(list(c)), raising=False)
    assert R.use_fast_cores(str(tmp_path)) == expected
    assert chosen == ([expected] if expected else [])
    assert R.use_fast_cores(str(tmp_path / "missing")) is None      # no cpufreq: leave it alone


def test_multicast_silence_rejoins_the_group():
    """No frames for a while after some arrived: leave and rejoin, in that order."""
    import socket
    cli = natnet.NatNetClient("127.0.0.1", "127.0.0.1")
    cli._server_addr, cli._mreq, calls = "127.0.0.1", b"mreq", []
    script = [socket.timeout, _frame_packet((4, 0), [(3, (0, 0, 1), (0, 0, 0, 1), True)]), socket.timeout]

    class Sock(object):
        def recvfrom(self, n):
            item = script.pop(0)
            if not script:
                cli._stop.set()
            if item is socket.timeout:
                raise socket.timeout()
            return item, ("127.0.0.1", 1511)

        def setsockopt(self, level, opt, value):
            calls.append(opt)

    cli.data = Sock()
    cli._rx(cli.data)
    assert calls == [socket.IP_DROP_MEMBERSHIP, socket.IP_ADD_MEMBERSHIP]     # not before the first frame
    assert cli.rejoins == 1 and cli.get(3) is not None


@pytest.mark.parametrize("args,ok", [(["--trajectory", "circle"], True), (["--trajectory", "figure8"], True),
                                     (["--trajectory", "figure8", "--period", "9"], True), ([], False)])
def test_trajectory_presets_and_fence_check(tmp_path, monkeypatch, capsys, args, ok):
    """Presets replace the config's path; a path too close to the fence never starts."""
    import json
    from deploy import run as R
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"mocap": {"rigid_body_id": 3}, "vehicle": {"mass_kg": 0.9, "hover_throttle": 0.3},
                                "trajectory": {"name": "circle", "radius": 0.45}}))    # reaches x = -0.9 m
    seen = []

    def stop(cfg):
        seen.append(cfg["trajectory"])
        raise RuntimeError("got past the check")

    monkeypatch.setattr(R, "_make_mocap", stop)
    monkeypatch.setattr(R, "use_fast_cores", lambda: None)
    argv = ["run", "--config", str(path), "--dry-run", "--no-px4"] + args
    if ok:
        with pytest.raises(RuntimeError):
            R.main(argv)
        assert seen[0]["name"] == args[1] and seen[0]["period"] == (9.0 if "--period" in args else {"circle": 8.0, "figure8": 12.0}[args[1]])
    else:
        assert R.main(argv) == 2 and not seen
        assert "make it smaller" in capsys.readouterr().out


# ---------------------------------------------------------------------- PPO policy
def _ppo_core(**traj):
    core = DeployCore(C.load(overrides={"mocap": {"rigid_body_id": 1}, "controller": {"type": "ppo"},
                                        "vehicle": {"mass_kg": 0.935, "hover_throttle": 0.285},
                                        "trajectory": dict({"name": "hover"}, **traj)}))
    core.px4_required = True
    mocap = lambda t: {"t": t, "frame": int(round(t * 50)), "pos": np.zeros(3), "quat": np.array([1.0, 0, 0, 0]), "valid": True}
    att = lambda t: {"t": t, "rpy_frd": np.zeros(3), "rates_frd": np.zeros(3)}
    imu = lambda t: {"t": t, "acc_frd": np.array([0.1, 0.2, -9.81])}
    return core, mocap, att, imu


def test_ppo_needs_the_accelerometer():
    core, mocap, att, imu = _ppo_core()
    out = core.step(0.0, mocap(0.0), att(0.0), False, None)
    assert not out["send"] and out["reason"] == "no accelerometer"
    for k in range(1, 20):
        t = k * 0.02
        out = core.step(t, mocap(t), att(t), k > 5, imu(t))
        assert out["send"] and out["status"] == S.OK and out["acc_src"] == "px4_imu"
        assert 0.2 < out["throttle"] < 0.4 and np.all(np.abs(out["rates_frd"]) < 1.0)
    np.testing.assert_allclose(core.ctrl._hist[-1][9:12], [0.1, -0.2, 9.81], atol=1e-5)     # FLU
    out = core.step(0.8, mocap(0.8), att(0.8), True, imu(0.4))
    assert out["status"] == S.ABORT and out["reason"] == "accelerometer late" and out["levelling"]


def test_ppo_sees_where_the_path_goes_next():
    core, mocap, att, imu = _ppo_core(name="figure8", hold_s=1.0, ramp_time=1.0)
    seen = {}
    compute = core.ctrl.compute
    core.ctrl.compute = lambda *a, **k: seen.update(k, ref=a[4]) or compute(*a, **k)
    for t in (0.0, 0.5, 0.9, 1.6):
        core.step(t, mocap(t), att(t), True, imu(t))
        for key, s in (("ref_ahead_025", 0.25), ("ref_ahead_050", 0.5)):
            np.testing.assert_allclose(seen[key], core.traj(max(0.0, t + s - 1.0)).pos)
        np.testing.assert_allclose(seen["ref"].pos, core.traj(max(0.0, t - 1.0)).pos)


def test_unknown_controller_is_refused():
    with pytest.raises(ValueError):
        DeployCore(C.load(overrides={"controller": {"type": "lqr"}, "vehicle": {"mass_kg": 1, "hover_throttle": 0.3}}))


def test_px4_link_reads_the_accelerometer_over_real_mavlink():
    import threading
    import time
    pytest.importorskip("pymavlink")
    from pymavlink import mavutil
    from deploy.px4_link import PX4Link
    port = 15700 + np.random.default_rng().integers(0, 300)
    stop = threading.Event()

    def px4():
        fc = mavutil.mavlink_connection("udpout:127.0.0.1:%d" % port, source_system=1, source_component=1)
        t0 = time.monotonic() - 20.0
        while not stop.is_set():
            t = time.monotonic() - t0
            fc.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_PX4, 0, 1 << 16, 4)
            fc.mav.attitude_send(int(t * 1000), 0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
            fc.mav.highres_imu_send(int(t * 1e6), 0.5, -0.25, -9.75, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 63)
            time.sleep(0.01)
        fc.close()

    th = threading.Thread(target=px4, daemon=True)
    th.start()
    link = PX4Link("udpin:127.0.0.1:%d" % port).connect(timeout=5)
    try:
        time.sleep(0.4)
        imu, age = link.get_imu(), time.monotonic() - link.get_imu()["t"]
    finally:
        stop.set(); th.join(2.0); link.close()
    np.testing.assert_allclose(imu["acc_frd"], [0.5, -0.25, -9.75])
    assert -0.01 < age < 0.15


def test_natnet_skips_to_the_newest_queued_frame():
    """After falling behind, the client must use the newest frame, not work through the queue."""
    import socket
    import time
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(2.0)
    cli = natnet.NatNetClient("127.0.0.1", "127.0.0.1", multicast=False, natnet_version=(4, 0),
                              command_port=srv.getsockname()[1]).start()
    try:
        _, addr = srv.recvfrom(1024)
        pkt = lambda k: _frame_packet((4, 0), [(3, (float(k), 0.0, 1.0), (0, 0, 0, 1), True)], frame=k)
        srv.sendto(pkt(0), addr)
        t0 = time.monotonic()
        while cli.get(3) is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        with cli._lock:                      # hold the reader up while 40 frames queue
            srv.sendto(pkt(1), addr)
            time.sleep(0.1)
            for k in range(2, 42):
                srv.sendto(pkt(k), addr)
            time.sleep(0.1)
        time.sleep(0.2)
        assert cli.get(3)["frame"] == 41 and cli.skipped >= 35 and cli.frames == 42
    finally:
        cli.stop()
        srv.close()


@pytest.mark.parametrize("controller", ["geometric", "ppo", "mpc"])
def test_run_loop_survives_starting_before_mocap(tmp_path, monkeypatch, capsys, controller):
    import json
    import time
    from deploy import run as R
    t0 = time.monotonic()

    class Mocap(object):
        rejoins = 0

        def get(self, rb_id):
            t = time.monotonic()
            return None if t - t0 < 0.7 else {"t": t, "frame": int(t * 240), "pos": np.zeros(3),
                                              "quat": np.array([1.0, 0, 0, 0]), "valid": True}

        def stop(self):
            pass

    monkeypatch.setattr(R, "_make_mocap", lambda cfg: Mocap())
    monkeypatch.setattr(R, "use_fast_cores", lambda: None)
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"mocap": {"rigid_body_id": 3}, "log_dir": str(tmp_path),
                                "vehicle": {"mass_kg": 0.935, "hover_throttle": 0.285}}))
    assert R.main(["run", "--config", str(path), "--dry-run", "--no-px4", "--engage-now",
                   "--controller", controller, "--trajectory", "figure8", "--duration", "1.8"]) == 0
    text = capsys.readouterr().out
    assert "no mocap" in text and "controller: %s" % controller.upper() in text


# ---------------------------------------------------------------------- flight MPC
def _builder():
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "build_deploy_mpc.py")
    spec = importlib.util.spec_from_file_location("build_deploy_mpc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mpc_core(traj):
    core = DeployCore(C.load(overrides={"mocap": {"rigid_body_id": 1}, "controller": {"type": "mpc"},
                                        "vehicle": {"mass_kg": 0.935, "hover_throttle": 0.285}, "trajectory": traj}))
    core.px4_required = True
    return core


def _fly_plant(core, plant, seconds, yaw=0.0, engage_at=0.2, disturb=None):
    """Closed loop with one step of command delay; returns [(t, error, out)]."""
    d, cmd, log = plant.d, (0.285, np.zeros(3)), []
    d.qpos[2], d.qpos[3:7] = 1.2, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    for k in range(int(seconds * 50)):
        t = k * 0.02
        if disturb:
            disturb(t, d)
        out = core.step(t, {"t": t, "frame": k, "pos": d.qpos[:3].copy(), "quat": d.qpos[3:7].copy(), "valid": True},
                        {"t": t, "rpy_frd": np.zeros(3), "rates_frd": d.qvel[3:6] * [1, -1, -1]}, t >= engage_at)
        assert out["send"]
        plant.step(*cmd)
        cmd = (out["throttle"], out["rates_frd"] * [1, -1, -1])
        if core.engaged:
            log.append((t, d.qpos[:3] - core.origin - out["ref_pos"], out))
    return log


def test_mpc_matrices_are_up_to_date():
    from deploy.mpc import FlightMPC
    new, saved = _builder().build(), np.load(C.DEFAULTS["controller"]["mpc_model"])
    assert sorted(new) == sorted(saved.files)
    for k in new:
        np.testing.assert_allclose(saved[k], new[k], rtol=1e-3, atol=1e-4 * np.max(np.abs(new[k])), err_msg=k)
    assert FlightMPC(C.DEFAULTS["controller"]["mpc_model"], 0.285).N == 50


def test_mpc_box_qp_matches_scipy():
    from scipy.optimize import lsq_linear
    from deploy.mpc import FlightMPC, solve_box_qp
    m = FlightMPC(C.DEFAULTS["controller"]["mpc_model"], 0.285)
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(m.H)
    for _ in range(5):
        f = -m.H @ (m._hi * rng.normal(scale=1.5, size=len(m._hi)))
        x = m._s * solve_box_qp(m._Hs, m._s * f, -m._hi / m._s, m._hi / m._s, np.zeros(len(f)), m._step, iters=3000)
        ref = lsq_linear(L.T, -np.linalg.solve(L, f), bounds=(-m._hi, m._hi), method="bvls").x
        cost = lambda v: 0.5 * v @ m.H @ v + f @ v
        assert np.all(np.abs(x) <= m._hi + 1e-9) and cost(x) - cost(ref) < 1e-3 * abs(cost(ref))


def test_mpc_path_points_match_the_trajectory():
    from deploy.mpc import FlightMPC
    from deploy.trajectories import PRESETS, make
    m, traj = FlightMPC(C.DEFAULTS["controller"]["mpc_model"], 0.285), make(PRESETS["figure8"])
    m.reset(0.0)
    m.x = np.zeros(27)
    path = lambda t: traj(max(0.0, t))
    m.MAX_ERROR = 10.0
    for t in (-0.513, -0.49, 3.007, 3.0312, 9.5):
        X = m._reference(path, t)[0].reshape(m.N, -1)
        for k in (0, 20, m.N - 1):
            r = path(t + (k + 1) * m.dt)
            np.testing.assert_allclose(X[k, :3], r.pos, atol=1e-4)
            np.testing.assert_allclose(X[k, 8:11], r.vel, atol=1e-3)


@pytest.mark.parametrize("yaw", [0.0, 2.0])
def test_mpc_flies_the_figure8_and_cancels_a_steady_push(yaw):
    b = _builder()
    core = _mpc_core({"name": "figure8", "width": 1.0, "height": 0.5, "period": 12.0, "hold_s": 5.0, "ramp_time": 4.0})
    log = _fly_plant(core, b.Plant(push=(-0.2, 0.1)), 24.0, yaw)
    assert all(o.get("mpc") for _, _, o in log)
    err = np.array([np.linalg.norm(e) for t, e, _ in log if t > 9.2])
    assert np.sqrt((err ** 2).mean()) < 0.03 and err.max() < 0.06
    np.testing.assert_allclose(core.mpc.disturbance_acc[:2], [-0.2, 0.1], atol=0.08)


def test_mpc_hands_over_to_geometric_and_says_so():
    import io
    from deploy.run import EventReporter
    core = _mpc_core({"name": "hover", "hold_s": 1.0})

    def shove(t, d):
        if abs(t - 4.0) < 1e-6:
            d.qvel[0] += 2.5
    log = _fly_plant(core, _builder().Plant(), 16.0, disturb=shove)
    on = [bool(o.get("mpc")) for _, _, o in log]
    k = on.index(False)
    assert 4.0 < log[k][0] < 5.0 and not any(on[k:])                 # latched
    assert np.linalg.norm(log[-1][1]) < 0.1                          # geometric brings it back
    stream = io.StringIO()
    rep = EventReporter(stream=stream, color=False)
    for t, _, o in log:
        rep.update(t, o)
    assert stream.getvalue().count("MPC OFF") == 1 and "1 MPC handover" in rep.summary()
    t = log[-1][0] + 0.02                                            # switching out re-arms the MPC
    mocap = {"t": t, "frame": 10 ** 6, "pos": np.zeros(3), "quat": np.array([1.0, 0, 0, 0]), "valid": True}
    att = {"t": t, "rpy_frd": np.zeros(3), "rates_frd": np.zeros(3)}
    assert not core.step(t, mocap, att, False).get("mpc_off")
    assert core.step(t, mocap, att, True).get("mpc")
