"""Deployment configuration: JSON file merged over these defaults.

Fields set to None are required before the run loop will start; see
config.example.json for what each one means.
"""

import copy
import json

DEFAULTS = {
    "mocap": {
        "server_ip": "192.168.1.7",       # Motive PC on the cage WiFi
        "local_ip": "0.0.0.0",            # this computer's interface (0.0.0.0 = any)
        "multicast": True,
        "multicast_group": "239.255.42.99",
        "command_port": 1510,
        "data_port": 1511,
        "rigid_body_id": None,            # the drone's Streaming ID in Motive
        "link1_id": None,                 # LINK1 rigid body Streaming ID (optional)
        "link2_id": None,                 # LINK2 rigid body Streaming ID (optional)
        "hinge_axis": [0.0, 1.0, 0.0],    # bearing axis in the parent body frame (CAD: +y; real drone: +x)
        "link1_zero": None,               # LINK1-in-drone orientation at q1 = 0 (calibrate-links)
        "link2_zero": None,               # LINK2-in-LINK1 orientation at q2 = 0 (calibrate-links)
        "up_axis": "z",                   # Motive streaming Up Axis: "z" or "y"
        "yaw_offset_deg": 0.0,
        "drone_offset": None,             # drone body frame in its Motive rigid body (calibrate-body)
        "natnet_version": None,           # e.g. [4, 0]; None = ask the server
    },
    "px4": {
        "url": "udpin:127.0.0.1:14551",   # on the VOXL via voxl-vision-hub local MAVLink (localhost only)
        "source_system": 1,
        "source_component": 191,          # MAV_COMP_ID_ONBOARD_COMPUTER
        "expect_system": 1,               # only accept PX4 heartbeats from this system id
        "expect_component": 1,            # ... and component id (autopilot)
        "telemetry_hz": 100.0,
        "heartbeat_timeout_s": 1.0,
        "forward_mocap": True,            # send mocap to PX4's EKF2 (its only position source)
        "forward_hz": 50.0,               # mocap -> EKF2 rate
    },
    "vehicle": {
        "mass_kg": None,                  # weighed, with the payload attached
        "hover_throttle": None,           # PX4 thrust setpoint in steady hover (0.285 flown at 0.935 kg)
        "min_throttle": 0.05,             # floor so a command never stops the motors in the air
        "max_throttle": 1.0,              # uncapped: the drone is thrust-limited (~1.8x hover)
        "max_body_rate": 3.0,             # rad/s clamp on commanded rates
        "g": 9.81,
    },
    "controller": {
        "type": "geometric",              # geometric | ppo (Percy's policy) | mpc; or run --controller
        "mpc_model": "deploy/models/mpc_hw.npz",      # from scripts/build_deploy_mpc.py
        "policy_path": "deploy/policies/obs_v3_lr.npz",
        "imu_timeout_s": 0.1,             # ppo: assume gravity only if the accelerometer is older than this
        "rate_hz": 50.0,
        # about half the simulator gains for first flights
        "kp": [2.0, 2.0, 3.0],
        "kd": [2.0, 2.0, 2.5],
        "k_att": [4.0, 4.0, 2.0],
        # integral action removes steady offsets (off-centre mass, hover-throttle error);
        # 0.6 clears a 4 cm offset in ~8 s on the CAD model
        "ki": [0.6, 0.6, 1.0],
        "max_integral_acc": 2.0,
        "max_tilt_deg": 15.0,
        "use_feedforward": True,
    },
    "trajectory": {
        "name": "hover",                  # hover | circle | figure8 | waypoints
        "hold_s": 3.0,                    # hover at the engage point before moving
        "radius": 0.3, "period": 8.0, "width": 0.6, "height": 0.3, "ramp_time": 3.0,
    },
    "safety": {
        "fence_min": [-1.0, -1.0, -0.3],  # relative to the engage point, metres
        "fence_max": [1.0, 1.0, 0.8],
        "abort_tilt_deg": 35.0,
        "mocap_timeout_s": 0.3,           # abort if the newest pose is older than this
        "px4_timeout_s": 0.3,             # abort if PX4's newest attitude is older than this
        "abort_grace_s": 0.5,
        "level_gain": 2.0,                # 1/s, roll/pitch levelling during an abort
    },
    "log_dir": "runs/deploy",
}

REQUIRED_TO_RUN = ["mocap.rigid_body_id", "vehicle.mass_kg", "vehicle.hover_throttle"]


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load(path=None, overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            _merge(cfg, json.load(f))
    if overrides:
        _merge(cfg, overrides)
    return cfg


def missing(cfg, keys=REQUIRED_TO_RUN):
    out = []
    for key in keys:
        node = cfg
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            out.append(key)
    return out
