"""Command-line entry point (Python 3.6+). Run from the repository root:

    python3 -m deploy.run check-mocap --config deploy/cage.json
    python3 -m deploy.run check-px4   --config deploy/cage.json
    python3 -m deploy.run record --config deploy/cage.json
    python3 -m deploy.run run --config deploy/cage.json --dry-run --engage-now
    python3 -m deploy.run run --config deploy/cage.json --send

check-mocap  print the rigid bodies Motive is streaming, with rate and pose
check-px4    print PX4's heartbeat (armed, OFFBOARD), attitude and gyro rates
calibrate-body   find the drone frame inside its Motive rigid body from PX4's attitude
             (tilt it by hand); --write saves it into the config
calibrate-links  record the links' zero pose (drone level, links hanging still);
             --write saves it into the config
record       log mocap + PX4 telemetry at 100 Hz while the pilot flies manually; sends
             no setpoints (for the offline check of the controller on real data)
Mocap forwarding: record and run also send each mocap pose to PX4's EKF2 as
             ODOMETRY (on by default: with no VIO it is PX4's only
             position source, needed for position mode and for Land on RC loss).
             --no-forward-mocap turns it off (or px4.forward_mocap: false).
run          the control loop. --dry-run computes and logs commands but never sends
             them (add --engage-now to run the controller without PX4 in OFFBOARD).
             --send streams setpoints to PX4; the pilot engages with the RC OFFBOARD
             switch and can switch out or kill at any time.
"""

import argparse
import csv
import os
import sys
import time

# One BLAS thread: the policy's small matrix products are several times slower on the VOXL
# with more. Must be set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from deploy import config as C


def _fmt(v, n=2):
    return "  ---  " if v is None else " ".join("%+.*f" % (n, x) for x in np.atleast_1d(v))


def _link_tracker(cfg):
    """LinkAngles for the configured LINK1/LINK2 rigid bodies, or None if not set."""
    m = cfg["mocap"]
    if m.get("link1_id") is None or m.get("link2_id") is None:
        return None
    from deploy.links import LinkAngles
    return LinkAngles(m.get("hinge_axis", [0.0, 1.0, 0.0]), m.get("link1_zero"), m.get("link2_zero"))


def _link_reading(cfg, mocap, tracker, now, max_age):
    """Joint angles from the latest drone/LINK1/LINK2 poses, or None if any is missing,
    untracked or older than max_age."""
    if tracker is None:
        return None
    m = cfg["mocap"]
    ss = [mocap.get(m["rigid_body_id"]), mocap.get(m["link1_id"]), mocap.get(m["link2_id"])]
    if any(s is None or not s["valid"] or now - s["t"] > max_age for s in ss):
        return None
    out = tracker.update(min(s["t"] for s in ss), ss[0]["quat"], ss[1]["quat"], ss[2]["quat"])
    out["link1"], out["link2"] = ss[1], ss[2]
    return out


class MocapForwarder(object):
    """Sends each fresh, tracked mocap pose to PX4's EKF2, at most `hz` times a second."""

    def __init__(self, link, hz, timeout_s):
        self.link, self.period, self.timeout_s = link, 1.0 / float(hz), float(timeout_s)
        self.last_frame, self.last_t = None, -1e9

    def step(self, now, sample):
        if (self.link is None or sample is None or not sample.get("valid", True)
                or now - sample["t"] > self.timeout_s or sample["frame"] == self.last_frame
                or now - self.last_t < self.period):
            return False
        self.link.send_vision(sample["pos"], sample["quat"], sample["t"])
        self.last_frame, self.last_t = sample["frame"], now
        return True


def _forwarding(cfg, args):
    """Mocap -> EKF2 forwarding: on by default, off with --no-forward-mocap."""
    if getattr(args, "no_forward_mocap", False):
        return False
    return bool(cfg["px4"].get("forward_mocap", True)) or bool(getattr(args, "forward_mocap", False))


def _make_mocap(cfg):
    from deploy.natnet import NatNetClient
    m = cfg["mocap"]
    offsets = {m["rigid_body_id"]: m["drone_offset"]} if m.get("drone_offset") else None
    return NatNetClient(m["server_ip"], m["local_ip"], m["multicast"], m["multicast_group"],
                        m["command_port"], m["data_port"], m["up_axis"], m["yaw_offset_deg"],
                        m["natnet_version"], offsets).start()


def _make_link(cfg):
    from deploy.px4_link import PX4Link
    p = cfg["px4"]
    return PX4Link(p["url"], p["source_system"], p["source_component"], p["telemetry_hz"], p["expect_system"], p["expect_component"]).connect()


def record(cfg, args):
    """Log mocap + PX4 telemetry while the pilot flies manually. Sends no setpoints."""
    from deploy.px4_link import world_to_ned_pose
    if cfg["mocap"]["rigid_body_id"] is None:
        print("Set mocap.rigid_body_id in the config first")
        return 2
    rb = cfg["mocap"]["rigid_body_id"]
    mocap = _make_mocap(cfg)
    link = None if args.no_px4 else _make_link(cfg)
    fwd = MocapForwarder(link, cfg["px4"]["forward_hz"], cfg["safety"]["mocap_timeout_s"]) \
        if _forwarding(cfg, args) and link else None
    os.makedirs(cfg["log_dir"], exist_ok=True)
    path = os.path.join(cfg["log_dir"], time.strftime("record_%Y%m%d_%H%M%S.csv"))
    fields = (["t", "mocap_frame", "mocap_age", "valid", "x", "y", "z", "qw", "qx", "qy", "qz",
               "att_age", "roll", "pitch", "yaw", "p", "q", "r", "thrust_sp", "sp_p", "sp_q", "sp_r",
               "armed", "main_mode", "rc_chancount", "rc_rssi"] + ["rc%d" % i for i in range(1, 17)]
              + ["ekf_n", "ekf_e", "ekf_d", "ekf_vn", "ekf_ve", "ekf_vd", "vision_sent"]
              + ["l1_qw", "l1_qx", "l1_qy", "l1_qz", "l2_qw", "l2_qx", "l2_qy", "l2_qz",
                 "q1", "q2", "q1_dot", "q2_dot", "wobble1", "wobble2"])
    tracker = _link_tracker(cfg)
    f = open(path, "w", newline="")
    log = csv.writer(f)
    log.writerow(fields)
    print("RECORDING to %s at 100 Hz. No setpoints are sent; the pilot flies manually." % path)
    print("Mocap forwarding to PX4's EKF2: %s. Ctrl+C or --duration stops." % ("ON" if fwd else "off"))
    nan = float("nan")
    t_start = t_next = time.monotonic()
    last_print, rows = 0.0, 0
    try:
        while not (args.duration and time.monotonic() - t_start > args.duration):
            now = time.monotonic()
            s = mocap.get(rb)
            if fwd:
                fwd.step(now, s)
            att = link.get_attitude() if link else None
            sp = link.get_attitude_target() if link else None
            rc = link.get_rc() if link else None
            lp = link.get_local_position() if link else None
            row = [round(now - t_start, 4)]
            row += ([s["frame"], round(now - s["t"], 4), int(s["valid"])] + list(s["pos"]) + list(s["quat"])
                    if s else [nan] * 10)
            row += ([round(now - att["t"], 4)] + list(att["rpy_frd"]) + list(att["rates_frd"])
                    if att else [nan] * 7)
            row += [sp["thrust"]] + list(sp["rates_frd"]) if sp else [nan] * 4
            row += [int(link.armed) if link else nan, link.main_mode if link else nan]
            row += ([rc["chancount"], rc["rssi"]] + rc["chan"][:16] if rc else [nan] * 18)
            row += list(lp["pos_ned"]) + list(lp["vel_ned"]) if lp else [nan] * 6
            row += [link.vision_sent if link else 0]
            lk = _link_reading(cfg, mocap, tracker, now, cfg["safety"]["mocap_timeout_s"])
            row += (list(lk["link1"]["quat"]) + list(lk["link2"]["quat"]) + list(lk["q"])
                    + list(lk["q_dot"]) + list(lk["wobble"]) if lk else [nan] * 14)
            log.writerow(row)
            rows += 1
            if now - last_print > 1.0:
                last_print = now
                msg = "%6.1fs  mocap %s" % (now - t_start, "---" if s is None else "%3.0f ms %s" % (
                    1000 * (now - s["t"]), "tracked" if s["valid"] else "NOT TRACKED"))
                if link:
                    msg += "  armed=%s mode=%s thrust_sp=%s  RC %s" % (
                        link.armed, link.main_mode, "---" if sp is None else "%.2f" % sp["thrust"],
                        "LOST" if rc is None or rc["chancount"] == 0 else "%d ch" % rc["chancount"])
                    if s is not None and lp is not None:
                        pm, _ = world_to_ned_pose(s["pos"], s["quat"])
                        msg += "  EKF-mocap %.2f m" % float(np.linalg.norm(lp["pos_ned"] - pm))
                if tracker is not None:
                    msg += "  links %s" % ("---" if lk is None else "q1 %+5.1f q2 %+5.1f deg" % tuple(np.degrees(lk["q"])))
                print(msg)
                sys.stdout.flush()
            t_next += 0.01
            delay = t_next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        mocap.stop()
        if link:
            link.close()
    print("\nrecorded %d rows to %s" % (rows, path))
    return 0


class EventReporter(object):
    """Announces every change of safety/engagement state, loudly and with the cause.

    Each change prints a banner (red for ABORT, yellow for HOLD and warnings, with a
    terminal bell on ABORT) and is appended to the events log with its time.
    """

    STYLE = {"ABORT": "\033[1;97;41m", "WARN": "\033[1;30;43m", "INFO": "\033[1;30;46m"}
    RESET = "\033[0m"

    def __init__(self, stream=None, events_path=None, color=None, sending=True,
                 grace_s=0.5, hold_s=3.0, traj_name="hover"):
        self.stream = stream or sys.stdout
        self.color = self.stream.isatty() if color is None and hasattr(self.stream, "isatty") else bool(color)
        self.events = open(events_path, "a") if events_path else None
        self.sending, self.grace_s, self.hold_s, self.traj = sending, grace_s, hold_s, traj_name
        self.phase = None
        self.counts = {"ABORT": 0, "HOLD": 0, "MPC": 0}
        self.mpc_off = None

    @staticmethod
    def phase_of(out):
        if not out["engaged"]:
            return "idle_blocked" if out["status"] == "ABORT" else "idle_ok"
        if out["status"] == "HOLD":
            return "hold"
        if out["status"] == "ABORT":
            return "abort_levelling" if out.get("levelling") else "abort_stopped"
        return "engaged"

    def update(self, t, out):
        off = out.get("mpc_off")
        if off and not self.mpc_off:
            self.counts["MPC"] += 1
            self._emit(t, "WARN", "MPC OFF: geometric controller has taken over",
                       ["Cause:  " + off, "It flies the same path until the pilot switches out. If it isn't steady, take over."])
        self.mpc_off = off
        phase = self.phase_of(out)
        if phase == self.phase:
            return None
        prev, self.phase = self.phase, phase
        detail = out.get("detail") or out.get("reason") or ""
        dry = "" if self.sending else "  (dry run: nothing is sent to PX4)"
        if phase == "idle_blocked":
            ev = ("WARN", "NOT STREAMING: " + (out.get("reason") or "mocap unusable"),
                  ["Cause:  " + detail,
                   "PX4 will not accept OFFBOARD until this clears. Do not switch to autonomous."])
        elif phase == "idle_ok":
            ev = ("INFO", "READY" if prev in (None, "idle_blocked") else "DISENGAGED",
                  ["Mocap and PX4 data OK; streaming a hover setpoint at the current position." + dry,
                   "Pilot may switch to the autonomous (OFFBOARD) position when hovering steadily."]
                  if prev in (None, "idle_blocked") else
                  ["PX4 left OFFBOARD (pilot switched mode, disarmed, or heartbeat lost).",
                   "Any hold or abort is cleared. Control is with the pilot."])
        elif phase == "engaged" and prev in (None, "idle_ok", "idle_blocked"):
            ev = ("INFO", "ENGAGED: controller in control",
                  ["Origin set at the current position. Hovering for %.1f s, then trajectory '%s'."
                   % (self.hold_s, self.traj) + dry])
        elif phase == "engaged":
            ev = ("INFO", "BACK INSIDE THE FENCE", ["Trajectory resumed."])
        elif phase == "hold":
            self.counts["HOLD"] += 1
            ev = ("WARN", "SAFETY HOLD: outside fence",
                  ["Cause:  " + detail,
                   "Action: holding at the nearest point inside the fence; trajectory paused."])
        elif phase == "abort_levelling":
            self.counts["ABORT"] += 1
            ev = ("ABORT", "SAFETY ABORT: " + (out.get("reason") or "").upper(),
                  ["Cause:  " + detail,
                   "Action: levelling the drone for %.1f s, then STOP sending setpoints." % self.grace_s
                   + dry,
                   "        PX4 then fails safe after COM_OF_LOSS_T (action COM_OBL_RC_ACT).",
                   "PILOT:  TAKE OVER NOW with the RC mode switch (manual).",
                   "Latched until the pilot switches out of the autonomous position."])
        else:  # abort_stopped
            if prev != "abort_levelling":
                self.counts["ABORT"] += 1
            ev = ("ABORT", "SETPOINTS STOPPED",
                  ["Cause:  " + detail,
                   "No more commands are being sent. PX4's offboard-loss failsafe is active.",
                   "PILOT:  control the drone with the RC (manual)."])
        self._emit(t, *ev)
        return ev

    def _emit(self, t, level, title, lines):
        width = max([len(title)] + [len(l) for l in lines]) + 4
        bar = "=" * width
        head = " %s  [t = %.2f s]" % (title, t)
        if self.color:
            head = self.STYLE[level] + head.ljust(width) + self.RESET
        out = ["", bar, head] + ["  " + l for l in lines] + [bar, ""]
        if level == "ABORT":
            out[0] = "\a"
        self.stream.write("\n".join(out) + "\n")
        self.stream.flush()
        if self.events:
            self.events.write("%s  t=%.2fs  %s: %s\n" % (time.strftime("%H:%M:%S"), t, level, title))
            for l in lines:
                self.events.write("        %s\n" % l)
            self.events.flush()

    def summary(self):
        return "safety events this run: %d abort(s), %d fence hold(s)%s" % (
            self.counts["ABORT"], self.counts["HOLD"],
            ", %d MPC handover(s)" % self.counts["MPC"] if self.counts["MPC"] else "")

    def close(self):
        if self.events:
            self.events.close()


def check_mocap(cfg, seconds):
    m = cfg["mocap"]
    cli = _make_mocap(cfg)
    print("listening for Motive at %s (%s) for %.0f s ..." % (
        m["server_ip"], "multicast " + m["multicast_group"] if m["multicast"] else "unicast", seconds))
    names = {m.get("rigid_body_id"): "drone", m.get("link1_id"): "LINK1", m.get("link2_id"): "LINK2"}
    tracker = _link_tracker(cfg)
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            time.sleep(1.0)
            bodies = cli.bodies()
            print("server=%s natnet=%s frames=%d parse_errors=%d bodies=%d" % (
                cli.server_name, cli.version, cli.frames, cli.errors, len(bodies)))
            for rb_id, s in sorted(bodies.items()):
                print("   id %3d %-6s pos %s  quat %s  valid=%s  age %.0f ms" % (
                    rb_id, names.get(rb_id, ""), _fmt(s["pos"], 3), _fmt(s["quat"], 3), s["valid"],
                    1000 * (time.monotonic() - s["t"])))
            if tracker is not None:
                lk = _link_reading(cfg, cli, tracker, time.monotonic(), 0.3)
                print("   link angles: %s" % ("--- (a body is missing, untracked or stale)" if lk is None else
                      "q1 %+6.1f deg  q2 %+6.1f deg   off-axis wobble %.1f / %.1f deg%s" % (
                          np.degrees(lk["q"][0]), np.degrees(lk["q"][1]),
                          np.degrees(lk["wobble"][0]), np.degrees(lk["wobble"][1]),
                          "" if m.get("link1_zero") else "   (not calibrated: run calibrate-links)")))
    finally:
        cli.stop()
    if cli.frames == 0:
        print("\nNo frames. Check: same network as the Motive PC; Motive streaming on and "
              "its Local Interface set to the network address (not the camera network); "
              "multicast vs unicast matches; firewall.")
        return 1
    return 0


def calibrate_body(cfg, args):
    """Find the drone's true body frame inside its Motive rigid body, from PX4's attitude.

    Tilt the drone slowly by 20-30 deg nose up, nose down, left and right. Corrects both
    tilt and heading, so the rigid body can be created in any orientation. With --write,
    saves mocap.drone_offset and clears the link zeros, which depend on it.
    """
    import json
    from deploy.attitude_check import fit_body_offset
    from deploy.natnet import _mat_to_quat
    cfg["mocap"]["drone_offset"] = None      # measure against the uncorrected rigid body
    rb = cfg["mocap"]["rigid_body_id"]
    link = _make_link(cfg)
    cli = _make_mocap(cfg)
    print("Tilt the drone slowly 20-30 deg: nose up, nose down, left, right (markers visible).")
    Q, A, exc, rms, O = [], [], 0.0, 0.0, None
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < 120 and not (time.monotonic() - t0 > 25 and exc > 0.04 and len(Q) >= 300):
            time.sleep(0.04)
            now = time.monotonic()
            s, a = cli.get(rb), link.get_attitude()
            tracked = s is not None and s["valid"] and now - s["t"] < 0.1
            fresh = a is not None and now - a["t"] < 0.1
            slow = fresh and np.linalg.norm(a["rates_frd"]) < 0.5     # so a delay costs little
            if tracked and slow:
                Q.append(s["quat"])
                A.append(a["rpy_frd"])
                if len(Q) >= 20:
                    O, rms, exc = fit_body_offset(Q, A)
            sys.stdout.write("\r %s  samples %3d  tilt variety %3.0f%%  %-12s" % (
                "VOXL ok         " if tracked else "VOXL NOT TRACKED", len(Q), min(100.0, 100 * exc / 0.04),
                "PX4 ---" if not fresh else ("" if slow else "slow down")))
            sys.stdout.flush()
    finally:
        print()
        cli.stop()
        link.close()
    if len(Q) < 300 or exc <= 0.04:
        print("Not enough: %d samples, tilt variety %.0f%%. Nothing saved." % (len(Q), 100 * exc / 0.04))
        return 1
    up = O[2]                                # rigid-body 'up' seen in the true body frame
    print("rigid body is off by %.1f deg tilt, %.1f deg heading; fit residual %.2f deg rms" % (
        np.degrees(np.arccos(np.clip(up[2], -1, 1))), np.degrees(np.arctan2(O[1, 0], O[0, 0])), np.degrees(rms)))
    if rms > np.radians(2.0):
        print("Residual over 2 deg: mocap and PX4 disagree. Nothing saved; repeat more slowly.")
        return 1
    val = [round(float(v), 6) for v in _mat_to_quat(O)]
    print('"drone_offset": %s' % json.dumps(val))
    if args.write and args.config:
        with open(args.config) as f:
            c = json.load(f)
        c.setdefault("mocap", {})["drone_offset"] = val
        c["mocap"].pop("link1_zero", None)
        c["mocap"].pop("link2_zero", None)
        with open(args.config, "w") as f:
            json.dump(c, f, indent=2)
        print("saved to %s (link zeros cleared: calibrate the links next)" % args.config)
    return 0


def calibrate_links(cfg, args):
    """Record a link's zero pose (links hanging still) and save it.

    --link 1: LINK1 relative to the drone; needs the drone level (use --px4-level so
              samples are taken only while PX4 reports level). Needs drone + LINK1.
    --link 2: LINK2 relative to link 1's aligned frame; needs link1_zero already set and
              the links hanging still (the drone needn't be level). Needs LINK1 + LINK2.
    Prints the value and, with --write, saves it into the --config file.
    """
    import json
    from deploy.links import average_quat, quat_conj, quat_mul, relative, twist_angle
    m = cfg["mocap"]
    which = args.link
    ids = {"drone": m.get("rigid_body_id"), "l1": m.get("link1_id"), "l2": m.get("link2_id")}
    pair = ("drone", "l1") if which == 1 else ("l1", "l2")
    if None in (ids[pair[0]], ids[pair[1]]):
        print("Set the rigid body IDs for %s and %s in the config first" % pair)
        return 2
    if which == 2 and not m.get("link1_zero"):
        print("Calibrate link 1 first (link1_zero is not set)")
        return 2
    z1 = None if which == 1 else np.asarray(m["link1_zero"], float)
    cli = _make_mocap(cfg)
    link = _make_link(cfg) if (args.px4_level and which == 1) else None
    names = {"drone": "VOXL", "l1": "LINK1", "l2": "LINK2"}
    print("Calibrating link %d zero (%s + %s tracked, links hanging still%s)." % (
        which, names[pair[0]], names[pair[1]], ", drone level per PX4 (< 1.5 deg)" if link else ""))
    time.sleep(0.5)
    A, B = [], []
    need = 150
    t0 = time.monotonic()
    while len(A) < need and time.monotonic() - t0 < 180:
        now = time.monotonic()
        sa, sb = cli.get(ids[pair[0]]), cli.get(ids[pair[1]])
        ok = lambda s: s is not None and s["valid"] and now - s["t"] < 0.3   # noqa: E731
        tracked = ok(sa) and ok(sb)
        level, tilt = True, None
        if link is not None:
            a = link.get_attitude()
            tilt = None if a is None else float(np.degrees(np.arccos(np.clip(
                np.cos(a["rpy_frd"][0]) * np.cos(a["rpy_frd"][1]), -1, 1))))
            level = tilt is not None and tilt < 1.5
        if tracked and level:
            A.append(sa["quat"]); B.append(sb["quat"])
        sys.stdout.write("\r %s %s, %s %s   %s  collected %3d / %d   " % (
            names[pair[0]], "ok" if ok(sa) else "NOT TRACKED", names[pair[1]], "ok" if ok(sb) else "NOT TRACKED",
            "" if link is None else ("PX4 tilt %4.1f deg %s" % (tilt, "LEVEL" if level else "level it")
                                     if tilt is not None else "PX4 ---"), len(A), need))
        sys.stdout.flush()
        time.sleep(0.02)
    print()
    if link is not None:
        link.close()
    cli.stop()
    if len(A) < need:
        print("Only %d samples in 3 minutes: check both rigid bodies stay tracked." % len(A))
        return 1
    if which == 1:
        rels = [relative(a, b) for a, b in zip(A, B)]
    else:
        rels = [relative(quat_mul(a, quat_conj(z1)), b) for a, b in zip(A, B)]
    z = average_quat(rels)
    axis = m.get("hinge_axis", [0, 1, 0])
    spread = np.degrees(np.std([twist_angle(quat_mul(r, quat_conj(z)), axis)[0] for r in rels]))
    print("samples %d   link %d angle spread (std) %.2f deg" % (len(A), which, spread))
    if spread > 1.0:
        print("WARNING: the link wasn't still; repeat for a clean zero.")
    key = "link%d_zero" % which
    val = [round(float(v), 6) for v in z]
    print('"%s": %s' % (key, json.dumps(val)))
    if args.write and args.config:
        with open(args.config) as f:
            c = json.load(f)
        c.setdefault("mocap", {})[key] = val
        if which == 1:
            c["mocap"].pop("link2_zero", None)   # link 2's zero depends on link 1's
        with open(args.config, "w") as f:
            json.dump(c, f, indent=2)
        print("saved %s to %s%s" % (key, args.config, " (link2_zero cleared: recalibrate link 2)" if which == 1 else ""))
    return 0


def check_px4(cfg, seconds):
    from deploy.px4_link import PX4Link
    p = cfg["px4"]
    link = PX4Link(p["url"], p["source_system"], p["source_component"], p["telemetry_hz"], p["expect_system"], p["expect_component"]).connect()
    print("PX4 heartbeat from system %d component %d" % (link.target_system, link.target_component))
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            time.sleep(0.5)
            att = link.get_attitude()
            print("armed=%s offboard=%s  rpy(deg) %s  rates(FRD) %s  age %s ms (worst delay %.0f ms)" % (
                link.armed, link.offboard,
                _fmt(None if att is None else np.degrees(att["rpy_frd"]), 1),
                _fmt(None if att is None else att["rates_frd"], 2),
                "---" if att is None else "%.0f" % (1000 * (time.monotonic() - att["t"])),
                1000 * link.max_attitude_delay))
    finally:
        link.close()
    return 0


def run(cfg, args):
    from deploy.core import DeployCore
    from deploy.trajectories import extent
    need = C.missing(cfg)
    if need:
        print("Set these in the config first: " + ", ".join(need))
        return 2
    if args.send and args.dry_run:
        print("choose --send or --dry-run")
        return 2
    m, p = cfg["mocap"], cfg["px4"]
    core = DeployCore(cfg)
    lo, hi, speed = extent(core.traj)
    sf, margin = cfg["safety"], 0.15          # room for tracking error before the fence trips
    if np.any(lo < np.array(sf["fence_min"]) + margin) or np.any(hi > np.array(sf["fence_max"]) - margin):
        print("Trajectory '%s' spans %s .. %s m, within %.2f m of the fence or beyond it: make it smaller" % (
            cfg["trajectory"]["name"], _fmt(lo), _fmt(hi), margin))
        return 2
    core.px4_required = not args.no_px4
    mocap = _make_mocap(cfg)
    link = None
    if not args.no_px4:
        from deploy.px4_link import PX4Link
        link = PX4Link(p["url"], p["source_system"], p["source_component"], p["telemetry_hz"], p["expect_system"], p["expect_component"]).connect()
        if args.send and link.offboard:
            print("PX4 is already in OFFBOARD: switch out first, start this, then engage.")
            link.close(); mocap.stop()
            return 2
    fwd = (MocapForwarder(link, p["forward_hz"], cfg["safety"]["mocap_timeout_s"])
           if _forwarding(cfg, args) and link else None)
    print("mocap forwarding to PX4's EKF2: %s" % ("ON" if fwd else "OFF"))

    os.makedirs(cfg["log_dir"], exist_ok=True)
    log_path = os.path.join(cfg["log_dir"], time.strftime("deploy_%Y%m%d_%H%M%S.csv"))
    fields = ["t", "engaged", "status", "reason", "sent", "throttle", "p", "q", "r",
              "x", "y", "z", "vx", "vy", "vz", "rx", "ry", "rz", "qw", "qx", "qy", "qz",
              "wx", "wy", "wz", "rate_src", "mocap_age", "px4_age", "q1", "q2", "q1_dot", "q2_dot"]
    tracker = _link_tracker(cfg)
    f = open(log_path, "w", newline="")
    log = csv.writer(f)
    log.writerow(fields)
    events_path = log_path.replace(".csv", "_events.txt")
    reporter = EventReporter(events_path=events_path, sending=bool(args.send),
                             grace_s=cfg["safety"]["abort_grace_s"],
                             hold_s=cfg["trajectory"].get("hold_s", 3.0),
                             traj_name=cfg["trajectory"]["name"])
    print("logging to %s (safety events: %s)" % (log_path, events_path))
    print("Ctrl+C stops: streaming stops and PX4's failsafe takes over")
    mode = "SEND" if args.send else "DRY RUN"
    print("mode: %s   controller: %s   trajectory: %s   rigid body: %s" % (mode, core.ctrl_type.upper(), cfg["trajectory"]["name"], m["rigid_body_id"]))
    print("path from the engage point: %s .. %s m (Motive x y z), peak %.2f m/s" % (_fmt(lo), _fmt(hi), speed))
    print("safety: mocap timeout %.0f ms, PX4 timeout %.0f ms, abort tilt %.0f deg, fence %s .. %s m (from engage point)" % (
        1000 * sf["mocap_timeout_s"], 1000 * sf["px4_timeout_s"], sf["abort_tilt_deg"], sf["fence_min"], sf["fence_max"]))

    dt = core.dt
    t_next = time.monotonic()
    t_start = t_next
    overruns, last_print = 0, 0.0
    try:
        while True:
            now = time.monotonic()
            if args.duration and now - t_start > args.duration:
                print("duration reached; no more setpoints are being sent")
                break
            sample = mocap.get(m["rigid_body_id"])
            if fwd:
                fwd.step(now, sample)
            att = link.get_attitude() if link else None
            imu = link.get_imu() if link else None
            if args.dry_run and args.engage_now:
                engage = True                # nothing is sent in a dry run
            elif link:
                hb = link.heartbeat_age()
                engage = link.armed and link.offboard and hb is not None and hb < p["heartbeat_timeout_s"]
            else:
                engage = False
            out = core.step(now, sample, att, engage, imu)
            reporter.update(now - t_start, out)
            sent = False
            if out["send"] and args.send:
                link.send_rates_thrust(out["throttle"], out["rates_frd"])
                sent = True
            st = out["state"]
            rel = out["rel_pos"] if out["rel_pos"] is not None else [np.nan] * 3
            ref = out["ref_pos"] if out["ref_pos"] is not None else [np.nan] * 3
            rates = out["rates_frd"] if out["rates_frd"] is not None else [np.nan] * 3
            vel = st["vel"] if st else [np.nan] * 3
            quat = st["quat"] if st else [np.nan] * 4
            om = st["omega"] if st else [np.nan] * 3
            age = now - sample["t"] if sample else np.nan
            lk = _link_reading(cfg, mocap, tracker, now, cfg["safety"]["mocap_timeout_s"])
            log.writerow([round(now - t_start, 4), int(out["engaged"]), out["status"], out["reason"],
                          int(sent), out["throttle"]] + list(rates) + list(rel) + list(vel)
                         + list(ref) + list(quat) + list(om) + [core.est.rate_source, age, now - att["t"] if att else np.nan]
                         + (list(lk["q"]) + list(lk["q_dot"]) if lk else [np.nan] * 4))
            if now - last_print > 0.5:
                last_print = now
                print("%6.1fs %-7s %-5s %-15s thr %s  rates(FRD) %s  pos %s  ref %s  mocap %s ms  px4 %s ms  rates from %s  overruns %d" % (
                    now - t_start, "ENGAGED" if out["engaged"] else "idle", out["status"], out["reason"][:15],
                    _fmt(out["throttle"], 2), _fmt(out["rates_frd"], 2), _fmt(out["rel_pos"], 2),
                    _fmt(out["ref_pos"], 2), "---" if sample is None else "%.0f" % (1000 * age),
                    "---" if att is None else "%.0f" % (1000 * (now - att["t"])),
                    "%s%s" % (core.est.rate_source, " acc %s" % out["acc_src"] if "acc_src" in out else ""), overruns))
                sys.stdout.flush()
            t_next += dt
            delay = t_next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                overruns += 1
                t_next = time.monotonic()
    except KeyboardInterrupt:
        print("\nstopped; no more setpoints are being sent")
    finally:
        print(reporter.summary() + "  (details: %s)" % events_path)
        if mocap.rejoins:
            print("mocap multicast went silent and was rejoined %d time(s): use Unicast in Motive" % mocap.rejoins)
        reporter.close()
        f.close()
        mocap.stop()
        if link:
            link.close()
    return 0


def use_fast_cores(cpu_dir="/sys/devices/system/cpu"):
    """Keep this process (and the threads it starts later) on the faster CPU cores.

    The VOXL 2 has four slow and four fast cores, and the scheduler left this program on
    the slow ones: a control step took ~7 ms instead of ~2 and the 50 Hz loop ran at 40.
    Returns the cores chosen, or None where there is nothing to choose (laptop, Windows).
    """
    if not hasattr(os, "sched_setaffinity"):
        return None
    try:
        freq = {}
        for c in os.sched_getaffinity(0):
            with open(os.path.join(cpu_dir, "cpu%d" % c, "cpufreq", "cpuinfo_max_freq")) as fh:
                freq[c] = int(fh.read())
        fast = sorted(c for c in freq if freq[c] > min(freq.values()))
        if not fast:
            return None
        os.sched_setaffinity(0, fast)
        return fast
    except (OSError, ValueError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deploy the geometric controller to PX4")
    ap.add_argument("command", choices=["check-mocap", "check-px4", "calibrate-body", "calibrate-links", "record", "run"])
    ap.add_argument("--config", help="JSON config (merged over deploy/config.py defaults)")
    ap.add_argument("--seconds", type=float, default=5.0, help="duration of the checks")
    ap.add_argument("--dry-run", action="store_true", help="compute and log, never send")
    ap.add_argument("--send", action="store_true", help="stream setpoints to PX4")
    ap.add_argument("--engage-now", action="store_true",
                    help="dry run only: run the controller as if engaged")
    ap.add_argument("--no-px4", action="store_true", help="dry run without a PX4 connection")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--link", type=int, choices=[1, 2], default=1,
                    help="calibrate-links: which link to calibrate (1 first, then 2)")
    ap.add_argument("--px4-level", action="store_true",
                    help="calibrate-links: only take samples while PX4 reports the drone level")
    ap.add_argument("--write", action="store_true",
                    help="calibrate-body / calibrate-links: save the result into the --config file")
    ap.add_argument("--no-forward-mocap", action="store_true",
                    help="don't send the mocap pose to PX4's EKF2 (on by default)")
    ap.add_argument("--forward-mocap", action="store_true", help=argparse.SUPPRESS)  # old flag
    ap.add_argument("--controller", choices=["geometric", "ppo", "mpc"],
                    help="run: fly this controller instead of the config's controller.type")
    ap.add_argument("--trajectory", choices=["hover", "circle", "figure8"],
                    help="run: fly this preset (deploy/trajectories.py) instead of the config's trajectory")
    ap.add_argument("--period", type=float, help="run: seconds per lap (smaller is faster)")
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    if args.controller:
        cfg["controller"]["type"] = args.controller
    if args.trajectory:
        from deploy.trajectories import PRESETS
        cfg["trajectory"].update(PRESETS[args.trajectory])
    if args.period:
        cfg["trajectory"]["period"] = args.period
    if args.engage_now and args.send:
        ap.error("--engage-now is only for dry runs")
    if args.no_px4 and args.send:
        ap.error("--send needs PX4")
    cores = use_fast_cores()         # before any thread starts: threads inherit it
    if cores:
        print("running on the fast CPU cores: %s" % ", ".join(map(str, cores)))
    if args.command == "check-mocap":
        return check_mocap(cfg, args.seconds)
    if args.command == "check-px4":
        return check_px4(cfg, args.seconds)
    if args.command == "record":
        return record(cfg, args)
    if args.command == "calibrate-body":
        return calibrate_body(cfg, args)
    if args.command == "calibrate-links":
        return calibrate_links(cfg, args)
    if not (args.dry_run or args.send):
        ap.error("run needs --dry-run or --send")
    return run(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
