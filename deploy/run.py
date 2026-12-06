"""Command-line entry point (Python 3.6+). Run from the repository root:

    python3 -m deploy.run check-mocap --config deploy/cage.json
    python3 -m deploy.run check-px4   --config deploy/cage.json
    python3 -m deploy.run record --config deploy/cage.json
    python3 -m deploy.run run --config deploy/cage.json --dry-run --engage-now
    python3 -m deploy.run run --config deploy/cage.json --send

check-mocap  print the rigid bodies Motive is streaming, with rate and pose
check-px4    print PX4's heartbeat (armed, OFFBOARD), attitude and gyro rates
record       log mocap + PX4 telemetry at 100 Hz while the pilot flies manually; sends
             no setpoints (for the offline check of the controller on real data)
Mocap forwarding: record and run also send each mocap pose to PX4's EKF2 as
             VISION_POSITION_ESTIMATE (on by default: with no VIO it is PX4's only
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

# Avoid OpenBLAS multi-thread contention on tiny 256x256 matmuls (6-12x faster on VOXL 2)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from deploy import config as C


def _fmt(v, n=2):
    return "  ---  " if v is None else " ".join("%+.*f" % (n, x) for x in np.atleast_1d(v))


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
    return NatNetClient(m["server_ip"], m["local_ip"], m["multicast"], m["multicast_group"],
                        m["command_port"], m["data_port"], m["up_axis"], m["yaw_offset_deg"],
                        m["natnet_version"]).start()


def _make_link(cfg):
    from deploy.px4_link import PX4Link
    p = cfg["px4"]
    return PX4Link(p["url"], p["source_system"], p["source_component"], p["telemetry_hz"], p["expect_system"], p["expect_component"]).connect()


def record(cfg, args):
    """Log mocap + PX4 telemetry (including HIGHRES_IMU acc_FLU) while the pilot flies manually. Sends no setpoints."""
    from deploy.px4_link import frd_to_flu, world_to_ned_pose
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
               "armed", "main_mode", "rc_chancount", "rc_rssi"] + ["rc%d" % i for i in range(1, 9)]
              + ["ekf_n", "ekf_e", "ekf_d", "ekf_vn", "ekf_ve", "ekf_vd", "vision_sent",
                 "imu_age", "acc_fx", "acc_fy", "acc_fz"])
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
            imu = link.get_imu() if link else None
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
            row += ([rc["chancount"], rc["rssi"]] + rc["chan"][:8] if rc else [nan] * 10)
            row += list(lp["pos_ned"]) + list(lp["vel_ned"]) if lp else [nan] * 6
            row += [link.vision_sent if link else 0]
            row += ([round(now - imu["t"], 4)] + list(frd_to_flu(imu["acc_frd"])) if imu else [nan] * 4)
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
        self.counts = {"ABORT": 0, "HOLD": 0}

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
        phase = self.phase_of(out)
        if phase == self.phase:
            return None
        prev, self.phase = self.phase, phase
        detail = out.get("detail") or out.get("reason") or ""
        dry = "" if self.sending else "  (dry run: nothing is sent to PX4)"
        if phase == "idle_blocked":
            ev = ("WARN", "NOT STREAMING: " + (out.get("reason") or "mocap unusable"),
                  ["Cause:  " + detail,
                   "PX4 will not accept OFFBOARD until mocap is back. Do not switch to autonomous."])
        elif phase == "idle_ok":
            ev = ("INFO", "READY" if prev in (None, "idle_blocked") else "DISENGAGED",
                  ["Mocap OK; streaming a hover setpoint at the current position." + dry,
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
        return "safety events this run: %d abort(s), %d fence hold(s)" % (
            self.counts["ABORT"], self.counts["HOLD"])

    def close(self):
        if self.events:
            self.events.close()


def check_mocap(cfg, seconds):
    from deploy.natnet import NatNetClient
    m = cfg["mocap"]
    cli = NatNetClient(m["server_ip"], m["local_ip"], m["multicast"], m["multicast_group"],
                       m["command_port"], m["data_port"], m["up_axis"], m["yaw_offset_deg"],
                       m["natnet_version"]).start()
    print("listening for Motive at %s (%s) for %.0f s ..." % (
        m["server_ip"], "multicast " + m["multicast_group"] if m["multicast"] else "unicast", seconds))
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            time.sleep(1.0)
            bodies = cli.bodies()
            print("server=%s natnet=%s frames=%d parse_errors=%d bodies=%d" % (
                cli.server_name, cli.version, cli.frames, cli.errors, len(bodies)))
            for rb_id, s in sorted(bodies.items()):
                print("   id %3d  pos %s  quat %s  valid=%s  age %.0f ms" % (
                    rb_id, _fmt(s["pos"], 3), _fmt(s["quat"], 3), s["valid"],
                    1000 * (time.monotonic() - s["t"])))
    finally:
        cli.stop()
    if cli.frames == 0:
        print("\nNo frames. Check: same network as the Motive PC; Motive streaming on and "
              "its Local Interface set to the network address (not the camera network); "
              "multicast vs unicast matches; firewall.")
        return 1
    return 0


def check_px4(cfg, seconds):
    from deploy.px4_link import PX4Link, frd_to_flu
    p = cfg["px4"]
    link = PX4Link(p["url"], p["source_system"], p["source_component"], p["telemetry_hz"], p["expect_system"], p["expect_component"]).connect()
    print("PX4 heartbeat from system %d component %d" % (link.target_system, link.target_component))
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            time.sleep(0.5)
            att = link.get_attitude()
            imu = link.get_imu()
            acc_flu = None if imu is None else frd_to_flu(imu["acc_frd"])
            print("armed=%s offboard=%s  rpy(deg) %s  rates(FRD) %s  acc(FLU) %s" % (
                link.armed, link.offboard,
                _fmt(None if att is None else np.degrees(att["rpy_frd"]), 1),
                _fmt(None if att is None else att["rates_frd"], 2),
                _fmt(acc_flu, 2)))
    finally:
        link.close()
    return 0


def run(cfg, args):
    from deploy.core import DeployCore
    from deploy.natnet import NatNetClient
    need = C.missing(cfg)
    if need:
        print("Set these in the config first: " + ", ".join(need))
        return 2
    if args.send and args.dry_run:
        print("choose --send or --dry-run")
        return 2
    m, p = cfg["mocap"], cfg["px4"]
    core = DeployCore(cfg)
    mock_mocap = bool(getattr(args, "mock_mocap", False))
    mocap = None if mock_mocap else NatNetClient(
        m["server_ip"], m["local_ip"], m["multicast"], m["multicast_group"],
        m["command_port"], m["data_port"], m["up_axis"], m["yaw_offset_deg"],
        m["natnet_version"]).start()
    link = None
    if not args.no_px4:
        from deploy.px4_link import PX4Link
        link = PX4Link(p["url"], p["source_system"], p["source_component"], p["telemetry_hz"], p["expect_system"], p["expect_component"]).connect()
        if args.send and link.offboard:
            print("PX4 is already in OFFBOARD: switch out first, start this, then engage.")
            link.close()
            if mocap:
                mocap.stop()
            return 2
    fwd = (MocapForwarder(link, p["forward_hz"], cfg["safety"]["mocap_timeout_s"])
           if (_forwarding(cfg, args) and link and not mock_mocap) else None)
    print("controller: %s   thrust_model: %s   mocap forwarding to PX4 EKF2: %s" % (
        core.ctrl_type, core.thrust_model, "ON" if fwd else "OFF"))

    os.makedirs(cfg["log_dir"], exist_ok=True)
    log_path = os.path.join(cfg["log_dir"], time.strftime("deploy_%Y%m%d_%H%M%S.csv"))
    fields = ["t", "engaged", "status", "reason", "sent", "throttle", "p", "q", "r",
              "x", "y", "z", "vx", "vy", "vz", "rx", "ry", "rz", "qw", "qx", "qy", "qz",
              "wx", "wy", "wz", "rate_src", "mocap_age"]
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
    sf = cfg["safety"]
    print("mode: %s   trajectory: %s   rigid body: %s" % (mode, cfg["trajectory"]["name"], m["rigid_body_id"]))
    print("safety: mocap timeout %.0f ms, abort tilt %.0f deg, fence %s .. %s m (from engage point)" % (
        1000 * sf["mocap_timeout_s"], sf["abort_tilt_deg"], sf["fence_min"], sf["fence_max"]))

    dt = core.dt
    t_next = time.monotonic()
    t_start = t_next
    overruns, last_print, mock_frame = 0, 0.0, 0
    step_ms = []
    try:
        while True:
            now = time.monotonic()
            if args.duration and now - t_start > args.duration:
                print("duration reached; no more setpoints are being sent")
                break
            if mock_mocap:
                mock_frame += 1
                sample = {"t": now, "frame": mock_frame, "pos": np.array([0.0, 0.0, 1.5]),
                          "quat": np.array([1.0, 0.0, 0.0, 0.0]), "valid": True, "error": 0.0}
            else:
                sample = mocap.get(m["rigid_body_id"])
            if fwd:
                fwd.step(now, sample)
            att = link.get_attitude() if link else None
            imu = link.get_imu() if link else None
            if args.dry_run and args.engage_now:
                engage = True
            elif link:
                hb = link.heartbeat_age()
                engage = link.armed and link.offboard and hb is not None and hb < p["heartbeat_timeout_s"]
            else:
                engage = bool(args.engage_now)
            t_step0 = time.monotonic()
            out = core.step(now, sample, att, engage, imu=imu)
            step_ms.append((time.monotonic() - t_step0) * 1000.0)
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
            log.writerow([round(now - t_start, 4), int(out["engaged"]), out["status"], out["reason"],
                          int(sent), out["throttle"]] + list(rates) + list(rel) + list(vel)
                         + list(ref) + list(quat) + list(om) + [core.est.rate_source, age])
            if now - last_print > 0.5:
                last_print = now
                acc_tag = ("  acc=" + str(out.get("acc_src"))) if core.ctrl_type == "ppo" else ""
                print("%6.1fs %-7s %-5s %-15s thr %s  rates(FRD) %s  pos %s  ref %s  mocap %s ms  rates=%s%s  overruns %d" % (
                    now - t_start, "ENGAGED" if out["engaged"] else "idle", out["status"], out["reason"][:15],
                    _fmt(out["throttle"], 3), _fmt(out["rates_frd"], 2), _fmt(out["rel_pos"], 2),
                    _fmt(out["ref_pos"], 2), "---" if sample is None else "%.0f" % (1000 * age),
                    core.est.rate_source, acc_tag, overruns))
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
        if step_ms:
            arr = np.array(step_ms)
            print("step compute time (%d ticks): mean=%.3f ms (%.0f Hz)  med=%.3f ms  p95=%.3f ms  max=%.3f ms  overruns=%d" % (
                len(arr), arr.mean(), 1000.0 / max(arr.mean(), 1e-6), np.median(arr),
                np.percentile(arr, 95), arr.max(), overruns))
        print(reporter.summary() + "  (details: %s)" % events_path)
        reporter.close()
        f.close()
        if mocap:
            mocap.stop()
        if link:
            link.close()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deploy the geometric controller to PX4")
    ap.add_argument("command", choices=["check-mocap", "check-px4", "record", "run"])
    ap.add_argument("--config", help="JSON config (merged over deploy/config.py defaults)")
    ap.add_argument("--seconds", type=float, default=5.0, help="duration of the checks")
    ap.add_argument("--dry-run", action="store_true", help="compute and log, never send")
    ap.add_argument("--send", action="store_true", help="stream setpoints to PX4")
    ap.add_argument("--engage-now", action="store_true",
                    help="dry run only: run the controller as if engaged")
    ap.add_argument("--no-px4", action="store_true", help="dry run without a PX4 connection")
    ap.add_argument("--mock-mocap", action="store_true",
                    help="dry run only: synthesize static level pose [0, 0, 1.5] when outside mocap cage")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--no-forward-mocap", action="store_true",
                    help="don't send the mocap pose to PX4's EKF2 (on by default)")
    ap.add_argument("--forward-mocap", action="store_true", help=argparse.SUPPRESS)  # old flag
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    if args.engage_now and args.send:
        ap.error("--engage-now is only for dry runs")
    if args.mock_mocap and args.send:
        ap.error("--mock-mocap is only for dry runs")
    if args.no_px4 and args.send:
        ap.error("--send needs PX4")
    if args.command == "check-mocap":
        return check_mocap(cfg, args.seconds)
    if args.command == "check-px4":
        return check_px4(cfg, args.seconds)
    if args.command == "record":
        return record(cfg, args)
    if not (args.dry_run or args.send):
        ap.error("run needs --dry-run or --send")
    return run(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
