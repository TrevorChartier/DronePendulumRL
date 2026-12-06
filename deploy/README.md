# Deploying the geometric controller on the PX4 drone

Runs `controllers/tracking_3d.py`'s geometric tracker on the real drone. OptiTrack
Motive provides the pose; PX4 provides the gyro rates and runs its own rate controller
on our thrust and body-rate commands.

```
Motive (NatNet) ──► natnet.py ─► state.py ─► core.py: geometric.py + safety.py ─► px4_link.py ──► PX4
     pose, 120+ Hz          velocity, rates    50 Hz, rate compensation off      SET_ATTITUDE_TARGET
                                     ▲                                          (thrust 0–1 + FRD rates)
                                     └──────────── PX4 ATTITUDE (gyro) ◄────────────────┘
```

The code is **Python 3.6 with numpy and pymavlink only**, so it runs on the VOXL 2 as
it is. It doesn't import `drone_pendulum`: `geometric.py` and `trajectories.py` are
ports, and `tests/test_deploy.py` checks they match the originals to float precision.

## Status

What's tested:
- **Against the original code:** the control law and trajectories match.
- **Real sockets:** the NatNet client against a fake Motive server, and the PX4 link
  against a fake PX4 (pymavlink).
- **Software in the loop:** `DeployCore` flying the MuJoCo CAD drone, with simulated
  mocap and a PX4 stand-in. It holds hover within 2 cm, tracks a 0.3 m circle within
  5 cm, and aborts correctly when mocap drops out.

**Nothing has been tested on hardware or against a real Motive stream yet.** The NatNet
parser follows the protocol layout but has only seen synthetic packets.

## How it behaves

- **Engaging:** the pilot engages by switching PX4 to OFFBOARD on the RC transmitter
  while armed. The current position becomes the origin. The drone hovers there for
  `hold_s`, then the trajectory starts.
- **Disengaging:** switching out of OFFBOARD disengages at once.
- **Before engaging:** it streams a hover setpoint at the current position, because
  PX4 only accepts OFFBOARD while setpoints are already arriving.
- **No arming or mode changes:** it never arms the drone or changes PX4's mode.
- **Safety:**
  - **Outside the fence** (`fence_min` / `fence_max`, relative to the origin): it holds
    at the nearest point inside.
  - **Abort** (mocap older than 300 ms, rigid body lost, or tilt over 35°): it
    levels the drone using PX4's attitude for 0.5 s, then stops sending setpoints so
    PX4's offboard-loss failsafe (`COM_OBL_RC_ACT`) takes over. An abort stays latched
    until the pilot leaves OFFBOARD.
  - **Ctrl+C:** stops sending, which triggers the same failsafe.
  - **Every change is announced.** Each change of state prints a banner the moment it
    happens: ABORT in red with a terminal bell, HOLD and warnings in yellow. It gives
    the cause with the measured value and the limit (for example "newest mocap pose is
    450 ms old (limit 300 ms)"), what the code is doing, and what the pilot should do.
    Each event is also written, with its time, to `deploy_<time>_events.txt` beside the
    CSV log, and the run ends with a count of aborts and holds.
- **Thrust conversion:** normalized throttle = `hover_throttle × T / (m g)`, clipped to
  `[min_throttle, max_throttle]`. The defaults are 0.05 to 1.0: there's no upper cap,
  because the drone has only about 1.8× hover thrust (about 8.2 N to hover out of 15 N
  at the URDF mass of 0.83 kg), and it needs all of it for corrections. This assumes PX4's thrust curve is linearised
  (`THR_MDL_FAC`); check the hover throttle in flight.
- **Frames:**
  - The world is z-up with yaw 0 along Motive's +x.
  - The body frame is FLU (x forward, y left, z up). Rates sent to PX4 are FRD:
    `(p, −q, −r)`.
  - Create the rigid body in Motive with the drone level and facing Motive's +x. If it
    isn't facing +x, set `yaw_offset_deg`.

## Cage setup

1. **Network:** the Motive PC streams on its WiFi (`192.168.1.7` on `192.168.1.x`).
   The VOXL must join that same network; its camera Ethernet (`169.254.x.x`) is not
   reachable.
2. **Motive:**
   - Streaming on, with Local Interface set to `192.168.1.7`, and the up axis Z (or set
     `"up_axis": "y"`).
   - Transmission multicast (or unicast, with `"multicast": false`).
   - Note the drone rigid body's Streaming ID.
3. **VOXL:** turn on local MAVLink for onboard apps. In
   `/etc/modalai/voxl-vision-hub.conf`, set `"en_localhost_mavlink_udp": true`, then run
   `systemctl restart voxl-vision-hub`. The default `udpin:127.0.0.1:14551` (localhost only) assumes this.
4. **PX4 (QGroundControl):**
   - Read `MPC_THR_HOVER`, `COM_OF_LOSS_T` and `COM_OBL_RC_ACT`.
   - Map the OFFBOARD and kill switches.
   - Fly Position mode with the payload attached first.
5. **Config:** copy `config.example.json` to `deploy/cage.json` and fill in
   `rigid_body_id`, `mass_kg` (weighed, with the payload) and `hover_throttle`. The run
   loop refuses to start until these are set.

## Bring-up, in order

```bash
python3 -m deploy.run check-mocap --config deploy/cage.json       # see the rigid body
python3 -m deploy.run check-px4   --config deploy/cage.json       # heartbeat, attitude, gyro
python3 -m deploy.run record --config deploy/cage.json   # manual flight log (forwards mocap)
python3 -m deploy.run run --config deploy/cage.json --dry-run --engage-now   # props off, disarmed
python3 -m deploy.run run --config deploy/cage.json --send        # props off, then tethered
```

0. **Manual flight, recorded:** the pilot flies in manual mode while `record` logs
   mocap and PX4 telemetry at 100 Hz: attitude, gyro, PX4's thrust setpoint and the RC
   channels. It sends no setpoints. The log is then replayed offline through
   `state.py`, `safety.py` and the controller. That checks the frames (mocap versus PX4
   attitude), timing and mocap gaps, would-be safety triggers, the hover throttle, and
   that the commands it would have sent are sane, all before the controller flies.
1. **Dry run, disarmed:** move the drone by hand.
   - Displace it forward (+x): the commanded pitch rate `q` should go positive
     (nose up, to move back).
   - Displace it left (+y): the roll rate `p` should go positive (right side down).
   - At rest, throttle should read `hover_throttle`.
2. **Props off, `--send`:** arm, flip to OFFBOARD, and check each motor's response to
   tilting the drone by hand.
3. **Props on, tethered, `"name": "hover"`:** pilot ready on the switch.
4. **Then free hover**, then a slow `circle` (larger `period`) or `figure8`.

Logs: one CSV per run in `log_dir` (default `runs/deploy/`). It records every input and
output at 50 Hz.

## Mocap into PX4's estimator (on by default)

The cage has no VIO, so PX4's EKF2 has no position source of its own. `record` and
`run` therefore send each fresh, tracked mocap pose to PX4 as
`VISION_POSITION_ESTIMATE` at `px4.forward_hz` (default 50 Hz). This is what MAVROS
`vision_pose` does. Turn it off with `--no-forward-mocap` or `"forward_mocap": false`.
- **Why it's on by default:** it's what lets PX4's position mode, and a controlled Land
  on RC loss (`NAV_RCL_ACT = 3`, at `MPC_LAND_SPEED = 0.2 m/s`), work at all. Without
  it, PX4 can only do an uncontrolled Descend.
- **Frame:** NED, with North = Motive +X, so heading 0 means nose along +X.
- **Noise:** covariance is marked unknown, so EKF2 uses its `EKF2_EVP_NOISE` and
  `EKF2_EVA_NOISE` parameters.
- **Result:** PX4's position mode and position-based failsafes get a position source.
  `record` prints the gap between PX4's position estimate and mocap, as a check that
  the fusion is working.

Before relying on it:
- **PX4's estimator setup:** on this drone EKF2 already expects external vision
  (`EKF2_EV_CTRL = 15`, `EKF2_HGT_REF = 3`).
- **No second vision source:** on this drone `voxl-vision-hub`'s `en_vio` is now
  `false` (it was `true`, and was sending VIO odometry to PX4), so mocap is EKF2's only
  vision input. Keep it off for cage flights.
- **Delay:** tune `EKF2_EV_DELAY` by comparing PX4's and mocap's attitude.

## Not done yet

- The payload-aware controllers (MPC, Kalman filter) need the inner-loop model
  re-identified for PX4 first.
