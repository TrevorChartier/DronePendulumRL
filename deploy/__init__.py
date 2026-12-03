"""Hardware deployment of the geometric tracking controller on a PX4 drone.

Self-contained on purpose: Python 3.6+ with numpy and pymavlink only, so it runs on the
VOXL 2 (Ubuntu 18.04, Python 3.6) without MuJoCo, gymnasium or scipy. It does not
import `drone_pendulum`; the control law in geometric.py is a port of
drone_pendulum.controllers.tracking_3d.TrackingController3D, checked against it by
tests/test_deploy.py.

Modules:
    geometric      control law: drone state -> collective thrust [N] + body rates
    trajectories   hover / circle / figure-8 / waypoints references
    natnet         OptiTrack Motive NatNet client (multicast or unicast)
    px4_link       MAVLink to PX4: telemetry in, SET_ATTITUDE_TARGET out
    state          mocap + gyro -> controller state (velocity filter, frames)
    safety         fence, tilt, stale-mocap watchdog
    core           one control step, hardware-free (unit-testable)
    run            command-line entry point: check-mocap, check-px4, run
"""
