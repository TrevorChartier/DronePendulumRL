"""Run the Starling demo with a random command or a back-and-forth flight path."""

import argparse
from contextlib import contextmanager, nullcontext
import math
import threading
import time

import mujoco
import numpy as np

from drone_pendulum.envs.registration import STARLING_MODEL_PATH
from drone_pendulum.simulation.ideal_rate_simulator import IdealRateSimulator

SWEEP_AMPLITUDE = 1.5  # m
SWEEP_PERIOD = 3.6  # s
FLIGHT_ALTITUDE = 1.0  # m


@contextmanager
def open_viewer(sim: IdealRateSimulator):
    """Open a tracking viewer and wait for its render thread to release resources on exit.

    Parameters
    ----------
    sim : IdealRateSimulator
        Simulator displayed by the viewer.

    Returns
    -------
    ContextManager[mujoco.viewer.Handle]
        Context manager yielding the passive viewer.
    """
    from mujoco.viewer import launch_passive

    existing_threads = set(threading.enumerate())
    viewer = launch_passive(sim.model, sim.data)
    viewer_threads = [
        thread for thread in threading.enumerate()
        if thread.daemon and thread not in existing_threads
    ]
    try:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = sim.drone_model.drone_id
            viewer.cam.distance = 2.5
        yield viewer
    finally:
        viewer.close()
        # The passive viewer closes asynchronously. Let its render thread
        # destroy the GL context before GLFW's interpreter-exit cleanup.
        for thread in viewer_threads:
            thread.join()


def swing_command(sim: IdealRateSimulator) -> np.ndarray:
    """Compute a control command for tracking the sinusoidal path along world X.

    Parameters
    ----------
    sim : IdealRateSimulator
        Simulator supplying current time, pose, and velocity.

    Returns
    -------
    numpy.ndarray, shape (4,)
        Collective thrust in N followed by body rates in rad/s.
    """
    frequency = 2 * math.pi / SWEEP_PERIOD
    phase = frequency * sim.data.time
    target_x = -SWEEP_AMPLITUDE * math.cos(phase)
    target_vx = SWEEP_AMPLITUDE * frequency * math.sin(phase)

    model = sim.drone_model
    x, y, z = model.get_drone_position()
    vx, vy, vz = model.get_drone_linear_velocity()
    ax = -frequency**2 * target_x + 4.0 * (target_x - x) + 3.0 * (target_vx - vx)
    ay = -4.0 * y - 3.0 * vy
    az = max(-sim.model.opt.gravity[2] + 5.0 * (FLIGHT_ALTITUDE - z) - 4.0 * vz, 1.0)
    ax, ay = np.clip([ax, ay], -0.8 * az, 0.8 * az)

    rotation = sim.data.xmat[model.drone_id].reshape(3, 3)
    thrust_axis = rotation[:, 2]
    target_axis = np.array([ax, ay, az])
    target_axis /= np.linalg.norm(target_axis)
    world_rates = 10.0 * np.cross(thrust_axis, target_axis)
    world_rates[2] -= 4.0 * math.atan2(rotation[1, 0], rotation[0, 0])
    body_rates = np.clip(rotation.T @ world_rates, -5.0, 5.0)
    thrust = model.total_mass * az / max(thrust_axis[2], 0.5)
    return np.array([thrust, *body_rates])


def main() -> None:
    """Parse demo options and run the ideal-rate simulation for the requested duration.

    Returns
    -------
    None
        Prints the final state and optionally displays the viewer.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=60.0, help="Simulation seconds (default: 60)")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=True,
                        help="Open the MuJoCo viewer (default: on)")
    parser.add_argument("--backforth", action="store_true",
                        help="Fly back and forth along the pendulum's swing plane")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a positive finite number")

    scene_path = STARLING_MODEL_PATH
    if args.backforth:
        scene_path = scene_path.with_name("starling2max_pendulum_floor.xml")
    sim = IdealRateSimulator(str(scene_path), drone_body_name="starling2max")
    sim.reset()
    free_joint_start = sim.model.jnt_qposadr[sim.drone_model.drone_free_id]
    sim.data.qpos[free_joint_start + 2] = FLIGHT_ALTITUDE
    if args.backforth:
        sim.data.qpos[free_joint_start] = -SWEEP_AMPLITUDE
        sim.drone_model.set_pendulum_state(np.deg2rad([35.0, -20.0]), np.zeros(2))
    else:
        rng = np.random.default_rng()
        hover_thrust = sim.drone_model.total_mass * abs(sim.model.opt.gravity[2])
        thrust = hover_thrust * rng.uniform(0.95, 1.15)
        fixed_action = np.array([thrust, *rng.uniform(-0.35, 0.35, size=3)])
        print(f"Fixed command [T (N), p, q, r (rad/s)] = {fixed_action}", flush=True)
    mujoco.mj_forward(sim.model, sim.data)

    timestep = sim.model.opt.timestep
    with open_viewer(sim) if args.render else nullcontext() as viewer:
        for _ in range(math.ceil(args.duration / timestep)):
            if viewer is not None and not viewer.is_running():
                break
            tick_start = time.monotonic()
            with viewer.lock() if viewer is not None else nullcontext():
                sim.step(swing_command(sim) if args.backforth else fixed_action)
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0.0, timestep - (time.monotonic() - tick_start)))

    print(f"Final state at {sim.data.time:.3f} s")
    for name, value in sim.get_state().items():
        print(f"  {name} = {value}")


if __name__ == "__main__":
    main()
