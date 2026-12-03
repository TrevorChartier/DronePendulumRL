"""Generate independent Starling transitions and held-out action rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import mujoco
import numpy as np

from drone_pendulum.envs.registration import STARLING_MODEL_PATH
from drone_pendulum.simulation.ideal_rate_simulator import IdealRateSimulator


if __package__:
    from . import state_bounds
else:
    import state_bounds

CONTROL_DT = state_bounds.CONTROL_DT
DRONE_STATE_NAMES = state_bounds.DRONE_STATE_NAMES
DRONE_STATE_SIZE = state_bounds.DRONE_STATE_SIZE
FULL_STATE_SIZE = state_bounds.FULL_STATE_SIZE
STATE_NAMES = state_bounds.STATE_NAMES
MIN_ALTITUDE_M = state_bounds.MIN_ALTITUDE_M
ACTION_LOWER = state_bounds.ACTION_LOWER
ACTION_UPPER = state_bounds.ACTION_UPPER


def reset_pose(sim, rng):
    """Reset the simulator to a sampled flight pose and recompute its derived state.

    Parameters
    ----------
    sim : IdealRateSimulator
        Simulator to reset.
    rng : numpy.random.Generator
        Source of pose and velocity samples.

    Returns
    -------
    None
        Updates the simulator in place.
    """
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data)
    drone = sim.drone_model
    qpos_start = model.jnt_qposadr[drone.drone_free_id]
    dof_start = drone.drone_dof_adr
    data.qpos[qpos_start:qpos_start + 3] = (*rng.uniform(*state_bounds.INITIAL_XY_BOUNDS_M, size=2), state_bounds.INITIAL_HEIGHT_M)
    roll, pitch = np.deg2rad(rng.uniform(*state_bounds.ROLL_PITCH_BOUNDS_DEG, size=2))
    yaw = rng.uniform(*state_bounds.YAW_BOUNDS_RAD)
    r, p, y = roll / 2, pitch / 2, yaw / 2
    cr, cp, cy = np.cos([r, p, y])
    sr, sp, sy = np.sin([r, p, y])
    data.qpos[qpos_start + 3:qpos_start + 7] = [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
    data.qvel[dof_start:dof_start + 3] = rng.uniform(*state_bounds.LINEAR_VELOCITY_BOUNDS_M_S, size=3)
    data.qvel[dof_start + 3:dof_start + 6] = np.deg2rad(
        rng.uniform(*state_bounds.BODY_RATE_BOUNDS_DEG_S, size=3)
    )
    data.qpos[[drone.joint1_qpos_adr, drone.joint2_qpos_adr]] = np.deg2rad(
        rng.uniform(state_bounds.JOINT_ANGLE_LOWER_DEG, state_bounds.JOINT_ANGLE_UPPER_DEG)
    )
    data.qvel[[drone.joint1_dof_adr, drone.joint2_dof_adr]] = np.deg2rad(
        rng.uniform(*state_bounds.JOINT_RATE_BOUNDS_DEG_S, size=2)
    )
    mujoco.mj_forward(model, data)


def observation(sim):
    """Encode the current drone and pendulum state in STATE_NAMES order.

    Parameters
    ----------
    sim : IdealRateSimulator
        Simulator to read.

    Returns
    -------
    numpy.ndarray, float32, shape (14,)
        Roll, pitch, cosine and sine of yaw, world velocity, body rates, and two joint
        angles and rates.
    """
    drone = sim.drone_model
    rot = sim.data.xmat[drone.drone_id].reshape(3, 3)
    roll = math.atan2(rot[2, 1], rot[2, 2])
    pitch = math.atan2(-rot[2, 0], math.hypot(rot[0, 0], rot[1, 0]))
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    return np.array([
        roll, pitch, math.cos(yaw), math.sin(yaw),
        *drone.get_drone_linear_velocity(),
        *drone.get_drone_angular_velocity(frame="body"),
        *drone.get_joint_positions(), *drone.get_joint_velocities(),
    ], dtype=np.float32)


def generate_chunk(job):
    """Simulate independently reset trajectories under randomly sampled commands.

    Parameters
    ----------
    job : tuple[int, int, int]
        Trajectory count N, control steps L per trajectory, and random seed.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Float32 states of shape (N, L + 1, 11) and actions of shape (N, L, 4).
    """
    count, length, seed = job
    rng = np.random.default_rng(seed)
    scene = STARLING_MODEL_PATH.with_name("starling2max_pendulum_floor.xml")
    sim = IdealRateSimulator(str(scene), drone_body_name="starling2max")
    substeps = round(CONTROL_DT / sim.model.opt.timestep)
    if not math.isclose(substeps * sim.model.opt.timestep, CONTROL_DT):
        raise ValueError("Control interval must be a multiple of the physics timestep.")

    states = np.empty((count, length + 1, len(STATE_NAMES)), dtype=np.float32)
    actions = np.empty((count, length, 4), dtype=np.float32)
    index = rejected = 0
    while index < count:
        if rejected >= 10 * count:
            raise RuntimeError("Too many trajectories approached the floor or reset during simulation.")
        reset_pose(sim, rng)
        states[index, 0] = observation(sim)
        for step in range(length):
            actions[index, step] = rng.uniform(ACTION_LOWER, ACTION_UPPER)
            sim.step(actions[index, step], n_substeps=substeps)
            if (
                not math.isclose(sim.data.time, (step + 1) * CONTROL_DT, abs_tol=1e-9)
                or sim.data.xpos[sim.drone_model.drone_id, 2] < MIN_ALTITUDE_M
            ):
                rejected += 1
                break
            states[index, step + 1] = observation(sim)
        else:
            index += 1
    if not np.isfinite(states).all():
        raise RuntimeError("MuJoCo produced a non-finite observation.")
    return states, actions


def main():
    """Parse command-line settings and write training, validation, and test splits to a
    NumPy archive.

    Returns
    -------
    None
        Writes the dataset to the requested path.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/SimpleModel/runs/data.npz"))
    parser.add_argument("--train", type=int, default=250_000)
    parser.add_argument("--validation", type=int, default=15_000)
    parser.add_argument("--test", type=int, default=15_000)
    parser.add_argument("--rollouts", type=int, default=2048, help="Per held-out split")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train, args.validation, args.test, args.rollouts, args.workers) < 1:
        parser.error("Dataset sizes and worker count must be positive.")

    splits = (
        ("train", args.train, 1),
        ("validation", args.validation, 1),
        ("test", args.test, 1),
        ("validation_rollout", args.rollouts, 10),
        ("test_rollout", args.rollouts, 10),
    )
    rng = np.random.default_rng(args.seed)
    dataset = {"control_dt": CONTROL_DT, "state_names": STATE_NAMES}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, count, length in splits:
            sizes = [count // args.workers] * args.workers
            for index in range(count % args.workers):
                sizes[index] += 1
            jobs = [(size, length, int(rng.integers(2**63))) for size in sizes if size]
            results = list(pool.map(generate_chunk, jobs))
            dataset[f"{name}_states"] = np.concatenate([pair[0] for pair in results])
            dataset[f"{name}_actions"] = np.concatenate([pair[1] for pair in results])
            print(f"{name}: {count:,} samples × {length} steps", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **dataset)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
