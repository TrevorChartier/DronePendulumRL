"""Generate independent 3D trajectories for the AdvancedModel history sweeps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import math
from pathlib import Path

import numpy as np

from models.SimpleModel.generate_data import (
    ACTION_LOWER,
    ACTION_UPPER,
    CONTROL_DT,
    STATE_NAMES,
    MIN_ALTITUDE_M,
    observation,
    reset_pose,
)
from drone_pendulum.envs.registration import STARLING_MODEL_PATH
from drone_pendulum.simulation.ideal_rate_simulator import IdealRateSimulator


HISTORY_LENGTHS = (1, 2, 5, 10, 20)
OBSERVED_NAMES = ("roll", "pitch", "cos_yaw", "sin_yaw", "vx", "vy", "vz")
ACTION_NAMES = ("thrust", "p_des", "q_des", "r_des")
ROLLOUT_STEPS = 10
TRAJECTORY_STEPS = max(HISTORY_LENGTHS) - 1 + ROLLOUT_STEPS


def advance(sim, action, substeps, check_state):
    if check_state is None:
        sim.step(action, n_substeps=substeps)
        return True
    for _ in range(substeps):
        sim.step(action)
        if not check_state(sim):
            return False
    return True


def generate_chunk(job, *, state_names=OBSERVED_NAMES, check_state=None, attempts_per_episode=10):
    """Generate complete trajectories, resampling episodes that approach the floor or reset.

    Parameters
    ----------
    job : tuple[int, int]
        Number N of trajectories to collect and random seed.
    state_names : tuple[str, ...]
        Ordered state fields to record from the simulator.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, int]
        Float32 states (N, 30, len(state_names)), actions (N, 29, 4), and rejected count.
    """
    count, seed = job
    rng = np.random.default_rng(seed)
    scene = STARLING_MODEL_PATH.with_name("starling2max_pendulum_floor.xml")
    sim = IdealRateSimulator(str(scene), drone_body_name="starling2max")
    substeps = round(CONTROL_DT / sim.model.opt.timestep)
    if not np.isclose(substeps * sim.model.opt.timestep, CONTROL_DT):
        raise ValueError("Control interval must be a multiple of the physics timestep.")

    states = np.empty((count, TRAJECTORY_STEPS + 1, len(state_names)), dtype=np.float32)
    actions = np.empty((count, TRAJECTORY_STEPS, len(ACTION_NAMES)), dtype=np.float32)
    indices = [STATE_NAMES.index(name) for name in state_names]
    index = rejected = 0
    while index < count:
        if rejected >= attempts_per_episode * count:
            raise RuntimeError(f"Rejected {rejected} trajectories and accepted {index} of {count} requested.")
        reset_pose(sim, rng)
        states[index, 0] = observation(sim)[indices]
        for step in range(TRAJECTORY_STEPS):
            actions[index, step] = rng.uniform(ACTION_LOWER, ACTION_UPPER)
            if (
                not advance(sim, actions[index, step], substeps, check_state)
                or not math.isclose(sim.data.time, (step + 1) * CONTROL_DT, abs_tol=1e-9)
                or sim.data.xpos[sim.drone_model.drone_id, 2] < MIN_ALTITUDE_M
            ):
                rejected += 1
                break
            states[index, step + 1] = observation(sim)[indices]
        else:
            index += 1
    if not np.isfinite(states).all():
        raise RuntimeError("MuJoCo produced a non-finite state.")
    return states, actions, rejected


def main(*, state_names=OBSERVED_NAMES, output=Path("models/AdvancedModel/runs/data.npz"), check_state=None):
    """Generate disjoint training, validation, and test episodes from the CLI settings.

    Parameters
    ----------
    state_names : tuple[str, ...]
        Ordered state fields to store per timestep.
    output : pathlib.Path
        Default dataset output path, overridable on the command line.

    Returns
    -------
    None
        Writes the dataset and its schema to a NumPy archive.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=output)
    parser.add_argument("--train", type=int, default=25000, help="Training episodes")
    parser.add_argument("--validation", type=int, default=2048, help="Validation episodes")
    parser.add_argument("--test", type=int, default=2048, help="Test episodes")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rejections-per-episode", type=int, default=10000 if check_state else 10)
    args = parser.parse_args()
    if min(args.train, args.validation, args.test, args.workers, args.max_rejections_per_episode) < 1:
        parser.error("Split sizes and worker count must be positive.")

    dataset = {
        "state_names": state_names, "action_names": ACTION_NAMES,
        "control_dt": CONTROL_DT, "history_lengths": HISTORY_LENGTHS,
        "rollout_steps": ROLLOUT_STEPS, "seed": args.seed,
    }
    if check_state is not None:
        dataset["checked_physics_step_bounds_v1"] = True
    seed_source = np.random.default_rng(args.seed)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ("train", "validation", "test"):
            count = getattr(args, split)
            size, remainder = divmod(count, args.workers)
            sizes = [size + (index < remainder) for index in range(args.workers)]
            jobs = [(size, int(seed_source.integers(2**63))) for size in sizes if size]
            results = list(pool.map(partial(generate_chunk, state_names=state_names, check_state=check_state,
                                            attempts_per_episode=args.max_rejections_per_episode), jobs))
            dataset[f"{split}_states"] = np.concatenate([result[0] for result in results])
            dataset[f"{split}_actions"] = np.concatenate([result[1] for result in results])
            print(f"{split}: {count:,} episodes, {sum(result[2] for result in results):,} rejected", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **dataset)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
