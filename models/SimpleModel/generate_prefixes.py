"""Collect complete control transitions preceding the first out-of-bounds physics tick."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from models.AdvancedModel.generate_data import ACTION_NAMES, TRAJECTORY_STEPS, advance
from models.AdvancedModel2.bounds import within_bounds
from models.SimpleModel.generate_data import (
    ACTION_LOWER, ACTION_UPPER, CONTROL_DT, STATE_NAMES, IdealRateSimulator,
    STARLING_MODEL_PATH, observation, reset_pose,
)

DATA_PATH = Path("models/SimpleModel/runs/prefixes/data.npz")


def collect(job):
    attempts, seed = job
    rng = np.random.default_rng(seed)
    scene = STARLING_MODEL_PATH.with_name("starling2max_pendulum_floor.xml")
    sim = IdealRateSimulator(str(scene), drone_body_name="starling2max")
    ticks = round(CONTROL_DT / sim.model.opt.timestep)
    if not np.isclose(ticks * sim.model.opt.timestep, CONTROL_DT):
        raise ValueError("Control period must be a whole number of physics ticks.")
    states, commands, lengths = [], [], []
    for _ in range(attempts):
        reset_pose(sim, rng)
        if not within_bounds(sim):
            continue
        start = observation(sim)
        length = 0
        for step in range(TRAJECTORY_STEPS):
            action = rng.uniform(ACTION_LOWER, ACTION_UPPER).astype(np.float32)
            if (not advance(sim, action, ticks, within_bounds)
                    or not np.isclose(sim.data.time, (step + 1) * CONTROL_DT, atol=1e-9, rtol=0)):
                break
            if length == 0:
                states.append(start)
            states.append(observation(sim))
            commands.append(action)
            length += 1
        if length:
            lengths.append(length)
    return (np.asarray(states, np.float32).reshape(-1, len(STATE_NAMES)),
            np.asarray(commands, np.float32).reshape(-1, len(ACTION_NAMES)),
            np.asarray(lengths, np.int32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_PATH)
    parser.add_argument("--train", type=int, default=250000)
    parser.add_argument("--validation", type=int, default=25000)
    parser.add_argument("--test", type=int, default=25000)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if min(args.train, args.validation, args.test, args.workers) < 1:
        parser.error("Counts must be positive")
    data = dict(state_names=STATE_NAMES, action_names=ACTION_NAMES, control_dt=CONTROL_DT)
    seeds = np.random.default_rng(42)
    with ProcessPoolExecutor(args.workers) as pool:
        for split in ("train", "validation", "test"):
            count = getattr(args, split)
            jobs = [(min(1000, count - i), int(seeds.integers(2**63))) for i in range(0, count, 1000)]
            chunks = list(pool.map(collect, jobs))
            for field, arrays in zip(("states", "actions", "lengths"), zip(*chunks)):
                data[f"{split}_{field}"] = np.concatenate(arrays)
            lengths = data[f"{split}_lengths"]
            data[f"{split}_attempts"] = count
            print(split, count, "resets,", len(lengths), "usable prefixes,", lengths.sum(), "transitions", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **data)


if __name__ == "__main__":
    main()
