"""Generate valid variable-length prefixes from the canonical UnifiedHWLRSim for MBRL."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from unified.sim import (
    ACTION_LOWER,
    ACTION_UPPER,
    CONTROL_DT,
    NOM_M2,
    UnifiedHWLRSim,
    norm_to_phys,
)

STATE_NAMES = (
    "roll", "pitch", "cos_yaw", "sin_yaw",
    "vx", "vy", "vz",
    "p", "q", "r",
    "theta1", "theta2", "omega1", "omega2",
)
DRONE_STATE_NAMES = STATE_NAMES[:10]
ACTION_NAMES = ("thrust", "p_des", "q_des", "r_des")
DRONE_STATE_SIZE = 10
FULL_STATE_SIZE = 14
TRAJECTORY_STEPS = 29

# Initial sampling bounds (exact match to startingConfigs / state_bounds.py)
INITIAL_XY_BOUNDS_M = (-1.0, 1.0)
INITIAL_HEIGHT_M = 5.0
MIN_ALTITUDE_M = 0.7
ROLL_PITCH_BOUNDS_DEG = (-30.0, 30.0)
LINEAR_VELOCITY_BOUNDS_M_S = (-1.0, 1.0)
BODY_RATE_BOUNDS_DEG_S = (-60.0, 60.0)
JOINT_ANGLE_LOWER_DEG = (-50.0, -120.0)
JOINT_ANGLE_UPPER_DEG = (50.0, 120.0)
JOINT_RATE_BOUNDS_DEG_S = (-60.0, 60.0)

STATE_LIMITS = np.array([
    *[2 * np.deg2rad(30.0)] * 2, 1.01, 1.01,
    *[2 * 1.0] * 3,
    *[2 * np.deg2rad(60.0)] * 3,
    np.deg2rad(100.0), np.deg2rad(240.0),
    20.0, 20.0,
], dtype=np.float32)
XY_LIMIT = 2.0
INIT_PENDING_PHYS = norm_to_phys(np.zeros(4)).astype(np.float32)  # [7.5, 0, 0, 0]

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "checkpoints" / "mbrl_hw_prefixes.npz"


def _within_bounds(sim: UnifiedHWLRSim, obs: np.ndarray) -> bool:
    pos = sim.data.qpos[:3]
    return bool(
        abs(pos[0]) <= XY_LIMIT
        and abs(pos[1]) <= XY_LIMIT
        and MIN_ALTITUDE_M <= pos[2] <= 2.0 * INITIAL_HEIGHT_M
        and np.all(np.isfinite(obs))
        and np.all(np.abs(obs) <= STATE_LIMITS)
    )


def _sample_reset(sim: UnifiedHWLRSim, rng: np.random.Generator) -> None:
    x, y = rng.uniform(*INITIAL_XY_BOUNDS_M, size=2)
    roll, pitch = np.deg2rad(rng.uniform(*ROLL_PITCH_BOUNDS_DEG, size=2))
    yaw = float(rng.uniform(0.0, 2.0 * np.pi))
    vel = rng.uniform(*LINEAR_VELOCITY_BOUNDS_M_S, size=3)
    omega = np.deg2rad(rng.uniform(*BODY_RATE_BOUNDS_DEG_S, size=3))
    theta = np.deg2rad([
        rng.uniform(JOINT_ANGLE_LOWER_DEG[0], JOINT_ANGLE_UPPER_DEG[0]),
        rng.uniform(JOINT_ANGLE_LOWER_DEG[1], JOINT_ANGLE_UPPER_DEG[1]),
    ])
    theta_dot = np.deg2rad(rng.uniform(*JOINT_RATE_BOUNDS_DEG_S, size=2))
    sim.reset_state(
        pos=(x, y, INITIAL_HEIGHT_M),
        euler_zyx=(roll, pitch, yaw),
        vel=vel,
        omega_body=omega,
        theta=theta,
        theta_dot=theta_dot,
        m2_kg=NOM_M2,
    )


def _collect_chunk(job: tuple[int, int]):
    attempts, seed = job
    rng = np.random.default_rng(seed)
    sim = UnifiedHWLRSim(latency_steps=1)
    hover = np.array([sim.hover_thrust, 0.0, 0.0, 0.0], dtype=np.float64)
    scale = (ACTION_UPPER - ACTION_LOWER) * 0.5

    states, commands, lengths = [], [], []
    for _ in range(attempts):
        _sample_reset(sim, rng)
        start = sim.mbrl_obs()
        if not _within_bounds(sim, start):
            continue

        # 60% white-noise uniform excitation, 40% smooth AR(1) correlated commands around hover
        correlated = bool(rng.random() < 0.40)
        if correlated:
            a_curr = np.clip(hover + rng.normal(0.0, [2.5, 0.6, 0.6, 0.3]), ACTION_LOWER, ACTION_UPPER)
            alpha = float(rng.uniform(0.55, 0.90))
            step_sigma = np.array([1.2, 0.35, 0.35, 0.20])

        length = 0
        for _step in range(TRAJECTORY_STEPS):
            if correlated:
                target = hover + rng.normal(0.0, [2.0, 0.5, 0.5, 0.25])
                a_curr = np.clip(alpha * a_curr + (1.0 - alpha) * target + rng.normal(0.0, step_sigma), ACTION_LOWER, ACTION_UPPER)
                act = a_curr.astype(np.float32)
            else:
                act = rng.uniform(ACTION_LOWER, ACTION_UPPER).astype(np.float32)

            sim.step_phys(act)
            obs = sim.mbrl_obs()
            if not _within_bounds(sim, obs):
                break
            if length == 0:
                states.append(start)
            states.append(obs)
            commands.append(act)
            length += 1
        if length:
            lengths.append(length)

    return (
        np.asarray(states, dtype=np.float32).reshape(-1, FULL_STATE_SIZE),
        np.asarray(commands, dtype=np.float32).reshape(-1, 4),
        np.asarray(lengths, dtype=np.int32),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--train", type=int, default=200_000)
    p.add_argument("--validation", type=int, default=20_000)
    p.add_argument("--test", type=int, default=20_000)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    t0 = time.perf_counter()
    data = dict(
        state_names=np.array(STATE_NAMES),
        action_names=np.array(ACTION_NAMES),
        control_dt=np.array(CONTROL_DT),
        init_pending_phys=INIT_PENDING_PHYS,
    )
    seeds = np.random.default_rng(42)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ("train", "validation", "test"):
            count = getattr(args, split)
            jobs = [(min(1000, count - i), int(seeds.integers(2**63))) for i in range(0, count, 1000)]
            chunks = list(pool.map(_collect_chunk, jobs))
            for field, arrays in zip(("states", "actions", "lengths"), zip(*chunks)):
                data[f"{split}_{field}"] = np.concatenate(arrays)
            lengths = data[f"{split}_lengths"]
            print(
                f"  [{split:10s}] {count:6d} resets -> {len(lengths):6d} prefixes, "
                f"{int(lengths.sum()):7d} transitions (mean len {lengths.mean():.1f})",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **data)
    print(f"Saved {args.output} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
