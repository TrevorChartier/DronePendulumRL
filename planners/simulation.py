"""MuJoCo episode loop shared by the planner viewer and headless evaluation."""

from collections import deque
from contextlib import nullcontext
import math
import time

import mujoco
import numpy as np
import torch

from drone_pendulum.controllers.trajectories import Figure8

from planners.RandomShooting.planner import RandomShooting
from models.SimpleModel.generate_data import (
    ACTION_LOWER, ACTION_UPPER, CONTROL_DT, FULL_STATE_SIZE, observation, reset_pose,
)
from drone_pendulum.envs.registration import STARLING_MODEL_PATH
from drone_pendulum.simulation.ideal_rate_simulator import IdealRateSimulator
from scripts.run_ideal_rate import open_viewer


START_HEIGHT_M = 1.0


def figure8():
    return Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0)


def reference_horizon(trajectory, time, dt, steps, device):
    # Endpoint position/velocity and interval-average acceleration (Simpson's rule).
    previous = trajectory.sample(time)
    samples = []
    for step in range(steps):
        midpoint = trajectory.sample(time + (step + 0.5) * dt)
        endpoint = trajectory.sample(time + (step + 1) * dt)
        acceleration = (previous.acc + 4 * midpoint.acc + endpoint.acc) / 6
        samples.append((endpoint.pos, endpoint.vel, acceleration))
        previous = endpoint
    return torch.as_tensor(np.asarray(samples), dtype=torch.float32, device=device)


def make_simulator():
    """Load the same 3D Starling scene with floor used for model training.

    Returns
    -------
    IdealRateSimulator
        Fresh physics simulator.
    """
    scene = STARLING_MODEL_PATH.with_name("starling2max_pendulum_floor.xml")
    return IdealRateSimulator(str(scene), drone_body_name="starling2max")


def run_episode(sim, seed, predictor=None, config=None, duration=None, render=False,
                record=True, *, reset=reset_pose, planner_factory=RandomShooting,
                start_height=START_HEIGHT_M, first_command=None, observe_tick=None, trajectory=None):
    """Run from a seeded reset until floor contact, a time limit, or viewer closure.

    Parameters
    ----------
    sim : IdealRateSimulator
        Simulation to reset and advance.
    seed : int
        Seed controlling initial state and action candidate sampling.
    predictor : Predictor or None
        Learned dynamics. None applies constant hover thrust.
    config : PlannerConfig or None
        Random-shooting parameters, required with a predictor.
    duration : float or None
        Maximum simulated seconds, or None to continue until crash or viewer closure.
    render : bool
        Open the tracking viewer and pace simulation in real time.
    record : bool
        Store complete traces when true, or keep only the initial and final state.
    reset : Callable[[IdealRateSimulator, numpy.random.Generator], None]
        Initializes the episode pose and velocities before the planner sets its starting altitude.
    planner_factory : type
        Planner constructor with the same interface as RandomShooting.

    Returns
    -------
    dict
        States (N+1, 11), positions (N+1, 3), actions (N, 4), selected predictions
        (N, 11), planning times (N,), and an episode outcome string.
    """
    if trajectory is None:
        reset(sim, np.random.default_rng(seed))
    else:
        mujoco.mj_resetData(sim.model, sim.data)
        sim.data.qvel[:] = 0
    qpos_start = sim.model.jnt_qposadr[sim.drone_model.drone_free_id]
    if start_height is not None:
        sim.data.qpos[qpos_start + 2] = start_height
    mujoco.mj_forward(sim.model, sim.data)
    dt = sim.model.opt.timestep
    substeps = round(CONTROL_DT / dt)
    if substeps < 1 or not math.isclose(substeps * dt, CONTROL_DT):
        raise ValueError("The control interval must be a multiple of the physics timestep.")
    if predictor is not None and not math.isclose(predictor.dt, CONTROL_DT):
        raise ValueError("Checkpoint and simulator control intervals differ.")
    hover_thrust = sim.drone_model.total_mass * -sim.model.opt.gravity[2]
    hover = np.array([hover_thrust, 0, 0, 0], dtype=np.float32)
    planner = None if predictor is None else planner_factory(
        predictor, config, hover_thrust, np.asarray(ACTION_LOWER), np.asarray(ACTION_UPPER), seed,
    )
    k = 1 if predictor is None else predictor.k
    states = [observation(sim)]
    positions = [sim.drone_model.get_drone_position()]
    target_position = positions[0]
    current_position = target_position
    state_history = deque((states[0],), maxlen=k)
    action_history = deque(maxlen=k - 1)
    if getattr(predictor, "pad_initial_history", False):
        # Match the reset padding used by the valid-prefix training windows.
        state_history.extend([states[0]] * (k - 1))
        action_history.extend([np.zeros_like(hover)] * (k - 1))
    actions, predictions, planning_ms, planned_cost, times = [], [], [], [], [0.0]
    floor = sim.model.geom("floor").id
    max_steps = math.ceil(duration / CONTROL_DT) if duration is not None else math.inf
    outcome = "time_limit"
    steps = 0
    pending_commands = deque()
    last_action = hover

    with open_viewer(sim) if render else nullcontext() as viewer:
        while steps < max_steps:
            if viewer is not None and not viewer.is_running():
                outcome = "viewer_closed"
                break
            started = time.monotonic()
            prediction = np.full(FULL_STATE_SIZE, np.nan, dtype=np.float32)
            elapsed = cost = np.nan
            command = hover
            if steps == 0 and first_command is not None:
                command = np.asarray(first_command, dtype=np.float32)
            elif pending_commands:
                command = pending_commands.popleft()
            elif planner is not None and len(state_history) == k:
                before = time.perf_counter()
                tracking = {}
                if trajectory is not None:
                    tracking["reference"] = reference_horizon(
                        trajectory, sim.data.time, predictor.dt, config.horizon, predictor.device)
                command, estimate, cost = planner.plan(
                    np.stack(state_history)[:, :predictor.input_size],
                    np.asarray(action_history, dtype=np.float32).reshape(k - 1, 4),
                    last_action,
                    current_position,
                    target_position, **tracking,
                )
                if getattr(planner, "execution_steps", 1) > 1:
                    pending_commands.extend(planner.previous[1:planner.execution_steps].cpu().numpy())
                elapsed = (time.perf_counter() - before) * 1000
                prediction[:len(estimate)] = estimate
            for _ in range(substeps):
                with viewer.lock() if viewer is not None else nullcontext():
                    previous_time = sim.data.time
                    sim.step(command)
                    collided = any(floor in (contact.geom1, contact.geom2) for contact in sim.data.contact)
                    invalid = (not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all()
                               or not math.isclose(sim.data.time, previous_time + dt, abs_tol=1e-9))
                    if observe_tick is not None and not invalid:
                        observe_tick(sim)
                if collided or invalid:
                    outcome = "invalid_state" if invalid else "floor_contact"
                    break
            state = observation(sim)
            current_position = sim.drone_model.get_drone_position()
            if record:
                states.append(state)
                positions.append(current_position)
                times.append(float(sim.data.time))
                actions.append(command)
                predictions.append(prediction)
                planning_ms.append(elapsed)
                planned_cost.append(cost)
            steps += 1
            last_action = command
            state_history.append(state)
            action_history.append(command)
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0, CONTROL_DT - (time.monotonic() - started)))
            if collided or invalid:
                break

    if not record and steps:
        states.append(state)
        positions.append(current_position)
        times.append(float(sim.data.time))

    return {
        "seed": seed, "outcome": outcome, "time": np.array(times), "state": np.stack(states),
        "position": np.stack(positions), "action": np.asarray(actions).reshape(-1, 4),
        "prediction": np.asarray(predictions).reshape(-1, FULL_STATE_SIZE), "planning_ms": np.array(planning_ms),
        "planned_cost": np.array(planned_cost), "hover_thrust": hover_thrust,
    }
