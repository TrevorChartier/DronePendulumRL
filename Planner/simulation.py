"""MuJoCo episode loop shared by the planner viewer and headless evaluation."""

from collections import deque
from contextlib import nullcontext
import math
import time

import mujoco
import numpy as np

from Planner.planner import RandomShooting
from SimpleModel.generate_data import (
    BODY_RATE_BOUNDS_DEG_S, CONTROL_DT, THRUST_HOVER_FACTOR_BOUNDS, observation, reset_pose,
)
from drone_pendulum.envs.registration import STARLING_MODEL_PATH
from drone_pendulum.simulation.ideal_rate_simulator import IdealRateSimulator
from scripts.run_ideal_rate import open_viewer


START_HEIGHT_M = 1.0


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
                record=True, *, reset=reset_pose, planner_factory=RandomShooting):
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
    reset(sim, np.random.default_rng(seed))
    qpos_start = sim.model.jnt_qposadr[sim.drone_model.drone_free_id]
    sim.data.qpos[qpos_start + 2] = START_HEIGHT_M
    mujoco.mj_forward(sim.model, sim.data)
    dt = sim.model.opt.timestep
    substeps = round(CONTROL_DT / dt)
    if substeps < 1 or not math.isclose(substeps * dt, CONTROL_DT):
        raise ValueError("The control interval must be a multiple of the physics timestep.")
    if predictor is not None and not math.isclose(predictor.dt, CONTROL_DT):
        raise ValueError("Checkpoint and simulator control intervals differ.")
    hover_thrust = sim.drone_model.total_mass * -sim.model.opt.gravity[2]
    hover = np.array([hover_thrust, 0, 0, 0], dtype=np.float32)
    bounds = np.column_stack((
        hover_thrust * np.asarray(THRUST_HOVER_FACTOR_BOUNDS),
        np.repeat(np.deg2rad(BODY_RATE_BOUNDS_DEG_S)[:, None], 3, axis=1),
    ))
    planner = None if predictor is None else planner_factory(predictor, config, hover_thrust, *bounds, seed)
    k = 1 if predictor is None else predictor.k
    states = [observation(sim)]
    positions = [sim.drone_model.get_drone_position()]
    target_position = positions[0]
    current_position = target_position
    state_history = deque((states[0],), maxlen=k)
    action_history = deque(maxlen=k - 1)
    actions, predictions, planning_ms, planned_cost, times = [], [], [], [], [0.0]
    floor = sim.model.geom("floor").id
    max_steps = math.ceil(duration / CONTROL_DT) if duration is not None else math.inf
    outcome = "time_limit"
    steps = 0
    last_action = hover

    with open_viewer(sim) if render else nullcontext() as viewer:
        while steps < max_steps:
            if viewer is not None and not viewer.is_running():
                outcome = "viewer_closed"
                break
            started = time.monotonic()
            prediction = np.full(11, np.nan, dtype=np.float32)
            elapsed = cost = np.nan
            command = hover
            if planner is not None and len(state_history) == k:
                before = time.perf_counter()
                command, estimate, cost = planner.plan(
                    np.stack(state_history)[:, :predictor.input_size],
                    np.asarray(action_history, dtype=np.float32).reshape(k - 1, 4),
                    last_action,
                    current_position,
                    target_position,
                )
                elapsed = (time.perf_counter() - before) * 1000
                prediction[:len(estimate)] = estimate
            for _ in range(substeps):
                with viewer.lock() if viewer is not None else nullcontext():
                    sim.step(command)
                    collided = any(floor in (contact.geom1, contact.geom2) for contact in sim.data.contact)
                    invalid = not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all()
                if collided or invalid:
                    outcome = "floor_contact" if collided else "invalid_state"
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
        "prediction": np.asarray(predictions).reshape(-1, 11), "planning_ms": np.array(planning_ms),
        "planned_cost": np.array(planned_cost), "hover_thrust": hover_thrust,
    }
