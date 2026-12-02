"""Tests for the drone-only Kalman filter and the MPC running on it."""

import gymnasium as gym
import numpy as np
import pytest

import drone_pendulum  # noqa: F401  (registers envs)
from drone_pendulum.controllers.estimator_3d import (
    PendulumKalmanFilter, add_sensor_noise, measurement_from_obs)
from drone_pendulum.controllers.mpc_3d import LinearMPC3D, state_from_obs
from drone_pendulum.controllers.trajectories import Hover, make_trajectory
from drone_pendulum.envs.registration import CAD_MODEL_PATH, ENV_ID, MODEL_PATH

MODELS = {"original": MODEL_PATH, "cad": CAD_MODEL_PATH}


def make_env(model, steps=400):
    return gym.make(ENV_ID, episode_limit=steps, model_path=str(MODELS[model]))


@pytest.mark.parametrize("model", MODELS)
def test_joint_states_are_observable_from_drone_measurements(model):
    env = make_env(model, steps=1)
    env.reset(seed=0)
    kf = PendulumKalmanFilter.from_env(env)
    env.close()
    # The filter's own (deliberately conservative) uncertainty; realized errors in
    # closed loop are 0.1-0.5 deg. An unobservable joint would give a huge std here.
    std = kf.std()
    assert np.degrees(std[6:8]).max() < 2.0      # joint angles
    assert np.degrees(std[14:16]).max() < 20.0   # joint rates


@pytest.mark.parametrize("model", MODELS)
def test_filter_converges_to_true_joint_angles(model):
    """Hover from a random 10 deg swing; a filter fed only drone data must find it."""
    env = make_env(model, steps=200)
    ctrl = LinearMPC3D(env, Hover())
    kf = PendulumKalmanFilter(ctrl.A, ctrl.B, ctrl.c)
    obs, info = env.reset(seed=3)
    ctrl.reset(); kf.reset()
    u, errs = None, []
    for _ in range(200):
        kf.update(measurement_from_obs(obs), u)
        errs.append(np.abs(kf.x_hat[6:8] - state_from_obs(obs)[6:8]))
        u = ctrl.act(obs, info)
        obs, _, term, trunc, info = env.step(u)
    env.close()
    errs = np.degrees(np.array(errs))
    assert errs[0].max() > 2.0                 # it really started from a wrong guess
    assert errs[-25:].max() < 1.0              # converged within 3.5 s


def test_mpc_with_estimate_never_reads_joint_observations():
    env = make_env("original", steps=50)
    ctrl = LinearMPC3D(env, make_trajectory("circle", planar=False), estimate_pendulum=True)
    obs, info = env.reset(seed=0)
    ctrl.reset()
    for _ in range(50):
        blind = dict(obs)
        blind["pendulum_joint_pos"] = np.full(4, np.nan)
        blind["pendulum_joint_angular_velocities"] = np.full(2, np.nan)
        a = ctrl.act(blind, info)
        assert np.all(np.isfinite(a))
        obs, *_ = env.step(a)
    env.close()


@pytest.mark.parametrize("model", MODELS)
def test_mpc_with_estimate_tracks_with_sensor_noise(model):
    env = make_env(model)
    traj = make_trajectory("circle", planar=False)
    ctrl = LinearMPC3D(env, traj, estimate_pendulum=True)
    rng = np.random.default_rng(0)
    obs, info = env.reset(seed=0)
    ctrl.reset()
    errs, term = [], False
    while True:
        obs, _, term, trunc, info = env.step(ctrl.act(add_sensor_noise(obs, rng), info))
        errs.append(np.linalg.norm(obs["drone_position_delta"] - traj(ctrl.t).pos))
        if term or trunc:
            break
    env.close()
    assert not term
    assert np.sqrt(np.mean(np.square(errs[len(errs) // 4:]))) < 0.01


def test_damping_objective_on_estimate_damps_a_push():
    """Original model, 3 N push on the lower mass along the swing direction."""
    env = make_env("original", steps=500)
    ctrl = LinearMPC3D(env, Hover(), estimate_pendulum=True, objective="damping")
    sim = env.unwrapped.simulator
    link2, j1 = sim.model.body("link2").id, sim.model.joint("joint1").id
    obs, info = env.reset(seed=0)
    ctrl.reset()
    q = []
    for k in range(500):
        if k == 100:
            d = np.cross(sim.data.xaxis[j1], [0.0, 0.0, 1.0])
            sim.data.xfrc_applied[link2, :3] = 3.0 * d / np.linalg.norm(d)
        if k == 105:
            sim.data.xfrc_applied[link2, :3] = 0.0
        obs, _, term, trunc, info = env.step(ctrl.act(obs, info))
        q.append(np.degrees(np.abs(state_from_obs(obs)[6:8])).max())
        assert not term
    env.close()
    assert max(q[100:150]) > 20.0     # the push really swung it
    assert max(q[-100:]) < 1.0        # and it is damped within 8 s


def test_unknown_objective_rejected():
    env = make_env("original", steps=1)
    with pytest.raises(ValueError):
        LinearMPC3D(env, Hover(), objective="speed")
    env.close()
