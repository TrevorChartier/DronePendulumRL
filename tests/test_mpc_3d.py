"""Tests for the 3D linear MPC (controllers/mpc_3d.py)."""

import gymnasium as gym
import numpy as np
import pytest

import drone_pendulum  # noqa: F401  (registers envs)
from drone_pendulum.controllers.mpc_3d import (
    NX, LinearMPC3D, _default_blocks, linearize_3d, state_from_obs)
from drone_pendulum.controllers.trajectories import Circle, Hover, make_trajectory
from drone_pendulum.envs.registration import CAD_MODEL_PATH, ENV_ID, MODEL_PATH

MODELS = {"original": MODEL_PATH, "cad": CAD_MODEL_PATH}


def make_env(model, steps=400):
    return gym.make(ENV_ID, episode_limit=steps, model_path=str(MODELS[model]))


def run(env, ctrl, traj):
    obs, info = env.reset(seed=0)
    ctrl.reset()
    errs, terminated = [], False
    while True:
        obs, _, terminated, trunc, info = env.step(ctrl.act(obs, info))
        errs.append(np.linalg.norm(obs["drone_position_delta"] - traj(ctrl.t).pos))
        if terminated or trunc:
            break
    env.close()
    settled = np.array(errs[len(errs) // 4:])
    return terminated, float(np.sqrt(np.mean(settled**2)))


def test_default_blocks_cover_horizon():
    for N in (5, 17, 40, 63):
        assert sum(_default_blocks(N)) == N
    assert _default_blocks(40) == [1, 1, 1, 1, 2, 2, 4, 4, 8, 8, 8]


@pytest.mark.parametrize("model", MODELS)
def test_linear_model_is_controllable_with_exact_kinematics(model):
    env = make_env(model, steps=1)
    env.reset(seed=0)
    A, B, c = linearize_3d(env)
    dt = env.unwrapped.control_dt
    env.close()
    # position integrates velocity over exactly one control step (not one substep less)
    np.testing.assert_allclose(np.diag(A[0:3, 8:11]), dt, rtol=1e-3)
    C = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(NX)])
    assert np.linalg.matrix_rank(C, tol=1e-9) == NX


def test_linearize_restores_env_state():
    env = make_env("original", steps=10)
    obs, _ = env.reset(seed=3)
    before = state_from_obs(obs)
    linearize_3d(env)
    obs2, *_ = env.step(np.zeros(4, dtype=np.float32))
    env.close()
    after = state_from_obs(obs2)
    assert np.allclose(after[6:8], before[6:8], atol=0.05)   # pendulum kept its start
    assert np.linalg.norm(after[0:3]) < 0.01


def test_one_step_prediction_matches_simulator():
    env = make_env("cad")
    traj = make_trajectory("circle", planar=False)
    ctrl = LinearMPC3D(env, traj, disturbance_gain=0.0)
    obs, info = env.reset(seed=0)
    ctrl.reset()
    errs = []
    for _ in range(200):
        x = state_from_obs(obs)
        u = ctrl.act(obs, info)
        obs, *_ = env.step(u)
        errs.append(state_from_obs(obs) - (ctrl.A @ x + ctrl.B @ u + ctrl.c))
    env.close()
    errs = np.abs(np.array(errs))
    assert errs[:, 0:3].max() < 5e-3    # m   (2 ms observation lag on pose only)
    assert errs[:, 8:11].max() < 5e-3   # m/s


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", ["hover", "circle", "figure8"])
def test_mpc_tracks(model, name):
    env = make_env(model)
    traj = Hover() if name == "hover" else make_trajectory(name, planar=False)
    terminated, rms = run(env, LinearMPC3D(env, traj), traj)
    assert not terminated
    assert rms < (0.01 if model == "original" else 0.005)


def test_mpc_respects_limits_on_aggressive_circle():
    """2 s lap at 0.5 m radius: the action limits bind and the QP path is exercised."""
    env = make_env("original", steps=500)
    traj = Circle(radius=0.5, period=2.0)
    ctrl = LinearMPC3D(env, traj)
    obs, info = env.reset(seed=0)
    ctrl.reset()
    constrained, terminated = 0, False
    for _ in range(500):
        a = ctrl.act(obs, info)
        assert np.all(np.abs(a) <= 1.0)
        constrained += ctrl.last_debug["constrained"]
        obs, _, terminated, trunc, info = env.step(a)
        if terminated:
            break
    env.close()
    assert constrained > 50
    assert not terminated
