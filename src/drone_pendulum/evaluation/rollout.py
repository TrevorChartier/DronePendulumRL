"""Run a controller in an env and record the trajectory (works for any Controller)."""

from dataclasses import dataclass, field

import numpy as np

from drone_pendulum.controllers.base import Controller


@dataclass
class Trajectory:
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))          # (T,)
    states: np.ndarray = field(default_factory=lambda: np.zeros((0, 10)))  # (T, 10)
    actions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (T, 2)
    rewards: np.ndarray = field(default_factory=lambda: np.zeros(0))     # (T,)
    terminated: bool = False

    @property
    def episode_return(self) -> float:
        """Sum all rewards recorded in the episode.

        Returns
        -------
        float
            Undiscounted episode return.
        """
        return float(np.sum(self.rewards))


def rollout(env, controller: Controller, seed: int | None = None, reset_options=None,
            disturbance=None) -> Trajectory:
    """Run one controller episode and record reset and step results. Apply the optional
    disturbance once when the simulation reaches its scheduled time.

    Parameters
    ----------
    env : gymnasium.Env
        Environment with time and state in its info dictionary and a disturbance-capable
        simulator if a push is requested.
    controller : Controller
        Controller to reset and step.
    seed : int or None
        Optional environment seed.
    reset_options : dict or None
        Options forwarded to env.reset.
    disturbance : tuple or None
        Optional (float time in s, str or int body identifier, array-like force with
        shape (2,), float duration in s).

    Returns
    -------
    Trajectory
        Times (T + 1,), states (T + 1, S), actions (T, A), rewards (T,), and termination
        flag for T steps.
    """
    obs, info = env.reset(seed=seed, options=reset_options)
    controller.reset()

    ts, xs, us, rs = [info["time"]], [info["state"]], [], []
    pushed = disturbance is None
    terminated = truncated = False

    while not (terminated or truncated):
        if not pushed and info["time"] >= disturbance[0]:
            env.unwrapped.sim.apply_disturbance(*disturbance[1:])
            pushed = True
        u = controller.act(obs, info)
        obs, r, terminated, truncated, info = env.step(u)
        ts.append(info["time"])
        xs.append(info["state"])
        us.append(u)
        rs.append(r)

    return Trajectory(
        t=np.array(ts), states=np.array(xs), actions=np.array(us),
        rewards=np.array(rs), terminated=terminated,
    )
