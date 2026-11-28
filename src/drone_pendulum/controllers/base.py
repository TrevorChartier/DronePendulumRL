"""Common interface for every controller (classical baselines and RL policies).

Controllers receive both the environment observation and the info dict,
so they can use any additional state the environment exposes:

    obs, info = env.reset()
    controller.reset()
    while True:
        action = controller.act(obs, info)
        obs, r, term, trunc, info = env.step(action)
"""

from abc import ABC, abstractmethod

import numpy as np


class Controller(ABC):
    def reset(self) -> None:
        """Clear any internal controller state before a new episode.

        Returns
        -------
        None
            Implementations may update controller state in place.
        """

    @abstractmethod
    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        """Compute a normalized control action from the current observation and
        diagnostics.

        Parameters
        ----------
        obs : numpy.ndarray or dict
            Current environment observation in its declared observation space.
        info : dict
            Extra state and diagnostics supplied by the environment.

        Returns
        -------
        numpy.ndarray, shape (A,)
            Normalized action in [-1, 1], where A is the action dimension.
        """


class RandomController(Controller):
    def __init__(self, action_space):
        """Store the action space used to sample commands.

        Parameters
        ----------
        action_space : gymnasium.Space
            Environment action space.

        Returns
        -------
        None
            Initializes the controller.
        """
        self.action_space = action_space

    def act(self, obs, info):
        """Draw a random command from the stored action space.

        Parameters
        ----------
        obs : numpy.ndarray or dict
            Current observation, unused.
        info : dict
            Environment diagnostics, unused.

        Returns
        -------
        Sample from action_space
            Type and shape follow the stored space.
        """
        return self.action_space.sample()
