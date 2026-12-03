"""Manages the simulation

Has the following responsibilities:
    - Initialize and reset the simulation.
    - Accept control commands.
    - Advance physics by the appropriate number of steps.
    - Return the current physical state.
"""

import mujoco
import numpy as np

from drone_pendulum.simulation.model import DronePendulumModel
from drone_pendulum.simulation.actuation import Actuation


class DronePendulumSimulator:
    """Manages the MuJoCo simulation and drone actuation."""

    def __init__(self, model_path: str, *, drone_body_name: str = "drone") -> None:
        """Load the MuJoCo model and initialize its actuation controller.

        Parameters
        ----------
        model_path : str
            MJCF scene path.
        drone_body_name : str
            Name of the drone body in the scene.

        Returns
        -------
        None
            Initializes the simulator.
        """
        self.drone_model = DronePendulumModel(model_path, drone_body_name=drone_body_name)
        self.actuation = Actuation(self.drone_model)

        self.model = self.drone_model.model
        self.data = self.drone_model.data
        self._renderer = None

    def reset(
        self,
        joint_positions: np.ndarray | None = None,
        joint_velocities: np.ndarray | None = None,
    ) -> None:
        """Reset physics data and optionally set both initial joint angles and rates.

        Parameters
        ----------
        joint_positions : numpy.ndarray, shape (2,), or None
            Initial angles in rad. Supply with joint_velocities.
        joint_velocities : numpy.ndarray, shape (2,), or None
            Initial rates in rad/s. Supply with joint_positions.

        Returns
        -------
        None
            Updates simulation data in place.
        """

        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        if joint_positions is not None or joint_velocities is not None:
            if joint_positions is None or joint_velocities is None:
                raise ValueError(
                    "Both joint_positions and joint_velocities must be provided."
                )

            self.drone_model.set_pendulum_state(
                joint_positions,
                joint_velocities,
            )

    def step(self, action: np.ndarray, n_substeps: int = 1) -> None:
        """Apply the normalized command and advance the requested number of physics steps.

        Parameters
        ----------
        action : numpy.ndarray, shape (4,)
            Normalized collective thrust and three body-rate commands.
        n_substeps : int
            Number of MuJoCo steps to take.

        Returns
        -------
        None
            Updates simulation data in place.
        """
        if n_substeps < 1:
            raise ValueError("n_substeps must be at least 1.")

        for _ in range(n_substeps):
            self.actuation.apply_action(action)
            mujoco.mj_step(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)

    def get_state(self) -> dict[str, np.ndarray]:
        """Collect the current physical state in arrays independent of the simulator.

        Returns
        -------
        dict[str, numpy.ndarray]
            World position and velocity (3,) each, quaternion (4,), body rates (3,), and
            joint angles and rates (2,) each.
        """
        return {
            "drone_position": self.drone_model.get_drone_position(),
            "drone_orientation": self.drone_model.get_drone_orientation(),
            "drone_linear_velocity": self.drone_model.get_drone_linear_velocity(),
            "drone_angular_velocity": self.drone_model.get_drone_angular_velocity(
                frame="body"
            ),
            "joint_positions": self.drone_model.get_joint_positions(),
            "joint_velocities": self.drone_model.get_joint_velocities(),
        }

    def render(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Render the current state and reuse the renderer after its first call.

        Parameters
        ----------
        width : int
            Frame width in pixels when creating the renderer.
        height : int
            Frame height in pixels when creating the renderer.

        Returns
        -------
        numpy.ndarray, uint8, shape (H, W, 3)
            RGB frame at the cached renderer's dimensions.
        """
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data)
        return self._renderer.render().copy()

    def close(self) -> None:
        """Release the cached renderer if one exists.

        Returns
        -------
        None
            Closes resources in place.
        """
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
