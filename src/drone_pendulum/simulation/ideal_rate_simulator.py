"""MuJoCo simulation with physical collective-thrust and body-rate actuation."""

import mujoco
import numpy as np

from drone_pendulum.simulation.simulator import DronePendulumSimulator


class IdealRateSimulator(DronePendulumSimulator):
    """Accept physical collective thrust in newtons and body rates in rad/s.

    Matches the proportional inner body-rate controller used on ``origin/cad-model``
    (``Actuation`` with ``rate_gain = 0.1`` N·m·s/rad) so MuJoCo integrates the full
    coupled drone-pendulum equations of motion without overwriting ``qpos`` or ``qvel``.
    """

    def __init__(
        self,
        model_path: str,
        *,
        drone_body_name: str = "drone",
        rate_gain: float = 0.1,
    ) -> None:
        """Load the scene and configure the proportional body-rate loop gain.

        Parameters
        ----------
        model_path : str
            MJCF scene path.
        drone_body_name : str
            Name of the drone body in the scene.
        rate_gain : float
            Proportional body-rate gain in N·m·s/rad (default 0.1, matching Actuation).
        """
        super().__init__(model_path, drone_body_name=drone_body_name)
        if not np.isfinite(rate_gain) or rate_gain <= 0:
            raise ValueError("rate_gain must be positive and finite.")
        self.rate_gain = float(rate_gain)

    def step(self, action: np.ndarray, n_substeps: int = 1) -> None:
        """Advance the simulation under collective thrust along body +Z and proportional
        body-rate tracking torque.

        Parameters
        ----------
        action : array-like, shape (4,)
            Nonnegative collective thrust in N followed by desired roll, pitch, and yaw
            rates in rad/s.
        n_substeps : int
            Number of MuJoCo steps to take.

        Returns
        -------
        None
            Updates simulation state in place and refreshes derived kinematics.
        """
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.all(np.isfinite(action)):
            raise ValueError("Expected four finite values: [thrust, p, q, r].")
        if action[0] < 0:
            raise ValueError("Collective thrust must be nonnegative.")
        if n_substeps < 1:
            raise ValueError("n_substeps must be at least 1.")

        drone_id = self.drone_model.drone_id
        free_joint = self.drone_model.drone_free_id
        pos_start = self.model.jnt_qposadr[free_joint]
        quat = self.data.qpos[pos_start + 3:pos_start + 7]
        vel_start = self.drone_model.drone_dof_adr
        body_rates = self.data.qvel[vel_start + 3:vel_start + 6]
        thrust, desired_rates = action[0], action[1:]
        rotation_flat = np.empty(9, dtype=float)

        if self.model.nu:
            self.data.ctrl[:] = 0.0

        for _ in range(n_substeps):
            # Compute current attitude directly from qpos so multi-substep calls
            # never lag by one tick behind mj_step2's state integration.
            mujoco.mju_quat2Mat(rotation_flat, quat)
            rotation = rotation_flat.reshape(3, 3)

            body_torque = self.rate_gain * (desired_rates - body_rates)
            wrench = self.data.xfrc_applied[drone_id]
            wrench[:3] = thrust * rotation[:, 2]
            wrench[3:] = rotation @ body_torque
            mujoco.mj_step(self.model, self.data)

        # Synchronize xpos, xquat, and xmat with the post-step qpos/qvel.
        mujoco.mj_forward(self.model, self.data)
