
"""Loads the MJCF file and provides access to the underlying MuJoCo objects."""

import mujoco
import numpy as np


class DronePendulumModel:
    """Loads and provides access to the drone-pendulum simulation model."""

    def __init__(self, model_path: str, *, drone_body_name: str = "drone") -> None:
        """Load the MJCF and resolve the drone and pendulum joint indices.

        Parameters
        ----------
        model_path : str
            MJCF scene path.
        drone_body_name : str
            Name of the drone body, which must have a free joint.

        Returns
        -------
        None
            Initializes the model and data.
        """
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        drone_body = self.model.body(drone_body_name)
        self.drone_id = drone_body.id
        self.drone_free_id = int(drone_body.jntadr[0])
        if self.drone_free_id < 0 or (
            self.model.jnt_type[self.drone_free_id] != mujoco.mjtJoint.mjJNT_FREE
        ):
            raise ValueError(f"Drone body {drone_body_name!r} must have a free joint.")
        self.joint1_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint1"
        )
        self.joint2_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint2"
        )

        # Resolve generalized position addresses
        self.joint1_qpos_adr = self.model.jnt_qposadr[self.joint1_id]
        self.joint2_qpos_adr = self.model.jnt_qposadr[self.joint2_id]

        # Resolve generalized velocity addresses
        self.drone_dof_adr = self.model.jnt_dofadr[self.drone_free_id]
        self.joint1_dof_adr = self.model.jnt_dofadr[self.joint1_id]
        self.joint2_dof_adr = self.model.jnt_dofadr[self.joint2_id]
        
        self.total_mass = float(self.model.body_subtreemass[self.drone_id]) # (kg)
        
        mujoco.mj_forward(self.model, self.data)

    def get_drone_position(self) -> np.ndarray:
        """Read the drone's world-frame position.

        Returns
        -------
        numpy.ndarray, shape (3,)
            Copy of position in m.
        """
        return self.data.xpos[self.drone_id].copy()

    def get_drone_orientation(self) -> np.ndarray:
        """Read the drone's orientation in the world frame.

        Returns
        -------
        numpy.ndarray, shape (4,)
            Copy of the quaternion in (w, x, y, z) order.
        """
        return self.data.xquat[self.drone_id].copy()

    def get_drone_angular_velocity(self, frame: str = "body") -> np.ndarray:
        """Read the drone's angular velocity in the requested frame.

        Parameters
        ----------
        frame : str
            Either "body" or "world".

        Returns
        -------
        numpy.ndarray, shape (3,)
            Angular velocity in rad/s.
        """
        angular_velocity_body = self.data.qvel[
            self.drone_dof_adr + 3:self.drone_dof_adr + 6
        ]

        if frame == "body":
            return angular_velocity_body.copy()

        if frame == "world":
            rotation = self.data.xmat[self.drone_id].reshape(3, 3)
            return rotation @ angular_velocity_body

        raise ValueError(f"Unsupported coordinate frame: {frame}")

    def get_drone_linear_velocity(self) -> np.ndarray:
        """Read the drone's world-frame linear velocity.

        Returns
        -------
        numpy.ndarray, shape (3,)
            Copy of velocity in m/s.
        """
        return self.data.qvel[
            self.drone_dof_adr:self.drone_dof_adr + 3
        ].copy()

    def get_joint_positions(self) -> np.ndarray:
        """Read the two pendulum joint angles.

        Returns
        -------
        numpy.ndarray, shape (2,)
            Angles in rad in joint order.
        """
        return np.array([
            self.data.qpos[self.joint1_qpos_adr],
            self.data.qpos[self.joint2_qpos_adr],
        ])

    def get_joint_velocities(self) -> np.ndarray:
        """Read the two pendulum joint rates.

        Returns
        -------
        numpy.ndarray, shape (2,)
            Rates in rad/s in joint order.
        """
        return np.array([
            self.data.qvel[self.joint1_dof_adr],
            self.data.qvel[self.joint2_dof_adr],
        ])
        
    def set_pendulum_state(
        self,
        joint_positions: np.ndarray,
        joint_velocities: np.ndarray,
    ) -> None:
        """Set both pendulum joints and refresh derived MuJoCo state.

        Parameters
        ----------
        joint_positions : numpy.ndarray, shape (2,)
            Joint angles in rad.
        joint_velocities : numpy.ndarray, shape (2,)
            Joint rates in rad/s.

        Returns
        -------
        None
            Updates simulation data in place.
        """

        if np.shape(joint_positions) != (2,):
            raise ValueError("joint_positions must have shape (2,)")

        if np.shape(joint_velocities) != (2,):
            raise ValueError("joint_velocities must have shape (2,)")

        self.data.qpos[self.joint1_qpos_adr] = joint_positions[0]
        self.data.qpos[self.joint2_qpos_adr] = joint_positions[1]

        self.data.qvel[self.joint1_dof_adr] = joint_velocities[0]
        self.data.qvel[self.joint2_dof_adr] = joint_velocities[1]

        mujoco.mj_forward(self.model, self.data)
