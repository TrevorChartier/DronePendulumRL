"""Use the exact MuJoCo transition as a diagnostic MPC predictor."""

from copy import copy

import mujoco
import numpy as np
import torch

from models.SimpleModel.generate_data import CONTROL_DT, FULL_STATE_SIZE, observation


class MujocoPredictor:
    """Branch the live simulator state into an independent MjData per candidate."""

    k = 1
    dt = CONTROL_DT
    input_size = output_size = FULL_STATE_SIZE
    device = torch.device("cpu")

    def __init__(self, source):
        """Bind the predictor to the simulator being controlled.

        Parameters
        ----------
        source : IdealRateSimulator
            Live simulator from which each plan takes a snapshot.

        Returns
        -------
        None
            Allocates storage for the full integration state.
        """
        self.source = source
        self.signature = mujoco.mjtState.mjSTATE_INTEGRATION
        self.snapshot = np.empty(mujoco.mj_stateSize(source.model, self.signature))
        self.branches = []
        self.substeps = round(self.dt / source.model.opt.timestep)

    def begin_rollout(self, count):
        """Clone the live physics state into every candidate branch.

        Parameters
        ----------
        count : int
            Number of candidate sequences.

        Returns
        -------
        None
            Resets independent branch data and refreshes derived MuJoCo quantities.
        """
        model = self.source.model
        while len(self.branches) < count:
            branch = copy(self.source)
            branch.drone_model = copy(self.source.drone_model)
            branch.data = branch.drone_model.data = mujoco.MjData(model)
            self.branches.append(branch)
        self.active = count
        mujoco.mj_getState(model, self.source.data, self.snapshot, self.signature)
        for branch in self.branches[:count]:
            mujoco.mj_setState(model, branch.data, self.snapshot, self.signature)
            mujoco.mj_forward(model, branch.data)

    def predict(self, states, actions):
        """Advance each branch under its current candidate command.

        Parameters
        ----------
        states : torch.Tensor, shape (N, 1, 11)
            State history required by the common predictor interface. MuJoCo
            reads the corresponding branch state directly.
        actions : torch.Tensor, shape (N, 1, 4)
            Candidate thrust and body-rate commands.

        Returns
        -------
        torch.Tensor, shape (N, 11)
            Simulated next state for each candidate.
        """
        predicted = np.empty((self.active, self.output_size), dtype=np.float32)
        for index, command in enumerate(actions[:, -1].numpy()):
            branch = self.branches[index]
            branch.step(command, n_substeps=self.substeps)
            predicted[index] = observation(branch)
        return torch.from_numpy(predicted)
