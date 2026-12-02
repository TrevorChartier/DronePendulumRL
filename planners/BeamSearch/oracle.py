"""Exact simulator branching for beam search."""

import mujoco
import numpy as np

from planners.RandomShooting.oracle import MujocoPredictor


class BeamMujocoPredictor(MujocoPredictor):
    """Fork retained MuJoCo states before applying the next candidate commands."""

    def expand_branches(self, indices):
        """Replace candidate snapshots with copies of their selected parents.

        Parameters
        ----------
        indices : list[int]
            One index into the preceding expansion per upcoming candidate.

        Returns
        -------
        None
            Active MuJoCo branches hold their respective parent states.
        """
        model = self.source.model
        chunks = {}
        for index in set(indices):
            snapshot = np.empty_like(self.snapshot)
            mujoco.mj_getState(model, self.branches[index].data, snapshot, self.signature)
            chunks[index] = snapshot
        if len(indices) > len(self.branches):
            self.begin_rollout(len(indices))
        self.active = len(indices)
        for branch, index in zip(self.branches, indices):
            mujoco.mj_setState(model, branch.data, chunks[index], self.signature)
            mujoco.mj_forward(model, branch.data)
