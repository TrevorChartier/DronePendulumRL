"""MPPI planner for learned-dynamics MPC."""
import torch

from planners.gaussian_planner import GaussianPlanner


class PathIntegral(GaussianPlanner):
    def update(self, mean, std, candidates, costs):
        # Shift a Gaussian exploration distribution centred on hover to the nominal controls.
        perturbations = candidates - mean
        log_ratio = ((mean - self.hover) * perturbations / std.square()).sum((1, 2))
        weights = torch.softmax(-costs / self.config.temperature - log_ratio, dim=0)
        return (weights[:, None, None] * candidates).sum(0).clamp(self.low, self.high), std
