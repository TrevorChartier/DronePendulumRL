"""CEM planner for learned-dynamics MPC."""
import math

from planners.gaussian_planner import GaussianPlanner


class CrossEntropy(GaussianPlanner):
    def update(self, mean, std, candidates, costs):
        count = max(1, math.ceil(len(costs) * self.config.elite_fraction))
        elites = candidates[costs.topk(count, largest=False).indices]
        return elites.mean(0), elites.std(0, unbiased=False).clamp_min(.03 * self.action_scale)
