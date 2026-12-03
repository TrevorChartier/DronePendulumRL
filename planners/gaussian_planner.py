"""Shared Gaussian sampling loop for learned-dynamics MPC."""
from dataclasses import dataclass

import torch

from planners.RandomShooting.planner import PlannerConfig, RandomShooting


@dataclass(frozen=True)
class SamplingConfig(PlannerConfig):
    iterations: int = 2
    noise: float = 0.4
    elite_fraction: float = 0.12
    temperature: float = 1.0
    execution: int = 1


class GaussianPlanner(RandomShooting):
    @property
    def execution_steps(self):
        return self.config.execution

    def __init__(self, predictor, config, *args):
        super().__init__(predictor, config, *args)
        if (not 1 <= config.execution <= config.horizon or config.iterations < 1 or not 0 < config.noise or not 0 < config.elite_fraction <= 1
                or not 0 < config.temperature):
            raise ValueError("Invalid sampling distribution settings")

    @torch.inference_mode()
    def plan(self, states, past_actions, last_action, position, target_position, reference=None):
        cfg = self.config
        context = states, past_actions, last_action, position, target_position, reference
        mean = self.hover.repeat(cfg.horizon, 1)
        if self.previous is not None and self.execution_steps < cfg.horizon:
            mean[:-self.execution_steps] = self.previous[self.execution_steps:]
        std = cfg.noise * self.action_scale
        for _ in range(cfg.iterations):
            noise = torch.randn((cfg.samples, cfg.horizon, 4), generator=self.generator, device=mean.device)
            candidates = (mean + std * noise).clamp(self.low, self.high)
            costs, _ = self.score_sequences(candidates, *context)
            valid = torch.isfinite(costs)
            if not valid.any():
                break
            mean, std = self.update(mean, std, candidates[valid], costs[valid])
        self.previous = mean
        cost, estimate = self.score_sequences(mean[None], *context)
        return mean[0].cpu().numpy(), estimate[0].cpu().numpy(), cost.item()
