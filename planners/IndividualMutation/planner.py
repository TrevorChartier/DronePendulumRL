"""Elitist evolution strategy for shooting MPC."""
from dataclasses import dataclass
import math

import torch

from planners.RandomShooting.planner import PlannerConfig, RandomShooting


@dataclass(frozen=True)
class MutationConfig(PlannerConfig):
    horizon: int = 15
    elites: int = 16
    offspring_per_elite: int = 8
    cycles: int = 128
    mutation_std: float = 0.15

    execution: int | str = 1

    def __post_init__(self):
        value = str(self.execution)
        if value not in ("first", "half", "full") and not (
            value.isascii() and value.isdecimal() and 1 <= int(value) <= self.horizon
        ):
            raise ValueError("execution must be first, half, full, or a command count from 1 to horizon.")
        if not 1 <= self.elites <= self.samples:
            raise ValueError("elites must be between 1 and samples.")
        if self.offspring_per_elite < 1:
            raise ValueError("offspring_per_elite must be positive.")
        if self.cycles < 0:
            raise ValueError("cycles must be nonnegative.")
        if not math.isfinite(self.mutation_std) or self.mutation_std < 0:
            raise ValueError("mutation_std must be finite and nonnegative.")


class IndividualMutation(RandomShooting):
    """Generate independent bounded Gaussian offspring around each elite in each refinement cycle."""

    @property
    def execution_steps(self):
        if self.config.execution == "full":
            return self.config.horizon
        if self.config.execution == "half":
            return max(1, self.config.horizon // 2)
        return 1 if self.config.execution == "first" else int(self.config.execution)

    def initial_sequences(self):
        commands = self.uniform_sequences()
        stride = self.execution_steps
        if self.previous is not None and stride < self.config.horizon:
            commands[0, :-stride] = self.previous[stride:]
        return commands

    def search(self, commands, *rollout_inputs):
        costs, predictions = self.score_sequences(commands, *rollout_inputs)
        std = self.config.mutation_std * self.action_scale
        for _ in range(self.config.cycles):
            indices = costs.topk(self.config.elites, largest=False).indices
            parents = commands[indices]
            shape = (len(parents), self.config.offspring_per_elite, *parents.shape[1:])
            noise = torch.randn(shape, device=parents.device, generator=self.generator)
            mutants = (parents[:, None] + noise * std).clamp(self.low, self.high).flatten(0, 1)
            mutant_costs, mutant_predictions = self.score_sequences(mutants, *rollout_inputs)
            commands = torch.cat((parents, mutants))
            costs = torch.cat((costs[indices], mutant_costs))
            predictions = torch.cat((predictions[indices], mutant_predictions))
        return commands, costs, predictions
