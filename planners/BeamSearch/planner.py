"""Beam-search MPC with bounded, batched action expansion."""

from dataclasses import dataclass
import math

import torch

from planners.RandomShooting.planner import PlannerConfig, RandomShooting


@dataclass(frozen=True)
class BeamConfig(PlannerConfig):
    """Beam width, children per parent, and proportion of locally sampled actions."""

    samples: int = 32
    horizon: int = 15
    width: int = 8
    local_fraction: float = 0.5


class BeamSearch(RandomShooting):
    """Keep the lowest-cost partial paths at each depth of a receding-horizon search."""

    @torch.inference_mode()
    def plan(self, states, past_actions, last_action, position, target_position, reference=None):
        """Expand, rank, and prune candidate paths, then return the winner's root action.

        Parameters
        ----------
        states : numpy.ndarray, shape (k, S)
            Measured state history.
        past_actions : numpy.ndarray, shape (k - 1, 4)
            Executed commands aligned with the history.
        last_action : numpy.ndarray, shape (4,)
            Last real command for the root slew penalty.
        position, target_position : numpy.ndarray, shape (3,)
            Measured position and fixed XYZ reference in m.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, float]
            First command (4,), its predicted state (P,), and discounted path cost.
        """
        cfg, predictor = self.config, self.predictor
        if cfg.width < 1 or not 0 <= cfg.local_fraction <= 1:
            raise ValueError("Beam width must be positive and local fraction must be in [0, 1].")
        device = predictor.device
        k = predictor.k
        history = torch.as_tensor(states, device=device)[None]
        actions = torch.as_tensor(past_actions, device=device)[None]
        previous = torch.as_tensor(last_action, device=device)[None]
        displacement = (
            torch.as_tensor(position, dtype=torch.float32, device=device)
            - torch.as_tensor(target_position, dtype=torch.float32, device=device)
        )[None]
        costs = torch.zeros(1, device=device)
        local_count = round(max(0, cfg.samples - 2) * cfg.local_fraction)
        expand_branches = getattr(predictor, "expand_branches", None)

        for step in range(cfg.horizon):
            parents = len(costs)
            parent = torch.arange(parents, device=device).repeat_interleave(cfg.samples)
            draws = torch.rand((parents, cfg.samples, 4), device=device, generator=self.generator)
            commands = self.low + draws * (self.high - self.low)
            commands[:, 0] = self.hover
            if cfg.samples > 2:
                commands[:, 1] = previous
            if local_count:
                perturbation = (2 * draws[:, -local_count:] - 1) * (0.20 * self.action_scale)
                commands[:, -local_count:] = (previous[:, None] + perturbation).clamp(self.low, self.high)
            commands = commands.flatten(0, 1)
            action_window = torch.cat((actions[parent], commands[:, None]), dim=1)
            if step == 0:
                predictor.begin_rollout(len(parent))
            elif expand_branches is not None:
                expand_branches(survivors[parent].tolist())
            parent_history = history[parent]
            predicted = predictor.predict(parent_history, action_window)
            velocity = parent_history[:, -1, 4:7] + predicted[:, 4:7]
            next_disp = displacement[parent] + (0.5 * predictor.dt) * velocity
            stage = (
                self.motion_cost(predicted, parent_history[:, -1, 4:7], next_disp, reference, step)
                + (commands - self.hover).square() @ self.r
                + (commands - previous[parent]).square() @ self.t
            )
            expanded_cost = costs[parent] + cfg.gamma**step * stage
            expanded_cost = expanded_cost.masked_fill(~expanded_cost.isfinite(), torch.inf)
            costs, survivors = torch.topk(
                expanded_cost, min(cfg.width, len(expanded_cost)), largest=False, sorted=True,
            )
            if step == 0:
                hover_prediction = predicted[0]
                root_commands = commands[survivors]
                root_predictions = predicted[survivors]
            else:
                root_commands = root_commands[parent[survivors]]
                root_predictions = root_predictions[parent[survivors]]
            history = torch.cat((
                parent_history[survivors, 1:],
                predicted[survivors, None, :predictor.input_size],
            ), dim=1)
            actions = action_window[survivors, 1:k]
            previous = commands[survivors]
            displacement = next_disp[survivors]

        best_cost = float(costs[0])
        if not math.isfinite(best_cost):
            return self.hover.cpu().numpy(), hover_prediction.cpu().numpy(), best_cost
        return root_commands[0].cpu().numpy(), root_predictions[0].cpu().numpy(), best_cost
