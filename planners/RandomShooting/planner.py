"""Batched random-shooting MPC for the three trained dynamics models."""

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
import torch

from planners.pendulum_energy import swing_energy
from models.AdvancedModel.train import predict_next as predict_advanced
from models.AdvancedModel2.train import predict_next as predict_advanced2
from models.AdvancedModel3.train import predict_next as predict_advanced3
from models.SimpleModel.state_bounds import DRONE_STATE_SIZE, FULL_STATE_SIZE
from models.SimpleModel.train import DynamicsMLP, Trial


MODEL_PATHS = {
    "simple": Path("models/SimpleModel/runs/sweep/best.pt"),
    "advanced": Path("models/AdvancedModel/runs/sweep/best.pt"),
    "advanced2": Path("models/AdvancedModel2/runs/tuning/best.pt"),
    "advanced3": Path("models/AdvancedModel3/runs/prefixes/best.pt"),
}
for name, previous in MODEL_PATHS.copy().items():
    prefix_checkpoint = previous.parent.parent / "prefixes" / "best.pt"
    if prefix_checkpoint.is_file() and prefix_checkpoint.with_name("test.json").is_file():
        MODEL_PATHS[name] = prefix_checkpoint

STATE_SCALES = (
    math.pi / 6, math.pi / 6, math.pi,
    1.0, 1.0, 1.0,
    math.pi / 3, math.pi / 3, math.pi / 3,
    math.radians(50), math.radians(120),
    math.pi / 3, math.pi / 3,
)
POSITION_SCALES_M = (1.0, 1.0, 0.5)


@dataclass(frozen=True)
class PlannerConfig:
    """Shooting budget, discount, and diagonal Q, R, T, U weights."""

    samples: int = 512
    horizon: int = 15
    gamma: float = 0.98
    q: tuple = (3.0, 3.0, 0.0, 1.0, 1.0, 2.0, 0.1, 0.1, 0.05, 1.0, 0.5, 0.05, 0.02)
    r: tuple = (0.04, 0.02, 0.02, 0.02)
    t: tuple = (0.15, 0.08, 0.08, 0.08)
    u: tuple = (1.0, 1.0, 1.0)
    energy_weight: float = field(default=0.0, kw_only=True)
    acceleration_weight: float = field(default=1.0, kw_only=True)


def normalize_q(q):
    """Expand a legacy 10-entry Q tuple (without body rates) to the 13-entry format."""
    q = tuple(q)
    if len(q) == 10:
        return (*q[:6], 0.0, 0.0, 0.0, *q[6:])
    return q


def add_cost_arguments(parser):
    """Expose diagonal cost weights on the viewer and evaluation command lines.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to configure.

    Returns
    -------
    None
        Registers the Q, R, T, and U arguments.
    """
    parser.add_argument("--q", nargs="+", type=float, default=PlannerConfig.q)
    parser.add_argument("--r", nargs=4, type=float, default=PlannerConfig.r)
    parser.add_argument("--t", nargs=4, type=float, default=PlannerConfig.t)
    parser.add_argument("--u", nargs=3, type=float, default=PlannerConfig.u)


class Predictor:
    """Load a local checkpoint and expose the same batched interface for each model."""

    def __init__(self, name, checkpoint=None, device=None):
        """Reconstruct the dynamics network and determine its history requirements.

        Parameters
        ----------
        name : str
            Model identifier from MODEL_PATHS.
        checkpoint : pathlib.Path or None
            Optional checkpoint path override.
        device : str or None
            Inference device, automatically selected when omitted.

        Returns
        -------
        None
            Initializes the predictor.
        """
        path = checkpoint or MODEL_PATHS[name]
        if name == "advanced2" and checkpoint is None and not path.is_file():
            path = Path("models/AdvancedModel2/runs/sweep/best.pt")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            torch.set_num_threads(min(2, torch.get_num_threads()))
        saved = torch.load(path, map_location="cpu")
        self.k = saved.get("k", 1)
        self.pad_initial_history = saved.get("objective") == "valid_prefix_mse"
        self.dt = saved["control_dt"]
        if "input_state_names" in saved:
            self.input_size = len(saved["input_state_names"])
        else:
            self.input_size = FULL_STATE_SIZE if name == "simple" else DRONE_STATE_SIZE
        self.output_size = len(saved["state_names"])
        self.name = name
        self.predicts_energy = (name == "advanced3")
        self.energy_transform = saved.get("energy_transform", "none")
        action_size = len(saved["action_names"])
        context_size = (self.k - 1) * self.input_size + self.k * action_size
        output_size = len(saved.get("encoded_state_names", saved["state_names"]))
        self.model = DynamicsMLP(output_size, context_size, Trial(**saved["trial"]))
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device).eval()

    def begin_rollout(self, count):
        """Prepare candidate rollouts. The learned model carries no internal state.

        Parameters
        ----------
        count : int
            Number of candidates in the upcoming rollout.

        Returns
        -------
        None
            The caller supplies the complete model history on each step.
        """

    def predict(self, states, actions):
        """Predict one step for each candidate using the supplied state and action histories.

        Parameters
        ----------
        states : torch.Tensor, shape (N, k, S)
            Latest k measurements or model predictions for each candidate.
        actions : torch.Tensor, shape (N, k, 4)
            Aligned commands through the command applied now.

        Returns
        -------
        torch.Tensor, shape (N, P)
            Next state in physical units, with P equal to 7 or 11.
        """
        if self.name == "simple":
            return self.model.predict(states[:, -1], actions[:, -1])
        if self.name == "advanced3":
            return predict_advanced3(self.model, states, actions, self.energy_transform)
        predict = predict_advanced if self.name == "advanced" else predict_advanced2
        return predict(self.model, states, actions)


def state_errors(states):
    """Convert model features into attitude, velocity, body-rate, and optional joint errors.

    Parameters
    ----------
    states : torch.Tensor, shape (..., 10), (..., 11), or (..., 14)
        Predicted physical states in model order.

    Returns
    -------
    torch.Tensor, shape (..., 9) or (..., 13)
        Roll, pitch, yaw, velocity, body rates, and available joint errors relative to hover.
    """
    attitude = torch.cat((states[..., :2], torch.atan2(states[..., 3:4], states[..., 2:3])), dim=-1)
    if states.shape[-1] in (DRONE_STATE_SIZE, DRONE_STATE_SIZE + 1):
        return torch.cat((attitude, states[..., 4:DRONE_STATE_SIZE]), dim=-1)
    angles = states[..., DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2]
    return torch.cat((
        attitude,
        states[..., 4:DRONE_STATE_SIZE],
        torch.atan2(angles.sin(), angles.cos()),
        states[..., DRONE_STATE_SIZE + 2:],
    ), dim=-1)


class RandomShooting:
    """Sample bounded command sequences, score predicted motion, and apply one command."""

    execution_steps = 1

    def __init__(self, predictor, config, hover_thrust, action_low, action_high, seed=None):
        """Prepare the planner's action bounds, cost scales, and random generator.

        Parameters
        ----------
        predictor : Predictor
            Batched learned dynamics.
        config : PlannerConfig
            Horizon, sample count, discount, and cost weights.
        hover_thrust : float
            Collective thrust that balances vehicle weight in N.
        action_low, action_high : numpy.ndarray, shape (4,)
            Bounds in N and rad/s.
        seed : int or None
            Optional shooting random seed.

        Returns
        -------
        None
            Initializes the planner and clears any previous plan.
        """
        q_weights = normalize_q(config.q)
        if config.samples < 2 or config.horizon < 1 or not 0 < config.gamma <= 1:
            raise ValueError("Use at least two samples, a positive horizon, and gamma in (0, 1].")
        if (len(q_weights), len(config.r), len(config.t), len(config.u)) != (len(STATE_SCALES), 4, 4, 3):
            raise ValueError("Q, R, T, and U require 13 (or legacy 10), 4, 4, and 3 diagonal weights.")
        if any(not math.isfinite(value) or value < 0 for value in (*q_weights, *config.r, *config.t, *config.u, config.acceleration_weight, config.energy_weight)):
            raise ValueError("Cost weights must be finite and nonnegative.")
        self.predictor = predictor
        self.config = config
        device = predictor.device
        self.low = torch.as_tensor(action_low, device=device, dtype=torch.float32)
        self.high = torch.as_tensor(action_high, device=device, dtype=torch.float32)
        self.hover = torch.tensor([hover_thrust, 0, 0, 0], device=device, dtype=torch.float32)
        self.action_scale = (self.high - self.low) / 2
        self.q = torch.tensor(q_weights, device=device) / torch.tensor(STATE_SCALES, device=device).square()
        self.q[2] = 0  # Ignore yaw even for older Q configurations.
        predicts_energy = getattr(predictor, "predicts_energy", False)
        self.q = self.q[:DRONE_STATE_SIZE - 1] if predicts_energy else self.q[:predictor.output_size - 1]
        if config.energy_weight and not (predictor.output_size == FULL_STATE_SIZE or predicts_energy):
            raise ValueError("Pendulum energy requires a predictor with joint angles/rates or predicted energy.")
        self.r = torch.tensor(config.r, device=device) / self.action_scale.square()
        self.t = torch.tensor(config.t, device=device) / self.action_scale.square()
        self.u = torch.tensor(config.u, device=device) / torch.tensor(POSITION_SCALES_M, device=device).square()
        self.generator = torch.Generator(device=device)
        self.generator.seed() if seed is None else self.generator.manual_seed(seed)
        self.previous = None

    def motion_cost(self, prediction, previous_velocity, displacement, reference, step):
        errors = state_errors(prediction)
        if self.config.energy_weight:
            if getattr(self.predictor, "predicts_energy", False):
                energy = self.config.energy_weight * prediction[:, DRONE_STATE_SIZE]
            else:
                energy = self.config.energy_weight * swing_energy(prediction)
        else:
            energy = 0.
        if reference is None:
            return errors.square() @ self.q + displacement.square() @ self.u + energy
        position, velocity, acceleration = reference[step]
        errors[:, 3:6] -= velocity
        acceleration_error = (prediction[:, 4:7] - previous_velocity) / self.predictor.dt - acceleration
        return (energy + errors.square() @ self.q + (displacement - position).square() @ self.u
                + self.config.acceleration_weight * (acceleration_error / 9.81).square().sum(1))

    @torch.inference_mode()
    def plan(self, states, past_actions, last_action, position, target_position, reference=None):
        """Score sampled sequences and return the first action of the best sequence.

        Parameters
        ----------
        states : numpy.ndarray, shape (k, S)
            Actual measured state history from oldest to newest.
        past_actions : numpy.ndarray, shape (k - 1, 4)
            Actual commands aligned with the first k - 1 states.
        last_action : numpy.ndarray, shape (4,)
            Last executed command for first-step slew cost.
        position : numpy.ndarray, shape (3,)
            Measured world-frame XYZ position in m at the start of planning.
        target_position : numpy.ndarray, shape (3,)
            Fixed world-frame XYZ reference in m.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, float]
            Selected command (4,), its one-step prediction (P,), and horizon cost.
        """
        commands = self.initial_sequences()
        commands, total, first_prediction = self.search(commands, states, past_actions, last_action,
                                                        position, target_position, reference)
        best = int(total.argmin())
        self.previous = commands[best].clone()
        return commands[best, 0].cpu().numpy(), first_prediction[best].cpu().numpy(), float(total[best])

    def uniform_sequences(self):
        shape = (self.config.samples, self.config.horizon, 4)
        commands = torch.rand(shape, device=self.predictor.device, generator=self.generator)
        return commands.mul_(self.high - self.low).add_(self.low)

    def initial_sequences(self):
        """Sample the shooting population, including hover and the shifted previous plan."""
        commands = self.uniform_sequences()
        n, h = commands.shape[:2]
        commands[0] = self.hover
        stride = self.execution_steps
        if self.previous is not None and n > 2 and h > stride:
            commands[1, :-stride] = self.previous[stride:]
            commands[1, -stride:] = self.hover
        return commands

    def search(self, commands, *rollout_inputs):
        total, first_prediction = self.score_sequences(commands, *rollout_inputs)
        return commands, total, first_prediction

    def score_sequences(self, commands, states, past_actions, last_action, position, target_position, reference):
        """Roll out a batch of candidate command sequences from the measured history."""
        n, h = commands.shape[:2]
        k = self.predictor.k
        device = self.predictor.device
        self.predictor.begin_rollout(n)
        history = torch.as_tensor(states, device=device).expand(n, -1, -1)
        actions = torch.as_tensor(past_actions, device=device).expand(n, -1, -1)
        previous = torch.as_tensor(last_action, device=device)
        displacement = (
            torch.as_tensor(position, device=device, dtype=torch.float32)
            - torch.as_tensor(target_position, device=device, dtype=torch.float32)
        )
        total = torch.zeros(n, device=device)
        first_prediction = None
        for step in range(h):
            command = commands[:, step]
            action_window = torch.cat((actions, command[:, None]), dim=1)
            prediction = self.predictor.predict(history, action_window)
            if step == 0:
                first_prediction = prediction
            velocity_sum = history[:, -1, 4:7] + prediction[:, 4:7]
            displacement = displacement + (0.5 * self.predictor.dt) * velocity_sum
            stage = self.motion_cost(prediction, history[:, -1, 4:7], displacement, reference, step)
            stage += (command - self.hover).square() @ self.r
            stage += (command - previous).square() @ self.t
            total += self.config.gamma**step * stage
            history = torch.cat((history[:, 1:], prediction[:, None, :self.predictor.input_size]), dim=1)
            actions = action_window[:, 1:k]
            previous = command
        total = total.masked_fill(~torch.isfinite(total), torch.inf)
        return total, first_prediction
