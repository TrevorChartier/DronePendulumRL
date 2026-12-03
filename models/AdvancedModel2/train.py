"""Train a history-only model of observable drone state and latent pendulum motion."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.AdvancedModel2.bounds import load_episodes
from models.AdvancedModel.train import build_transitions, pack_context
from models.SimpleModel.state_bounds import DRONE_STATE_NAMES, STATE_NAMES
from models.SimpleModel.train import DynamicsMLP, Trial, prediction_metrics, train_trial


DRONE_SIZE = len(DRONE_STATE_NAMES)
PENDULUM_SIZE = 6
PREDICTION_NAMES = STATE_NAMES
ENCODED_NAMES = (
    *PREDICTION_NAMES[:DRONE_SIZE], "sin_theta1", "cos_theta1",
    "sin_theta2", "cos_theta2", "omega1", "omega2",
)


def encode_targets(states):
    """Represent both pendulum angles with sine and cosine for regression.

    Parameters
    ----------
    states : torch.Tensor, shape (..., 14)
        Drone state, joint angles in rad, and joint rates in rad/s.

    Returns
    -------
    torch.Tensor, shape (..., 16)
        Drone state, two sine/cosine pairs, and joint rates.
    """
    angles = states[..., DRONE_SIZE:DRONE_SIZE + 2]
    pairs = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
    return torch.cat((states[..., :DRONE_SIZE], pairs, states[..., DRONE_SIZE + 2:]), dim=-1)


def decode_predictions(encoded):
    """Convert predicted sine/cosine pairs to angles in [-π, π].

    Parameters
    ----------
    encoded : torch.Tensor, shape (..., 16)
        Drone state, two angle pairs, and joint rates.

    Returns
    -------
    torch.Tensor, shape (..., 14)
        Drone state, wrapped joint angles in rad, and joint rates in rad/s.
    """
    angles = torch.atan2(
        encoded[..., DRONE_SIZE:DRONE_SIZE + 4:2],
        encoded[..., DRONE_SIZE + 1:DRONE_SIZE + 4:2],
    )
    return torch.cat((encoded[..., :DRONE_SIZE], angles, encoded[..., DRONE_SIZE + 4:]), dim=-1)


def predict_encoded(model, current, context):
    """Predict the next encoded state from drone measurements and commands.

    Parameters
    ----------
    model : DynamicsMLP
        Fitted 16-output model.
    current : torch.Tensor, shape (..., 10)
        Latest observed or predicted drone state.
    context : torch.Tensor, shape (..., (k - 1) * DRONE_SIZE + 4 * k)
        Packed earlier drone states and aligned actions.

    Returns
    -------
    torch.Tensor, shape (..., 16)
        Predicted next encoded state with unit-norm angle pairs.
    """
    prediction = model.predict(F.pad(current, (0, PENDULUM_SIZE)), context)
    angles = prediction[..., DRONE_SIZE:DRONE_SIZE + 4].unflatten(-1, (2, 2))
    pairs = F.normalize(angles, dim=-1).flatten(-2)
    return torch.cat((prediction[..., :DRONE_SIZE], pairs, prediction[..., DRONE_SIZE + 4:]), dim=-1)


def predict_next(model, states, actions):
    """Predict the next drone and pendulum state using only drone and command history.

    Parameters
    ----------
    model : DynamicsMLP
        Fitted AdvancedModel2 predictor.
    states : torch.Tensor, shape (..., k, 7)
        Drone states, oldest through current.
    actions : torch.Tensor, shape (..., k, 4)
        Aligned commands, ending with the command to apply now.

    Returns
    -------
    torch.Tensor, shape (..., 11)
        Next drone state plus theta1, theta2, omega1, and omega2.
    """
    return decode_predictions(predict_encoded(model, states[..., -1, :], pack_context(states, actions)))


def supervised_transitions(episodes, k, anchor):
    """Build causal histories with encoded drone and pendulum supervision.

    Parameters
    ----------
    episodes : tuple[torch.Tensor, torch.Tensor]
        Full states (N, T + 1, 11) and commands (N, T, 4).
    k : int
        Number of drone states and commands per window.
    anchor : int
        First timestep used for prediction.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Current/target pairs (M, 2, 13) and packed histories (M, 1, 11 * k - 7).
        Each current state has zeros in its six hidden channels.
    """
    states, actions = episodes
    pairs, context = build_transitions((states[..., :DRONE_SIZE], actions), k, anchor)
    current = F.pad(pairs[:, 0], (0, PENDULUM_SIZE))
    targets = encode_targets(states[:, anchor + 1:]).flatten(0, 1)
    return torch.stack((current, targets), dim=1), context


def pendulum_error(predicted, actual):
    """Compute shortest-angle errors and ordinary joint-rate errors.

    Parameters
    ----------
    predicted, actual : torch.Tensor, shape (..., 14)
        Physical states in prediction order.

    Returns
    -------
    torch.Tensor, shape (..., 4)
        Two circular angle errors in rad and two linear rate errors in rad/s.
    """
    error = predicted[..., DRONE_SIZE:] - actual[..., DRONE_SIZE:]
    angles = error[..., :2]
    return torch.cat((torch.atan2(angles.sin(), angles.cos()), error[..., 2:]), dim=-1)


def rollout_encoded(model, states, actions, k, anchor):
    """Roll forward from recorded drone history using the remaining commands."""
    observed = states[..., :DRONE_SIZE]
    window = observed[:, anchor + 1 - k:anchor + 1]
    predictions = []
    for step in range(anchor, actions.shape[1]):
        action_window = actions[:, step + 1 - k:step + 1]
        prediction = predict_encoded(model, window[:, -1], pack_context(window, action_window))
        predictions.append(prediction)
        window = torch.cat((window[:, 1:], prediction[:, None, :DRONE_SIZE]), dim=1)
    return torch.stack(predictions, dim=1)


@torch.no_grad()
def evaluate(model, transitions, episodes, *, k, anchor):
    """Measure one-step and open-loop model rollout errors on held-out episodes.

    Parameters
    ----------
    model : DynamicsMLP
        Fitted predictor.
    transitions : tuple[torch.Tensor, torch.Tensor]
        One-step pairs and contexts from supervised_transitions.
    episodes : tuple[torch.Tensor, torch.Tensor]
        Full reference states (N, T + 1, 11) and commands (N, T, 4).
    k, anchor : int
        History length and rollout start index.

    Returns
    -------
    dict[str, float or list[float]]
        Encoded normalized errors and per-component physical RMSE, with wrapped angles.
    """
    pairs, context = transitions
    current, target = pairs.unbind(dim=1)
    one_step = predict_encoded(model, current[:, :DRONE_SIZE], context[:, 0])
    states, actions = episodes
    rollout = rollout_encoded(model, states, actions, k, anchor)
    true_next = states[:, anchor + 1:]
    metrics = prediction_metrics(
        model.delta_std, one_step - target,
        encode_targets(states[:, anchor:-1]).flatten(0, 1) - target,
        rollout - encode_targets(true_next),
    )
    for key, prediction, actual in (
        ("one_step_rmse", one_step, true_next.flatten(0, 1)),
        ("rollout_final_rmse", rollout[:, -1], true_next[:, -1]),
    ):
        physical = decode_predictions(prediction)
        error = torch.cat((physical[..., :DRONE_SIZE] - actual[..., :DRONE_SIZE],
                           pendulum_error(physical, actual)), dim=-1)
        metrics[key] = error.square().mean(dim=0).sqrt().tolist()
    return metrics


def main():
    """Train with the saved AdvancedModel settings and save weights and test metrics.

    Returns
    -------
    None
        Writes the fitted checkpoint, training history, and held-out metrics.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/AdvancedModel2/runs/data.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("models/AdvancedModel/runs/sweep/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/AdvancedModel2/runs/sweep"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    baseline = torch.load(args.baseline, map_location="cpu")
    k = baseline["k"]
    trial = Trial(**baseline["trial"])
    with np.load(args.data, allow_pickle=False) as dataset:
        if tuple(dataset["state_names"]) != PREDICTION_NAMES:
            parser.error("Dataset fields must match the AdvancedModel2 prediction order.")
        anchor = max(dataset["history_lengths"].tolist()) - 1
        if not 1 <= k <= anchor + 1:
            parser.error("Dataset does not have enough history for the baseline k.")
        episodes = load_episodes(dataset, device)
        schema = {
            "input_state_names": list(PREDICTION_NAMES[:DRONE_SIZE]),
            "state_names": list(PREDICTION_NAMES),
            "encoded_state_names": list(ENCODED_NAMES),
            "action_names": dataset["action_names"].tolist(),
            "control_dt": float(dataset["control_dt"]),
            "rollout_steps": int(dataset["rollout_steps"]),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate_trial = partial(evaluate, k=k, anchor=anchor)
    data = {split: supervised_transitions(episodes[split], k, anchor) for split in ("train", "validation")}
    data["validation_rollout"] = episodes["validation"]
    print(f"Training AdvancedModel2 on {device}, k={k}, epochs={args.epochs}", flush=True)
    model, report = train_trial(trial, data, args.epochs, args.epochs, args.seed, device,
                                evaluate_trial=evaluate_trial)
    test = evaluate_trial(model, supervised_transitions(episodes["test"], k, anchor), episodes["test"])
    metadata = {
        **schema, "k": k, "anchor": anchor, "trial": asdict(trial),
        "best_epoch": report["best_epoch"],
    }
    torch.save({**metadata, "state_dict": {name: value.cpu() for name, value in model.state_dict().items()}},
               args.output / "best.pt")
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "test.json").write_text(json.dumps({**metadata, "test": test}, indent=2) + "\n")
    print(f"Saved epoch {report['best_epoch']} to {args.output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
