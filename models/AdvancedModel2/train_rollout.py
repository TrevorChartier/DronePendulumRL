"""Train AdvancedModel2 using normalized MSE across an open-loop rollout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.AdvancedModel2.bounds import load_episodes
from models.AdvancedModel2.train import DRONE_SIZE, encode_targets, evaluate, rollout_encoded, supervised_transitions
from models.SimpleModel.train import DynamicsMLP, Trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/AdvancedModel2/runs/data.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("models/AdvancedModel2/runs/tuning/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/AdvancedModel2/runs/rollout"))
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline = torch.load(args.baseline, map_location="cpu")
    k = baseline["k"]
    trial = Trial(**baseline["trial"])
    with np.load(args.data) as data:
        anchor = max(data["history_lengths"].tolist()) - 1
        if tuple(data["state_names"]) != tuple(baseline["state_names"]):
            raise ValueError("Dataset fields must match the baseline")
        episodes = load_episodes(data, device)
    states, actions = episodes["train"]
    targets = encode_targets(states[:, anchor + 1:])
    horizon = targets.shape[1]
    torch.manual_seed(7)
    model = DynamicsMLP(targets.shape[-1], (k - 1) * DRONE_SIZE + k * actions.shape[-1], trial).to(device)
    pairs, contexts = supervised_transitions(episodes["train"], k, anchor)
    current, target = pairs.unbind(dim=1)
    inputs = torch.cat((current, contexts[:, 0]), dim=-1)
    deltas = target - current
    model.input_mean.copy_(inputs.mean(0))
    model.input_std.copy_(inputs.std(0, unbiased=False).clamp_min(1e-6))
    model.delta_mean.copy_(deltas.mean(0))
    model.delta_std.copy_(deltas.std(0, unbiased=False).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial.learning_rate, weight_decay=trial.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=trial.learning_rate * 0.05)
    validation_states, validation_actions = episodes["validation"]
    validation_targets = encode_targets(validation_states[:, anchor + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for batch in torch.randperm(len(states), device=device).split(trial.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = rollout_encoded(model, states[batch], actions[batch], k, anchor)
            loss = ((prediction - targets[batch]) / model.delta_std).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            prediction = rollout_encoded(model, validation_states, validation_actions, k, anchor)
            score = ((prediction - validation_targets) / model.delta_std).square().mean().item()
        history.append(score)
        if score < best:
            best = score
            checkpoint = {key: value for key, value in baseline.items() if key != "state_dict"}
            checkpoint.update(best_epoch=epoch, rollout_steps=horizon, objective="rollout_mse",
                              state_dict=model.state_dict())
            torch.save(checkpoint, args.output / "best.pt")
        if epoch == 1 or epoch % 25 == 0:
            print(f"Epoch {epoch}, validation rollout RMSE {score**0.5:.5f}", flush=True)

    checkpoint = torch.load(args.output / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test = episodes["test"]
    metrics = evaluate(model, supervised_transitions(test, k, anchor), test, k=k, anchor=anchor)
    (args.output / "test.json").write_text(json.dumps({
        "best_epoch": checkpoint["best_epoch"], "test": metrics,
    }, indent=2) + "\n")
    (args.output / "training.json").write_text(json.dumps({"validation_rollout_mse": history}, indent=2) + "\n")


if __name__ == "__main__":
    main()
