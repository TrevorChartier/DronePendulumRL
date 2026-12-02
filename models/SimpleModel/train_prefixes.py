"""Fit the three planner MLPs on valid, variable-length MuJoCo prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.AdvancedModel.train import pack_context
from models.AdvancedModel2.train import decode_predictions, encode_targets, pendulum_error, predict_encoded
from models.SimpleModel.train import DynamicsMLP, Trial


MODELS = {
    "simple": ("SimpleModel", "sweep", 120),
    "advanced": ("AdvancedModel", "sweep", 60),
    "advanced2": ("AdvancedModel2", "tuning", 300),
}


class Windows:
    def __init__(self, archive, split, k, device):
        self.k = k
        lengths = archive[f"{split}_lengths"].astype(np.int64)
        self.states, self.actions = (torch.from_numpy(archive[f"{split}_{field}"]).to(device)
                                     for field in ("states", "actions"))
        if (not len(lengths) or np.any(lengths < 1) or lengths.sum() != len(self.actions)
                or lengths.sum() + len(lengths) != len(self.states)):
            raise ValueError(f"Invalid or empty {split} prefixes")
        command_start = np.repeat(lengths.cumsum() - lengths, lengths)
        episode = np.repeat(np.arange(len(lengths)), lengths)
        self.index = torch.arange(len(self.actions), device=device)
        self.age = self.index - torch.as_tensor(command_start, device=device)
        self.state_index = self.index + torch.as_tensor(episode, device=device)
        self.remaining = torch.as_tensor(lengths[episode], device=device) - self.age
        self.lags = torch.arange(k - 1, -1, -1, device=device)

    def history(self, ids, visible):
        age = self.age[ids, None]
        lag = torch.minimum(self.lags, age)
        states = self.states[self.state_index[ids, None] - lag, :visible]
        actions = self.actions[ids[:, None] - lag].masked_fill((self.lags > age)[..., None], 0)
        return states, actions


def predict(model, name, history, commands):
    context = pack_context(history, commands)
    if name == "advanced2":
        return predict_encoded(model, history[:, -1], context)
    return model.predict(history[:, -1], context)


def errors(model, name, data, ids, horizon):
    """Shrink the batch before each prediction to exclude finished episodes."""
    visible = 11 if name == "simple" else 7
    history, commands = data.history(ids, visible)
    for step in range(horizon):
        pred = predict(model, name, history, commands)
        truth = data.states[data.state_index[ids] + step + 1]
        target = encode_targets(truth) if name == "advanced2" else truth[:, :visible]
        yield pred, target, truth
        if step + 1 == horizon:
            break
        keep = data.remaining[ids] > step + 1
        ids = ids[keep]
        if not len(ids):
            break
        history = torch.cat((history[keep, 1:], pred[keep, None, :visible]), 1)
        commands = torch.cat((commands[keep, 1:], data.actions[ids + step + 1, None]), 1)


@torch.no_grad()
def evaluate(model, name, data):
    normalized = np.zeros(10)
    counts = np.zeros(10, dtype=np.int64)
    physical = np.zeros((10, 7 if name == "advanced" else 11))
    for ids in data.index.split(2048):
        for step, (pred, target, truth) in enumerate(errors(model, name, data, ids, 10)):
            normalized[step] += ((pred - target) / model.delta_std).square().mean(1).sum().item()
            counts[step] += len(pred)
            if name == "advanced2":
                decoded = decode_predictions(pred)
                residual = torch.cat((decoded[:, :7] - truth[:, :7], pendulum_error(decoded, truth)), 1)
            else:
                residual = pred - target
            physical[step] += residual.square().sum(0).cpu().numpy()
    return [{"steps": i + 1, "count": int(n), "normalized_rmse": float(np.sqrt(normalized[i] / n)),
             "rmse": np.sqrt(physical[i] / n).tolist()} for i, n in enumerate(counts) if n]


def fit(name, archive, output_root, device):
    directory, previous, epochs = MODELS[name]
    runs = Path("models") / directory / "runs"
    baseline = torch.load(runs / previous / "best.pt", map_location="cpu")
    trial = Trial(**baseline["trial"])
    k = baseline.get("k", 1)
    visible = 11 if name == "simple" else 7
    train, val, test = (Windows(archive, split, k, device) for split in ("train", "validation", "test"))
    hist, cmds = train.history(train.index, visible)
    current = hist[:, -1]
    targets = train.states[train.state_index + 1]
    if name == "advanced2":
        current = F.pad(current, (0, 6))
        targets = encode_targets(targets)
    else:
        targets = targets[:, :visible]
    context = pack_context(hist, cmds)
    inputs, delta = torch.cat((current, context), 1), targets - current
    torch.manual_seed(7)
    model = DynamicsMLP(targets.shape[-1], context.shape[-1], trial).to(device)
    for prefix, values in (("input", inputs), ("delta", delta)):
        getattr(model, prefix + "_mean").copy_(values.mean(0))
        getattr(model, prefix + "_std").copy_(values.std(0, unbiased=False).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial.learning_rate, weight_decay=trial.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.05 * trial.learning_rate)
    horizon = 10 if name == "advanced2" else 1
    output = (output_root / name if output_root else runs / "prefixes")
    output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(train.index), device=device).split(trial.batch_size):
            optimizer.zero_grad(set_to_none=True)
            total, count = 0, 0
            for pred, target, _ in errors(model, name, train, ids, horizon):
                total += ((pred - target) / model.delta_std).square().mean(1).sum()
                count += len(pred)
            (total / count).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        validation = evaluate(model, name, val)
        relevant = validation[:horizon]
        score = sum(row["normalized_rmse"]**2 * row["count"] for row in relevant) / sum(row["count"] for row in relevant)
        if score < best:
            best = score
            checkpoint = {key: value for key, value in baseline.items() if key != "state_dict"}
            checkpoint.update(best_epoch=epoch, objective="valid_prefix_mse", rollout_steps=horizon,
                              state_dict=model.state_dict())
            torch.save(checkpoint, output / "best.pt")
        if epoch == 1 or epoch % 50 == 0:
            print(name, epoch, "validation RMSE", np.sqrt(score), flush=True)
    checkpoint = torch.load(output / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    (output / "test.json").write_text(json.dumps({"best_epoch": checkpoint["best_epoch"],
            "validation": evaluate(model, name, val), "test": evaluate(model, name, test)}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/SimpleModel/runs/prefixes/data.npz"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    with np.load(args.data) as archive:
        for name in args.models:
            fit(name, archive, args.output_root, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
