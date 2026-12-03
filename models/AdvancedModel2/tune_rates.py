"""Compare robust rollout losses and test for delayed generalization in AdvancedModel2."""
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.AdvancedModel2.bounds import load_episodes
from models.AdvancedModel2.train import (
    DRONE_SIZE, ENCODED_NAMES, encode_targets, evaluate, rollout_encoded, supervised_transitions,
)
from models.SimpleModel.train import DynamicsMLP, Trial


ROOT = Path("models/AdvancedModel2/runs")
OUTPUT = ROOT / "rate_study"


def fit(scales, episodes, baseline, name, rate_weight, lr, decay, epochs, subset=None):
    states, actions = episodes["train"]
    torch.manual_seed(7)
    if subset:
        indices = torch.randperm(len(states), device=states.device)[:subset]
        states, actions = states[indices], actions[indices]
    val_s, val_a = episodes["validation"]
    anchor, k = baseline["anchor"], baseline["k"]
    targets = encode_targets(states[:, anchor + 1:])
    val_targets = encode_targets(val_s[:, anchor + 1:])
    trial = replace(Trial(**baseline["trial"]), batch_size=128 if subset else 1024,
                    learning_rate=lr, weight_decay=decay)
    model = DynamicsMLP(targets.size(-1), DRONE_SIZE * (k - 1) + 4 * k, trial).to(states.device)
    for key, value in model.named_buffers():
        value.copy_(scales[key])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    weights = torch.ones(targets.size(-1), device=states.device)
    weights[-2:] = rate_weight

    def metrics(pred, truth):
        rate_error = pred[..., -2:] - truth[..., -2:]
        return rate_error.square().mean(dim=(0, 1)).sqrt().tolist()

    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(states), device=states.device).split(trial.batch_size):
            optimizer.zero_grad(set_to_none=True)
            pred = rollout_encoded(model, states[batch], actions[batch], k, anchor)
            error = (pred - targets[batch]) / model.delta_std
            loss = (F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none") * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        if epoch == 1 or epoch % 10 == 0:
            with torch.no_grad():
                pred = rollout_encoded(model, val_s, val_a, k, anchor)
                val = metrics(pred, val_targets)
                n = min(len(states), 1024)
                pred = rollout_encoded(model, states[:n], actions[:n], k, anchor)
                train = metrics(pred, targets[:n])
            history.append(dict(epoch=epoch, train=train, validation=val))
            score = sum(val)
            if score < best:
                best = score
                checkpoint = {key: value for key, value in baseline.items() if key != "state_dict"}
                checkpoint.update(best_epoch=epoch, trial=asdict(trial), state_dict=model.state_dict(),
                                  objective="weighted_huber_rollout", rate_weight=rate_weight)
                torch.save(checkpoint, folder / "best.pt")
    (folder / "history.json").write_text(json.dumps(history, indent=2))
    print(name, min(history, key=lambda row: sum(row["validation"])), flush=True)
    return best


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline = torch.load(ROOT / "tuning/best.pt", map_location="cpu")
    with np.load(ROOT / "data.npz") as data:
        episodes = load_episodes(data, device)
    k, anchor = baseline["k"], baseline["anchor"]
    pairs, contexts = supervised_transitions(episodes["train"], k, anchor)
    current, target = pairs.unbind(dim=1)
    scales = {}
    for prefix, values in (("input", torch.cat((current, contexts[:, 0]), dim=1)), ("delta", target - current)):
        low, high = torch.quantile(values, torch.tensor([0.001, 0.999], device=device), dim=0)
        bounded = values.clamp(low, high)
        scales[prefix + "_mean"] = bounded.mean(0)
        scales[prefix + "_std"] = bounded.std(0, unbiased=False).clamp_min(1e-6)
    trials = [
        ("balanced", 1, .001, .00001, 120, None),
        ("rate4", 4, .001, .00001, 120, None),
        ("rate8_slow", 8, .0004, .01, 120, None),
        ("small_weak_decay", 4, .001, .00001, 1500, 512),
        ("small_strong_decay", 4, .001, 1., 1500, 512),
    ]
    scores = {config[0]: fit(scales, episodes, baseline, *config) for config in trials}
    winner = min(scores, key=scores.get)
    test = episodes["test"]
    joint_rates = test[0][:, anchor + 1:, -2:]
    reports = {"zero_rate": {
        "rate_rollout_rmse": joint_rates.square().mean((0, 1)).sqrt().tolist(),
        "final_rate_rmse": joint_rates[:, -1].square().mean(0).sqrt().tolist(),
    }}
    for name, file in (("one_step", ROOT / "tuning/best.pt"), ("rollout", ROOT / "rollout/best.pt"),
                       (winner, OUTPUT / winner / "best.pt")):
        checkpoint = torch.load(file, map_location=device)
        model = DynamicsMLP(len(ENCODED_NAMES), DRONE_SIZE * (k - 1) + 4 * k, Trial(**checkpoint["trial"])).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        report = evaluate(model, supervised_transitions(test, k, anchor), test, k=k, anchor=anchor)
        with torch.no_grad():
            pred = rollout_encoded(model, *test, k, anchor)
            err = pred - encode_targets(test[0][:, anchor + 1:])
            report["rate_rollout_rmse"] = err[..., -2:].square().mean((0, 1)).sqrt().tolist()
            report["rollout_rmse_baseline_scale"] = (err / baseline["state_dict"]["delta_std"].to(device)).square().mean().sqrt().item()
        reports[name] = report
    (OUTPUT / "comparison.json").write_text(json.dumps(dict(winner=winner, validation_scores=scores, test=reports), indent=2))


if __name__ == "__main__":
    main()
