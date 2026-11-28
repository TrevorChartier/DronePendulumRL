"""Tune AdvancedModel2 on pendulum-specific validation errors."""

import argparse
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from AdvancedModel2.train import evaluate, supervised_transitions
from SimpleModel.train import Trial, train_trial


ANGLE_RATE_SCALES = np.array([1.0, 1.0, 10.0, 10.0])
VARIATIONS = (
    ("width", 384), ("depth", 4), ("activation", "gelu"), ("activation", "silu"),
    ("learning_rate", 0.001), ("batch_size", 512), ("batch_size", 2048),
    ("weight_decay", 0.001),
)


def pendulum_score(metrics):
    """Rank checkpoints using only the four pendulum outputs.

    Parameters
    ----------
    metrics : dict[str, float or list[float]]
        Validation metrics with physical-unit RMSE for each output.

    Returns
    -------
    float
        Scaled one-step pendulum RMSE plus 0.1 times scaled ten-step RMSE.
    """
    one_step, ten_step = (
        np.linalg.norm(np.asarray(metrics[key][-4:]) / ANGLE_RATE_SCALES) / 2
        for key in ("one_step_rmse", "rollout_final_rmse")
    )
    return float(one_step + 0.1 * ten_step)


def fit(episodes, trial, k, anchor, epochs, seed, device):
    """Fit one history configuration with pendulum-specific checkpoint selection.

    Parameters
    ----------
    episodes : dict[str, tuple[torch.Tensor, torch.Tensor]]
        Episode splits containing full states (N, T + 1, 11) and commands (N, T, 4).
    trial : Trial
        Architecture and optimizer settings.
    k, anchor, epochs, seed : int
        History length, rollout start index, epoch budget, and training seed.
    device : str
        Device holding the model and training data.

    Returns
    -------
    tuple[DynamicsMLP, dict]
        Selected weights and training report with k and validation metrics.
    """
    data = {split: supervised_transitions(episodes[split], k, anchor)
            for split in ("train", "validation")}
    data["validation_rollout"] = episodes["validation"]
    print(f"k={k} · {trial.name} · {epochs} epochs", flush=True)
    model, report = train_trial(
        trial, data, epochs, epochs, seed, device,
        evaluate_trial=partial(evaluate, k=k, anchor=anchor), selection_score=pendulum_score,
    )
    return model, {"k": k, **report}


def main():
    """Screen history and architecture settings, then train and save the best candidate.

    Returns
    -------
    None
        Writes tuning and test reports and the candidate checkpoint to the output directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("AdvancedModel2/runs/data.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("AdvancedModel2/runs/sweep/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("AdvancedModel2/runs/tuning"))
    parser.add_argument("--screen-epochs", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.screen_epochs, args.epochs) < 1:
        parser.error("Epoch counts must be positive.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    baseline = torch.load(args.baseline, map_location="cpu")
    architecture = Trial(**baseline["trial"])
    with np.load(args.data, allow_pickle=False) as dataset:
        lengths = dataset["history_lengths"].tolist()
        anchor = max(lengths) - 1
        episodes = {
            split: tuple(torch.from_numpy(dataset[f"{split}_{kind}"]).to(device)
                         for kind in ("states", "actions"))
            for split in ("train", "validation", "test")
        }
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": args.seed, "screen_epochs": args.screen_epochs, "epochs": args.epochs,
        "device": device, "baseline": str(args.baseline), "scales": ANGLE_RATE_SCALES.tolist(),
        "history": [], "hyperparameters": [],
    }
    path = args.output / "study.json"
    for k in lengths:
        _, result = fit(episodes, architecture, k, anchor, args.screen_epochs, args.seed, device)
        report["history"].append(result)
        path.write_text(json.dumps(report, indent=2) + "\n")
    best = min(report["history"], key=lambda result: result["score"])
    k = best["k"]
    for name, value in VARIATIONS:
        if value == getattr(architecture, name):
            continue
        trial = replace(architecture, name=f"{name}_{value}", **{name: value})
        _, result = fit(episodes, trial, k, anchor, args.screen_epochs, args.seed, device)
        report["hyperparameters"].append(result)
        path.write_text(json.dumps(report, indent=2) + "\n")
    best = min([best, *report["hyperparameters"]], key=lambda result: result["score"])
    trial = Trial(**best["trial"])
    model, result = fit(episodes, trial, k, anchor, args.epochs, args.seed, device)
    report["refit"] = result
    test_episodes = episodes["test"]
    test = evaluate(model, supervised_transitions(test_episodes, k, anchor),
                    test_episodes, k=k, anchor=anchor)
    schema = {key: baseline[key] for key in (
        "input_state_names", "state_names", "encoded_state_names", "action_names",
        "control_dt", "rollout_steps",
    )}
    metadata = {**schema, "k": k, "anchor": anchor, "trial": asdict(trial),
                "best_epoch": result["best_epoch"]}
    torch.save({**metadata, "state_dict": {name: value.cpu() for name, value in model.state_dict().items()}},
               args.output / "best.pt")
    (args.output / "test.json").write_text(json.dumps({**metadata, "test": test}, indent=2) + "\n")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected k={k}, {trial.name}, pendulum validation score {result['score']:.6f}", flush=True)


if __name__ == "__main__":
    main()
