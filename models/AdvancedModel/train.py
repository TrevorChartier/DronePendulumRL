"""Select a history length, tune the MLP, and repeat the history sweep."""

import argparse
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.SimpleModel.compare_hyperparameters import COMPARISONS, METRICS
from models.SimpleModel.train import DynamicsMLP, Trial, prediction_metrics, train_trial


def pack_context(states, actions):
    """Pack earlier states and all aligned actions for the shared dynamics MLP.

    Parameters
    ----------
    states : torch.Tensor, shape (..., k, S)
        Observed states from oldest through current.
    actions : torch.Tensor, shape (..., k, A)
        Actions aligned with those states, ending with the current command.

    Returns
    -------
    torch.Tensor, shape (..., (k - 1) * S + k * A)
        Flattened earlier states followed by flattened actions, oldest first.
    """
    return torch.cat((states[..., :-1, :].flatten(-2), actions.flatten(-2)), dim=-1)


def predict_next(model, states, actions):
    """Predict the next observable state from an ordered window and current command.

    Parameters
    ----------
    model : DynamicsMLP
        Trained MLP initialized for this history length.
    states : torch.Tensor, shape (..., k, S)
        Observed or predicted states ending at the current timestep.
    actions : torch.Tensor, shape (..., k, A)
        Previous commands and the current command, aligned to states.

    Returns
    -------
    torch.Tensor, shape (..., S)
        Next observable state in physical units.
    """
    return model.predict(states[..., -1, :], pack_context(states, actions))


def build_transitions(episodes, k, anchor):
    """Create teacher-forced examples at common timesteps for every history length.

    Parameters
    ----------
    episodes : tuple[torch.Tensor, torch.Tensor]
        States (N, T + 1, S) and actions (N, T, A) from N independent episodes.
    k : int
        Number of input state/action pairs.
    anchor : int
        First timestep used for prediction, shared across configurations.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Current/next states (M, 2, S) and packed contexts (M, 1, (k - 1) * S + k * A).
    """
    states, actions = episodes
    windows = torch.arange(anchor, actions.shape[1], device=states.device)[:, None]
    windows = windows + torch.arange(1 - k, 1, device=states.device)
    contexts = pack_context(states[:, windows], actions[:, windows]).flatten(0, 1)
    pairs = states.unfold(1, 2, 1)[:, anchor:].transpose(-1, -2).flatten(0, 1)
    return pairs, contexts.unsqueeze(1)


@torch.no_grad()
def evaluate_history(model, transitions, episodes, *, k, anchor):
    """Score one-step predictions and recursively roll forward from true history.

    Parameters
    ----------
    model : DynamicsMLP
        Fitted history model with normalized state-change outputs.
    transitions : tuple[torch.Tensor, torch.Tensor]
        Current/next states and packed contexts produced by build_transitions.
    episodes : tuple[torch.Tensor, torch.Tensor]
        Reference state and action sequences with warm-up and rollout portions.
    k : int
        Number of input state/action pairs.
    anchor : int
        Shared rollout starting index after the warm-up.

    Returns
    -------
    dict[str, float or list[float]]
        One-step, persistence, and per-step rollout errors.
    """
    pairs, contexts = transitions
    current, target = pairs.unbind(dim=1)
    error = model.predict(current, contexts[:, 0]) - target
    states, actions = episodes
    window = states[:, anchor + 1 - k:anchor + 1]
    rollout_errors = []
    for step in range(anchor, actions.shape[1]):
        action_window = actions[:, step + 1 - k:step + 1]
        prediction = predict_next(model, window, action_window)
        rollout_errors.append(prediction - states[:, step + 1])
        window = torch.cat((window[:, 1:], prediction.unsqueeze(1)), dim=1)
    return prediction_metrics(model.delta_std, error, current - target, torch.stack(rollout_errors, dim=1))


def fit(trial, k, anchor, episodes, epochs, seed, device):
    """Train one configuration and score it on the common validation episodes.

    Parameters
    ----------
    trial : Trial
        Architecture and optimizer settings.
    k, anchor : int
        History length and shared first prediction index.
    episodes : dict[str, tuple[torch.Tensor, torch.Tensor]]
        Training, validation, and test episode arrays on the training device.
    epochs, seed : int
        Full epoch budget and reproducibility seed.
    device : str
        PyTorch device for the model and data.

    Returns
    -------
    tuple[DynamicsMLP, dict]
        Selected model and its report including history length and learning curves.
    """
    data = {
        split: build_transitions(episodes[split], k, anchor)
        for split in ("train", "validation")
    }
    data["validation_rollout"] = episodes["validation"]
    print(f"k={k} · {trial.name}", flush=True)
    model, report = train_trial(
        trial, data, epochs, epochs, seed, device,
        evaluate_trial=partial(evaluate_history, k=k, anchor=anchor),
    )
    return model, {"k": k, **report}


def history_plot(initial, final, output):
    """Compare validation scores and learning curves before and after MLP tuning.

    Parameters
    ----------
    initial, final : list[dict]
        One report per history length for the initial and tuned architectures.
    output : pathlib.Path
        Output location for the PNG.

    Returns
    -------
    None
        Saves the figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for reports, label, style in ((initial, "SimpleModel settings", "o--"), (final, "Tuned settings", "s-")):
        for ax, key, title in zip(
            axes, ("score", "one_step", "rollout"),
            ("Selection score", "One-step RMSE", "Ten-step RMSE"),
        ):
            values = [report["history"][report["best_epoch"] - 1][key] for report in reports]
            ax.plot([report["k"] for report in reports], values, style, label=label)
            ax.set_title(title)
            ax.set_xlabel("History length k")
            ax.set_xticks([report["k"] for report in reports])
            ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("AdvancedModel · History length comparison")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def architecture_plots(reports, baseline, k, output):
    """Plot the one-setting-at-a-time hyperparameter learning curves.

    Parameters
    ----------
    reports : dict[tuple[str, object], dict]
        Trial reports indexed by varied setting and value.
    baseline : dict
        Report from the first history sweep at the selected k.
    k : int
        History length held constant during the hyperparameter sweep.
    output : pathlib.Path
        Directory for the produced figures.

    Returns
    -------
    None
        Writes training, one-step, and rollout learning-curve plots.
    """
    for metric, title, ylabel in METRICS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, layout="constrained")
        fig.suptitle(f"AdvancedModel · {title} · k={k}")
        for ax, (label, field, values) in zip(axes.flat, COMPARISONS):
            default = baseline["trial"][field]
            if default not in values:
                values = (*values, default)
            for value in values:
                report = baseline if value == default else reports[field, value]
                rows = report["history"]
                ax.plot(
                    [row["epoch"] for row in rows],
                    [row[metric] for row in rows],
                    "--" if value == default else "-",
                    label=f"{value:g}" if isinstance(value, (int, float)) else value,
                )
            ax.set_title(label, loc="left")
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(title="Dashed = baseline", frameon=False, fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("Epoch")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        fig.savefig(output / f"{metric}.png", dpi=180)
        plt.close(fig)


def main():
    """Execute the three sweeps and evaluate the final validation winner on test episodes.

    Returns
    -------
    None
        Writes reports, graphs, and a loadable checkpoint to the output directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/AdvancedModel/runs/data.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("models/SimpleModel/runs/sweep/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/AdvancedModel/runs/sweep"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    print(f"Running AdvancedModel sweeps on {device}", flush=True)
    initial_trial = Trial(**torch.load(args.baseline, map_location="cpu")["trial"])
    with np.load(args.data, allow_pickle=False) as dataset:
        lengths = dataset["history_lengths"].tolist()
        anchor = max(lengths) - 1
        episodes = {
            split: tuple(torch.from_numpy(dataset[f"{split}_{kind}"]).to(device) for kind in ("states", "actions"))
            for split in ("train", "validation", "test")
        }
        schema = {
            "state_names": dataset["state_names"].tolist(),
            "action_names": dataset["action_names"].tolist(),
            "control_dt": float(dataset["control_dt"]),
            "rollout_steps": int(dataset["rollout_steps"]),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    study = {
        **schema, "seed": args.seed, "epochs": args.epochs, "device": device, "anchor": anchor,
        "dataset": str(args.data), "baseline_checkpoint": str(args.baseline),
        "training_episodes": len(episodes["train"][0]), "initial_history": [],
        "hyperparameters": [], "final_history": [],
    }

    print("Stage 1 · history sweep with SimpleModel settings", flush=True)
    for k in lengths:
        _, report = fit(initial_trial, k, anchor, episodes, args.epochs, args.seed, device)
        study["initial_history"].append(report)
    initial = min(study["initial_history"], key=lambda report: report["score"])
    k = initial["k"]
    study["hyperparameters"].append(initial)
    (args.output / "study.json").write_text(json.dumps(study, indent=2) + "\n")

    print(f"Stage 2 · hyperparameters at k={k}", flush=True)
    variations = {}
    for _, field, values in COMPARISONS:
        for value in values:
            if value == getattr(initial_trial, field):
                continue
            trial = replace(initial_trial, name=f"{field}_{value}", **{field: value})
            _, report = fit(trial, k, anchor, episodes, args.epochs, args.seed, device)
            variations[field, value] = report
            study["hyperparameters"].append(report)
            (args.output / "study.json").write_text(json.dumps(study, indent=2) + "\n")
    tuned = Trial(**min(study["hyperparameters"], key=lambda report: report["score"])["trial"])
    architecture_plots(variations, initial, k, args.output)

    print(f"Stage 3 · history sweep with {tuned.name}", flush=True)
    best_model = best_report = None
    for k in lengths:
        model, report = fit(tuned, k, anchor, episodes, args.epochs, args.seed, device)
        study["final_history"].append(report)
        if best_report is None or report["score"] < best_report["score"]:
            best_model, best_report = model, report
        (args.output / "study.json").write_text(json.dumps(study, indent=2) + "\n")
    history_plot(study["initial_history"], study["final_history"], args.output / "history_length.png")

    k = best_report["k"]
    test_episodes = episodes["test"]
    test = evaluate_history(best_model, build_transitions(test_episodes, k, anchor), test_episodes, k=k, anchor=anchor)
    summary = {
        **schema, "k": k, "trial": asdict(tuned), "best_epoch": best_report["best_epoch"],
        "validation": best_report["validation"], "test": test,
    }
    torch.save(
        {**schema, "k": k, "trial": asdict(tuned),
         "state_dict": {name: value.cpu() for name, value in best_model.state_dict().items()}},
        args.output / "best.pt",
    )
    (args.output / "test.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Selected k={k}, {tuned.name}. Wrote {args.output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
