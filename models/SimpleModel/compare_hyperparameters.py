"""Train controlled SimpleModel comparisons and plot their learning curves."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__:
    from .train import TRIALS, train_trial
else:
    from train import TRIALS, train_trial


BASELINE = next(trial for trial in TRIALS if trial.name == "tanh_256x3")
COMPARISONS = (
    ("Hidden layers", "depth", (1, 2, 3, 4)),
    ("Units per hidden layer", "width", (64, 128, 256, 384)),
    ("Initial learning rate α", "learning_rate", (0.0003, 0.001, 0.003)),
    ("Activation", "activation", ("tanh", "silu", "gelu", "relu")),
    ("Batch size", "batch_size", (1024, 2048, 4096)),
    ("AdamW weight decay", "weight_decay", (0.0, 1e-5, 1e-3)),
)
METRICS = (
    ("training_mse", "Training MSE", "Normalized state-change MSE"),
    ("one_step", "One-step validation error", "Normalized RMSE at 0.1 s"),
    ("rollout", "Ten-step validation error", "Normalized RMSE at 1 s"),
)


def configurations():
    """Yield the baseline and variants that each change one hyperparameter.

    Returns
    -------
    Iterator[Trial]
        Baseline followed by each distinct comparison configuration.
    """
    yield BASELINE
    for _, field, values in COMPARISONS:
        for value in values:
            if value != getattr(BASELINE, field):
                yield replace(BASELINE, name=f"{field}_{value}", **{field: value})


def plot_curves(reports, metadata, output):
    """Plot training loss and both validation metrics by epoch for each hyperparameter.

    Parameters
    ----------
    reports : dict[str, dict]
        Trial reports keyed by configuration name.
    metadata : dict[str, object]
        Study settings, including integer sample count and seed.
    output : pathlib.Path
        Existing directory for the plots.

    Returns
    -------
    None
        Writes one PNG for each metric.
    """
    for metric, title, ylabel in METRICS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, layout="constrained")
        fig.suptitle(
            f"SimpleModel · {title}\n"
            f"{metadata['samples']:,} training transitions · seed {metadata['seed']}",
            fontsize=15,
        )
        for ax, (label, field, values) in zip(axes.flat, COMPARISONS):
            for value in values:
                baseline = value == getattr(BASELINE, field)
                name = BASELINE.name if baseline else f"{field}_{value}"
                history = reports[name]["history"]
                options = {"color": "#243243", "linestyle": "--", "zorder": 4} if baseline else {}
                ax.plot(
                    [row["epoch"] for row in history],
                    [row[metric] for row in history],
                    label=f"{value:g}" if isinstance(value, (int, float)) else value,
                    linewidth=1.7,
                    **options,
                )
            ax.set_title(label, loc="left")
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(title="Dashed = baseline", fontsize=8, title_fontsize=8, frameon=False)
        for ax in axes[-1]:
            ax.set_xlabel("Epoch")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        fig.savefig(output / f"{metric}.png", dpi=180, facecolor="white")
        plt.close(fig)


def main():
    """Parse study settings, train the comparisons, and save the reports and plots.

    Returns
    -------
    None
        Writes the study JSON and figures to the output directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/SimpleModel/runs/data.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/SimpleModel/runs/hyperparameters"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    with np.load(args.data, allow_pickle=False) as dataset:
        data = {
            split: tuple(torch.from_numpy(dataset[f"{split}_{kind}"]).to(device) for kind in ("states", "actions"))
            for split in ("train", "validation", "validation_rollout")
        }
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": str(args.data),
        "samples": len(data["train"][0]),
        "epochs": args.epochs,
        "seed": args.seed,
        "device": device,
        "baseline": BASELINE.name,
    }
    reports = {}
    print(f"Training hyperparameter comparisons on {device}", flush=True)
    for trial in configurations():
        # Give every configuration the same epoch budget and cosine schedule.
        _, report = train_trial(trial, data, args.epochs, args.epochs, args.seed, device)
        reports[trial.name] = report
        (args.output / "study.json").write_text(json.dumps({**metadata, "trials": reports}, indent=2) + "\n")
    plot_curves(reports, metadata, args.output)


if __name__ == "__main__":
    main()
