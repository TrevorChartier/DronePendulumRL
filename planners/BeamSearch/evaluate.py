"""Sweep beam-search settings and compare closed-loop MuJoCo results."""

import argparse
from dataclasses import asdict, replace
from functools import partial
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from planners.RandomShooting.evaluate import episode_metrics, wrap
from planners.RandomShooting.evaluate_damping import metrics as damping_metrics, plot as damping_plot, reset_disturbance
from planners.RandomShooting.oracle import MujocoPredictor
from planners.RandomShooting.planner import (
    POSITION_SCALES_M, STATE_SCALES, PlannerConfig, Predictor, RandomShooting, normalize_q,
)
from planners.simulation import START_HEIGHT_M, make_simulator, run_episode
from planners.BeamSearch.oracle import BeamMujocoPredictor
from planners.BeamSearch.planner import BeamConfig, BeamSearch
from models.SimpleModel.generate_data import ACTION_LOWER, ACTION_UPPER, DRONE_STATE_SIZE, reset_pose


DISTURBANCES = (("Upper joint · 20°", (20, 0)), ("Lower joint · 30°", (0, 30)))
GRID = tuple(BeamConfig(width=w, samples=n, horizon=h)
             for w, n, h in product((2, 8, 16), (8, 16, 32), (5, 10, 20, 50)))


def realized_cost(episode, config):
    """Compute the mean realized stage cost in the shared planner objective.

    Parameters
    ----------
    episode : dict
        MuJoCo trajectory from run_episode.
    config : PlannerConfig
        State, effort, slew, and displacement weights.

    Returns
    -------
    float
        Mean stage cost on actual states and commands.
    """
    s, p, a = (episode[key] for key in ("state", "position", "action"))
    s = s[1:]
    error = np.column_stack((
        s[:, :2], np.arctan2(s[:, 3], s[:, 2]), s[:, 4:DRONE_STATE_SIZE],
        wrap(s[:, DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2]),
        s[:, DRONE_STATE_SIZE + 2:DRONE_STATE_SIZE + 4],
    ))
    hover = np.array([episode["hover_thrust"], 0, 0, 0])
    action_scale = (np.asarray(ACTION_UPPER) - ACTION_LOWER) / 2
    delta = np.diff(np.vstack((hover, a)), axis=0)
    return float(np.mean(
        (error / STATE_SCALES)**2 @ np.asarray(normalize_q(config.q))
        + ((a - hover) / action_scale)**2 @ np.asarray(config.r)
        + (delta / action_scale)**2 @ np.asarray(config.t)
        + ((p[1:] - p[0]) / POSITION_SCALES_M)**2 @ np.asarray(config.u)
    ))


def rank(report):
    """Order candidates by failure count, then realized flight cost.

    Parameters
    ----------
    report : dict
        Evaluation record with per-episode results.

    Returns
    -------
    tuple[int, float]
        Number of incomplete episodes and mean realized cost.
    """
    rows = report["episodes"]
    return (sum(row["outcome"] != "time_limit" for row in rows),
            float(np.mean([row["stage_cost"] for row in rows])))


def assess(sim, predictor, config, settings, duration, factory):
    """Evaluate one setting on a shared list of starts.

    Parameters
    ----------
    sim : IdealRateSimulator
        Simulator reset before each episode.
    predictor : Predictor or None
        Dynamics adapter, or None for fixed hover.
    config : PlannerConfig
        Search settings and cost weights.
    settings : list[tuple[str, int, Callable]]
        Labels, seeds, and reset functions.
    duration : float
        Flight time limit in seconds.
    factory : type
        Planner implementation.

    Returns
    -------
    dict
        Settings and measured closed-loop metrics for each start.
    """
    reports = []
    for label, seed, reset in settings:
        trace = run_episode(sim, seed, predictor, config, duration, reset=reset, planner_factory=factory)
        reports.append({"start": label, **episode_metrics(trace), **damping_metrics(trace),
                        "stage_cost": realized_cost(trace, config)})
    return {"config": asdict(config), "episodes": reports}


def plot_sweep(report, output):
    """Plot screening cost and held-out performance.

    Parameters
    ----------
    report : dict
        Complete learned-model evaluation.
    output : pathlib.Path
        Directory for the figures.

    Returns
    -------
    None
        Writes screen.png and held_out.png.
    """
    widths, horizons, samples = (2, 8, 16), (5, 10, 20, 50), (8, 16, 32)
    values = np.empty((3, 3, 4))
    failures = np.empty_like(values, dtype=int)
    for record in report["grid"]:
        cfg = record["config"]
        idx = (widths.index(cfg["width"]), samples.index(cfg["samples"]), horizons.index(cfg["horizon"]))
        failures[idx], values[idx] = rank(record)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for i, ax in enumerate(axes):
        image = ax.imshow(values[i], vmin=values.min(), vmax=values.max(), cmap="viridis_r", aspect="auto")
        for row, col in product(range(3), range(4)):
            color = "white" if values[i, row, col] > (values.min() + values.max()) / 2 else "black"
            ax.text(col, row, f"{values[i, row, col]:.2f}\n({failures[i, row, col]} crashes)",
                    ha="center", va="center", fontsize=8, color=color)
        ax.set(xticks=range(4), xticklabels=horizons, yticks=range(3), yticklabels=samples,
               xlabel="Horizon (steps)", ylabel="Children per path", title=f"Beam width {widths[i]}")
    fig.colorbar(image, ax=axes, label="Mean actual stage cost")
    fig.savefig(output / "screen.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    cases = report["held_out"]
    labels = list(cases)
    for ax, key, title in zip(axes, ("seconds", "stage_cost", "planning_p95_ms"),
                              ("Survival time (s)", "Mean actual stage cost", "Planning latency p95 (ms)")):
        series = [[row[key] for row in records["episodes"] if row[key] is not None]
                  for records in cases.values()]
        ax.boxplot(series)
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=25, ha="right")
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("SimpleModel MPC · held-out random starts")
    fig.savefig(output / "held_out.png", dpi=180)
    plt.close(fig)


def learned_sweep(output, device):
    """Screen 36 beam shapes, tune sampling and discount, and test finalists.

    Parameters
    ----------
    output : pathlib.Path
        Directory for reports and plots.
    device : str or None
        Inference device override.

    Returns
    -------
    None
        Writes the learned-model study and figures.
    """
    sim, predictor = make_simulator(), Predictor("simple", device=device)
    controlled = [(name, 7, partial(reset_disturbance, angles_deg=angles)) for name, angles in DISTURBANCES]
    screen = controlled + [(f"Random seed {seed}", seed, reset_pose) for seed in (100, 106)]
    report = {"device": str(predictor.device), "start_height_m": START_HEIGHT_M,
              "screen_duration": 4, "held_out_duration": 10, "grid": [], "refinement": []}
    path = output / "learned.json"
    for config in GRID:
        result = assess(sim, predictor, config, screen, 4, BeamSearch)
        report["grid"].append(result)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"B={config.width} N={config.samples} H={config.horizon}: {rank(result)}", flush=True)
    first = min(report["grid"], key=rank)
    best = BeamConfig(**first["config"])
    for gamma, local in product((0.90, 0.98, 1.0), (0.0, 0.5, 1.0)):
        if (gamma, local) == (best.gamma, best.local_fraction):
            continue
        config = replace(best, gamma=gamma, local_fraction=local)
        result = assess(sim, predictor, config, screen, 4, BeamSearch)
        report["refinement"].append(result)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"gamma={gamma} local={local}: {rank(result)}", flush=True)
    winner = min([first, *report["refinement"]], key=rank)
    best = BeamConfig(**winner["config"])
    report["selected"] = asdict(best)
    short = BeamConfig(**min(
        [row for row in report["grid"] if row["config"]["horizon"] <= 10], key=rank,
    )["config"])
    held_out = [(f"Random seed {seed}", seed, reset_pose) for seed in range(200, 216)]
    report["held_out"] = {
        "Fixed hover": assess(sim, None, PlannerConfig(), held_out, 10, BeamSearch),
        "Random shooting": assess(sim, predictor, PlannerConfig(), held_out, 10, RandomShooting),
        "Selected beam": assess(sim, predictor, best, held_out, 10, BeamSearch),
        "Short beam": assess(sim, predictor, short, held_out, 10, BeamSearch),
    }
    report["disturbances"] = {
        "Random shooting": assess(sim, predictor, PlannerConfig(), controlled, 8, RandomShooting),
        "Selected beam": assess(sim, predictor, best, controlled, 8, BeamSearch),
    }
    path.write_text(json.dumps(report, indent=2) + "\n")
    plot_sweep(report, output)


def oracle_sweep(output):
    """Compare bounded exact-physics beam configurations against random shooting and hover.

    Parameters
    ----------
    output : pathlib.Path
        Directory for the diagnostic report and plot.

    Returns
    -------
    None
        Writes oracle.json and oracle_damping.png.
    """
    sim = make_simulator()
    exact, beam = MujocoPredictor(sim), BeamMujocoPredictor(sim)
    configs = (
        ("Fixed hover", None, PlannerConfig(), RandomShooting),
        ("Random shooting", exact, PlannerConfig(samples=64), RandomShooting),
        ("Beam 4×8 · H10", beam, BeamConfig(width=4, samples=8, horizon=10), BeamSearch),
        ("Beam 4×8 · H20", beam, BeamConfig(width=4, samples=8, horizon=20), BeamSearch),
        ("Beam 8×8 · H10", beam, BeamConfig(width=8, samples=8, horizon=10), BeamSearch),
    )
    results, traces = {}, {}
    for label, angles in DISTURBANCES:
        results[label], traces[label] = {}, {}
        for name, predictor, config, factory in configs:
            trace = run_episode(sim, 7, predictor, config, 8, reset=partial(reset_disturbance, angles_deg=angles),
                                planner_factory=factory)
            traces[label][name] = trace
            results[label][name] = {**damping_metrics(trace), "stage_cost": realized_cost(trace, config)}
            print(label, name, results[label][name], flush=True)
    (output / "oracle.json").write_text(json.dumps({
        "start_height_m": START_HEIGHT_M, "duration": 8, "seed": 7,
        "configs": {name: asdict(config) for name, _, config, _ in configs}, "episodes": results,
    }, indent=2) + "\n")
    representative = {
        label: {"Fixed hover": rows["Fixed hover"], "Random shooting": rows["Random shooting"],
                "Best exact beam": rows[min(list(rows)[2:], key=lambda key: results[label][key]["stage_cost"])]}
        for label, rows in traces.items()
    }
    damping_plot(representative, output / "oracle_damping.png", title="Pendulum damping with exact MuJoCo dynamics")


def main():
    """Run the learned-model sweep, exact-physics check, or both.

    Returns
    -------
    None
        Writes evaluation artifacts to the output directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("planners/BeamSearch/runs/sweep"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--part", choices=("learned", "oracle", "both"), default="both")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.part in ("learned", "both"):
        learned_sweep(args.output, args.device)
    if args.part in ("oracle", "both"):
        oracle_sweep(args.output)


if __name__ == "__main__":
    main()
