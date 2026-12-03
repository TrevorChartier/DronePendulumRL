"""Evaluate SimpleModel random shooting on matched MuJoCo starts and plot the results."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from planners.RandomShooting.planner import MODEL_PATHS, PlannerConfig, Predictor, add_cost_arguments
from planners.simulation import START_HEIGHT_M, make_simulator, run_episode
from models.SimpleModel.generate_data import CONTROL_DT, DRONE_STATE_SIZE, STATE_NAMES


def wrap(angles):
    """Map angles to their principal values.

    Parameters
    ----------
    angles : numpy.ndarray, any shape
        Angles in radians.

    Returns
    -------
    numpy.ndarray
        Wrapped radians with the input shape.
    """
    return np.arctan2(np.sin(angles), np.cos(angles))


def episode_metrics(episode):
    """Measure stability, swing, effort, and planner timing over one episode.

    Parameters
    ----------
    episode : dict
        Measured states, positions, commands, and timings from run_episode.

    Returns
    -------
    dict
        Scalar episode metrics in physical units.
    """
    state, pos, actions = (episode[key] for key in ("state", "position", "action"))
    angles = np.column_stack((state[:, DRONE_STATE_SIZE], state[:, DRONE_STATE_SIZE] + state[:, DRONE_STATE_SIZE + 1]))
    delays = episode["planning_ms"]
    delays = delays[np.isfinite(delays)]
    return {
        "seed": episode["seed"], "outcome": episode["outcome"],
        "seconds": float(episode["time"][-1]),
        "horizontal_drift_m": float(np.linalg.norm(pos[-1, :2] - pos[0, :2])),
        "altitude_min_m": float(pos[:, 2].min()),
        "speed_rms_m_s": float(np.sqrt(np.mean(np.sum(state[:, 4:7]**2, axis=1)))),
        "link_swing_rms_deg": np.rad2deg(np.sqrt(np.mean(wrap(angles)**2, axis=0))).tolist(),
        "rate_command_rms_deg_s": float(np.rad2deg(np.sqrt(np.mean(actions[:, 1:]**2)))),
        "planning_p95_ms": float(np.quantile(delays, .95)) if len(delays) else None,
        "planning_fraction_over_dt": float(np.mean(delays > 1000 * CONTROL_DT)) if len(delays) else None,
    }


def plots(groups, info, reference, output):
    """Plot survival, representative trajectories, and model error under control.

    Parameters
    ----------
    groups : dict[str, list[dict]]
        Recorded episodes grouped by controller.
    info : dict
        Evaluation settings including duration and primary horizon.
    reference : numpy.ndarray, shape (N, 2, 11)
        Independent transition pairs from SimpleModel training.
    output : pathlib.Path
        Directory for the generated PNGs.

    Returns
    -------
    dict
        Per-feature coverage and error diagnostics, and the plotted seed.
    """
    primary = f"H={info['horizon']}"
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
    t = np.linspace(0, info["duration"], 601)
    for label, episodes in groups.items():
        rows = [episode_metrics(ep) for ep in episodes]
        times = np.array([row["seconds"] for row in rows])
        complete = np.array([row["outcome"] == "time_limit" for row in rows])
        survival = (complete[:, None] | (times[:, None] > t)).mean(axis=0)
        axes[0].step(t, survival, where="post", label=label)
    axes[0].set(xlabel="Simulated seconds", ylabel="Fraction without floor contact or failure", ylim=(0, 1.04))
    axes[0].legend(frameon=False)
    for ax, key, label in zip(axes[1:], ("speed_rms_m_s", "horizontal_drift_m"),
                              ("RMS drone speed (m/s)", "Final horizontal drift (m)")):
        ax.boxplot([[episode_metrics(ep)[key] for ep in episodes] for episodes in groups.values()])
        ax.set_xticks(range(1, len(groups) + 1), list(groups), rotation=20)
        ax.set_ylabel(label)
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"SimpleModel MPC · {len(groups[primary])} matched starts")
    fig.savefig(output / "performance.png", dpi=180)
    plt.close(fig)

    ranked = sorted(groups[primary], key=lambda ep: (ep["time"][-1], ep["seed"]))
    selected = ranked[len(ranked) // 2]
    baseline = next(ep for ep in groups["Fixed hover"] if ep["seed"] == selected["seed"])
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, layout="constrained")
    for ep, label, color in ((baseline, "Fixed hover", "#737b86"), (selected, primary, "#067a70")):
        t, s, p, u = (ep[key] for key in ("time", "state", "position", "action"))
        series = (
            (p[:, 2], "Altitude (m)"),
            (np.linalg.norm(p[:, :2] - p[0, :2], axis=1), "Horizontal drift (m)"),
            (np.linalg.norm(s[:, 4:7], axis=1), "Speed (m/s)"),
            (np.rad2deg(np.arccos(np.clip(np.cos(s[:, 0])*np.cos(s[:, 1]), -1, 1))), "Tilt (degrees)"),
            (np.rad2deg(wrap(s[:, DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2])), "Joint angles (degrees)"),
            (u[:, 0] / ep["hover_thrust"], "Thrust / hover"),
        )
        for index, (ax, (values, title)) in enumerate(zip(axes.flat, series)):
            if index == 4:
                ax.plot(t, values[:, 0], color=color, label=f"{label} θ₁")
                ax.plot(t, values[:, 1], color=color, linestyle="--", label=f"{label} θ₂")
            elif index == 5:
                ax.step(t, np.r_[values, values[-1]], where="post", color=color)
            else:
                ax.plot(t, values, color=color, label=label)
            ax.set_ylabel(title)
            ax.grid(alpha=.22)
    axes[0, 0].legend(frameon=False)
    axes[2, 0].legend(frameon=False, ncol=2, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Simulated seconds")
    fig.suptitle(f"Matched flight traces · seed {selected['seed']}")
    fig.savefig(output / "flight_trace.png", dpi=180)
    plt.close(fig)

    low, high = np.quantile(reference[:, 0], [.01, .99], axis=0)
    scale = np.std(reference[:, 1] - reference[:, 0], axis=0)
    rollout_states = np.concatenate([ep["state"][:-1] for ep in groups[primary]])
    errors = []
    for ep in groups[primary]:
        error = ep["prediction"] - ep["state"][1:]
        error[:, DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2] = wrap(error[:, DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2])
        full_interval = np.isclose(np.diff(ep["time"]), info["control_dt"])
        errors.append(error[full_interval])
    normalized_rmse = np.sqrt(np.mean(np.concatenate(errors)**2, axis=0)) / scale
    outside = ((rollout_states < low) | (rollout_states > high)).mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    axes[0].bar(STATE_NAMES, 100 * outside, color="#067a70")
    axes[0].axhline(2, color="#596574", linestyle="--", label="Training reference (2%)")
    axes[0].set_ylabel("Inputs outside training 1st–99th percentile (%)")
    axes[0].legend(frameon=False)
    axes[1].bar(STATE_NAMES, normalized_rmse, color="#395e93")
    axes[1].set_ylabel("One-step RMSE / training change std.")
    for ax in axes:
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=.22)
    fig.suptitle(f"SimpleModel under MPC · {primary}")
    fig.savefig(output / "model_diagnostics.png", dpi=180)
    plt.close(fig)
    return {
        "outside_training_percentile_fraction": dict(zip(STATE_NAMES, outside.tolist())),
        "closed_loop_one_step_normalized_rmse": dict(zip(STATE_NAMES, normalized_rmse.tolist())),
        "trace_seed": selected["seed"],
    }


def main():
    """Run paired SimpleModel evaluations and save traces, summary statistics, and plots.

    Returns
    -------
    None
        Writes reports under the requested output directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_PATHS["simple"])
    parser.add_argument("--data", type=Path, default=Path("models/SimpleModel/runs/data.npz"))
    parser.add_argument("--output", type=Path, default=Path("planners/RandomShooting/runs/simple"))
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--horizons", type=int, nargs="+", default=(5, 10, 20))
    parser.add_argument("--samples", type=int, default=PlannerConfig.samples)
    parser.add_argument("--gamma", type=float, default=PlannerConfig.gamma)
    add_cost_arguments(parser)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.episodes < 1 or not np.isfinite(args.duration) or args.duration < 0.1:
        parser.error("Use a positive episode count and at least 0.1 seconds.")
    predictor = Predictor("simple", args.checkpoint, args.device)
    sim = make_simulator()
    config = PlannerConfig(args.samples, args.horizons[0], args.gamma, args.q, args.r, args.t, args.u)
    seeds = range(args.seed, args.seed + args.episodes)
    groups = {"Fixed hover": [run_episode(sim, seed, duration=args.duration) for seed in seeds]}
    for horizon in dict.fromkeys(args.horizons):
        label = f"H={horizon}"
        groups[label] = []
        for seed in seeds:
            episode = run_episode(sim, seed, predictor, replace(config, horizon=horizon), args.duration)
            groups[label].append(episode)
            print(f"{label} seed {seed}: {episode['outcome']} at {episode['time'][-1]:.2f} s", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    info = {**asdict(config), "duration": args.duration, "start_height_m": START_HEIGHT_M,
            "device": str(predictor.device),
            "control_dt": predictor.dt, "checkpoint": str(args.checkpoint)}
    with np.load(args.data, allow_pickle=False) as data:
        diagnostics = plots(groups, info, data["train_states"], args.output)
    metrics = {label: [episode_metrics(ep) for ep in episodes] for label, episodes in groups.items()}
    aggregate = {}
    for label, rows in metrics.items():
        delays = np.concatenate([ep["planning_ms"] for ep in groups[label]])
        delays = delays[np.isfinite(delays)]
        aggregate[label] = {
            "completed": sum(row["outcome"] == "time_limit" for row in rows),
            "floor_contacts": sum(row["outcome"] == "floor_contact" for row in rows),
            "median_seconds": float(np.median([row["seconds"] for row in rows])),
            "median_horizontal_drift_m": float(np.median([row["horizontal_drift_m"] for row in rows])),
            "median_speed_rms_m_s": float(np.median([row["speed_rms_m_s"] for row in rows])),
            "planning_p95_ms": float(np.quantile(delays, .95)) if len(delays) else None,
            "planning_fraction_over_dt": float(np.mean(delays > 1000 * CONTROL_DT)) if len(delays) else None,
        }
    (args.output / "summary.json").write_text(json.dumps(
        {"settings": info, "aggregate": aggregate, "episodes": metrics, "diagnostics": diagnostics},
        indent=2, allow_nan=False,
    ) + "\n")
    traces = {}
    for label, episodes in groups.items():
        for episode in episodes:
            for name in ("time", "state", "position", "action", "prediction", "planning_ms", "planned_cost"):
                traces[f"{label}_{episode['seed']}_{name}"] = episode[name]
    np.savez_compressed(args.output / "traces.npz", **traces)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
