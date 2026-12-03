"""Compare learned and exact-physics MPC from isolated pendulum disturbances."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from models.SimpleModel.state_bounds import CONTROL_DT, DRONE_STATE_SIZE
from planners.RandomShooting.evaluate import wrap
from planners.RandomShooting.oracle import MujocoPredictor
from planners.RandomShooting.planner import PlannerConfig, Predictor, add_cost_arguments
from planners.simulation import START_HEIGHT_M, make_simulator, run_episode


def reset_disturbance(sim, rng, *, angles_deg):
    """Set the drone level and motionless with one pendulum joint displaced.

    Parameters
    ----------
    sim : IdealRateSimulator
        Simulator to reset.
    rng : numpy.random.Generator
        Reset-interface random generator, unused for this controlled start.
    angles_deg : tuple[float, float]
        Initial relative joint angles in degrees.

    Returns
    -------
    None
        Resets the simulation and sets the initial pose in place.
    """
    mujoco.mj_resetData(sim.model, sim.data)
    sim.drone_model.set_pendulum_state(np.deg2rad(angles_deg), np.zeros(2))


def metrics(episode):
    """Measure both links over the final second and verify the next-state prediction.

    Parameters
    ----------
    episode : dict
        Trace returned by run_episode.

    Returns
    -------
    dict
        Per-link RMS angles and rates, settling status, altitude, and prediction error.
    """
    time, state, position = (episode[name] for name in ("time", "state", "position"))
    angles = np.rad2deg(wrap(state[:, DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2]))
    rates = np.rad2deg(state[:, DRONE_STATE_SIZE + 2:DRONE_STATE_SIZE + 4])
    tail = time >= time[-1] - 1.0 - 1e-9
    settled = ((np.abs(angles[tail]) <= 5).all() and (np.abs(rates[tail]) <= 15).all()
               and time[-1] >= 1.0 and episode["outcome"] == "time_limit")
    prediction = episode["prediction"]
    mask = np.isfinite(prediction).all(axis=1) & np.isclose(np.diff(time), CONTROL_DT)
    error = prediction[mask] - state[1:][mask]
    hover = np.array([episode["hover_thrust"], 0, 0, 0])
    non_hover = ~np.isclose(episode["action"], hover, atol=1e-6, rtol=0).all(axis=1)
    return {
        "outcome": episode["outcome"], "seconds": float(time[-1]),
        "settled_last_second": bool(settled),
        "tail_joint_angle_rms_deg": np.sqrt(np.mean(angles[tail]**2, axis=0)).tolist(),
        "tail_joint_rate_rms_deg_s": np.sqrt(np.mean(rates[tail]**2, axis=0)).tolist(),
        "final_altitude_m": float(position[-1, 2]),
        "non_hover_commands": int(non_hover.sum()),
        "max_one_step_prediction_error": float(np.max(np.abs(error))) if len(error) else None,
    }


def plot(groups, output, *, title="Pendulum damping with exact and learned dynamics"):
    """Plot measured joint angles, joint speeds, and altitude for each start.

    Parameters
    ----------
    groups : dict[str, dict[str, dict]]
        Traces grouped by disturbance and controller.
    output : pathlib.Path
        Destination PNG path.
    title : str
        Description of the compared controllers.

    Returns
    -------
    None
        Saves the plotted traces.
    """
    fig, axes = plt.subplots(len(groups), 3, figsize=(12, 6.8), layout="constrained")
    for row, (disturbance, controllers) in enumerate(groups.items()):
        for (label, episode), color in zip(controllers.items(), ("#737b86", "#006c72", "#ad5909")):
            time, state, position = (episode[name] for name in ("time", "state", "position"))
            angles = np.rad2deg(wrap(state[:, DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2]))
            rates = np.rad2deg(state[:, DRONE_STATE_SIZE + 2:DRONE_STATE_SIZE + 4])
            for col, values in enumerate((angles, rates)):
                axes[row, col].plot(time, values[:, 0], color=color, label=label)
                axes[row, col].plot(time, values[:, 1], color=color, linestyle="--")
            axes[row, 2].plot(time, position[:, 2], color=color)
        axes[row, 0].set_ylabel(disturbance)
        for ax, label in zip(axes[row], ("Joint angle (°)", "Joint rate (°/s)", "Altitude (m)")):
            ax.set_title(label)
            ax.set_xlabel("Simulated seconds")
            ax.grid(alpha=.23)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.suptitle(f"{title} · solid upper joint, dashed lower joint")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    """Run paired isolated disturbances and save plots and physical measurements.

    Returns
    -------
    None
        Writes summary.json and damping.png under the requested output directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("planners/RandomShooting/runs/damping"))
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=PlannerConfig.horizon)
    parser.add_argument("--seed", type=int, default=7)
    add_cost_arguments(parser)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration < 1:
        parser.error("Use a finite duration of at least one second.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    config = PlannerConfig(samples=args.samples, horizon=args.horizon, q=args.q, r=args.r, t=args.t, u=args.u)
    sim = make_simulator()
    oracle = MujocoPredictor(sim)
    learned = Predictor("simple", device="cpu")
    groups = {}
    for label, angles in (("Upper joint · 20°", (20, 0)), ("Lower joint · 30°", (0, 30))):
        groups[label] = {}
        reset = partial(reset_disturbance, angles_deg=angles)
        for name, predictor in (("Fixed hover", None), ("SimpleModel MPC", learned), ("MuJoCo MPC", oracle)):
            episode = run_episode(sim, args.seed, predictor, config, args.duration, reset=reset)
            groups[label][name] = episode
            print(label, name, metrics(episode), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": asdict(config), "seed": args.seed, "duration": args.duration,
        "start_height_m": START_HEIGHT_M,
        "episodes": {label: {name: metrics(episode) for name, episode in traces.items()}
                     for label, traces in groups.items()},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(groups, args.output / "damping.png")


if __name__ == "__main__":
    main()
