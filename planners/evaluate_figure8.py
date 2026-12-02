"""Evaluate both MPC planners on the cad-model figure-eight from rest."""
import argparse
import csv
from pathlib import Path

import numpy as np

from planners.RandomShooting.planner import MODEL_PATHS, PlannerConfig, Predictor, RandomShooting
from planners.simulation import figure8, make_simulator, run_episode
from planners.BeamSearch.planner import BeamConfig, BeamSearch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=15.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("planners/runs/figure8/results.csv"))
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be positive and finite")
    trajectory = figure8()
    rows = []
    for name in MODEL_PATHS:
        predictor = Predictor(name, device="cpu")
        for label, config, factory in (("shooting", PlannerConfig(), RandomShooting),
                                       ("beam", BeamConfig(), BeamSearch)):
            result = run_episode(make_simulator(), args.seed, predictor, config, args.duration,
                                 trajectory=trajectory, planner_factory=factory)
            times = result["time"][1:]
            positions = result["position"][1:] - result["position"][0]
            target = np.stack([trajectory.sample(t).pos for t in times])
            error = positions - target
            rmse = np.sqrt(np.mean(np.sum(error**2, axis=1)))
            row = dict(model=name, planner=label, seed=args.seed, duration_s=args.duration,
                       outcome=result["outcome"], last_time_s=times[-1], position_rmse_m=rmse)
            rows.append(row)
            print(row, flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
