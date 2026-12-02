"""Visualize the beam-search controller in the shared MuJoCo scene."""

import argparse
import math
from pathlib import Path
import secrets

from planners.RandomShooting.planner import MODEL_PATHS, Predictor, add_cost_arguments
from planners.simulation import figure8, make_simulator, run_episode
from planners.BeamSearch.planner import BeamConfig, BeamSearch


def main():
    """Run beam-search MPC from a random start until contact or viewer closure.

    Returns
    -------
    None
        Prints the seed and final outcome.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PATHS, default="simple")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples", type=int, default=BeamConfig.samples, help="Actions sampled per beam path")
    parser.add_argument("--width", type=int, default=BeamConfig.width)
    parser.add_argument("--horizon", type=int, default=BeamConfig.horizon)
    parser.add_argument("--gamma", type=float, default=BeamConfig.gamma)
    parser.add_argument("--local-fraction", type=float, default=BeamConfig.local_fraction)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    add_cost_arguments(parser)
    parser.add_argument("--trajectory", choices=("point", "figure8"), default="point")
    parser.add_argument("--acceleration-weight", type=float, default=1.)
    args = parser.parse_args()
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("Duration must be positive and finite.")
    seed = secrets.randbits(32) if args.seed is None else args.seed
    config = BeamConfig(samples=args.samples, horizon=args.horizon, gamma=args.gamma,
                        q=args.q, r=args.r, t=args.t, u=args.u, acceleration_weight=args.acceleration_weight, width=args.width,
                        local_fraction=args.local_fraction)
    predictor = Predictor(args.model, args.checkpoint, args.device)
    print(f"Model {args.model}, device {predictor.device}, seed {seed}", flush=True)
    result = run_episode(make_simulator(), seed, predictor, config, args.duration,
                         args.render, record=False, trajectory=figure8() if args.trajectory == "figure8" else None, planner_factory=BeamSearch)
    print(f"{result['outcome']} at {result['time'][-1]:.2f} s", flush=True)


if __name__ == "__main__":
    main()
