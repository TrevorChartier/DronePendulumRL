"""Run shooting or individual-mutation MPC in the MuJoCo viewer from a random start."""

import argparse
import math
from pathlib import Path
import secrets

from planners.IndividualMutation.planner import IndividualMutation, MutationConfig
from planners.RandomShooting.planner import RandomShooting, MODEL_PATHS, PlannerConfig, Predictor, add_cost_arguments
from planners.simulation import figure8, make_simulator, run_episode


def main():
    """Run one visual episode until floor contact or viewer closure.

    Returns
    -------
    None
        Prints the reproducible episode seed and outcome.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PATHS, help="Defaults to advanced for mutation and simple for shooting")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--planner", choices=("shooting", "mutation"), default="shooting")
    parser.add_argument("--execution", metavar="COUNT|first|half|full",
                        help="Commands executed before individual mutation replans (half rounds down, minimum one)")
    parser.add_argument("--elites", type=int, default=MutationConfig.elites)
    parser.add_argument("--offspring-per-elite", type=int, default=MutationConfig.offspring_per_elite)
    parser.add_argument("--cycles", type=int, default=MutationConfig.cycles)
    parser.add_argument("--mutation-std", type=float, default=MutationConfig.mutation_std,
                        help="Gaussian standard deviation as a fraction of each action's half-range")
    parser.add_argument("--samples", type=int, default=PlannerConfig.samples)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--gamma", type=float, default=PlannerConfig.gamma)
    add_cost_arguments(parser)
    parser.add_argument("--duration", type=float, help="Optional time limit in simulated seconds")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trajectory", choices=("point", "figure8"), default="point")
    parser.add_argument("--acceleration-weight", type=float, default=1.)
    args = parser.parse_args()
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("Duration must be positive and finite.")
    seed = secrets.randbits(32) if args.seed is None else args.seed
    settings = dict(samples=args.samples, gamma=args.gamma, q=args.q,
                    r=args.r, t=args.t, u=args.u, acceleration_weight=args.acceleration_weight)
    if args.planner == "mutation":
        config = MutationConfig(**settings, horizon=MutationConfig.horizon if args.horizon is None else args.horizon,
                                elites=args.elites, offspring_per_elite=args.offspring_per_elite,
                                cycles=args.cycles, mutation_std=args.mutation_std,
                                execution=args.execution or MutationConfig.execution)
        factory = IndividualMutation
    else:
        if args.execution not in (None, "first", "1"):
            parser.error("Multi-command execution requires --planner mutation.")
        config = PlannerConfig(**settings, horizon=PlannerConfig.horizon if args.horizon is None else args.horizon)
        factory = RandomShooting
    model = args.model or ("advanced" if args.planner == "mutation" else "simple")
    predictor = Predictor(model, args.checkpoint, args.device)
    print(f"Model {model}, device {predictor.device}, seed {seed}", flush=True)
    result = run_episode(make_simulator(), seed, predictor, config, args.duration, args.render, record=False,
                         planner_factory=factory, trajectory=figure8() if args.trajectory == "figure8" else None)
    print(f"{result['outcome']} at {result['time'][-1]:.2f} s", flush=True)


if __name__ == "__main__":
    main()
