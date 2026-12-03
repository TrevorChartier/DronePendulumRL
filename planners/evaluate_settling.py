"""Tune AdvancedModel2 point-hold costs on independent seeds, then test the winners."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

from planners.evaluate_point import DURATION, PLANNERS, evaluate, from_case, resources, stats
from planners.gaussian_planner import SamplingConfig
from planners.IndividualMutation.planner import MutationConfig
from planners.RandomShooting.planner import MODEL_PATHS
from planners.simulation import run_episode

OUT = Path("planners/runs/advanced2_settling")
GROUPS = list(product(("mutation", "cem"), ("velocity", "energy_angle")))
TUNING_SEEDS = range(50001, 50011)


def configuration(planner, cost, weights, search):
    # Each profile sets tilt, horizontal position, vertical position, linear speed,
    # joint rates, joint angles, and swing energy (cost units per joule).
    tilt, xy, z, speed, rate, angle, energy = (
        (3., 4., 2., 1., .05, .5, 5.),
        (8., 45., 15., 4., .25, 3., 30.),
        (12., 90., 30., 8., 1., 8., 90.),
    )[weights]
    if cost == "velocity":
        angle = energy = 0.
    else:
        speed = rate = 0.
    q = (tilt, tilt, 0., speed, speed, 2*speed, 0.1, 0.1, 0.05, angle, angle, rate, rate)
    common = dict(horizon=15, execution=1, q=q, u=(xy, xy, z), energy_weight=energy)
    if planner == "cem":
        samples, iterations, noise, fraction = ((64, 3, .35, .15), (128, 6, .50, .10),
                                                (256, 10, .65, .08))[search]
        return SamplingConfig(**common, samples=samples, iterations=iterations, noise=noise, elite_fraction=fraction)
    samples, elites, children, cycles, noise = ((128, 8, 4, 8, .25), (256, 12, 6, 24, .20),
                                               (512, 16, 8, 128, .15))[search]
    return MutationConfig(**common, samples=samples, elites=elites, offspring_per_elite=children,
                          cycles=cycles, mutation_std=noise)


def trial(job):
    planner, cost, w, s, seed, row = job
    result = evaluate(("advanced2", planner, cost, seed, row), configuration(planner, cost, w, s))
    return dict(**result, weights=w, search=s)


def save_runs(pool, jobs, path):
    rows = []
    with path.open("w", newline="") as stream:
        for row in pool.map(trial, jobs):
            if not rows:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
    return rows


def load_cases(commit):
    source = subprocess.check_output(["git", "show", commit + ":starting_configs.csv"], text=True)
    return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(io.StringIO(source))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--view", choices=["_".join(group) for group in GROUPS],
                        help="Replay the selected planner and cost on a seeded point-hold start")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--seed", type=int)
    start.add_argument("--case", type=int, help="Replay a startingConfigs case by config_id")
    parser.add_argument("--duration", type=float, metavar="SECONDS",
                        help=f"Viewer time limit in simulated seconds (default {DURATION:g})")
    args = parser.parse_args()
    if args.duration is not None:
        if not args.view:
            parser.error("--duration requires --view")
        if not math.isfinite(args.duration) or args.duration <= 0:
            parser.error("--duration must be positive and finite")
    if args.case is not None and not args.view:
        parser.error("--case requires --view")
    if args.view:
        entry = json.loads((args.output / "selection.json").read_text())[args.view]
        planner = entry["planner"]
        config_type = SamplingConfig if planner == "cem" else MutationConfig
        sim, predictor = resources("advanced2")
        seed = args.seed if args.seed is not None else 0
        start_options = {}
        if args.case is not None:
            commit = json.loads((args.output / "summary.json").read_text())["commit"]
            row = next((row for row in load_cases(commit) if row["config_id"] == args.case), None)
            if row is None:
                parser.error(f"Case {args.case} does not exist in {commit}")
            seed = args.case
            start_options = dict(reset=lambda sim, rng: from_case(sim, row),
                                 first_command=[row[key] for key in
                                                ("thrust_n", "p_des_rad_s", "q_des_rad_s", "r_des_rad_s")])
        run_episode(sim, seed, predictor, config_type(**entry["config"]),
                    duration=args.duration or DURATION, render=True, start_height=None,
                    planner_factory=PLANNERS[planner], **start_options)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "origin/startingConfigs"], text=True).strip()
    cases = load_cases(commit)
    grid = list(product(range(3), range(3)))
    selected = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(p,c,w,s,seed,None) for w,s in grid for seed in TUNING_SEEDS for p,c in GROUPS]
        tuning = save_runs(pool, jobs, args.output / "tuning.csv")
        for p,c in GROUPS:
            candidates = []
            for w,s in grid:
                metrics = stats([r for r in tuning if (r["planner"],r["variant"],r["weights"],r["search"]) == (p,c,w,s)])
                candidates.append(dict(weights=w, search=s, metrics=metrics))
            def rank(candidate):
                metrics = candidate["metrics"]
                return (metrics["penalized_mean_s"], -metrics["settled"], metrics["capped_first_entry_s"],
                        metrics["median_closest_ratio"], candidate["search"])
            best = min(candidates, key=rank)
            selected[p+"_"+c] = dict(**best, planner=p, cost=c, candidates=candidates,
                                       config=asdict(configuration(p,c,best["weights"],best["search"])))
        (args.output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
        jobs = [(p,c,selected[p+"_"+c]["weights"],selected[p+"_"+c]["search"],int(row["config_id"]),row)
                for row in cases for p,c in GROUPS]
        held_out = save_runs(pool, jobs, args.output / "cases.csv")
    summary = {p+"_"+c: stats([r for r in held_out if (r["planner"],r["variant"]) == (p,c)]) for p,c in GROUPS}
    checkpoint = MODEL_PATHS["advanced2"]
    report = dict(commit=commit, checkpoint=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  duration_s=DURATION, tuning_seeds=list(TUNING_SEEDS), held_out=summary)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
