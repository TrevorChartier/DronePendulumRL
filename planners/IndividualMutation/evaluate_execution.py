"""Evaluate mutation MPC on startingConfigs cases, seeded point hold, and figure-eight tracking."""
import argparse
import csv
import io
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from planners.IndividualMutation.planner import IndividualMutation, MutationConfig
from planners.RandomShooting.planner import MODEL_PATHS
from planners.evaluate_point import evaluate, resources, stats
from planners.simulation import figure8, run_episode


def run_seed(job):
    name, task, seed = job
    sim, predictor = resources(name)
    trajectory = figure8() if task == "figure8" else None
    config = MutationConfig()
    run = run_episode(sim, seed, predictor, config, 15. if trajectory else 8.,
                      trajectory=trajectory, planner_factory=IndividualMutation)
    times = run["time"][1:]
    positions = run["position"][1:] - run["position"][0]
    target = 0. if trajectory is None else np.array([trajectory.sample(t).pos for t in times])
    rmse = np.sqrt(np.mean(np.sum((positions - target)**2, axis=1)))
    return dict(model=name, task=task, seed=seed, horizon=config.horizon, execution=config.execution,
                outcome=run["outcome"], seconds=times[-1], plans=np.isfinite(run["planning_ms"]).sum(),
                position_rmse_m=rmse)


def save_rows(path, results):
    rows = []
    with path.open("w", newline="") as stream:
        for row in results:
            if not rows:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PATHS, default="advanced")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.seeds < 1 or args.workers < 1:
        parser.error("Use positive seed and worker counts.")
    commit = subprocess.check_output(["git", "rev-parse", "origin/startingConfigs"], text=True).strip()
    source = subprocess.check_output(["git", "show", commit + ":starting_configs.csv"], text=True)
    cases = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(io.StringIO(source))]
    out = args.output_dir or Path("planners/IndividualMutation/runs") / f"{args.model}_h10_exec3_c128"
    out.mkdir(exist_ok=True, parents=True)
    jobs = [(args.model, "mutation", "execution", int(case["config_id"]), case) for case in cases]
    with ProcessPoolExecutor(args.workers) as pool:
        case_results = pool.map(evaluate, jobs)
        seed_results = pool.map(run_seed, [(args.model, task, seed) for task in ("point", "figure8")
                                           for seed in range(args.seeds)])
        rows = save_rows(out / "starting_configs.csv", case_results)
        save_rows(out / "seeded.csv", seed_results)
    summary = dict(commit=commit, checkpoint=str(MODEL_PATHS[args.model]), config=asdict(MutationConfig()),
                   starting_configs=stats(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
