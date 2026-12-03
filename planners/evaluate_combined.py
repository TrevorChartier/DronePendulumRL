"""Re-evaluate the point-tuned configurations on point hold and figure-eight tracking."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from planners.evaluate_point import OUT, PAIRS, PLANNERS, configuration, evaluate, resources
from planners.RandomShooting.planner import MODEL_PATHS
from planners.simulation import figure8, run_episode


def tracking(job):
    name, planner, variant, seed = job
    sim, predictor = resources(name)
    trajectory = figure8()
    result = run_episode(sim, seed, predictor, configuration(planner, variant), 15.,
                         trajectory=trajectory, planner_factory=PLANNERS[planner])
    stop = -1 if result["outcome"] == "invalid_state" else None
    times = result["time"][1:stop]
    positions = result["position"][1:stop] - result["position"][0]
    target = np.array([trajectory.sample(t).pos for t in times]).reshape(-1, 3)
    mse = np.mean(np.sum((positions - target)**2, axis=1)) if len(times) else None
    return dict(model=name, planner=planner, seed=seed, outcome=result["outcome"],
                end_s=times[-1] if len(times) else 0., rmse_m=np.sqrt(mse) if mse is not None else None)


def save(path, results):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


def main():
    root = Path("planners/runs")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=None)
    args = parser.parse_args()
    settings_path = args.settings or OUT / "summary.json"
    if args.settings is None and not settings_path.exists():
        settings_path = root / "point_four_planners/summary.json"
    settings = json.loads(settings_path.read_text())
    out = root / "combined"
    out.mkdir(exist_ok=True)
    for name, path in MODEL_PATHS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == settings["checkpoints"][name]["sha256"]
    source = subprocess.check_output(["git", "show", settings["source_commit"] + ":starting_configs.csv"], text=True)
    cases = [{key: float(v) for key, v in row.items()} for row in csv.DictReader(io.StringIO(source))]
    selections = []
    for name, planner in PAIRS:
        if planner == "mutation" and not any(k.endswith("_mutation") for k in settings["results"]):
            continue
        entry = settings["results"][name + "_" + planner]
        variant = entry["variant"]
        assert json.loads(json.dumps(asdict(configuration(planner, variant)))) == entry["config"]
        selections.append((name, planner, variant))
    with ProcessPoolExecutor(16) as pool:
        save(out / "tracking.csv", list(pool.map(tracking, [(*s, i) for i in range(10) for s in selections])))
        print(f"Completed {10 * len(selections)} figure-eight episodes", flush=True)
        jobs = [(*s, int(row["config_id"]), row) for row in cases for s in selections]
        save(out / "point.csv", list(pool.map(evaluate, jobs)))
        print(f"Completed {len(jobs)} point episodes", flush=True)


if __name__ == "__main__":
    main()
