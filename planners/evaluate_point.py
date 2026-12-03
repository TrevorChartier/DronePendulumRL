"""Tune MPC planners on independent starts and evaluate the startingConfigs cases."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import torch

from planners.CEM.planner import CrossEntropy
from planners.IndividualMutation.planner import IndividualMutation, MutationConfig
from planners.MPPI.planner import PathIntegral
from planners.gaussian_planner import SamplingConfig
from planners.RandomShooting.planner import MODEL_PATHS, PlannerConfig, Predictor, RandomShooting
from planners.simulation import make_simulator, run_episode
from planners.BeamSearch.planner import BeamConfig, BeamSearch
from models.SimpleModel.generate_data import (
    ACTION_LOWER, ACTION_UPPER, DRONE_STATE_SIZE, observation, reset_pose,
)

DURATION = 8.0
OUT = Path("planners/runs/point_five_planners")
PLANNERS = {"shooting": RandomShooting, "beam": BeamSearch, "cem": CrossEntropy, "mppi": PathIntegral,
            "mutation": IndividualMutation}
PAIRS = list(product(MODEL_PATHS, PLANNERS))


def configuration(planner, variant):
    if planner == "mutation" and variant == "execution":
        return MutationConfig()
    if planner == "mutation":
        return MutationConfig(**asdict(configuration("shooting", variant)))
    if planner in ("cem", "mppi"):
        # Six candidate settings per planner/model, as for the original two planners.
        h, n, rounds, spread, elite, temp = {
            "standard": (5, 64, 2, .45, .15, 1.0),
            "default_weights": (4, 96, 2, .65, .10, .3),
            "position": (5, 64, 2, .45, .15, 1.0),
            "longer": (8, 64, 2, .45, .15, 2.0),
            "shorter": (3, 96, 3, .35, .10, .25),
            "damped": (6, 64, 3, .25, .20, .5),
        }[variant]
        cost = configuration("shooting", variant)
        return SamplingConfig(q=cost.q, r=cost.r, t=cost.t, u=cost.u, gamma=cost.gamma,
                              horizon=h, samples=n, iterations=rounds, noise=spread,
                              elite_fraction=elite, temperature=temp)
    base = PlannerConfig(samples=100) if planner == "shooting" else BeamConfig(width=8, samples=12)
    if variant == "standard":
        return PlannerConfig() if planner == "shooting" else BeamConfig()
    if variant == "default_weights":
        return base
    focused = replace(base, q=(8, 8, 0, 2, 2, 4, 6, 6, .05, .05),
                      u=(45, 45, 15), r=(.04,) * 4, t=(.08,) * 4)
    if variant == "damped":
        return replace(focused, horizon=6, r=(.25,) * 4, t=(1.,) * 4,
                       samples=256 if planner == "shooting" else 24)
    if variant == "position":
        return focused
    if variant == "longer":
        return replace(focused, horizon=8, gamma=1.)
    return replace(focused, horizon=3, q=(15, 15, 0, 4, 4, 5, 1, 1, .02, .02),
                   u=(100, 100, 30))


def from_case(sim, row):
    m, d, drone = sim.model, sim.data, sim.drone_model
    mujoco.mj_resetData(m, d)
    pos = m.jnt_qposadr[drone.drone_free_id]
    vel = drone.drone_dof_adr
    d.qpos[pos:pos + 3] = [row[f"{axis}_m"] for axis in "xyz"]
    yaw = np.arctan2(row["sin_yaw"], row["cos_yaw"])
    r, p, y = np.array([row["roll_rad"], row["pitch_rad"], yaw]) / 2
    cr, cp, cy = np.cos([r, p, y])
    sr, sp, sy = np.sin([r, p, y])
    d.qpos[pos + 3:pos + 7] = (cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                               cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy)
    d.qvel[vel:vel + 6] = [row[key] for key in
                           ("vx_m_s", "vy_m_s", "vz_m_s", "p_rad_s", "q_rad_s", "r_rad_s")]
    d.qpos[[drone.joint1_qpos_adr, drone.joint2_qpos_adr]] = [row["theta1_rad"], row["theta2_rad"]]
    d.qvel[[drone.joint1_dof_adr, drone.joint2_dof_adr]] = [row["omega1_rad_s"], row["omega2_rad_s"]]
    mujoco.mj_forward(m, d)


@lru_cache(None)
def resources(name):
    torch.set_num_threads(1)
    return make_simulator(), Predictor(name, device="cpu")


def evaluate(job, config=None):
    name, planner, variant, seed, row = job
    sim, predictor = resources(name)
    if row is None:
        command = np.random.default_rng(seed + 900000).uniform(ACTION_LOWER, ACTION_UPPER)
    else:
        command = np.array([row[key] for key in ("thrust_n", "p_des_rad_s", "q_des_rad_s", "r_des_rad_s")])
    target = None
    entry = first = None
    closest = float("inf")
    last_valid_time = 0.

    def tick(sim):
        nonlocal entry, first, closest, last_valid_time
        last_valid_time = float(sim.data.time)
        state = observation(sim)
        angles = state[[0, 1, DRONE_STATE_SIZE, DRONE_STATE_SIZE + 1]]
        tilt = np.abs(np.arctan2(np.sin(angles), np.cos(angles))).max()
        pos = np.abs(sim.drone_model.get_drone_position() - target).max()
        ratio = max(tilt / np.deg2rad(5), pos / .1)
        closest = min(closest, ratio)
        if ratio < 1:
            if entry is None:
                entry = float(sim.data.time)
            if first is None:
                first = entry
        else:
            entry = None

    def reset(sim, rng):
        nonlocal target
        if row is None:
            reset_pose(sim, rng)
        else:
            from_case(sim, row)
        target = sim.drone_model.get_drone_position().copy()
        tick(sim)

    if config is None:
        config = configuration(planner, variant)
    result = run_episode(sim, seed, predictor, config, DURATION, record=False,
                         reset=reset, start_height=None, first_command=command, observe_tick=tick,
                         planner_factory=PLANNERS[planner])
    outcome = result["outcome"]
    return dict(model=name, planner=planner, variant=variant, case=seed, outcome=outcome,
                settling_s=entry if outcome == "time_limit" else None, first_entry_s=first,
                closest_ratio=closest, end_s=last_valid_time if outcome == "invalid_state" else float(result["time"][-1]))


def stats(rows):
    settled = [r["settling_s"] for r in rows if r["settling_s"] is not None]
    entered = [r["first_entry_s"] for r in rows if r["first_entry_s"] is not None]
    return dict(cases=len(rows), settled=len(settled),
                penalized_mean_s=float(np.mean([DURATION if r["settling_s"] is None else r["settling_s"] for r in rows])),
                mean_settled_s=float(np.mean(settled)) if settled else None,
                median_settled_s=float(np.median(settled)) if settled else None,
                capped_first_entry_s=(sum(entered) + (len(rows) - len(entered)) * DURATION) / len(rows),
                entered=len(entered),
                mean_first_entry_s=float(np.mean(entered)) if entered else None,
                median_first_entry_s=float(np.median(entered)) if entered else None,
                contacts=sum(r["outcome"] == "floor_contact" for r in rows),
                invalid=sum(r["outcome"] == "invalid_state" for r in rows),
                median_closest_ratio=float(np.median([r["closest_ratio"] for r in rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "origin/startingConfigs"], text=True).strip()
    source = subprocess.check_output(["git", "show", commit + ":starting_configs.csv"], text=True)
    cases = [{key: float(v) for key, v in row.items()} for row in csv.DictReader(io.StringIO(source))]
    OUT.mkdir(parents=True, exist_ok=True)
    variants = ("standard", "default_weights", "position", "longer", "shorter", "damped")
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(m, p, v, seed, None) for m,p in PAIRS for v in variants for seed in range(50001,50011)]
        tuning = list(pool.map(evaluate, jobs))
        selected = {}
        summaries = {}
        for m,p in PAIRS:
            scores = {v: stats([r for r in tuning if (r["model"], r["planner"], r["variant"]) == (m,p,v)]) for v in variants}
            selected[m,p] = min(variants, key=lambda v: (scores[v]["capped_first_entry_s"], scores[v]["penalized_mean_s"],
                                                         scores[v]["median_closest_ratio"]))
            summaries[m+"_"+p] = scores
        (OUT/"tuning.json").write_text(json.dumps(summaries, indent=2))
        print("Selected", selected, flush=True)
        jobs = [(m,p,selected[m,p],int(row["config_id"]),row) for row in cases for m,p in PAIRS]
        results = []
        for result in pool.map(evaluate, jobs):
            results.append(result)
            if len(results) % 200 == 0:
                print("Evaluated", len(results), "of", len(jobs), flush=True)
    with (OUT/"cases.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    summary = {m+"_"+p: dict(**stats([r for r in results if (r["model"],r["planner"]) == (m,p)]),
                              variant=selected[m,p], config=asdict(configuration(p,selected[m,p])))
               for m,p in PAIRS}
    checkpoints = {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for name, path in MODEL_PATHS.items()}
    (OUT / "summary.json").write_text(json.dumps(dict(source_commit=commit, duration_s=DURATION,
                                                      checkpoints=checkpoints, results=summary), indent=2))
    print(summary,flush=True)


if __name__ == "__main__":
    main()
