"""Parallelized evaluation and hardware stress tests for drone-only (observable) residual policies.

Compares:
  - Drone-only student policies (`obs_v1_dagger`, `obs_v2_asym_ppo`, etc.)
  - Privileged `v7` teacher (upper bound)
  - Pendulum-unaware PD baseline (`pd_hw`)

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python evaluate_obs.py \
        --policies versions/obs_v1_dagger/policy.npz versions/obs_v2_asym_ppo/policy.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp.obs_env import ObservableDronePendulumEnv
from dp.trajectories import Figure8
from export_policy import NumpyPolicy

CSV_PATH = ROOT / "assets" / "starting_configs.csv"
TEACHER_NPZ = ROOT / "versions" / "v7" / "policy.npz"
REST = dict(x_m=0.0, y_m=0.0, z_m=5.0, roll_rad=0.0, pitch_rad=0.0, yaw=0.0, vx_m_s=0.0, vy_m_s=0.0,
            vz_m_s=0.0, theta1_rad=0.0, theta2_rad=0.0, omega1_rad_s=0.0, omega2_rad_s=0.0)
HARD = dict(REST, theta1_rad=np.radians(50.0), theta2_rad=np.radians(120.0))


def rollout_one(env, mode, pol, options, latency_override=None, noise_override=None, drone_mass_override=None):
    obs, _ = env.reset(seed=0, options=options)
    if latency_override is not None:
        env.latency = latency_override
        env.pending.clear()
        for _ in range(latency_override):
            env.pending.append(np.zeros(4))
    if noise_override is not None:
        env.noise_scale = 1.0
        env.acc_noise_std = np.array(noise_override["acc_std"], dtype=np.float64)
        env.acc_bias = np.array(noise_override["acc_bias"], dtype=np.float64)
        obs = env._build_obs_and_push(init=True)
    if drone_mass_override is not None:
        scale = drone_mass_override / env.nom_mass[env.drone_id]
        env.model.body_mass[env.drone_id] = drone_mass_override
        env.model.body_inertia[env.drone_id] = env.nom_inertia[env.drone_id] * scale

    swings, joints, jrates, pos, ref, ts, rews = [], [], [], [], [], [], []
    term = False
    while True:
        if mode == "student":
            a = pol(obs)
        elif mode == "teacher":
            a = pol(env.teacher_obs())
        else:  # pd
            a = np.zeros(4)
        obs, r, term, trunc, info = env.step(a)
        rp, _, _ = env._refpoint()
        swings.append(info["swing_deg"].max())
        joints.append(info["joint_deg"])
        jrates.append(info["joint_rate_deg"])
        pos.append(env.data.qpos[:3].copy())
        ref.append(rp)
        ts.append(env.steps * 0.02)
        rews.append(r)
        if term or trunc:
            break

    swings, joints, jrates, pos, ref, ts, rews = map(np.array, (swings, joints, jrates, pos, ref, ts, rews))
    above = np.nonzero(swings > 5.0)[0]
    settle = np.inf if term else ((above[-1] + 1) * 0.02 if len(above) else 0.0)
    tail = ts > ts[-1] - 1.0
    wrapped = (joints[tail] + 180) % 360 - 180
    percy = bool(not term and np.all(np.abs(wrapped) <= 5) and np.all(np.abs(jrates[tail]) <= 15))
    drift = float(np.linalg.norm(pos[-1] - pos[0]))
    e = np.linalg.norm(pos - ref, axis=1)
    k = np.searchsorted(ts, 3.0)
    rms_cm = float(np.sqrt(np.mean(e[k:] ** 2)) * 100) if len(e[k:]) else 0.0
    return dict(
        crashed=bool(term),
        percy=percy,
        settle=float(settle),
        drift_cm=drift * 100.0,
        ret=float(rews.sum()),
        cost=float(np.mean(2.0 - rews)),
        rms_cm=rms_cm,
        max_swing=float(swings.max()),
    )


def _chunk_worker(args):
    mode, pol_path, cfgs_chunk, m2, latency, noise, drone_mass = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from dp.obs_env import ObservableDronePendulumEnv
    from export_policy import NumpyPolicy

    env = ObservableDronePendulumEnv(randomize=False, eval_mode=True, traj_prob=0.0)
    pol = NumpyPolicy(pol_path) if pol_path is not None else None
    out = []
    for c in cfgs_chunk:
        r = rollout_one(env, mode, pol, {"m2": m2, "state": c}, latency, noise, drone_mass)
        out.append((r["crashed"], r["percy"], r["settle"], r["drift_cm"], r["ret"], r["cost"]))
    return out


def summarize(rows):
    cr = sum(x[0] for x in rows)
    pc = sum(x[1] for x in rows)
    settles = [x[2] for x in rows if not x[0]]
    drifts = [x[3] for x in rows if not x[0]]
    return dict(
        crashes=cr,
        settled=pc,
        med_settle=float(np.median(settles)) if settles else float("inf"),
        p90_settle=float(np.percentile(settles, 90)) if settles else float("inf"),
        mean_drift_cm=float(np.mean(drifts)) if drifts else float("inf"),
        mean_ret=float(np.mean([x[4] for x in rows])),
        mean_cost=float(np.mean([x[5] for x in rows])),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    t0 = time.time()
    with open(CSV_PATH) as f:
        cfgs = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

    entries = []
    for pp in args.policies:
        path = Path(pp)
        if not path.is_absolute():
            path = ROOT / path
        entries.append((path.parent.name, "student", str(path)))
    entries.append(("v7_teacher", "teacher", str(TEACHER_NPZ)))
    entries.append(("pd_hw", "pd", None))

    all_res = {"starting_configs": {}, "figure8": {}, "hard_start": {}, "stress_24g": {}}
    ctx = multiprocessing.get_context("spawn")

    # 1. Figure-8 & Hard start (fast, single-process)
    print("=== 1. FIGURE-8 TRACKING (12 s, full_ref, HW 675g+238g) ===", flush=True)
    env8 = ObservableDronePendulumEnv(randomize=False, eval_mode=True, traj_prob=0.0, episode_seconds=12.0)
    for m2_g in (0, 24, 50, 100):
        for name, mode, ppath in entries:
            pol = NumpyPolicy(ppath) if ppath else None
            r = rollout_one(env8, mode, pol, {"m2": max(m2_g, 1e-3) / 1000.0, "state": REST,
                                              "ref": Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0)})
            all_res["figure8"][f"{name}_m2_{m2_g}g"] = r
            print(f"  m2={m2_g:3d}g | {name:16s} | ok={not r['crashed']} | rms={r['rms_cm']:5.2f}cm | max_swing={r['max_swing']:5.2f}deg | ret={r['ret']:6.1f} | cost={r['cost']:.4f}", flush=True)

    print("\n=== 2. HARD START (theta1=50 deg, theta2=+120 deg, 10 s) ===", flush=True)
    env_h = ObservableDronePendulumEnv(randomize=False, eval_mode=True, traj_prob=0.0)
    for m2_g in (24, 100):
        for name, mode, ppath in entries:
            pol = NumpyPolicy(ppath) if ppath else None
            r = rollout_one(env_h, mode, pol, {"m2": m2_g / 1000.0, "state": HARD})
            all_res["hard_start"][f"{name}_m2_{m2_g}g"] = r
            print(f"  m2={m2_g:3d}g | {name:16s} | cr={r['crashed']} | settle={r['settle']:5.2f}s | drift={r['drift_cm']:5.2f}cm | ret={r['ret']:6.1f} | cost={r['cost']:.4f}", flush=True)

    # 3. 200 starting configs (parallel across all cores)
    print(f"\n=== 3. 200 STARTING CONFIGS ({args.workers} workers, m2=24g & 100g) ===", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for m2_g in (24, 100):
            for name, mode, ppath in entries:
                chunks = [cfgs[i::args.workers] for i in range(args.workers)]
                rows = [r for ch in ex.map(_chunk_worker, [(mode, ppath, ch, m2_g / 1000.0, None, None, None) for ch in chunks]) for r in ch]
                s = summarize(rows)
                all_res["starting_configs"][f"{name}_m2_{m2_g}g"] = s
                print(
                    f"  m2={m2_g:3d}g | {name:16s} | cr={s['crashes']:2d}/200 | set={s['settled']:3d}/200 | "
                    f"med={s['med_settle']:.2f}s | p90={s['p90_settle']:.2f}s | drift={s['mean_drift_cm']:5.2f}cm | "
                    f"ret={s['mean_ret']:6.1f} | cost={s['mean_cost']:.4f}",
                    flush=True,
                )

        # 4. Hardware stress tests on the best student(s) at m2=24g
        print("\n=== 4. HARDWARE STRESS TESTS @ m2=24g (200 starting configs) ===", flush=True)
        voxl_noise = {"acc_std": [0.72, 0.22, 0.33], "acc_bias": [0.18, -0.16, 0.10]}
        stress_cases = [
            ("voxl_imu_noise", None, voxl_noise, None),
            ("latency_60ms", 3, voxl_noise, None),
            ("latency_80ms_ood", 4, voxl_noise, None),
            ("drone_600g_cad", None, voxl_noise, 0.600),
            ("drone_740g_heavy", None, voxl_noise, 0.740),
        ]
        # Stress test the last (primary) student policy
        stu_name, stu_mode, stu_path = entries[-3]
        for label, lat, ns, dm in stress_cases:
            chunks = [cfgs[i::args.workers] for i in range(args.workers)]
            rows = [r for ch in ex.map(_chunk_worker, [(stu_mode, stu_path, ch, 0.024, lat, ns, dm) for ch in chunks]) for r in ch]
            s = summarize(rows)
            all_res["stress_24g"][f"{stu_name}_{label}"] = s
            print(
                f"  {stu_name} [{label:16s}] | cr={s['crashes']:2d}/200 | set={s['settled']:3d}/200 | "
                f"med={s['med_settle']:.2f}s | p90={s['p90_settle']:.2f}s | drift={s['mean_drift_cm']:5.2f}cm | "
                f"ret={s['mean_ret']:6.1f} | cost={s['mean_cost']:.4f}",
                flush=True,
            )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(all_res, indent=2))
    print(f"\nEvaluation complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
