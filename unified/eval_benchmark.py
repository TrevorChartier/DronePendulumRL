"""Canonical unified HW-LR evaluation harness (200 point-settling + 10 fig-8 + 10 waypoints).

All controllers are evaluated in the EXACT same UnifiedHWLRSim with identical:
  - Point settling: 200 shared starts (starting_configs.csv), 8.0 s (400 steps @ 50 Hz),
    settled once |pos_err_x,y,z| < 0.10 m AND |roll|, |pitch|, |theta1|, |theta2| < 5 deg
    continuously until t = 8.0 s.
  - Trajectory tracking: 10 shared starts per path (seeds 0..9, start at rest,
    theta1,theta2 ~ U(-10, 10) deg, omega1,omega2 ~ U(-11.5, 11.5) deg/s), 15.0 s (750 steps),
    full-run 3D position RMSE in cm and max absolute link swing in deg.
"""

from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from unified.sim import CONTROL_DT, NOM_M2, STARTING_CONFIGS_CSV, UnifiedHWLRSim
from unified.trajectories import Hover, benchmark_figure8, benchmark_waypoints

POINT_DURATION = 8.0
POINT_STEPS = int(round(POINT_DURATION / CONTROL_DT))
TRAJ_DURATION = 15.0
TRAJ_STEPS = int(round(TRAJ_DURATION / CONTROL_DT))
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_starting_configs() -> list[dict[str, float]]:
    with STARTING_CONFIGS_CSV.open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def tracking_initial_states(n_seeds: int = 10) -> list[dict[str, float]]:
    """Deterministic 10 starting states matching Sec. 6 of report_new.tex."""
    out = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        th1, th2 = np.deg2rad(rng.uniform(-10.0, 10.0, size=2))
        w1, w2 = np.deg2rad(rng.uniform(-11.5, 11.5, size=2))
        out.append(dict(
            seed=seed, x_m=0.0, y_m=0.0, z_m=5.0,
            roll_rad=0.0, pitch_rad=0.0, yaw=0.0,
            vx_m_s=0.0, vy_m_s=0.0, vz_m_s=0.0,
            p_rad_s=0.0, q_rad_s=0.0, r_rad_s=0.0,
            theta1_rad=float(th1), theta2_rad=float(th2),
            omega1_rad_s=float(w1), omega2_rad_s=float(w2),
        ))
    return out


def eval_point_case(sim: UnifiedHWLRSim, ctrl, row: dict[str, float]) -> dict[str, float]:
    sim.reset_from_case(row, m2_kg=NOM_M2)
    origin = np.array([row["x_m"], row["y_m"], row["z_m"]], dtype=np.float64)
    traj = Hover()
    ctrl.reset(sim, origin, traj)

    ok_flags = np.zeros(POINT_STEPS + 1, dtype=bool)
    link_ok_flags = np.zeros(POINT_STEPS + 1, dtype=bool)
    crashed = False
    invalid = False

    def record(step_idx: int) -> None:
        st = sim.get_state()
        pe = np.abs(st["pos"] - origin)
        roll, pitch, _ = st["euler"]
        q1, q2 = st["q"]
        ang_lim = np.deg2rad(5.0)
        links_ok = (abs(q1) < ang_lim) and (abs(q2) < ang_lim)
        link_ok_flags[step_idx] = links_ok
        ok_flags[step_idx] = bool(
            (pe[0] < 0.10) and (pe[1] < 0.10) and (pe[2] < 0.10)
            and (abs(roll) < ang_lim) and (abs(pitch) < ang_lim)
            and links_ok
        )

    record(0)
    for k in range(POINT_STEPS):
        t = k * CONTROL_DT
        a = ctrl.act(sim, origin, traj, t)
        sim.step_norm(a)
        if not sim.is_finite():
            invalid = True
            crashed = True
            break
        if sim.floor_contact():
            crashed = True
            break
        record(k + 1)

    def settling_time(flags: np.ndarray) -> float:
        if crashed or not flags[-1]:
            return float("nan")
        # Earliest step from which flags stays True through the end
        bad = np.where(~flags)[0]
        idx = int(bad[-1] + 1) if len(bad) else 0
        return idx * CONTROL_DT

    st_final = sim.get_state() if not invalid else None
    t_set = settling_time(ok_flags)
    t_link = settling_time(link_ok_flags)
    return {
        "config_id": int(row["config_id"]),
        "settled": int(np.isfinite(t_set)),
        "settle_s": float(t_set) if np.isfinite(t_set) else -1.0,
        "link_settled": int(np.isfinite(t_link)),
        "link_settle_s": float(t_link) if np.isfinite(t_link) else -1.0,
        "crash": int(crashed),
        "invalid": int(invalid),
        "final_pos_err_cm": float(np.linalg.norm(st_final["pos"] - origin) * 100.0) if st_final else -1.0,
    }


def eval_traj_case(sim: UnifiedHWLRSim, ctrl, case: dict[str, float], path_name: str) -> dict[str, float]:
    sim.reset_from_case(case, m2_kg=NOM_M2)
    origin = np.array([case["x_m"], case["y_m"], case["z_m"]], dtype=np.float64)
    traj = benchmark_figure8() if path_name == "figure8" else benchmark_waypoints()
    ctrl.reset(sim, origin, traj)

    sq_errs = []
    max_swing_deg = 0.0
    crashed = False
    for k in range(TRAJ_STEPS):
        t = k * CONTROL_DT
        a = ctrl.act(sim, origin, traj, t)
        sim.step_norm(a)
        if not sim.is_finite() or sim.floor_contact():
            crashed = True
            break
        st = sim.get_state()
        ref = traj((k + 1) * CONTROL_DT)
        err = st["pos"] - (origin + ref.pos)
        sq_errs.append(float(np.dot(err, err)))
        dirs = sim.link_dirs()
        sw = float(np.degrees(np.arccos(np.clip(-dirs[:, 2], -1.0, 1.0))).max())
        if sw > max_swing_deg:
            max_swing_deg = sw

    rmse_cm = float(np.sqrt(np.mean(sq_errs)) * 100.0) if sq_errs else -1.0
    return {
        "seed": int(case["seed"]),
        "path": path_name,
        "crash": int(crashed),
        "rmse_cm": rmse_cm,
        "max_swing_deg": max_swing_deg,
    }


def summarize_results(name: str, point_rows: list[dict], fig8_rows: list[dict], wp_rows: list[dict]) -> dict:
    settled_times = [r["settle_s"] for r in point_rows if r["settled"]]
    link_times = [r["link_settle_s"] for r in point_rows if r["link_settled"]]
    crashes = sum(r["crash"] for r in point_rows)
    fig8_ok = [r["rmse_cm"] for r in fig8_rows if not r["crash"]]
    wp_ok = [r["rmse_cm"] for r in wp_rows if not r["crash"]]

    # Settled fraction curve at 0.02s grid for plotting
    grid = np.linspace(0.0, POINT_DURATION, POINT_STEPS + 1)
    settled_curve = [
        float(np.mean([(r["settled"] and r["settle_s"] <= tg + 1e-9) for r in point_rows]))
        for tg in grid
    ]
    return {
        "name": name,
        "point": {
            "n_cases": len(point_rows),
            "settled": len(settled_times),
            "median_settle_s": float(np.median(settled_times)) if settled_times else None,
            "mean_settle_s": float(np.mean(settled_times)) if settled_times else None,
            "p90_settle_s": float(np.percentile(settled_times, 90)) if settled_times else None,
            "link_settled": len(link_times),
            "median_link_settle_s": float(np.median(link_times)) if link_times else None,
            "crashes": int(crashes),
            "settled_curve_t": grid[::5].tolist(),
            "settled_curve_frac": settled_curve[::5],
        },
        "figure8": {
            "n_cases": len(fig8_rows),
            "crashes": int(sum(r["crash"] for r in fig8_rows)),
            "mean_rmse_cm": float(np.mean(fig8_ok)) if fig8_ok else None,
            "std_rmse_cm": float(np.std(fig8_ok)) if fig8_ok else None,
            "max_swing_deg": float(np.mean([r["max_swing_deg"] for r in fig8_rows if not r["crash"]])) if fig8_ok else None,
        },
        "waypoints": {
            "n_cases": len(wp_rows),
            "crashes": int(sum(r["crash"] for r in wp_rows)),
            "mean_rmse_cm": float(np.mean(wp_ok)) if wp_ok else None,
            "std_rmse_cm": float(np.std(wp_ok)) if wp_ok else None,
            "max_swing_deg": float(np.mean([r["max_swing_deg"] for r in wp_rows if not r["crash"]])) if wp_ok else None,
        },
    }


def save_controller_result(name: str, summary: dict, point_rows: list[dict], fig8_rows: list[dict], wp_rows: list[dict]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"{name}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    with (RESULTS_DIR / f"{name}_point.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(point_rows[0].keys()))
        w.writeheader()
        w.writerows(point_rows)
    with (RESULTS_DIR / f"{name}_traj.csv").open("w", newline="") as f:
        all_t = fig8_rows + wp_rows
        w = csv.DictWriter(f, fieldnames=list(all_t[0].keys()))
        w.writeheader()
        w.writerows(all_t)
    return out_json


def _worker_run(args):
    factory_fn, kind, payload = args
    sim = UnifiedHWLRSim()
    ctrl = factory_fn()
    if kind == "point":
        return eval_point_case(sim, ctrl, payload)
    return eval_traj_case(sim, ctrl, payload, kind)


def run_benchmark(name: str, ctrl_factory: Callable, workers: int = 16) -> dict:
    t0 = time.perf_counter()
    cases = load_starting_configs()
    traj_cases = tracking_initial_states(10)
    jobs = (
        [(ctrl_factory, "point", row) for row in cases]
        + [(ctrl_factory, "figure8", c) for c in traj_cases]
        + [(ctrl_factory, "waypoints", c) for c in traj_cases]
    )
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_worker_run, jobs))
    else:
        results = [_worker_run(j) for j in jobs]
    n_p = len(cases)
    n_t = len(traj_cases)
    point_rows = results[:n_p]
    fig8_rows = results[n_p:n_p + n_t]
    wp_rows = results[n_p + n_t:]
    summary = summarize_results(name, point_rows, fig8_rows, wp_rows)
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    save_controller_result(name, summary, point_rows, fig8_rows, wp_rows)
    p, f8, wp = summary["point"], summary["figure8"], summary["waypoints"]
    print(
        f"[{name:24s}] settled={p['settled']:3d}/200 med={str(round(p['median_settle_s'], 2)) if p['median_settle_s'] else '--':>5s}s "
        f"cr={p['crashes']:2d} | fig8={str(round(f8['mean_rmse_cm'], 2)) if f8['mean_rmse_cm'] else '--':>6s}cm (cr={f8['crashes']}) "
        f"| wp={str(round(wp['mean_rmse_cm'], 2)) if wp['mean_rmse_cm'] else '--':>6s}cm (cr={wp['crashes']}) ({summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return summary
