"""Vectorized GPU-batched CEM planner for UnifiedHWLRSim.

Runs E independent episodes in parallel: MuJoCo steps E sims on CPU (~0.2 ms each),
while CEM evaluates all (E * samples) candidate rollouts simultaneously in one batched
CUDA pass on the RTX A4500 — giving ~20-40x speedup over single-episode CPU CEM with
the exact same CEM algorithm and cost function.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
from collections import deque
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from unified.eval_benchmark import (
    POINT_STEPS,
    TRAJ_STEPS,
    load_starting_configs,
    save_controller_result,
    summarize_results,
    tracking_initial_states,
)
from unified.mbrl_data import DRONE_STATE_SIZE
from unified.mbrl_planner import (
    CEMConfig,
    HWPredictor,
    _make_tuning_cases,
    _state_errors,
    candidates_for,
)
from unified.mbrl_train import CKPT_DIR
from unified.pendulum_energy import swing_energy
from unified.sim import ACTION_LOWER, ACTION_UPPER, CONTROL_DT, NOM_M2, UnifiedHWLRSim, phys_to_norm
from unified.trajectories import Hover, benchmark_figure8, benchmark_waypoints


@torch.inference_mode()
def run_batched_cem_episodes(
    predictor: HWPredictor,
    cfg: CEMConfig,
    cases: list[dict[str, float]],
    mode_kind: str,  # "point", "figure8", or "waypoints"
    seed: int = 0,
    batch_chunk: int = 100,
) -> list[dict]:
    """Run all `cases` with vectorized GPU CEM in chunks of `batch_chunk` episodes."""
    all_rows = []
    for start in range(0, len(cases), batch_chunk):
        chunk = cases[start:start + batch_chunk]
        all_rows.extend(_run_chunk(predictor, cfg, chunk, mode_kind, seed=seed + start))
    return all_rows


@torch.inference_mode()
def _run_chunk(
    predictor: HWPredictor,
    cfg: CEMConfig,
    cases: list[dict[str, float]],
    mode_kind: str,
    seed: int,
) -> list[dict]:
    dev = predictor.device
    E = len(cases)
    S = cfg.samples
    H = cfg.horizon
    k = predictor.k
    vis = predictor.visible_dim
    dt = predictor.dt
    n_steps = POINT_STEPS if mode_kind == "point" else TRAJ_STEPS

    # Build E simulators and reset to exact initial states
    sims = [UnifiedHWLRSim() for _ in range(E)]
    origins = np.zeros((E, 3), dtype=np.float64)
    for i, row in enumerate(cases):
        sims[i].reset_from_case(row, m2_kg=NOM_M2)
        origins[i] = [row["x_m"], row["y_m"], row["z_m"]]

    traj = Hover() if mode_kind == "point" else (benchmark_figure8() if mode_kind == "figure8" else benchmark_waypoints())

    # Precompute trajectory reference horizon tensor (n_steps, H, 3, 3) if tracking
    ref_all = None
    ref_pos_next = None
    if mode_kind != "point":
        ref_pos_next = np.array([traj((step + 1) * dt).pos for step in range(n_steps)], dtype=np.float64)
        # Precompute Simpson interval-average references for every step
        pts = [traj(t * 0.5 * dt) for t in range(2 * (n_steps + H) + 2)]
        ref_arr = np.zeros((n_steps, H, 3, 3), dtype=np.float32)
        for step in range(n_steps):
            for hs in range(H):
                p_prev = pts[2 * (step + hs)]
                p_mid = pts[2 * (step + hs) + 1]
                p_end = pts[2 * (step + hs) + 2]
                acc = (p_prev.acc + 4.0 * p_mid.acc + p_end.acc) / 6.0
                ref_arr[step, hs, 0] = p_end.pos
                ref_arr[step, hs, 1] = p_end.vel
                ref_arr[step, hs, 2] = acc
        ref_all = torch.from_numpy(ref_arr).to(dev)

    # Cost weights on GPU
    low = torch.as_tensor(ACTION_LOWER, dtype=torch.float32, device=dev)
    high = torch.as_tensor(ACTION_UPPER, dtype=torch.float32, device=dev)
    action_scale = 0.5 * (high - low)
    hover = torch.tensor([sims[0].hover_thrust, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)

    STATE_SCALES = torch.tensor([
        math.pi / 6, math.pi / 6, math.pi,
        1.0, 1.0, 1.0,
        math.pi / 3, math.pi / 3, math.pi / 3,
        math.radians(50), math.radians(120),
        math.pi / 3, math.pi / 3,
    ], dtype=torch.float32, device=dev)
    POS_SCALES = torch.tensor([1.0, 1.0, 0.5], dtype=torch.float32, device=dev)

    q_vec = torch.tensor(cfg.q, dtype=torch.float32, device=dev) / STATE_SCALES.square()
    q_vec[2] = 0.0
    q_w = q_vec[:DRONE_STATE_SIZE - 1] if predictor.predicts_energy else q_vec[:predictor.output_dim - 1]
    r_w = torch.tensor(cfg.r, dtype=torch.float32, device=dev) / action_scale.square()
    t_w = torch.tensor(cfg.t, dtype=torch.float32, device=dev) / action_scale.square()
    u_w = torch.tensor(cfg.u, dtype=torch.float32, device=dev) / POS_SCALES.square()
    gammas = torch.tensor([cfg.gamma ** hs for hs in range(H)], dtype=torch.float32, device=dev)

    # History buffers per episode
    state_hists = np.zeros((E, k, vis), dtype=np.float32)
    act_hists = np.zeros((E, max(1, k - 1), 4), dtype=np.float32)
    last_cmds = np.zeros((E, 4), dtype=np.float32)
    for i in range(E):
        obs0 = sims[i].mbrl_obs()[:vis]
        state_hists[i, :] = obs0
        act_hists[i, :] = predictor.init_pending
        last_cmds[i] = predictor.init_pending

    # Tracking metrics
    alive = np.ones(E, dtype=bool)
    crashed = np.zeros(E, dtype=bool)
    invalid = np.zeros(E, dtype=bool)
    if mode_kind == "point":
        ok_flags = np.zeros((E, n_steps + 1), dtype=bool)
        link_ok_flags = np.zeros((E, n_steps + 1), dtype=bool)
        ang_lim = np.deg2rad(5.0)
        for i in range(E):
            st = sims[i].get_state()
            pe = np.abs(st["pos"] - origins[i])
            roll, pitch, _ = st["euler"]
            q1, q2 = st["q"]
            lok = (abs(q1) < ang_lim) and (abs(q2) < ang_lim)
            link_ok_flags[i, 0] = lok
            ok_flags[i, 0] = bool((pe < 0.10).all() and abs(roll) < ang_lim and abs(pitch) < ang_lim and lok)
    else:
        sq_err_sum = np.zeros(E, dtype=np.float64)
        sq_err_cnt = np.zeros(E, dtype=np.int64)
        max_swing_deg = np.zeros(E, dtype=np.float64)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    prev_mean = None
    n_elites = max(1, math.ceil(S * cfg.elite_fraction))

    for step in range(n_steps):
        active_idx = np.where(alive)[0]
        if len(active_idx) == 0:
            break
        Ea = len(active_idx)

        # Gather active histories to GPU
        st_t = torch.from_numpy(state_hists[active_idx]).to(dev)       # (Ea, k, vis)
        ac_t = torch.from_numpy(act_hists[active_idx]).to(dev)         # (Ea, k-1, 4)
        lc_t = torch.from_numpy(last_cmds[active_idx]).to(dev)         # (Ea, 4)
        pos_rel = np.array([sims[i].data.qpos[:3] - origins[i] for i in active_idx], dtype=np.float32)
        disp0 = torch.from_numpy(pos_rel).to(dev)                      # (Ea, 3)

        mean = hover.view(1, 1, 4).expand(Ea, H, 4).clone()
        if prev_mean is not None and H > 1:
            mean[:, :-1] = prev_mean[active_idx, 1:]
        std = (cfg.noise * action_scale).view(1, 1, 4).expand(Ea, H, 4).clone()

        # Pre-expand static episode tensors across S samples: shape (Ea*S, ...)
        hist0 = st_t[:, None].expand(Ea, S, k, vis).reshape(Ea * S, k, vis)
        acts0 = ac_t[:, None].expand(Ea, S, max(1, k - 1), 4).reshape(Ea * S, max(1, k - 1), 4)
        prev0 = lc_t[:, None].expand(Ea, S, 4).reshape(Ea * S, 4)
        disp_init = disp0[:, None].expand(Ea, S, 3).reshape(Ea * S, 3)

        for _ in range(cfg.iterations):
            eps = torch.randn((Ea, S, H, 4), generator=gen, device=dev)
            cands = (mean[:, None] + std[:, None] * eps).clamp(low, high)  # (Ea, S, H, 4)
            cmds_flat = cands.reshape(Ea * S, H, 4)

            history = hist0
            actions = acts0
            previous = prev0
            disp = disp_init
            total = torch.zeros(Ea * S, dtype=torch.float32, device=dev)

            for hs in range(H):
                cmd = cmds_flat[:, hs]
                act_win = torch.cat((actions, cmd[:, None]), dim=1) if k > 1 else cmd[:, None]
                pred = predictor.predict(history, act_win)
                prev_v = history[:, -1, 4:7]
                disp = disp + (0.5 * dt) * (prev_v + pred[:, 4:7])
                errors = _state_errors(pred)

                if cfg.energy_weight > 0.0:
                    if predictor.predicts_energy:
                        energy = cfg.energy_weight * pred[:, DRONE_STATE_SIZE]
                    else:
                        energy = cfg.energy_weight * swing_energy(pred)
                else:
                    energy = 0.0

                if ref_all is None:
                    stage = errors.square() @ q_w + disp.square() @ u_w + energy
                else:
                    rp, rv, ra = ref_all[step, hs, 0], ref_all[step, hs, 1], ref_all[step, hs, 2]
                    errors[:, 3:6] = errors[:, 3:6] - rv
                    acc_err = (pred[:, 4:7] - prev_v) / dt - ra
                    stage = (
                        energy
                        + errors.square() @ q_w
                        + (disp - rp).square() @ u_w
                        + cfg.acceleration_weight * (acc_err / 9.81).square().sum(1)
                    )
                stage = stage + (cmd - hover).square() @ r_w + (cmd - previous).square() @ t_w
                total = total + gammas[hs] * stage
                history = torch.cat((history[:, 1:], pred[:, None, :vis]), dim=1) if k > 1 else pred[:, None, :vis]
                if k > 1:
                    actions = act_win[:, 1:k]
                previous = cmd

            costs = total.masked_fill(~torch.isfinite(total), 1e30).reshape(Ea, S)
            elite_idx = costs.topk(n_elites, dim=1, largest=False).indices  # (Ea, n_elites)
            gather_idx = elite_idx[:, :, None, None].expand(Ea, n_elites, H, 4)
            elites = cands.gather(1, gather_idx)
            mean = elites.mean(dim=1)
            std = elites.std(dim=1, unbiased=False).clamp_min((0.03 * action_scale).view(1, 1, 4))

        if prev_mean is None:
            prev_mean = torch.zeros((E, H, 4), dtype=torch.float32, device=dev)
        prev_mean[active_idx] = mean

        chosen_phys = mean[:, 0].cpu().numpy().astype(np.float64)  # (Ea, 4)

        # Step all active MuJoCo sims on CPU
        for local_j, ep_i in enumerate(active_idx):
            cmd_p = chosen_phys[local_j]
            sim = sims[ep_i]
            sim.step_phys(cmd_p)
            if not sim.is_finite():
                invalid[ep_i] = True
                crashed[ep_i] = True
                alive[ep_i] = False
                continue
            if sim.floor_contact():
                crashed[ep_i] = True
                alive[ep_i] = False
                continue

            obs_new = sim.mbrl_obs()[:vis]
            if k > 1:
                state_hists[ep_i, :-1] = state_hists[ep_i, 1:]
                state_hists[ep_i, -1] = obs_new
                if k > 2:
                    act_hists[ep_i, :-1] = act_hists[ep_i, 1:]
                act_hists[ep_i, -1] = cmd_p.astype(np.float32)
            else:
                state_hists[ep_i, 0] = obs_new
            last_cmds[ep_i] = cmd_p.astype(np.float32)

            if mode_kind == "point":
                st = sim.get_state()
                pe = np.abs(st["pos"] - origins[ep_i])
                roll, pitch, _ = st["euler"]
                q1, q2 = st["q"]
                lok = (abs(q1) < ang_lim) and (abs(q2) < ang_lim)
                link_ok_flags[ep_i, step + 1] = lok
                ok_flags[ep_i, step + 1] = bool((pe < 0.10).all() and abs(roll) < ang_lim and abs(pitch) < ang_lim and lok)
            else:
                st = sim.get_state()
                err = st["pos"] - (origins[ep_i] + ref_pos_next[step])
                sq_err_sum[ep_i] += float(np.dot(err, err))
                sq_err_cnt[ep_i] += 1
                dirs = sim.link_dirs()
                sw = float(np.degrees(np.arccos(np.clip(-dirs[:, 2], -1.0, 1.0))).max())
                if sw > max_swing_deg[ep_i]:
                    max_swing_deg[ep_i] = sw

    # Assemble per-episode output dicts matching eval_benchmark.py schema
    rows = []
    if mode_kind == "point":
        for i, row in enumerate(cases):
            def _st(flags):
                if crashed[i] or not flags[-1]:
                    return -1.0
                bad = np.where(~flags)[0]
                idx = int(bad[-1] + 1) if len(bad) else 0
                return idx * dt
            ts = _st(ok_flags[i])
            tl = _st(link_ok_flags[i])
            fpos = float(np.linalg.norm(sims[i].data.qpos[:3] - origins[i]) * 100.0) if not invalid[i] else -1.0
            rows.append({
                "config_id": int(row["config_id"]),
                "settled": int(ts >= 0.0),
                "settle_s": float(ts),
                "link_settled": int(tl >= 0.0),
                "link_settle_s": float(tl),
                "crash": int(crashed[i]),
                "invalid": int(invalid[i]),
                "final_pos_err_cm": fpos,
            })
    else:
        for i, row in enumerate(cases):
            rmse = float(math.sqrt(sq_err_sum[i] / sq_err_cnt[i]) * 100.0) if sq_err_cnt[i] > 0 else -1.0
            rows.append({
                "seed": int(row["seed"]),
                "path": mode_kind,
                "crash": int(crashed[i]),
                "rmse_cm": rmse,
                "max_swing_deg": float(max_swing_deg[i]),
            })
    return rows


def tune_and_eval_gpu(modes: list[str], device: str = "cuda"):
    tune_cases = _make_tuning_cases()
    point_cases = load_starting_configs()
    traj_cases = tracking_initial_states(10)

    for mode in modes:
        t0 = time.perf_counter()
        pred = HWPredictor(CKPT_DIR / f"{mode}_best.pt", device=device)
        cands = candidates_for(mode)
        print(f"[GPU MBRL {mode}] Tuning {len(cands)} CEM configs x {len(tune_cases)} seeds on {device}...", flush=True)
        scored = []
        for v, cfg in cands.items():
            t_c = time.perf_counter()
            rows = run_batched_cem_episodes(pred, cfg, tune_cases, "point", seed=100, batch_chunk=12)
            settled = [r["settle_s"] for r in rows if r["settled"]]
            crashes = sum(r["crash"] for r in rows)
            pen_mean = float(np.mean([r["settle_s"] if r["settled"] else 8.0 for r in rows]))
            med = f"{np.median(settled):.2f}s" if settled else "--"
            print(f"    {v:18s}: settled={len(settled):2d}/12 cr={crashes} pen_mean={pen_mean:.2f}s med={med} ({time.perf_counter()-t_c:.1f}s)", flush=True)
            scored.append((crashes, -len(settled), pen_mean, v, cfg))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        best_v, best_cfg = scored[0][3], scored[0][4]
        final_cfg = replace(best_cfg, samples=96, iterations=4, noise=0.30, elite_fraction=0.12)
        tune_s = time.perf_counter() - t0
        (CKPT_DIR / f"{mode}_cem_selection.json").write_text(json.dumps({
            "variant": best_v, "config": asdict(final_cfg), "tune_s": round(tune_s, 1),
        }, indent=2) + "\n")
        print(f"[GPU MBRL {mode}] Winner: {best_v} (tuned in {tune_s:.1f}s) -> full 200+20 eval...", flush=True)

        t1 = time.perf_counter()
        point_rows = run_batched_cem_episodes(pred, final_cfg, point_cases, "point", seed=0, batch_chunk=100)
        fig8_rows = run_batched_cem_episodes(pred, final_cfg, traj_cases, "figure8", seed=0, batch_chunk=10)
        wp_rows = run_batched_cem_episodes(pred, final_cfg, traj_cases, "waypoints", seed=0, batch_chunk=10)

        bench_name = "mbrl_full" if mode == "simple" else "mbrl_obs"
        summary = summarize_results(bench_name, point_rows, fig8_rows, wp_rows)
        summary["elapsed_s"] = round(time.perf_counter() - t1, 2)
        summary["cem_variant"] = best_v
        summary["cem_config"] = asdict(final_cfg)
        save_controller_result(bench_name, summary, point_rows, fig8_rows, wp_rows)
        p, f8, wp = summary["point"], summary["figure8"], summary["waypoints"]
        print(
            f"[{bench_name:24s}] settled={p['settled']:3d}/200 med={str(round(p['median_settle_s'], 2)) if p['median_settle_s'] else '--':>5s}s "
            f"cr={p['crashes']:2d} | fig8={str(round(f8['mean_rmse_cm'], 2)) if f8['mean_rmse_cm'] else '--':>6s}cm (cr={f8['crashes']}) "
            f"| wp={str(round(wp['mean_rmse_cm'], 2)) if wp['mean_rmse_cm'] else '--':>6s}cm (cr={wp['crashes']}) ({summary['elapsed_s']:.1f}s)",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["simple", "advanced3"], choices=("simple", "advanced3"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    tune_and_eval_gpu(args.modes, device=args.device)


if __name__ == "__main__":
    main()
