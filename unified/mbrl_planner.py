"""CEM planner, 12-seed tuner, and unified HW-LR benchmark runner for MBRL models."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from unified.eval_benchmark import (
    eval_point_case,
    eval_traj_case,
    load_starting_configs,
    run_benchmark,
    tracking_initial_states,
)
from unified.mbrl_data import DRONE_STATE_SIZE, FULL_STATE_SIZE, INIT_PENDING_PHYS
from unified.mbrl_train import CKPT_DIR, DynamicsMLP, pack_context
from unified.pendulum_energy import swing_energy
from unified.sim import ACTION_LOWER, ACTION_UPPER, CONTROL_DT, NOM_M2, UnifiedHWLRSim, phys_to_norm
from unified.trajectories import Hover, Trajectory

STATE_SCALES = (
    math.pi / 6, math.pi / 6, math.pi,
    1.0, 1.0, 1.0,
    math.pi / 3, math.pi / 3, math.pi / 3,
    math.radians(50), math.radians(120),
    math.pi / 3, math.pi / 3,
)
POSITION_SCALES_M = (1.0, 1.0, 0.5)
TUNING_SEEDS = tuple(range(50001, 50013))  # 12 held-out tuning starts (same seed range as origin/mbrl)


@dataclass(frozen=True)
class CEMConfig:
    samples: int = 96
    horizon: int = 25
    iterations: int = 4
    noise: float = 0.30
    elite_fraction: float = 0.12
    gamma: float = 0.98
    q: tuple = (8.0, 8.0, 0.0, 2.0, 2.0, 4.0, 0.2, 0.2, 0.1, 4.0, 2.0, 0.04, 0.02)
    r: tuple = (0.04, 0.02, 0.02, 0.02)
    t: tuple = (0.08, 0.04, 0.04, 0.04)
    u: tuple = (90.0, 90.0, 37.5)
    energy_weight: float = 40.0
    acceleration_weight: float = 1.0


class HWPredictor:
    def __init__(self, ckpt_path: str | Path, device: str = "cpu"):
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        saved = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.mode = saved["mode"]
        self.k = int(saved["k"])
        self.visible_dim = int(saved["visible_dim"])
        self.output_dim = int(saved["output_dim"])
        self.dt = float(saved["control_dt"])
        self.init_pending = np.asarray(saved.get("init_pending_phys", INIT_PENDING_PHYS), dtype=np.float32)
        self.predicts_energy = (self.mode == "advanced3")
        self.model = DynamicsMLP(
            self.output_dim,
            int(saved["context_dim"]),
            width=int(saved["width"]),
            depth=int(saved["depth"]),
            activation=str(saved["activation"]),
        )
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        ctx = pack_context(states, actions)
        if self.mode == "simple":
            return self.model.predict(states[:, -1], ctx)
        cur_pad = torch.nn.functional.pad(states[:, -1], (0, 1))
        out = self.model.predict(cur_pad, ctx)
        return torch.cat((out[:, :-1], out[:, -1:].clamp_min(0.0)), dim=-1)


def _state_errors(states: torch.Tensor) -> torch.Tensor:
    att = torch.cat((states[..., :2], torch.atan2(states[..., 3:4], states[..., 2:3])), dim=-1)
    if states.shape[-1] in (DRONE_STATE_SIZE, DRONE_STATE_SIZE + 1):
        return torch.cat((att, states[..., 4:DRONE_STATE_SIZE]), dim=-1)
    angles = states[..., DRONE_STATE_SIZE:DRONE_STATE_SIZE + 2]
    return torch.cat((
        att,
        states[..., 4:DRONE_STATE_SIZE],
        torch.atan2(angles.sin(), angles.cos()),
        states[..., DRONE_STATE_SIZE + 2:],
    ), dim=-1)


class MBRLCEMController:
    """CEM planner controller compatible with UnifiedHWLRSim and eval_benchmark."""

    def __init__(self, predictor: HWPredictor, config: CEMConfig, seed: int = 0):
        self.predictor = predictor
        self.config = config
        self.seed = int(seed)
        dev = predictor.device
        self.low = torch.as_tensor(ACTION_LOWER, dtype=torch.float32, device=dev)
        self.high = torch.as_tensor(ACTION_UPPER, dtype=torch.float32, device=dev)
        self.action_scale = 0.5 * (self.high - self.low)

        q_vec = torch.tensor(config.q, dtype=torch.float32, device=dev) / torch.tensor(STATE_SCALES, dtype=torch.float32, device=dev).square()
        q_vec[2] = 0.0  # yaw-free settling / tracking
        self.q = q_vec[:DRONE_STATE_SIZE - 1] if predictor.predicts_energy else q_vec[:predictor.output_dim - 1]
        self.r = torch.tensor(config.r, dtype=torch.float32, device=dev) / self.action_scale.square()
        self.t = torch.tensor(config.t, dtype=torch.float32, device=dev) / self.action_scale.square()
        self.u = torch.tensor(config.u, dtype=torch.float32, device=dev) / torch.tensor(POSITION_SCALES_M, dtype=torch.float32, device=dev).square()

        self.hover = torch.tensor([9.19197, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
        self.generator = torch.Generator(device=dev)
        self.previous = None
        self.state_hist: deque[np.ndarray] = deque(maxlen=predictor.k)
        self.act_hist: deque[np.ndarray] = deque(maxlen=max(1, predictor.k - 1))
        self.last_cmd_phys = predictor.init_pending.copy()

    def reset(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory) -> None:
        self.hover = torch.tensor([sim.hover_thrust, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.predictor.device)
        self.generator.manual_seed(self.seed)
        self.previous = None
        self.state_hist.clear()
        self.act_hist.clear()
        obs0 = sim.mbrl_obs()[:self.predictor.visible_dim]
        for _ in range(self.predictor.k):
            self.state_hist.append(obs0.copy())
        for _ in range(max(1, self.predictor.k - 1)):
            self.act_hist.append(self.predictor.init_pending.copy())
        self.last_cmd_phys = self.predictor.init_pending.copy()

    def _ref_horizon(self, traj: Trajectory, t: float) -> torch.Tensor | None:
        if isinstance(traj, Hover):
            return None
        dt = self.predictor.dt
        h = self.config.horizon
        prev = traj.sample(t)
        rows = []
        for step in range(h):
            mid = traj.sample(t + (step + 0.5) * dt)
            end = traj.sample(t + (step + 1.0) * dt)
            acc = (prev.acc + 4.0 * mid.acc + end.acc) / 6.0
            rows.append((end.pos, end.vel, acc))
            prev = end
        return torch.as_tensor(np.asarray(rows, dtype=np.float32), device=self.predictor.device)

    @torch.inference_mode()
    def _score(
        self,
        commands: torch.Tensor,
        states_np: np.ndarray,
        past_acts_np: np.ndarray,
        last_cmd_np: np.ndarray,
        pos_rel: np.ndarray,
        ref_horizon: torch.Tensor | None,
    ) -> torch.Tensor:
        n, h = commands.shape[:2]
        k = self.predictor.k
        dev = self.predictor.device
        history = torch.as_tensor(states_np, dtype=torch.float32, device=dev).expand(n, -1, -1)
        actions = torch.as_tensor(past_acts_np, dtype=torch.float32, device=dev).expand(n, -1, -1)
        previous = torch.as_tensor(last_cmd_np, dtype=torch.float32, device=dev)
        disp = torch.as_tensor(pos_rel, dtype=torch.float32, device=dev).expand(n, -1)
        total = torch.zeros(n, dtype=torch.float32, device=dev)
        cfg = self.config
        dt = self.predictor.dt
        vis = self.predictor.visible_dim

        for step in range(h):
            cmd = commands[:, step]
            act_win = torch.cat((actions, cmd[:, None]), dim=1) if k > 1 else cmd[:, None]
            pred = self.predictor.predict(history, act_win)
            prev_v = history[:, -1, 4:7]
            disp = disp + (0.5 * dt) * (prev_v + pred[:, 4:7])
            errors = _state_errors(pred)

            if cfg.energy_weight > 0.0:
                if self.predictor.predicts_energy:
                    energy = cfg.energy_weight * pred[:, DRONE_STATE_SIZE]
                else:
                    energy = cfg.energy_weight * swing_energy(pred)
            else:
                energy = 0.0

            if ref_horizon is None:
                stage = errors.square() @ self.q + disp.square() @ self.u + energy
            else:
                rp, rv, ra = ref_horizon[step]
                errors[:, 3:6] = errors[:, 3:6] - rv
                acc_err = (pred[:, 4:7] - prev_v) / dt - ra
                stage = (
                    energy
                    + errors.square() @ self.q
                    + (disp - rp).square() @ self.u
                    + cfg.acceleration_weight * (acc_err / 9.81).square().sum(1)
                )
            stage = stage + (cmd - self.hover).square() @ self.r + (cmd - previous).square() @ self.t
            total = total + (cfg.gamma ** step) * stage
            history = torch.cat((history[:, 1:], pred[:, None, :vis]), dim=1) if k > 1 else pred[:, None, :vis]
            if k > 1:
                actions = act_win[:, 1:k]
            previous = cmd

        return total.masked_fill(~torch.isfinite(total), torch.inf)

    @torch.inference_mode()
    def act(self, sim: UnifiedHWLRSim, origin: np.ndarray, traj: Trajectory, t: float) -> np.ndarray:
        obs_now = sim.mbrl_obs()[:self.predictor.visible_dim]
        if sim.steps > 0:
            self.state_hist.append(obs_now.copy())
            if self.predictor.k > 1:
                self.act_hist.append(self.last_cmd_phys.copy())

        states_np = np.asarray(list(self.state_hist), dtype=np.float32)
        past_acts_np = np.asarray(list(self.act_hist), dtype=np.float32) if self.predictor.k > 1 else np.zeros((0, 4), dtype=np.float32)
        pos_rel = (sim.data.qpos[:3] - origin).astype(np.float32)
        ref_h = self._ref_horizon(traj, t)

        cfg = self.config
        mean = self.hover.repeat(cfg.horizon, 1)
        if self.previous is not None and cfg.horizon > 1:
            mean[:-1] = self.previous[1:]
        std = cfg.noise * self.action_scale
        for _ in range(cfg.iterations):
            eps = torch.randn((cfg.samples, cfg.horizon, 4), generator=self.generator, device=mean.device)
            cands = (mean + std * eps).clamp(self.low, self.high)
            costs = self._score(cands, states_np, past_acts_np, self.last_cmd_phys, pos_rel, ref_h)
            valid = torch.isfinite(costs)
            if not valid.any():
                break
            cands_v = cands[valid]
            costs_v = costs[valid]
            count = max(1, math.ceil(len(costs_v) * cfg.elite_fraction))
            elites = cands_v[costs_v.topk(count, largest=False).indices]
            mean = elites.mean(0)
            std = elites.std(0, unbiased=False).clamp_min(0.03 * self.action_scale)

        self.previous = mean
        cmd_phys = mean[0].cpu().numpy().astype(np.float64)
        self.last_cmd_phys = cmd_phys.astype(np.float32)
        return phys_to_norm(cmd_phys)


def _make_tuning_cases() -> list[dict[str, float]]:
    out = []
    for seed in TUNING_SEEDS:
        rng = np.random.default_rng(seed)
        yaw = float(rng.uniform(0.0, 2.0 * np.pi))
        out.append(dict(
            config_id=seed,
            x_m=float(rng.uniform(-1.0, 1.0)),
            y_m=float(rng.uniform(-1.0, 1.0)),
            z_m=5.0,
            roll_rad=float(np.deg2rad(rng.uniform(-30.0, 30.0))),
            pitch_rad=float(np.deg2rad(rng.uniform(-30.0, 30.0))),
            cos_yaw=float(np.cos(yaw)),
            sin_yaw=float(np.sin(yaw)),
            vx_m_s=float(rng.uniform(-1.0, 1.0)),
            vy_m_s=float(rng.uniform(-1.0, 1.0)),
            vz_m_s=float(rng.uniform(-1.0, 1.0)),
            p_rad_s=0.0, q_rad_s=0.0, r_rad_s=0.0,
            theta1_rad=float(np.deg2rad(rng.uniform(-50.0, 50.0))),
            theta2_rad=float(np.deg2rad(rng.uniform(-120.0, 120.0))),
            omega1_rad_s=float(np.deg2rad(rng.uniform(-60.0, 60.0))),
            omega2_rad_s=float(np.deg2rad(rng.uniform(-60.0, 60.0))),
        ))
    return out


_WORKER_PREDICTORS: dict[str, HWPredictor] = {}


def _get_predictor(mode: str) -> HWPredictor:
    if mode not in _WORKER_PREDICTORS:
        _WORKER_PREDICTORS[mode] = HWPredictor(CKPT_DIR / f"{mode}_best.pt", device="cpu")
    return _WORKER_PREDICTORS[mode]


def _tune_job(job):
    mode, variant, row, cfg = job
    sim = UnifiedHWLRSim()
    ctrl = MBRLCEMController(_get_predictor(mode), cfg, seed=int(row["config_id"]))
    res = eval_point_case(sim, ctrl, row)
    res["variant"] = variant
    return res


def candidates_for(mode: str) -> dict[str, CEMConfig]:
    """Focused 8-candidate CEM grid per model (based on origin/mbrl Stage 2 winners)."""
    if mode == "simple":
        return {
            "h25_e40_u90": CEMConfig(horizon=25, energy_weight=40.0, u=(90.0, 90.0, 37.5), samples=64, iterations=3),
            "h30_e40_u90": CEMConfig(horizon=30, energy_weight=40.0, u=(90.0, 90.0, 37.5), samples=64, iterations=3),
            "h25_e80_u90": CEMConfig(horizon=25, energy_weight=80.0, u=(90.0, 90.0, 37.5), samples=64, iterations=3),
            "h30_e80_u110": CEMConfig(horizon=30, energy_weight=80.0, u=(110.0, 110.0, 45.0), samples=64, iterations=3),
            "h25_e120_u90": CEMConfig(horizon=25, energy_weight=120.0, u=(90.0, 90.0, 37.5), samples=64, iterations=3),
            "h20_e60_u110_sm": CEMConfig(horizon=20, energy_weight=60.0, u=(110.0, 110.0, 45.0), t=(0.12, 0.06, 0.06, 0.06), samples=64, iterations=3),
            "h25_e40_u60_sm": CEMConfig(horizon=25, energy_weight=40.0, u=(60.0, 60.0, 30.0), t=(0.14, 0.07, 0.07, 0.07), samples=64, iterations=3),
            "h30_e20_u75": CEMConfig(horizon=30, energy_weight=20.0, u=(75.0, 75.0, 30.0), samples=64, iterations=3),
        }
    else:
        q_d = (10.0, 10.0, 0.0, 2.5, 2.5, 5.0, 0.25, 0.25, 0.1, 0.0, 0.0, 0.0, 0.0)
        return {
            "h20_e100_u112": CEMConfig(horizon=20, q=q_d, energy_weight=100.0, u=(112.5, 112.5, 45.0), samples=64, iterations=3),
            "h25_e100_u112": CEMConfig(horizon=25, q=q_d, energy_weight=100.0, u=(112.5, 112.5, 45.0), samples=64, iterations=3),
            "h20_e150_u112": CEMConfig(horizon=20, q=q_d, energy_weight=150.0, u=(112.5, 112.5, 45.0), samples=64, iterations=3),
            "h25_e60_u90": CEMConfig(horizon=25, q=q_d, energy_weight=60.0, u=(90.0, 90.0, 37.5), samples=64, iterations=3),
            "h20_e60_u90_sm": CEMConfig(horizon=20, q=q_d, energy_weight=60.0, u=(90.0, 90.0, 37.5), t=(0.14, 0.07, 0.07, 0.07), samples=64, iterations=3),
            "h25_e150_u90_sm": CEMConfig(horizon=25, q=q_d, energy_weight=150.0, u=(90.0, 90.0, 37.5), t=(0.14, 0.07, 0.07, 0.07), samples=64, iterations=3),
            "h20_e200_u112": CEMConfig(horizon=20, q=q_d, energy_weight=200.0, u=(112.5, 112.5, 45.0), samples=64, iterations=3),
            "h15_e100_u120": CEMConfig(horizon=15, q=q_d, energy_weight=100.0, u=(120.0, 120.0, 45.0), samples=64, iterations=3),
        }


def tune_and_eval(modes: list[str], workers: int = 16):
    tune_cases = _make_tuning_cases()
    selected = {}
    for mode in modes:
        t0 = time.perf_counter()
        cands = candidates_for(mode)
        jobs = [(mode, v, row, cfg) for v, cfg in cands.items() for row in tune_cases]
        print(f"[MBRL {mode}] Tuning {len(cands)} CEM configs x {len(tune_cases)} seeds ({len(jobs)} episodes)...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_tune_job, jobs))
        scored = []
        for v, cfg in cands.items():
            vr = [r for r in rows if r["variant"] == v]
            settled = [r["settle_s"] for r in vr if r["settled"]]
            crashes = sum(r["crash"] for r in vr)
            pen_mean = float(np.mean([r["settle_s"] if r["settled"] else 8.0 for r in vr]))
            scored.append((crashes, -len(settled), pen_mean, v, cfg, settled))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        for cr, neg_s, pm, v, _, st in scored[:4]:
            med = f"{np.median(st):.2f}s" if st else "--"
            print(f"    {v:18s}: settled={-neg_s:2d}/12 cr={cr} pen_mean={pm:.2f}s med={med}", flush=True)
        best_v, best_cfg = scored[0][3], scored[0][4]
        # Upgrade winning config to full 96 samples x 4 iterations for held-out evaluation
        final_cfg = replace(best_cfg, samples=96, iterations=4, noise=0.30, elite_fraction=0.12)
        selected[mode] = {"variant": best_v, "config": asdict(final_cfg), "tune_s": round(time.perf_counter() - t0, 1)}
        print(f"[MBRL {mode}] Winner: {best_v} (tuned in {time.perf_counter()-t0:.1f}s) -> evaluating full 200+20 benchmark...", flush=True)

        # Save tuning selection
        (CKPT_DIR / f"{mode}_cem_selection.json").write_text(json.dumps(selected[mode], indent=2) + "\n")

        # Run full benchmark (uses process-cached predictor per worker!)
        bench_name = "mbrl_full" if mode == "simple" else "mbrl_obs"
        factory = _MakeMBRLFactory(mode, final_cfg)
        run_benchmark(bench_name, factory, workers=workers)


class _MakeMBRLFactory:
    """Picklable factory for ProcessPoolExecutor workers."""
    def __init__(self, mode: str, cfg: CEMConfig):
        self.mode = mode
        self.cfg = cfg

    def __call__(self):
        return MBRLCEMController(_get_predictor(self.mode), self.cfg, seed=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["simple", "advanced3"], choices=("simple", "advanced3"))
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    tune_and_eval(args.modes, workers=args.workers)


if __name__ == "__main__":
    main()
