"""Parallelized DAgger distillation of privileged v7 into a drone-only (observable) residual MLP.

Uses 8+ spawn workers for fast MuJoCo data collection (OMP_NUM_THREADS=1) and PyTorch AdamW
with an auxiliary head predicting true pendulum state (sin q, cos q, qd) to shape the hidden
representation. Exports directly to a pure-NumPy `policy.npz` and PyTorch checkpoint ready
for optional Asymmetric PPO fine-tuning.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python train_dagger.py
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
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp.obs_env import OBS_DIM, PRIV_DIM, ObservableDronePendulumEnv
from dp.trajectories import Figure8
from export_policy import NumpyPolicy

TEACHER_NPZ = ROOT / "versions" / "v7" / "policy.npz"
CSV_PATH = ROOT / "assets" / "starting_configs.csv"
PRIV_SCALE = np.array([1.0, 1.0, 1.0, 1.0, 0.2, 0.2], dtype=np.float32)  # scale qd ~ +/-5 rad/s -> +/-1


class StudentNet(nn.Module):
    """2x256 tanh MLP with linear action head (matching SB3/NumpyPolicy) + auxiliary pendulum head."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256):
        super().__init__()
        self.fc0 = nn.Linear(obs_dim, hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.act_head = nn.Linear(hidden, 4)
        self.aux_head = nn.Linear(hidden, PRIV_DIM)

    def forward(self, x: torch.Tensor):
        h = torch.tanh(self.fc0(x))
        h = torch.tanh(self.fc1(h))
        return self.act_head(h), self.aux_head(h)

    def export_numpy_weights(self) -> dict[str, np.ndarray]:
        layers = [self.fc0, self.fc1, self.act_head]
        out = {"n_layers": np.array(len(layers))}
        for i, l in enumerate(layers):
            out[f"W{i}"] = l.weight.detach().cpu().numpy().astype(np.float32)
            out[f"b{i}"] = l.bias.detach().cpu().numpy().astype(np.float32)
        return out


def _collect_worker(args):
    worker_id, seed, n_steps, beta, student_weights, obs_mean, obs_var, m2_range = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from dp.obs_env import ObservableDronePendulumEnv
    from export_policy import NumpyPolicy

    rng = np.random.default_rng(seed)
    env = ObservableDronePendulumEnv(randomize=True, eval_mode=False, m2_range=m2_range)
    teacher = NumpyPolicy(TEACHER_NPZ)

    inv_std = 1.0 / np.sqrt(obs_var + 1e-8) if obs_var is not None else None

    def student_act(obs_s):
        x = np.clip((obs_s - obs_mean) * inv_std, -10.0, 10.0)
        x = np.tanh(student_weights["W0"] @ x + student_weights["b0"])
        x = np.tanh(student_weights["W1"] @ x + student_weights["b1"])
        return np.clip(student_weights["W2"] @ x + student_weights["b2"], -1.0, 1.0)

    obs_arr = np.empty((n_steps, OBS_DIM), dtype=np.float32)
    act_arr = np.empty((n_steps, 4), dtype=np.float32)
    priv_arr = np.empty((n_steps, PRIV_DIM), dtype=np.float32)

    obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    ep_ret, ep_rets, crashes = 0.0, [], 0
    for i in range(n_steps):
        a_t = teacher(env.teacher_obs())
        obs_arr[i] = obs
        act_arr[i] = a_t
        priv_arr[i] = env.privileged_obs() * PRIV_SCALE

        if student_weights is None or rng.random() < beta:
            a_exec = a_t
        else:
            a_exec = student_act(obs)

        obs, r, term, trunc, _ = env.step(a_exec)
        ep_ret += r
        if term or trunc:
            ep_rets.append(ep_ret)
            crashes += int(term)
            ep_ret = 0.0
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))

    return obs_arr, act_arr, priv_arr, ep_rets, crashes


def _quick_eval_worker(args):
    cfgs_chunk, student_weights, obs_mean, obs_var, m2 = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from dp.obs_env import ObservableDronePendulumEnv

    env = ObservableDronePendulumEnv(randomize=False, eval_mode=True, traj_prob=0.0)
    inv_std = 1.0 / np.sqrt(obs_var + 1e-8)

    def student_act(obs_s):
        x = np.clip((obs_s - obs_mean) * inv_std, -10.0, 10.0)
        x = np.tanh(student_weights["W0"] @ x + student_weights["b0"])
        x = np.tanh(student_weights["W1"] @ x + student_weights["b1"])
        return np.clip(student_weights["W2"] @ x + student_weights["b2"], -1.0, 1.0)

    out = []
    for c in cfgs_chunk:
        obs, _ = env.reset(seed=0, options={"m2": m2, "state": c})
        swings, rews = [], []
        term = False
        while True:
            obs, r, term, trunc, info = env.step(student_act(obs))
            swings.append(info["swing_deg"].max())
            rews.append(r)
            if term or trunc:
                break
        swings = np.array(swings)
        above = np.nonzero(swings > 5.0)[0]
        settle = np.inf if term else ((above[-1] + 1) * 0.02 if len(above) else 0.0)
        out.append((bool(term), settle, float(np.sum(rews))))
    return out


def save_artifacts(out_dir: Path, net: StudentNet, obs_mean: np.ndarray, obs_var: np.ndarray, m2_range):
    out_dir.mkdir(parents=True, exist_ok=True)
    w = net.export_numpy_weights()
    np.savez(
        out_dir / "policy.npz",
        obs_mean=obs_mean.astype(np.float32),
        obs_var=obs_var.astype(np.float32),
        clip_obs=np.float32(10.0),
        hover_thrust_norm=np.float32(0.0),
        max_rate=np.radians([100.0, 100.0, 60.0]).astype(np.float32),
        residual=np.float32(0.5),
        hist_len=np.int32(15),
        **w,
    )
    torch.save(
        {
            "state_dict": net.state_dict(),
            "obs_mean": obs_mean.astype(np.float32),
            "obs_var": obs_var.astype(np.float32),
            "m2_range": m2_range,
        },
        out_dir / "student.pt",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="obs_v1_dagger")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--steps-per-round", type=int, default=160_000)
    p.add_argument("--buffer-size", type=int, default=800_000)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--aux-weight", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(args.workers, 8))

    out_dir = ROOT / "versions" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    m2_range = (0.0, 0.100)  # hardware-targeted around 24 g (0..100 g)

    with open(CSV_PATH) as f:
        eval_cfgs = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)][:40]

    net = StudentNet(OBS_DIM, hidden=256)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.rounds * args.epochs, eta_min=1e-4)

    betas = [1.0, 0.5, 0.25, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    while len(betas) < args.rounds:
        betas.append(0.0)

    buf_obs = np.empty((args.buffer_size, OBS_DIM), dtype=np.float32)
    buf_act = np.empty((args.buffer_size, 4), dtype=np.float32)
    buf_priv = np.empty((args.buffer_size, PRIV_DIM), dtype=np.float32)
    buf_len = 0
    buf_ptr = 0

    obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
    obs_var = np.ones(OBS_DIM, dtype=np.float32)
    best_eval_ret = -1e9

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for rnd in range(args.rounds):
            t0 = time.time()
            beta = betas[rnd]
            w_np = None if rnd == 0 else net.export_numpy_weights()
            per_w = args.steps_per_round // args.workers
            jobs = [
                (wid, args.seed * 10000 + rnd * 100 + wid, per_w, beta, w_np, obs_mean, obs_var, m2_range)
                for wid in range(args.workers)
            ]
            results = list(ex.map(_collect_worker, jobs))
            ep_rets, crashes = [], 0
            for o_a, a_a, p_a, rets, cr in results:
                m = len(o_a)
                if buf_ptr + m <= args.buffer_size:
                    buf_obs[buf_ptr:buf_ptr + m] = o_a
                    buf_act[buf_ptr:buf_ptr + m] = a_a
                    buf_priv[buf_ptr:buf_ptr + m] = p_a
                else:
                    first = args.buffer_size - buf_ptr
                    buf_obs[buf_ptr:] = o_a[:first]
                    buf_act[buf_ptr:] = a_a[:first]
                    buf_priv[buf_ptr:] = p_a[:first]
                    rem = m - first
                    buf_obs[:rem] = o_a[first:]
                    buf_act[:rem] = a_a[first:]
                    buf_priv[:rem] = p_a[first:]
                buf_ptr = (buf_ptr + m) % args.buffer_size
                buf_len = min(args.buffer_size, buf_len + m)
                ep_rets.extend(rets)
                crashes += cr
            t_col = time.time() - t0

            # Freeze obs normalization stats after round 0 (and refine slightly on round 1) so weights stay well-scaled
            if rnd <= 1:
                obs_mean = buf_obs[:buf_len].mean(axis=0).astype(np.float32)
                obs_var = np.maximum(buf_obs[:buf_len].var(axis=0), 1e-6).astype(np.float32)

            inv_std = (1.0 / np.sqrt(obs_var + 1e-8)).astype(np.float32)
            # Train/val split (95% / 5%)
            n_val = min(20_000, buf_len // 20)
            perm_all = np.random.permutation(buf_len)
            val_idx = perm_all[:n_val]
            tr_idx = perm_all[n_val:]

            t1 = time.time()
            net.train()
            last_act_loss, last_aux_loss = 0.0, 0.0
            for ep in range(args.epochs):
                np.random.shuffle(tr_idx)
                act_sum, aux_sum, nb = 0.0, 0.0, 0
                for start in range(0, len(tr_idx) - args.batch_size + 1, args.batch_size):
                    idx = tr_idx[start:start + args.batch_size]
                    xb = torch.from_numpy(np.clip((buf_obs[idx] - obs_mean) * inv_std, -10.0, 10.0))
                    ab = torch.from_numpy(buf_act[idx])
                    pb = torch.from_numpy(buf_priv[idx])
                    a_pred, p_pred = net(xb)
                    loss_a = nn.functional.mse_loss(a_pred, ab)
                    loss_p = nn.functional.mse_loss(p_pred, pb)
                    loss = loss_a + args.aux_weight * loss_p
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    act_sum += float(loss_a.item())
                    aux_sum += float(loss_p.item())
                    nb += 1
                sched.step()
                last_act_loss = act_sum / max(nb, 1)
                last_aux_loss = aux_sum / max(nb, 1)

            net.eval()
            with torch.no_grad():
                xv = torch.from_numpy(np.clip((buf_obs[val_idx] - obs_mean) * inv_std, -10.0, 10.0))
                av = torch.from_numpy(buf_act[val_idx])
                pv = torch.from_numpy(buf_priv[val_idx])
                ap, pp = net(xv)
                val_act_mse = float(nn.functional.mse_loss(ap, av).item())
                # Reconstruct theta1, theta2 angle MAE in degrees from auxiliary head
                q1_pred = torch.atan2(pp[:, 0], pp[:, 2])
                q1_true = torch.atan2(pv[:, 0], pv[:, 2])
                q2_pred = torch.atan2(pp[:, 1], pp[:, 3])
                q2_true = torch.atan2(pv[:, 1], pv[:, 3])
                e1 = torch.rad2deg(torch.atan2(torch.sin(q1_pred - q1_true), torch.cos(q1_pred - q1_true))).abs().mean().item()
                e2 = torch.rad2deg(torch.atan2(torch.sin(q2_pred - q2_true), torch.cos(q2_pred - q2_true))).abs().mean().item()
            t_tr = time.time() - t1

            eval_str = ""
            if rnd % 2 == 1 or rnd == args.rounds - 1:
                w_cur = net.export_numpy_weights()
                chunks = [eval_cfgs[i::args.workers] for i in range(args.workers)]
                ev_rows = [r for ch in ex.map(_quick_eval_worker, [(ch, w_cur, obs_mean, obs_var, 0.024) for ch in chunks]) for r in ch]
                ev_cr = sum(x[0] for x in ev_rows)
                ev_set = np.median([x[1] for x in ev_rows if not x[0]]) if ev_cr < len(ev_rows) else np.inf
                ev_ret = float(np.mean([x[2] for x in ev_rows]))
                eval_str = f" | eval40@24g: cr={ev_cr}/40 med_settle={ev_set:.2f}s ret={ev_ret:.1f}"
                if ev_cr == 0 and ev_ret > best_eval_ret:
                    best_eval_ret = ev_ret
                    save_artifacts(out_dir, net, obs_mean, obs_var, m2_range)

            mean_ep = float(np.mean(ep_rets)) if ep_rets else 0.0
            print(
                f"[Round {rnd:2d}/{args.rounds-1} beta={beta:.2f}] buf={buf_len//1000:3d}k "
                f"col={t_col:4.1f}s tr={t_tr:4.1f}s | roll_ret={mean_ep:6.1f} cr={crashes:2d} | "
                f"val_act_mse={val_act_mse:.4f} aux_deg=({e1:4.1f}°, {e2:4.1f}°){eval_str}",
                flush=True,
            )

    # Always save final if nothing saved yet
    if not (out_dir / "policy.npz").exists():
        save_artifacts(out_dir, net, obs_mean, obs_var, m2_range)
    (out_dir / "meta.json").write_text(json.dumps({
        "obs_dim": OBS_DIM,
        "hist_len": 15,
        "m2_range": m2_range,
        "best_eval40_ret": best_eval_ret,
        "elapsed_s": round(time.time() - t_start, 1),
    }, indent=2))
    print(f"Finished DAgger in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
