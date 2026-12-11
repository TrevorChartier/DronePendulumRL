"""Train HW-LR MBRL dynamics models on GPU (RTX A4500):
  1. simple_hw (full 14-D state, k=4 history to capture 20 ms latency + 55/85 ms motor lag)
  2. advanced3_hw (drone-only 10-D state + calibrated left-right swing energy, k=5 history)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from unified.mbrl_data import (
    ACTION_NAMES,
    DEFAULT_DATA_PATH,
    DRONE_STATE_NAMES,
    DRONE_STATE_SIZE,
    FULL_STATE_SIZE,
    INIT_PENDING_PHYS,
    STATE_NAMES,
)
from unified.pendulum_energy import swing_energy

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints" / "mbrl_hw"


class DynamicsMLP(nn.Module):
    """Residual normalized MLP predicting next_state = current + delta_mean + delta_std * f(ctx)."""

    def __init__(self, state_dim: int, context_dim: int, width: int = 256, depth: int = 3, activation: str = "silu"):
        super().__init__()
        act_cls = {"silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU}[activation]
        layers: list[nn.Module] = []
        in_dim = context_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            layers.append(act_cls())
            in_dim = width
        layers.append(nn.Linear(in_dim, state_dim))
        self.net = nn.Sequential(*layers)

        self.register_buffer("ctx_mean", torch.zeros(context_dim))
        self.register_buffer("ctx_std", torch.ones(context_dim))
        self.register_buffer("delta_mean", torch.zeros(state_dim))
        self.register_buffer("delta_std", torch.ones(state_dim))

    def set_stats(self, ctx_mean: torch.Tensor, ctx_std: torch.Tensor, delta_mean: torch.Tensor, delta_std: torch.Tensor):
        self.ctx_mean.copy_(ctx_mean)
        self.ctx_std.copy_(ctx_std.clamp_min(1e-5))
        self.delta_mean.copy_(delta_mean)
        self.delta_std.copy_(delta_std.clamp_min(1e-5))

    def predict(self, current: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = (context - self.ctx_mean) / self.ctx_std
        delta = self.delta_mean + self.delta_std * self.net(x)
        out = current + delta
        # Renormalize (cos_yaw, sin_yaw) at indices 2:4 so heading stays unit-length during rollouts
        yaw_vec = out[..., 2:4]
        norm = yaw_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        out = torch.cat((out[..., :2], yaw_vec / norm, out[..., 4:]), dim=-1)
        return out


def pack_context(states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Flatten (..., k, D) states and (..., k, 4) actions -> (..., k*(D+4))."""
    batch_shape = states.shape[:-2]
    return torch.cat((states.reshape(*batch_shape, -1), actions.reshape(*batch_shape, -1)), dim=-1)


class PrefixWindows:
    """Fast GPU prefix sampler with exact pending-command padding at step 0."""

    def __init__(self, archive, split: str, k: int, device: torch.device):
        self.k = int(k)
        lengths = archive[f"{split}_lengths"].astype(np.int64)
        self.states = torch.from_numpy(archive[f"{split}_states"]).to(device)
        self.actions = torch.from_numpy(archive[f"{split}_actions"]).to(device)
        pad = archive["init_pending_phys"] if "init_pending_phys" in archive else INIT_PENDING_PHYS
        self.pad_action = torch.as_tensor(pad, dtype=torch.float32, device=device)

        command_start = np.repeat(lengths.cumsum() - lengths, lengths)
        episode = np.repeat(np.arange(len(lengths)), lengths)
        self.index = torch.arange(len(self.actions), device=device)
        self.age = self.index - torch.as_tensor(command_start, device=device)
        self.state_index = self.index + torch.as_tensor(episode, device=device)
        self.remaining = torch.as_tensor(lengths[episode], device=device) - self.age
        self.lags = torch.arange(self.k - 1, -1, -1, device=device)

    def history(self, ids: torch.Tensor, visible: int) -> tuple[torch.Tensor, torch.Tensor]:
        age = self.age[ids, None]
        lag = torch.minimum(self.lags, age)
        states = self.states[self.state_index[ids, None] - lag, :visible]
        actions = self.actions[ids[:, None] - lag]
        mask = (self.lags > age)[..., None]
        actions = torch.where(mask, self.pad_action, actions)
        return states, actions


@torch.no_grad()
def evaluate_rollout(model: DynamicsMLP, data: PrefixWindows, mode: str, horizon: int = 10) -> list[dict]:
    model.eval()
    visible = FULL_STATE_SIZE if mode == "simple" else DRONE_STATE_SIZE
    out_dim = FULL_STATE_SIZE if mode == "simple" else DRONE_STATE_SIZE + 1
    norm_sq = np.zeros(horizon)
    drone_sq = np.zeros(horizon)
    aux_sq = np.zeros(horizon)
    counts = np.zeros(horizon, dtype=np.int64)

    for ids in data.index.split(4096):
        hist, cmds = data.history(ids, visible)
        cur_ids = ids
        for step in range(horizon):
            ctx = pack_context(hist, cmds)
            if mode == "simple":
                pred = model.predict(hist[:, -1], ctx)
                truth = data.states[data.state_index[cur_ids] + step + 1]
                target = truth
            else:
                cur_pad = F.pad(hist[:, -1], (0, 1))
                pred = model.predict(cur_pad, ctx)
                pred_e = pred[:, -1].clamp_min(0.0)
                pred = torch.cat((pred[:, :-1], pred_e.unsqueeze(-1)), dim=-1)
                truth = data.states[data.state_index[cur_ids] + step + 1]
                target = torch.cat((truth[:, :DRONE_STATE_SIZE], swing_energy(truth).unsqueeze(-1)), dim=-1)

            err_n = (pred - target) / model.delta_std
            norm_sq[step] += err_n.square().mean(1).sum().item()
            drone_sq[step] += err_n[:, :DRONE_STATE_SIZE].square().mean(1).sum().item()
            aux_sq[step] += err_n[:, DRONE_STATE_SIZE:].square().mean(1).sum().item()
            counts[step] += len(pred)
            if step + 1 == horizon:
                break
            keep = data.remaining[cur_ids] > step + 1
            cur_ids = cur_ids[keep]
            if not len(cur_ids):
                break
            hist = torch.cat((hist[keep, 1:], pred[keep, None, :visible]), dim=1)
            cmds = torch.cat((cmds[keep, 1:], data.actions[cur_ids + step + 1, None]), dim=1)

    return [
        {
            "step": i + 1,
            "count": int(counts[i]),
            "norm_rmse": float(math.sqrt(norm_sq[i] / counts[i])),
            "drone_norm_rmse": float(math.sqrt(drone_sq[i] / counts[i])),
            "aux_norm_rmse": float(math.sqrt(aux_sq[i] / counts[i])),
        }
        for i in range(horizon) if counts[i] > 0
    ]


def train_model(
    archive,
    mode: str,
    k: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    energy_loss_weight: float = 0.05,
    age_energy_boost: float = 2.0,
) -> Path:
    t0 = time.perf_counter()
    torch.manual_seed(7)
    visible = FULL_STATE_SIZE if mode == "simple" else DRONE_STATE_SIZE
    out_dim = FULL_STATE_SIZE if mode == "simple" else DRONE_STATE_SIZE + 1
    ctx_dim = k * (visible + 4)

    train_w = PrefixWindows(archive, "train", k, device)
    val_w = PrefixWindows(archive, "validation", k, device)
    test_w = PrefixWindows(archive, "test", k, device)

    # Precompute full training targets & normalization stats in chunks (fast on 20GB RTX A4500!)
    n_train = len(train_w.index)
    # Sample 200k indices for exact mean/std computation
    stat_ids = train_w.index[torch.randperm(n_train, device=device)[:min(200_000, n_train)]]
    sh, sa = train_w.history(stat_ids, visible)
    ctx_sample = pack_context(sh, sa)
    truth_sample = train_w.states[train_w.state_index[stat_ids] + 1]
    if mode == "simple":
        delta_sample = truth_sample - sh[:, -1]
    else:
        tgt = torch.cat((truth_sample[:, :DRONE_STATE_SIZE], swing_energy(truth_sample).unsqueeze(-1)), dim=-1)
        delta_sample = tgt - F.pad(sh[:, -1], (0, 1))

    model = DynamicsMLP(out_dim, ctx_dim, width=256, depth=3, activation="silu").to(device)
    model.set_stats(ctx_sample.mean(0), ctx_sample.std(0), delta_sample.mean(0), delta_sample.std(0))

    # Precompute swing energy for all train next-states if advanced3 (avoids recomputing each epoch)
    if mode == "advanced3":
        all_energy = swing_energy(train_w.states).detach()
    else:
        all_energy = None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.05 * lr)

    best_score = float("inf")
    best_state = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for ids in perm.split(batch_size):
            h, a = train_w.history(ids, visible)
            ctx = pack_context(h, a)
            next_idx = train_w.state_index[ids] + 1
            if mode == "simple":
                pred = model.predict(h[:, -1], ctx)
                target = train_w.states[next_idx]
                loss = ((pred - target) / model.delta_std).square().mean()
            else:
                pred = model.predict(F.pad(h[:, -1], (0, 1)), ctx)
                target_d = train_w.states[next_idx, :DRONE_STATE_SIZE]
                target_e = all_energy[next_idx]
                err_d = ((pred[:, :DRONE_STATE_SIZE] - target_d) / model.delta_std[:DRONE_STATE_SIZE]).square().mean()
                err_e_vec = ((pred[:, -1] - target_e) / model.delta_std[-1]).square()
                # Weight mature prefixes higher for energy estimation (matching AdvancedModel3)
                w_age = torch.where(train_w.age[ids] >= (k - 1), age_energy_boost, 1.0)
                err_e = (err_e_vec * w_age).mean() / w_age.mean()
                loss = err_d + energy_loss_weight * err_e
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            val_rep = evaluate_rollout(model, val_w, mode, horizon=10)
            score = val_rep[0]["norm_rmse"] + 0.2 * val_rep[4]["norm_rmse"]
            if score < best_score:
                best_score = score
                best_epoch = ep
                best_state = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}
            print(
                f"  [{mode:9s} ep {ep:3d}/{epochs}] val 1-step={val_rep[0]['norm_rmse']:.4f} "
                f"(drone={val_rep[0]['drone_norm_rmse']:.4f}, aux={val_rep[0]['aux_norm_rmse']:.4f}) "
                f"5-step={val_rep[4]['norm_rmse']:.4f} 10-step={val_rep[9]['norm_rmse']:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    test_rep = evaluate_rollout(model, test_w, mode, horizon=10)
    elapsed = time.perf_counter() - t0
    print(
        f"  [{mode:9s} DONE] best_ep={best_epoch} test 1-step={test_rep[0]['norm_rmse']:.4f} "
        f"5-step={test_rep[4]['norm_rmse']:.4f} 10-step={test_rep[9]['norm_rmse']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_pt = CKPT_DIR / f"{mode}_best.pt"
    ckpt = {
        "mode": mode,
        "k": k,
        "visible_dim": visible,
        "output_dim": out_dim,
        "context_dim": ctx_dim,
        "width": 256,
        "depth": 3,
        "activation": "silu",
        "control_dt": float(archive["control_dt"]),
        "init_pending_phys": archive["init_pending_phys"].tolist(),
        "input_state_names": list(STATE_NAMES if mode == "simple" else DRONE_STATE_NAMES),
        "state_names": list(STATE_NAMES if mode == "simple" else (*DRONE_STATE_NAMES, "pendulum_energy")),
        "action_names": list(ACTION_NAMES),
        "best_epoch": best_epoch,
        "elapsed_s": round(elapsed, 2),
        "test_rollout": test_rep,
        "state_dict": best_state,
    }
    torch.save(ckpt, out_pt)
    (CKPT_DIR / f"{mode}_test.json").write_text(json.dumps({"best_epoch": best_epoch, "elapsed_s": round(elapsed, 2), "test": test_rep}, indent=2) + "\n")
    return out_pt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    print(f"Loading {args.data} onto {device}...", flush=True)
    archive = np.load(args.data)
    train_model(archive, mode="simple", k=4, epochs=args.epochs, batch_size=1024, lr=2e-3, weight_decay=1e-4, device=device)
    train_model(archive, mode="advanced3", k=5, epochs=args.epochs, batch_size=1024, lr=3e-3, weight_decay=1e-2, device=device)


if __name__ == "__main__":
    main()
