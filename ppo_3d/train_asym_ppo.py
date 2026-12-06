"""Asymmetric Actor-Critic PPO fine-tuning starting from the DAgger drone-only student.

- Actor sees ONLY the 259-dim drone-only history observation (warm-started from DAgger).
- Critic sees the full 265-dim observation (259-dim drone history + 6-dim true pendulum state).
- Two-phase schedule to prevent early policy collapse:
    Phase 1 (critic warm-up): freeze actor + log_std while the privileged critic learns V(s).
    Phase 2 (joint fine-tune): unfreeze actor with small lr, tight clip_range, and KL guard.
- Exports a pure-NumPy `policy.npz` verified against the PyTorch actor to <1e-6.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python train_asym_ppo.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp.obs_env import OBS_DIM, PRIV_DIM, ObservableDronePendulumEnv
from export_policy import NumpyPolicy

PRIV_SCALE = np.array([1.0, 1.0, 1.0, 1.0, 0.2, 0.2], dtype=np.float32)


class AsymmetricMlpExtractor(nn.Module):
    """SB3-compatible MlpExtractor: actor sees [:OBS_DIM], critic sees [:OBS_DIM + PRIV_DIM]."""

    def __init__(self, obs_mean: np.ndarray, obs_var: np.ndarray, hidden: int = 256):
        super().__init__()
        self.latent_dim_pi = hidden
        self.latent_dim_vf = hidden

        mean = torch.tensor(obs_mean, dtype=torch.float32)
        inv_std = torch.tensor(1.0 / np.sqrt(obs_var + 1e-8), dtype=torch.float32)
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_inv_std", inv_std)
        self.register_buffer("priv_scale", torch.tensor(PRIV_SCALE, dtype=torch.float32))

        self.policy_net = nn.Sequential(
            nn.Linear(OBS_DIM, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(OBS_DIM + PRIV_DIM, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )

    def _norm_student(self, features: torch.Tensor) -> torch.Tensor:
        s = features[:, :OBS_DIM]
        return torch.clamp((s - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)

    def _norm_critic(self, features: torch.Tensor) -> torch.Tensor:
        s_norm = self._norm_student(features)
        p_norm = features[:, OBS_DIM:OBS_DIM + PRIV_DIM] * self.priv_scale
        return torch.cat([s_norm, p_norm], dim=-1)

    def forward(self, features: torch.Tensor):
        return self.policy_net(self._norm_student(features)), self.value_net(self._norm_critic(features))

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(self._norm_student(features))

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(self._norm_critic(features))


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args, obs_mean=None, obs_var=None, hidden=256, **kwargs):
        self._init_obs_mean = obs_mean if obs_mean is not None else np.zeros(OBS_DIM, dtype=np.float32)
        self._init_obs_var = obs_var if obs_var is not None else np.ones(OBS_DIM, dtype=np.float32)
        self._init_hidden = hidden
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = AsymmetricMlpExtractor(
            self._init_obs_mean, self._init_obs_var, hidden=self._init_hidden
        )


def load_dagger_into_ppo(model: PPO, ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["state_dict"]
    with torch.no_grad():
        model.policy.mlp_extractor.policy_net[0].weight.copy_(sd["fc0.weight"])
        model.policy.mlp_extractor.policy_net[0].bias.copy_(sd["fc0.bias"])
        model.policy.mlp_extractor.policy_net[2].weight.copy_(sd["fc1.weight"])
        model.policy.mlp_extractor.policy_net[2].bias.copy_(sd["fc1.bias"])
        model.policy.action_net.weight.copy_(sd["act_head.weight"])
        model.policy.action_net.bias.copy_(sd["act_head.bias"])
        model.policy.log_std.fill_(-2.0)  # std ~ 0.135 for gentle fine-tuning
    return ckpt["obs_mean"], ckpt["obs_var"], tuple(ckpt.get("m2_range", (0.0, 0.100)))


def export_ppo_actor_npz(model: PPO, out_path: Path):
    ext = model.policy.mlp_extractor
    linears = [ext.policy_net[0], ext.policy_net[2], model.policy.action_net]
    arrays = {"n_layers": np.array(len(linears))}
    for i, l in enumerate(linears):
        arrays[f"W{i}"] = l.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = l.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(
        out_path,
        obs_mean=ext.obs_mean.detach().cpu().numpy().astype(np.float32),
        obs_var=(1.0 / (ext.obs_inv_std.detach().cpu().numpy() ** 2) - 1e-8).clip(1e-8).astype(np.float32),
        clip_obs=np.float32(10.0),
        hover_thrust_norm=np.float32(0.0),
        max_rate=np.radians([100.0, 100.0, 60.0]).astype(np.float32),
        residual=np.float32(0.5),
        hist_len=np.int32(15),
        **arrays,
    )
    # Verify numpy matches torch
    pol = NumpyPolicy(out_path)
    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(50):
        obs = rng.normal(size=OBS_DIM + PRIV_DIM).astype(np.float32)
        a_np = pol(obs[:OBS_DIM])
        a_pt = np.clip(model.predict(obs, deterministic=True)[0], -1.0, 1.0)
        err = max(err, float(np.abs(a_np - a_pt).max()))
    print(f"Exported {out_path} | max |numpy - torch| = {err:.2e}", flush=True)


def set_actor_trainable(model: PPO, flag: bool):
    for p in model.policy.mlp_extractor.policy_net.parameters():
        p.requires_grad = flag
    for p in model.policy.action_net.parameters():
        p.requires_grad = flag
    model.policy.log_std.requires_grad = flag


class ProgressCallback(BaseCallback):
    def __init__(self, out_dir: Path, save_every: int = 1_000_000):
        super().__init__()
        self.out_dir = out_dir
        self.save_every = save_every
        self.last_saved = 0
        self.t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_saved >= self.save_every:
            self.last_saved = self.num_timesteps
            export_ppo_actor_npz(self.model, self.out_dir / f"policy_{self.num_timesteps // 1000}k.npz")
            elapsed = time.time() - self.t0
            fps = self.num_timesteps / max(elapsed, 1e-3)
            print(f"[AsymPPO] steps={self.num_timesteps:,} elapsed={elapsed:.0f}s ({fps:.0f} steps/s)", flush=True)
        return True


def make_env_fn(m2_range):
    def _init():
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        return ObservableDronePendulumEnv(randomize=True, eval_mode=False, m2_range=m2_range, asymmetric_obs=True)
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dagger-dir", default="versions/obs_v1_dagger")
    p.add_argument("--name", default="obs_v2_asym_ppo")
    p.add_argument("--warmup-steps", type=int, default=400_000)
    p.add_argument("--steps", type=int, default=6_000_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    dagger_ckpt = ROOT / args.dagger_dir / "student.pt"
    ckpt = torch.load(dagger_ckpt, map_location="cpu")
    obs_mean = ckpt["obs_mean"]
    obs_var = ckpt["obs_var"]
    m2_range = tuple(ckpt.get("m2_range", (0.0, 0.100)))

    out_dir = ROOT / "versions" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Normalize rewards ONLY (obs normalization is frozen inside AsymmetricMlpExtractor)
    venv = make_vec_env(
        make_env_fn(m2_range),
        n_envs=args.envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO(
        AsymmetricActorCriticPolicy,
        venv,
        n_steps=512,
        batch_size=2048,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=lambda prog: args.lr * (0.2 + 0.8 * prog),
        clip_range=0.12,
        target_kl=0.02,
        ent_coef=0.0,
        max_grad_norm=0.5,
        policy_kwargs=dict(obs_mean=obs_mean, obs_var=obs_var, hidden=256),
        device="cpu",
        seed=args.seed,
        verbose=1,
    )
    load_dagger_into_ppo(model, dagger_ckpt)
    export_ppo_actor_npz(model, out_dir / "policy_init.npz")

    # Phase 1: Warm up privileged critic with actor frozen
    if args.warmup_steps > 0:
        print(f"=== Phase 1: Critic warm-up ({args.warmup_steps:,} steps, actor frozen) ===", flush=True)
        set_actor_trainable(model, False)
        model.learning_rate = 5e-4
        model._setup_lr_schedule()
        model.learn(total_timesteps=args.warmup_steps, reset_num_timesteps=True, progress_bar=False)
        set_actor_trainable(model, True)
        # Restore gentle actor+critic lr schedule for phase 2
        model.learning_rate = lambda prog: args.lr * (0.2 + 0.8 * prog)
        model._setup_lr_schedule()

    # Phase 2: Joint asymmetric PPO fine-tuning
    print(f"=== Phase 2: Asymmetric PPO fine-tuning ({args.steps:,} steps) ===", flush=True)
    cb = ProgressCallback(out_dir, save_every=1_500_000)
    model.learn(total_timesteps=args.steps, reset_num_timesteps=False, callback=cb, progress_bar=False)

    model.save(str(out_dir / "final"))
    venv.save(str(out_dir / "vecnormalize.pkl"))
    export_ppo_actor_npz(model, out_dir / "policy.npz")
    (out_dir / "meta.json").write_text(json.dumps({
        "obs_dim": OBS_DIM,
        "priv_dim": PRIV_DIM,
        "hist_len": 15,
        "m2_range": m2_range,
        "warmup_steps": args.warmup_steps,
        "finetune_steps": args.steps,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"Finished Asymmetric PPO in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
