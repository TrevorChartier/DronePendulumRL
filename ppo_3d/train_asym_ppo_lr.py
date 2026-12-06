"""Fast warm-started Asymmetric PPO training for the REAL left-right pendulum orientation (obs_v3_lr).

Uses `assets/drone_pendulum_hw_lr.xml` (hinge along body -X, swinging LEFT <-> RIGHT in body Y-Z)
with measured hardware masses (675 g drone+battery, 238 g links, m2 around 24 g) and calibrated
bearing friction (~0.65x CAD nominal from the 25 s 45 deg -> <1 deg drop test, randomized 0.2-1.2x).

Warm-starts directly from `obs_v2_asym_ppo` via an exact 90-degree orthogonal weight permutation
(baking the Y->X symmetry straight into W0, W2, b2, obs_mean, obs_var so no runtime wrapper is needed),
then adapts to the roll inertia Ixx (1.76x smaller than Iyy) and calibrated friction in ~22 minutes.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python train_asym_ppo_lr.py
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
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp.obs_env import HW_LR_MODEL_PATH, OBS_DIM, PRIV_DIM, ObservableDronePendulumEnv
from export_policy import NumpyPolicy
from train_asym_ppo import (
    AsymmetricActorCriticPolicy,
    export_ppo_actor_npz,
    set_actor_trainable,
)


def build_rot90_matrices():
    """Build exact orthogonal signed-permutation matrices for body-frame Rz(-90 deg):
    v_pol = [vy, -vx, vz], a_pol = [a0, q, -p, r], and inverse a_real = [a0, -q_pol, p_pol, r_pol].
    """
    R3 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    R4 = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)

    P_obs = np.zeros((OBS_DIM, OBS_DIM), dtype=np.float32)
    for i in range(15):
        b = i * 16
        for off in (0, 3, 6, 9):
            P_obs[b + off:b + off + 3, b + off:b + off + 3] = R3
        P_obs[b + 12:b + 16, b + 12:b + 16] = R4
    base = 15 * 16
    for off in (0, 3, 6, 9, 12):
        P_obs[base + off:base + off + 3, base + off:base + off + 3] = R3
    P_obs[base + 15:base + 19, base + 15:base + 19] = R4
    P_act_inv = R4.T  # inverse of R4
    return P_obs, P_act_inv


def load_rotated_v2_into_ppo(model: PPO, v2_npz_path: Path):
    z = np.load(v2_npz_path)
    P_obs, P_act_inv = build_rot90_matrices()
    # Permute obs stats so (P_obs @ obs - mean_old) / std_old == P_obs @ ((obs - mean_new) / std_new)
    mean_old = z["obs_mean"].astype(np.float32)
    var_old = z["obs_var"].astype(np.float32)
    mean_new = P_obs.T @ mean_old
    var_new = (np.abs(P_obs.T) @ var_old).astype(np.float32)

    W0_new = z["W0"].astype(np.float32) @ P_obs
    b0_new = z["b0"].astype(np.float32)
    W1_new = z["W1"].astype(np.float32)
    b1_new = z["b1"].astype(np.float32)
    W2_new = P_act_inv @ z["W2"].astype(np.float32)
    b2_new = P_act_inv @ z["b2"].astype(np.float32)

    ext = model.policy.mlp_extractor
    with torch.no_grad():
        ext.obs_mean.copy_(torch.from_numpy(mean_new))
        ext.obs_inv_std.copy_(torch.from_numpy(1.0 / np.sqrt(var_new + 1e-8)))
        ext.policy_net[0].weight.copy_(torch.from_numpy(W0_new))
        ext.policy_net[0].bias.copy_(torch.from_numpy(b0_new))
        ext.policy_net[2].weight.copy_(torch.from_numpy(W1_new))
        ext.policy_net[2].bias.copy_(torch.from_numpy(b1_new))
        model.policy.action_net.weight.copy_(torch.from_numpy(W2_new))
        model.policy.action_net.bias.copy_(torch.from_numpy(b2_new))
        model.policy.log_std.fill_(-1.6)  # std ~ 0.20 for fast adaptation to Ixx & low friction
    return mean_new, var_new


def quick_eval_lr(npz_path: Path):
    """Fast (~1.5 s) deterministic check on 3 left-right starts at m2=24g with calibrated 0.65x friction."""
    pol = NumpyPolicy(npz_path)
    env = ObservableDronePendulumEnv(
        randomize=False, eval_mode=True, traj_prob=0.0,
        episode_seconds=10.0, model_path=HW_LR_MODEL_PATH, low_friction=True,
    )
    REST = dict(x_m=0.0, y_m=0.0, z_m=5.0, roll_rad=0.0, pitch_rad=0.0, yaw=0.0,
                vx_m_s=0.0, vy_m_s=0.0, vz_m_s=0.0, theta1_rad=0.0, theta2_rad=0.0,
                omega1_rad_s=0.0, omega2_rad_s=0.0)
    cases = [
        dict(REST, theta1_rad=np.radians(45.0), theta2_rad=np.radians(90.0)),
        dict(REST, theta1_rad=np.radians(-40.0), theta2_rad=np.radians(80.0), vy_m_s=0.6),
        dict(REST, theta1_rad=np.radians(30.0), theta2_rad=np.radians(-90.0), roll_rad=np.radians(15.0)),
    ]
    settles, rets, crashes = [], [], 0
    for c in cases:
        obs, _ = env.reset(seed=0, options={"m2": 0.024, "state": c})
        swings, ret = [], 0.0
        term = False
        while True:
            obs, r, term, trunc, info = env.step(pol(obs))
            swings.append(info["swing_deg"].max())
            ret += r
            if term or trunc:
                break
        swings = np.array(swings)
        above = np.nonzero(swings > 5.0)[0]
        settle = np.inf if term else ((above[-1] + 1) * 0.02 if len(above) else 0.0)
        settles.append(settle)
        rets.append(ret)
        crashes += int(term)
    return crashes, float(np.mean(settles)), float(np.mean(rets))


class BestCheckpointCallback(BaseCallback):
    def __init__(self, out_dir: Path, eval_every: int = 400_000):
        super().__init__()
        self.out_dir = out_dir
        self.eval_every = eval_every
        self.last_eval = 0
        self.best_ret = -1e9
        self.t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.last_eval = self.num_timesteps
            tmp = self.out_dir / "policy_latest.npz"
            export_ppo_actor_npz(self.model, tmp)
            cr, mean_settle, mean_ret = quick_eval_lr(tmp)
            elapsed = time.time() - self.t0
            fps = self.num_timesteps / max(elapsed, 1e-3)
            tag = ""
            if cr == 0 and mean_ret > self.best_ret:
                self.best_ret = mean_ret
                export_ppo_actor_npz(self.model, self.out_dir / "policy_best.npz")
                tag = "  <-- NEW BEST"
            print(
                f"[obs_v3_lr] steps={self.num_timesteps:,} ({elapsed/60:.1f}m, {fps:.0f} fps) | "
                f"LR eval3@24g: cr={cr}/3 mean_settle={mean_settle:.2f}s mean_ret={mean_ret:.1f}{tag}",
                flush=True,
            )
        return True


def make_lr_env(m2_range, traj_prob):
    def _init():
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        return ObservableDronePendulumEnv(
            randomize=True,
            eval_mode=False,
            traj_prob=traj_prob,
            m2_range=m2_range,
            asymmetric_obs=True,
            model_path=HW_LR_MODEL_PATH,
            low_friction=True,
        )
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v2-npz", default="versions/obs_v2_asym_ppo/policy.npz")
    p.add_argument("--name", default="obs_v3_lr")
    p.add_argument("--warmup-steps", type=int, default=250_000)
    p.add_argument("--steps", type=int, default=2_600_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--traj-prob", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    m2_range = (0.0, 0.060)  # focused on measured 24 g (covers 0..60 g)
    out_dir = ROOT / "versions" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    venv = make_vec_env(
        make_lr_env(m2_range, args.traj_prob),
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
        clip_range=0.18,
        target_kl=0.03,
        ent_coef=0.0,
        max_grad_norm=0.5,
        policy_kwargs=dict(hidden=256),
        device="cpu",
        seed=args.seed,
        verbose=1,
    )
    load_rotated_v2_into_ppo(model, ROOT / args.v2_npz)
    init_npz = out_dir / "policy_init.npz"
    export_ppo_actor_npz(model, init_npz)
    cr0, s0, r0 = quick_eval_lr(init_npz)
    print(f"Initial 90°-rotated v2 on LR@24g (0.65x friction): cr={cr0}/3 mean_settle={s0:.2f}s mean_ret={r0:.1f}", flush=True)

    # Phase 1: Privileged critic warm-up
    if args.warmup_steps > 0:
        print(f"=== Phase 1: Critic warm-up ({args.warmup_steps:,} steps, actor frozen) ===", flush=True)
        set_actor_trainable(model, False)
        model.learning_rate = 5e-4
        model._setup_lr_schedule()
        model.learn(total_timesteps=args.warmup_steps, reset_num_timesteps=True, progress_bar=False)
        set_actor_trainable(model, True)
        model.learning_rate = lambda prog: args.lr * (0.2 + 0.8 * prog)
        model._setup_lr_schedule()

    # Phase 2: Joint Asymmetric PPO fine-tuning
    print(f"=== Phase 2: Asymmetric PPO left-right adaptation ({args.steps:,} steps) ===", flush=True)
    cb = BestCheckpointCallback(out_dir, eval_every=400_000)
    cb.best_ret = r0
    model.learn(total_timesteps=args.steps, reset_num_timesteps=False, callback=cb, progress_bar=False)

    model.save(str(out_dir / "final"))
    venv.save(str(out_dir / "vecnormalize.pkl"))
    export_ppo_actor_npz(model, out_dir / "policy.npz")
    cr_f, s_f, r_f = quick_eval_lr(out_dir / "policy.npz")
    print(f"Final obs_v3_lr on LR@24g (0.65x friction): cr={cr_f}/3 mean_settle={s_f:.2f}s mean_ret={r_f:.1f}", flush=True)
    if (out_dir / "policy_best.npz").exists() and cb.best_ret > r_f:
        print(f"Note: policy_best.npz had higher eval ret ({cb.best_ret:.1f} vs {r_f:.1f})", flush=True)

    (out_dir / "meta.json").write_text(json.dumps({
        "model_xml": "assets/drone_pendulum_hw_lr.xml",
        "pendulum_axis": "body_X (swings left-right in body Y-Z)",
        "calibrated_friction_scale": 0.65,
        "m2_range": m2_range,
        "traj_prob": args.traj_prob,
        "warmup_steps": args.warmup_steps,
        "finetune_steps": args.steps,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"Finished obs_v3_lr in {(time.time() - t0)/60:.1f} min -> {out_dir}", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
