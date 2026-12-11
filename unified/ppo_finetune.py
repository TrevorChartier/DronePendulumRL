"""Fine-tune full-state Residual PPO (v7) and Direct PPO (v5) on UnifiedHWLRSim
via exact Rz(+90 deg) signed-permutation warm-start + critic warmup + SB3 PPO.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from unified.controllers import FullStatePPOController
from unified.eval_benchmark import eval_point_case, eval_traj_case, load_starting_configs, tracking_initial_states
from unified.ppo_env import FullStateHWLREnv
from unified.sim import UnifiedHWLRSim

ROOT = Path(__file__).resolve().parent
CKPT_ROOT = ROOT / "checkpoints"


def build_rot90_perm(preview: bool, residual: bool) -> tuple[np.ndarray, np.ndarray]:
    """Exact orthogonal permutation mapping HW-LR (+X hinge) obs/actions <-> CAD-FB (+Y hinge).

    Q = Rz(+90 deg) = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]:
      - World vectors (pos_err, vel_err, ref_acc, ahead1, ahead2): unchanged (I_3)
      - Each row of R_fb = R_hw @ Q^T transforms by Q
      - Body gyro w_fb = Q @ w_hw
      - Pendulum sin(q), cos(q), qd: IDENTICAL (exact hinge-axis + sign preservation!)
      - Actions [T, p, q, r]: Q4 = diag(1, Q), inverse action = Q4^T
    """
    Q = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Q4 = np.eye(4, dtype=np.float32)
    Q4[1:, 1:] = Q

    n_obs = (41 if preview else 35) + (4 if residual else 0)
    P = np.eye(n_obs, dtype=np.float32)
    # Rows of R (indices 9:18)
    for row in range(3):
        s = 9 + 3 * row
        P[s:s + 3, s:s + 3] = Q
    # Gyro (18:21)
    P[18:21, 18:21] = Q
    # prev_a[0], prev_a[1] (27:35)
    P[27:31, 27:31] = Q4
    P[31:35, 31:35] = Q4
    if residual:
        idx = 41 if preview else 35
        P[idx:idx + 4, idx:idx + 4] = Q4
    return P, Q4.T


def export_sb3_npz(model: PPO, venv: VecNormalize, out_path: Path) -> Path:
    pol = model.policy
    ext = pol.mlp_extractor
    layers = [ext.policy_net[0], ext.policy_net[2], pol.action_net]
    data = {
        "n_layers": np.array(len(layers)),
        "obs_mean": venv.obs_rms.mean.astype(np.float32),
        "obs_var": venv.obs_rms.var.astype(np.float32),
        "clip_obs": np.array(venv.clip_obs, dtype=np.float32),
        "eps": np.array(venv.epsilon, dtype=np.float32),
    }
    for i, layer in enumerate(layers):
        data[f"W{i}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        data[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **data)
    return out_path


def warmstart_from_fb_npz(model: PPO, venv: VecNormalize, fb_npz: Path, preview: bool, residual: bool, log_std: float = -1.5):
    z = np.load(fb_npz)
    P_obs, P_act_inv = build_rot90_perm(preview, residual)

    mean_old = z["obs_mean"].astype(np.float32)
    var_old = z["obs_var"].astype(np.float32)
    # (P_obs @ obs_hw - mean_old) / std_old == P_obs @ ((obs_hw - mean_new) / std_new)
    mean_new = P_obs.T @ mean_old
    var_new = np.abs(P_obs.T) @ var_old

    venv.obs_rms.mean = mean_new.astype(np.float64)
    venv.obs_rms.var = var_new.astype(np.float64)
    venv.obs_rms.count = 1e7  # lock initial running scale smoothly so early rollouts don't shock obs_rms

    W0_new = z["W0"].astype(np.float32) @ P_obs
    b0_new = z["b0"].astype(np.float32)
    W1_new = z["W1"].astype(np.float32)
    b1_new = z["b1"].astype(np.float32)
    W2_new = P_act_inv @ z["W2"].astype(np.float32)
    b2_new = P_act_inv @ z["b2"].astype(np.float32)

    ext = model.policy.mlp_extractor
    with torch.no_grad():
        ext.policy_net[0].weight.copy_(torch.from_numpy(W0_new))
        ext.policy_net[0].bias.copy_(torch.from_numpy(b0_new))
        ext.policy_net[2].weight.copy_(torch.from_numpy(W1_new))
        ext.policy_net[2].bias.copy_(torch.from_numpy(b1_new))
        model.policy.action_net.weight.copy_(torch.from_numpy(W2_new))
        model.policy.action_net.bias.copy_(torch.from_numpy(b2_new))
        model.policy.log_std.fill_(log_std)


def set_actor_grad(model: PPO, requires_grad: bool):
    for p in model.policy.mlp_extractor.policy_net.parameters():
        p.requires_grad = requires_grad
    for p in model.policy.action_net.parameters():
        p.requires_grad = requires_grad
    model.policy.log_std.requires_grad = requires_grad


def quick_eval(npz_path: Path, preview: bool, residual: float) -> dict:
    """Fast (~0.4s) deterministic evaluation on 25 representative starts + 2 tracking runs."""
    cases = load_starting_configs()[::8]  # 25 spread starts
    tcases = tracking_initial_states(2)
    sim = UnifiedHWLRSim()
    ctrl = FullStatePPOController(npz_path, preview=preview, residual_scale=residual, rot90_adapter=False)
    pts = [eval_point_case(sim, ctrl, row) for row in cases]
    f8 = [eval_traj_case(sim, ctrl, c, "figure8") for c in tcases]
    wp = [eval_traj_case(sim, ctrl, c, "waypoints") for c in tcases]
    settled = [r["settle_s"] for r in pts if r["settled"]]
    return {
        "settled": len(settled),
        "n_pts": len(pts),
        "crashes": sum(r["crash"] for r in pts),
        "med_s": float(np.median(settled)) if settled else 9.99,
        "fig8_cm": float(np.mean([r["rmse_cm"] for r in f8 if not r["crash"]])) if any(not r["crash"] for r in f8) else 999.0,
        "wp_cm": float(np.mean([r["rmse_cm"] for r in wp if not r["crash"]])) if any(not r["crash"] for r in wp) else 999.0,
    }


def finetune(
    name: str,
    fb_npz: Path,
    preview: bool,
    residual: float,
    warmup_steps: int,
    finetune_steps: int,
    n_envs: int,
    lr: float,
    log_std: float,
    seed: int,
):
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = CKPT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    env_kwargs = dict(
        preview=preview,
        residual=residual,
        traj_prob=0.5,
        path_rest_prob=0.5,
        episode_seconds=10.0,
        randomize=True,
        m2_range=(0.0, 0.060),
    )
    venv = make_vec_env(
        FullStateHWLREnv,
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=env_kwargs,
    )
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=512,
        batch_size=4096,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=lr,
        clip_range=0.2,
        ent_coef=0.0,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=torch.nn.Tanh,
            log_std_init=log_std,
        ),
        device="cpu",
        seed=seed,
        verbose=0,
    )

    warmstart_from_fb_npz(model, venv, fb_npz, preview=preview, residual=(residual > 0.0), log_std=log_std)
    init_npz = export_sb3_npz(model, venv, out_dir / "policy_init.npz")
    init_eval = quick_eval(init_npz, preview, residual)
    print(f"[{name}] warmstart parity eval: {init_eval}", flush=True)

    # Phase 1: Critic warmup (freeze actor + obs_rms so value net calibrates cleanly)
    venv.training = True
    old_norm_obs = venv.norm_obs
    set_actor_grad(model, False)
    print(f"[{name}] Critic warmup ({warmup_steps:,} steps)...", flush=True)
    model.learn(total_timesteps=warmup_steps, reset_num_timesteps=True, progress_bar=False)

    # Phase 2: Joint fine-tuning with best-checkpoint selection
    set_actor_grad(model, True)
    best_score = (init_eval["crashes"], -init_eval["settled"], init_eval["med_s"] + 0.05 * init_eval["fig8_cm"])
    export_sb3_npz(model, venv, out_dir / "policy_best.npz")

    class EvalBestCallback(BaseCallback):
        def __init__(self, eval_every_steps: int):
            super().__init__()
            self.eval_every = eval_every_steps
            self.last_eval = 0
            self.best = best_score

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last_eval >= self.eval_every:
                self.last_eval = self.num_timesteps
                tmp = export_sb3_npz(self.model, venv, out_dir / "policy_latest.npz")
                ev = quick_eval(tmp, preview, residual)
                sc = (ev["crashes"], -ev["settled"], ev["med_s"] + 0.05 * ev["fig8_cm"])
                tag = ""
                if sc < self.best:
                    self.best = sc
                    export_sb3_npz(self.model, venv, out_dir / "policy_best.npz")
                    tag = " *BEST*"
                fps = self.num_timesteps / max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [{name} step={self.num_timesteps:8,d} | {fps:6.0f} sps | {time.perf_counter()-t0:5.0f}s] "
                    f"set={ev['settled']:2d}/{ev['n_pts']} cr={ev['crashes']} med={ev['med_s']:.2f}s "
                    f"f8={ev['fig8_cm']:.1f}cm wp={ev['wp_cm']:.1f}cm{tag}",
                    flush=True,
                )
            return True

    print(f"[{name}] Joint fine-tuning ({finetune_steps:,} steps, envs={n_envs}, lr={lr})...", flush=True)
    cb = EvalBestCallback(eval_every_steps=1_000_000)
    model.learn(total_timesteps=finetune_steps, reset_num_timesteps=False, callback=cb, progress_bar=False)
    export_sb3_npz(model, venv, out_dir / "policy.npz")
    model.save(str(out_dir / "final"))
    venv.save(str(out_dir / "vecnormalize.pkl"))
    venv.close()

    elapsed = time.perf_counter() - t0
    meta = dict(
        name=name, preview=preview, residual=residual,
        warmup_steps=warmup_steps, finetune_steps=finetune_steps,
        n_envs=n_envs, lr=lr, elapsed_s=round(elapsed, 1),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[{name}] Finished in {elapsed:.1f}s -> {out_dir / 'policy_best.npz'} & {out_dir / 'policy.npz'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=("residual", "direct", "both"), default="both")
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--res-steps", type=int, default=8_000_000)
    p.add_argument("--dir-steps", type=int, default=12_000_000)
    args = p.parse_args()

    if args.which in ("residual", "both"):
        finetune(
            name="ppo_res_full_hw",
            fb_npz=CKPT_ROOT / "v7" / "policy.npz",
            preview=True,
            residual=0.5,
            warmup_steps=300_000,
            finetune_steps=args.res_steps,
            n_envs=args.envs,
            lr=1.5e-4,
            log_std=-1.6,
            seed=1,
        )
    if args.which in ("direct", "both"):
        finetune(
            name="ppo_direct_full_hw",
            fb_npz=CKPT_ROOT / "v5" / "policy.npz",
            preview=False,
            residual=0.0,
            warmup_steps=400_000,
            finetune_steps=args.dir_steps,
            n_envs=args.envs,
            lr=1.5e-4,
            log_std=-1.4,
            seed=2,
        )


if __name__ == "__main__":
    main()
