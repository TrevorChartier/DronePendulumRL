"""Export a v4+ policy (dp/env4.py) to a numpy-only .npz and check it against SB3.

    DP_MODEL=versions/v7/model.xml PYTHONPATH=. uv run python export_policy4.py --version v7

Deployment (v7 is a residual policy):
    obs  = env4 observation (45): pos-ref (clipped to 2 m), vel-ref_vel, ref_acc, R (9), gyro (3),
           sin/cos(q) (4), qd (2), last two applied actions (8), ref 0.25 s / 0.5 s ahead minus ref now (6),
           PD action (4)
    a    = clip(PD(state, ref) + 0.5 * policy(obs), -1, 1)     # see DronePendulumEnv4.pd_action
    thrust_N = 7.5 * (a[0] + 1)  (0..15 N),  rates = a[1:] * [100, 100, 60] deg/s (FLU; PX4 FRD: p, -q, -r)
"""

import argparse
import json
from pathlib import Path

import numpy as np

from export_policy import NumpyPolicy


def main():
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from dp.env4 import DronePendulumEnv4

    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v7")
    args = p.parse_args()
    out = Path("versions") / args.version
    kw = json.loads((out / "env_kwargs.json").read_text())
    model = PPO.load(str(out / "final"), device="cpu")
    norm = VecNormalize.load(str(out / "vecnormalize.pkl"), DummyVecEnv([lambda: DronePendulumEnv4(**kw)]))

    linears = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    linears.append(model.policy.action_net)
    arrays = {f"W{i}": l.weight.detach().numpy() for i, l in enumerate(linears)}
    arrays.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(linears)})
    np.savez(out / "policy.npz", n_layers=len(linears), obs_mean=norm.obs_rms.mean, obs_var=norm.obs_rms.var,
             clip_obs=norm.clip_obs, hover_thrust_norm=0.0, max_rate=np.radians([100.0, 100.0, 60.0]),
             residual=kw.get("residual", 0.0), **arrays)

    pol = NumpyPolicy(out / "policy.npz")
    env = DronePendulumEnv4(**kw)
    obs, _ = env.reset(seed=0)
    err = 0.0
    for _ in range(300):
        a_np = pol(obs)
        a_sb = np.clip(model.predict(norm.normalize_obs(obs), deterministic=True)[0], -1, 1)
        err = max(err, np.abs(a_np - a_sb).max())
        obs, _, term, trunc, _ = env.step(a_np)
        if term or trunc:
            obs, _ = env.reset()
    print(f"wrote {out / 'policy.npz'}; max |numpy - sb3| = {err:.2e}")


if __name__ == "__main__":
    main()
