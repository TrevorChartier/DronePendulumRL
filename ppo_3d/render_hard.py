"""Hard-start videos (theta1 = 50 deg, theta2 = +120 deg from rest) for any v4+ policy.

    DP_MODEL=versions/v5/model.xml MUJOCO_GL=egl PYTHONPATH=. uv run python render_hard.py --version v5
"""
import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np

import evaluate4 as ev
from dp.env4 import DronePendulumEnv4


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v5")
    p.add_argument("--m2", default="0,100,200")
    args = p.parse_args()
    out = Path("versions") / args.version
    kw = json.loads((out / "env_kwargs.json").read_text())
    ekw = {k: v for k, v in kw.items() if k in ("obs_pos_clip", "preview", "residual")}
    ppo = ev.load_ppo(out)
    env = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0, **ekw)
    env.model.site_rgba[env.model.site("target").id, 3] = 0.0
    renderer = mujoco.Renderer(env.model, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 120.0, -15.0, 1.0
    cam.lookat[:] = [0, 0, 4.9]
    fmt = lambda s: "crashed" if not np.isfinite(s) else f"{s:.2f} s"
    for g in [float(x) for x in args.m2.split(",")]:
        env.model.geom_rgba[env.model.geom("m2_geom").id, 3] = 0.0 if g == 0 else 1.0
        opts = dict(m2=max(g, 1e-3) / 1000, state=ev.HARD)
        pd_log = ev.rollout(env, lambda o: ev.pd_baseline(env), opts)
        frames = []
        lg = ev.rollout(env, ppo, opts, frames, cam, renderer)
        unseen = not (49 <= g <= 150)
        lines = [f"{args.version}: m2 = {g:.0f} g" + ("   (UNSEEN IN TRAINING)" if unseen else "   (in training range 49-150 g)"),
                 "Hard start: theta1 = 50 deg, theta2 = +120 deg (spec limits), released from rest",
                 f"PPO settle (<5 deg): {fmt(lg['settle'])}     PD baseline settle: {fmt(pd_log['settle'])}"]
        imageio.mimsave(out / f"hard_m2_{g:.0f}g.mp4", ev.label(frames, lg, lines, unseen), fps=50, quality=8)
        print(f"m2={g:.0f}g ppo {fmt(lg['settle'])} pd {fmt(pd_log['settle'])} -> {out}/hard_m2_{g:.0f}g.mp4", flush=True)


if __name__ == "__main__":
    main()
