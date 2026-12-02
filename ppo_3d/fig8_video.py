"""Figure-8 video with the reference path and the flown trail drawn in.

    DP_MODEL=versions/v7/model.xml MUJOCO_GL=egl PYTHONPATH=. uv run python fig8_video.py --version v7
"""
import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np

import evaluate4 as ev
from dp.env4 import DronePendulumEnv4
from dp.trajectories import Figure8


def add_sphere(scn, pos, rgba, size=0.008):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), np.asarray(pos, float),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v7")
    p.add_argument("--m2", type=float, default=100.0)
    args = p.parse_args()
    out = Path("versions") / args.version
    kw = json.loads((out / "env_kwargs.json").read_text())
    ekw = {k: v for k, v in kw.items() if k in ("obs_pos_clip", "preview", "residual")}
    ppo = ev.load_ppo(out)
    env = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0, episode_seconds=12.0, **ekw)
    env.ref_feedforward = True
    env.model.site_rgba[env.model.site("target").id, 3] = 0.0
    fig8 = Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0)
    path = [np.array([0, 0, 5.0]) + fig8(t).pos for t in np.linspace(2.0, 7.0, 120)]
    renderer = mujoco.Renderer(env.model, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 4.92]
    cam.azimuth, cam.elevation, cam.distance = 110.0, -38.0, 1.55

    frames, trail = [], []
    obs, _ = env.reset(seed=0, options=dict(m2=args.m2 / 1000, state=ev.REST, ref=fig8))
    log = dict(swing=[], pos=[], ref=[], t=[])
    for _ in range(env.max_steps):
        obs, _, term, trunc, info = env.step(ppo(obs))
        rp, _, _ = env._refpoint()
        log["swing"].append(info["swing_deg"].max()); log["pos"].append(env.data.qpos[:3].copy())
        log["ref"].append(rp); log["t"].append(env.steps * 0.02)
        trail.append(env.data.qpos[:3].copy())
        renderer.update_scene(env.data, cam)
        for q in path:
            add_sphere(renderer.scene, q, (0.2, 0.9, 0.3, 0.6), 0.006)
        for q in trail[-150::3]:
            add_sphere(renderer.scene, q, (1.0, 0.55, 0.1, 0.9), 0.005)
        add_sphere(renderer.scene, rp, (0.2, 0.9, 0.3, 1.0), 0.015)
        frames.append(renderer.render())
        if term or trunc:
            break
    log = {k: np.array(v) for k, v in log.items()}
    log["settle"] = 0.0
    g = f"{args.m2:.0f}"
    m = ev.fig8_metrics(dict(log, crashed=False))
    mpd = ev.fig8_metrics(ev.rollout(env, lambda o: ev.pd_baseline(env),
                                     dict(m2=args.m2 / 1000, state=ev.REST, ref=Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0))))
    lines = [f"Figure 8, full reference (Rian's: 1.0 x 0.5 m, 5 s period), m2 = {g} g",
             f"PPO: RMS err {m['rms_err_cm']:.1f} cm, max swing {m['max_swing_deg']:.1f} deg   |   "
             f"PD: RMS err {mpd['rms_err_cm']:.1f} cm, max swing {mpd['max_swing_deg']:.1f} deg",
             "green = reference path / current target, orange = flown trail"]
    imageio.mimsave(out / f"figure8_m2_{g}g.mp4", ev.label(frames, log, lines, False), fps=50, quality=8)
    print("wrote", out / f"figure8_m2_{g}g.mp4")


if __name__ == "__main__":
    main()
