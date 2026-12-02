"""Side-by-side videos: PPO policy (left) vs PD given the TRUE mass incl. m2 (right).

    DP_MODEL=versions/v7/model.xml MUJOCO_GL=egl PYTHONPATH=. uv run python compare_videos.py --version v7
"""
import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import evaluate4 as ev
from dp.env4 import DronePendulumEnv4
from dp.trajectories import Figure8
from fig8_video import add_sphere

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
F8 = dict(width=1.0, height=0.5, period=5.0, ramp_time=2.0)


def run(env, policy, opts, renderer, cam, path=None):
    obs, _ = env.reset(seed=0, options=opts)
    frames, sw, err, trail = [], [], [], []
    for _ in range(env.max_steps):
        obs, _, term, trunc, info = env.step(policy(obs))
        rp, _, _ = env._refpoint()
        sw.append(info["swing_deg"].max())
        err.append(np.linalg.norm(env.data.qpos[:3] - rp))
        trail.append(env.data.qpos[:3].copy())
        renderer.update_scene(env.data, cam)
        if path is not None:
            for q in path:
                add_sphere(renderer.scene, q, (0.2, 0.9, 0.3, 0.6), 0.006)
            for q in trail[-150::3]:
                add_sphere(renderer.scene, q, (1.0, 0.55, 0.1, 0.9), 0.005)
        frames.append(renderer.render())
        if term or trunc:
            break
    sw, err = np.array(sw), np.array(err)
    above = np.nonzero(sw > 5)[0]
    settle = np.inf if term else ((above[-1] + 1) * 0.02 if len(above) else 0.0)
    t = np.arange(1, len(sw) + 1) * 0.02
    rms = float(np.sqrt(np.mean(err[t >= 3.0] ** 2)) * 100) if (t >= 3.0).any() else np.nan
    return frames, sw, err, settle, rms


def panel(fr, title, sub, t, sw, err, settled):
    img = Image.fromarray(fr)
    dr = ImageDraw.Draw(img, "RGBA")
    fb, fs = ImageFont.truetype(FONT_B, 24), ImageFont.truetype(FONT, 18)
    dr.rectangle([0, 0, img.width, 66], fill=(0, 0, 0, 170))
    dr.text((14, 6), title, font=fb, fill=(255, 255, 255))
    dr.text((14, 38), sub, font=fs, fill=(220, 220, 220))
    dr.rectangle([0, img.height - 34, img.width, img.height], fill=(0, 0, 0, 170))
    dr.text((14, img.height - 28), f"t={t:5.2f}s  swing={sw:5.1f} deg  err={100 * err:4.1f} cm", font=fs, fill=(220, 220, 220))
    if settled:
        dr.text((img.width - 110, img.height - 28), "SETTLED", font=ImageFont.truetype(FONT_B, 18), fill=(90, 230, 120))
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v7")
    args = p.parse_args()
    out = Path("versions") / args.version
    kw = json.loads((out / "env_kwargs.json").read_text())
    ekw = {k: v for k, v in kw.items() if k in ("obs_pos_clip", "preview", "residual")}
    ppo = ev.load_ppo(out)
    W, H = 640, 640
    fmt = lambda s: "crashed" if not np.isfinite(s) else f"{s:.2f} s"

    cases = [(f"hard_{g}g", g, ev.HARD, None, 10.0) for g in (0, 100, 200)] + \
            [(f"figure8_{g}g", g, ev.REST, "f8", 12.0) for g in (100, 200)]
    for name, g, state, ref, secs in cases:
        e_ppo = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0, episode_seconds=secs, **ekw)
        e_pd = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0, episode_seconds=secs)
        for e in (e_ppo, e_pd):
            e.model.site_rgba[e.model.site("target").id, 3] = 0.0
            e.model.geom_rgba[e.model.geom("m2_geom").id, 3] = 0.0 if g == 0 else 1.0
            e.ref_feedforward = True
        r1, r2 = mujoco.Renderer(e_ppo.model, H, W), mujoco.Renderer(e_pd.model, H, W)
        cam = mujoco.MjvCamera()
        if ref:
            cam.lookat[:] = [0, 0, 4.92]
            cam.azimuth, cam.elevation, cam.distance = 110.0, -38.0, 1.6
            path = [np.array([0, 0, 5.0]) + Figure8(**F8)(t).pos for t in np.linspace(2.0, 7.0, 120)]
        else:
            cam.lookat[:] = [0, 0, 4.9]
            cam.azimuth, cam.elevation, cam.distance = 120.0, -15.0, 1.0
            path = None
        mk = lambda: dict(m2=max(g, 1e-3) / 1000, state=state, **({"ref": Figure8(**F8)} if ref else {}))
        fa, swa, era, sa, rmsa = run(e_ppo, ppo, mk(), r1, cam, path)
        fb, swb, erb, sb, rmsb = run(e_pd, lambda o: e_pd.pd_action(ff=True, true_mass=True), mk(), r2, cam, path)
        n = max(len(fa), len(fb))
        unseen = " (unseen)" if g in (0, 200) else ""
        if ref:
            sub_a = f"RMS err {rmsa:.1f} cm, max swing {swa.max():.1f} deg"
            sub_b = f"RMS err {rmsb:.1f} cm, max swing {swb.max():.1f} deg"
            head = f"Figure 8, m2={g} g{unseen}"
        else:
            sub_a, sub_b = f"settle {fmt(sa)}", f"settle {fmt(sb)}"
            head = f"Hard start, m2={g} g{unseen}"
        frames = []
        for i in range(n):
            ia, ib = min(i, len(fa) - 1), min(i, len(fb) - 1)
            t = (i + 1) * 0.02
            a = panel(fa[ia], f"{args.version} PPO | {head}", sub_a, t, swa[ia], era[ia], (not ref) and np.isfinite(sa) and t >= sa > 0)
            b = panel(fb[ib], "PD, TRUE mass (knows m2)", sub_b, t, swb[ib], erb[ib], (not ref) and np.isfinite(sb) and t >= sb > 0)
            frames.append(np.concatenate([a, np.full((H, 6, 3), 40, np.uint8), b], 1))
        path_out = out / f"compare_{name}.mp4"
        imageio.mimsave(path_out, frames, fps=50, quality=8)
        print(f"{name}: PPO {sub_a} | PD-true {sub_b} -> {path_out}", flush=True)


if __name__ == "__main__":
    main()
