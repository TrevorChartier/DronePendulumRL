"""v4 evaluation: Percy's 200 starting configs, Rian's figure 8, and labeled hard-start videos.

    DP_MODEL=versions/v4/model.xml MUJOCO_GL=egl PYTHONPATH=. uv run python evaluate4.py --version v4

Every test runs the PPO policy and a pendulum-unaware PD hover/tracking baseline under the
same limits (15 N collective with 3.76 N per rotor, +/-100/100/60 deg/s). Evaluation
physics is nominal, with no sensor noise and 1 step of latency.

1. starting_configs.csv (Percy, branch startingConfigs): 200 starts, target = start
   position, 10 s. The episode ends only on floor contact (Percy's criterion). The CSV's
   first-command columns are for MBRL state-action tests and are not used here.
   Metrics: floor-contact rate, Percy's "settled in last second" (|joint angles| <= 5 deg
   and |joint rates| <= 15 deg/s for the whole last second), median time until both links
   stay within 5 deg of world vertical, and final distance from the start.
2. Figure 8 (Rian, branch cad-model): Figure8(width=1.0, height=0.5, period=5.0,
   ramp_time=2.0) in world x-y, starting at rest at the origin with the pendulum hanging,
   12 s. Metrics match Rian's: RMS tracking error after 3 s, max error, max link swing.
3. Videos: hard start at several m2, plus the figure 8.
"""

import argparse
import csv
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from dp.env4 import MAX_RATE4, THRUST_MAX, DronePendulumEnv4
from dp.trajectories import Figure8

CSV = Path(__file__).resolve().parent / "assets" / "starting_configs.csv"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
TRAIN_M2 = (0.049, 0.150)


def pd_baseline(env):
    """Pendulum-unaware cascaded PD tracker (same one the residual policies build on).
    In a residual env the env already adds the PD action, so the baseline adds nothing."""
    return np.zeros(4) if env.residual > 0 else env.pd_action()


def load_ppo(out):
    model = PPO.load(str(out / "final"), device="cpu")
    kw = json.loads((out / "env_kwargs.json").read_text()) if (out / "env_kwargs.json").exists() else {}
    norm = VecNormalize.load(str(out / "vecnormalize.pkl"), DummyVecEnv([lambda: DronePendulumEnv4(**kw)]))
    norm.training = False
    return lambda o: model.predict(norm.normalize_obs(o), deterministic=True)[0]


def rollout(env, policy, options, frames=None, cam=None, renderer=None):
    obs, _ = env.reset(seed=0, options=options)
    log = dict(swing=[], joint=[], jrate=[], pos=[], ref=[], t=[])
    term = False
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        rp, _, _ = env._refpoint()
        log["swing"].append(info["swing_deg"].max())
        log["joint"].append(info["joint_deg"])
        log["jrate"].append(info["joint_rate_deg"])
        log["pos"].append(env.data.qpos[:3].copy())
        log["ref"].append(rp)
        log["t"].append(env.steps * 0.02)
        if frames is not None:
            renderer.update_scene(env.data, cam)
            frames.append(renderer.render())
        if term or trunc:
            break
    log = {k: np.array(v) for k, v in log.items()}
    above = np.nonzero(log["swing"] > 5.0)[0]
    log["crashed"] = bool(term)
    log["settle"] = np.inf if term else ((above[-1] + 1) * 0.02 if len(above) else 0.0)
    tail = log["t"] > log["t"][-1] - 1.0
    wrapped = (log["joint"][tail] + 180) % 360 - 180
    log["percy_settled"] = bool(not term and np.all(np.abs(wrapped) <= 5) and np.all(np.abs(log["jrate"][tail]) <= 15))
    log["final_drift"] = float(np.linalg.norm(log["pos"][-1] - log["pos"][0]))
    return log


def configs():
    with open(CSV) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def fig8_metrics(log):
    e = np.linalg.norm(log["pos"] - log["ref"], axis=1)
    k = np.searchsorted(log["t"], 3.0)
    return dict(completed=not log["crashed"], rms_err_cm=float(np.sqrt(np.mean(e[k:] ** 2)) * 100),
                max_err_cm=float(e.max() * 100), max_swing_deg=float(log["swing"].max()))


REST = dict(x_m=0.0, y_m=0.0, z_m=5.0, roll_rad=0.0, pitch_rad=0.0, yaw=0.0, vx_m_s=0.0, vy_m_s=0.0,
            vz_m_s=0.0, theta1_rad=0.0, theta2_rad=0.0, omega1_rad_s=0.0, omega2_rad_s=0.0)
HARD = dict(REST, theta1_rad=np.radians(50.0), theta2_rad=np.radians(120.0))


def label(frames, log, lines, warn):
    f_big, f_small, f_b = ImageFont.truetype(FONT_B, 28), ImageFont.truetype(FONT, 21), ImageFont.truetype(FONT_B, 21)
    out = []
    for i, fr in enumerate(frames):
        img = Image.fromarray(fr)
        dr = ImageDraw.Draw(img, "RGBA")
        dr.rectangle([0, 0, img.width, 30 + 30 * len(lines)], fill=(0, 0, 0, 170))
        dr.text((18, 8), lines[0], font=f_big, fill=(255, 170, 60) if warn else (255, 255, 255))
        for j, ln in enumerate(lines[1:]):
            dr.text((18, 46 + 28 * j), ln, font=f_small, fill=(220, 220, 220))
        dr.rectangle([0, img.height - 42, img.width, img.height], fill=(0, 0, 0, 170))
        dr.text((18, img.height - 34),
                f"t = {log['t'][i]:5.2f} s    max link angle = {log['swing'][i]:5.1f} deg    "
                f"pos err = {100 * np.linalg.norm(log['pos'][i] - log['ref'][i]):4.1f} cm",
                font=f_small, fill=(220, 220, 220))
        if np.isfinite(log["settle"]) and log["t"][i] >= log["settle"] and log["settle"] > 0:
            dr.text((img.width - 140, img.height - 34), "SETTLED", font=f_b, fill=(90, 230, 120))
        out.append(np.asarray(img))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v4")
    p.add_argument("--m2", default="49,100,150", help="grams, for the 200-config test")
    p.add_argument("--video-m2", default="0,50,100,150,200")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    out = Path("versions") / args.version
    ppo = load_ppo(out)
    kw_path = out / "env_kwargs.json"
    run_kw = json.loads(kw_path.read_text()) if kw_path.exists() else {}
    EKW = {k: v for k, v in run_kw.items() if k in ("obs_pos_clip", "preview", "residual")}
    env = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0, **EKW)
    env_pd = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0)  # PD baselines fly without residual
    pd = lambda o: env_pd.pd_action()
    CTRL = [("ppo", env, ppo), ("pd", env_pd, pd), ("pdtrue", env_pd, lambda o: env_pd.pd_action(true_mass=True))]
    results = {}

    # 1. Percy's 200 starting configurations
    cfgs = configs()
    res1 = {}
    for g in [float(x) for x in args.m2.split(",")]:
        for name, e, pol in CTRL:
            logs = [rollout(e, pol, dict(m2=g / 1000, state=c)) for c in cfgs]
            ok = [lg for lg in logs if not lg["crashed"]]
            s = dict(
                floor_contacts=sum(lg["crashed"] for lg in logs),
                percy_settled_last_s=sum(lg["percy_settled"] for lg in logs),
                median_settle_s=float(np.median([lg["settle"] for lg in logs])),
                p90_settle_s=float(np.percentile([lg["settle"] for lg in logs], 90)),
                mean_final_drift_m=float(np.mean([lg["final_drift"] for lg in ok])) if ok else None,
            )
            res1[f"{name}_m2_{g:.0f}g"] = s
            print(f"[200 configs] m2={g:3.0f}g {name:6s} floor {s['floor_contacts']:3d}/200  "
                  f"settled(Percy) {s['percy_settled_last_s']:3d}/200  median settle {s['median_settle_s']:.2f}s  "
                  f"p90 {s['p90_settle_s']:.2f}s  drift {s['mean_final_drift_m']:.2f}m", flush=True)
    results["starting_configs"] = res1

    # 2. Rian's figure 8, given as a moving holding point (no velocity/acceleration feedforward)
    env8 = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0, episode_seconds=12.0, **EKW)
    env8_pd = DronePendulumEnv4(randomize=False, eval_mode=True, traj_prob=0.0, episode_seconds=12.0)
    CTRL8 = [("ppo", env8, ppo), ("pd", env8_pd, lambda o: env8_pd.pd_action()),
             ("pdtrue", env8_pd, lambda o: env8_pd.pd_action(true_mass=True))]
    env8.ref_feedforward = env8_pd.ref_feedforward = False
    res2 = {}
    for g in [float(x) for x in args.video_m2.split(",")]:
        for name, e, pol in CTRL8:
            fig8 = Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0)
            lg = rollout(e, pol, dict(m2=max(g, 1e-3) / 1000, state=REST, ref=fig8))
            m = res2[f"{name}_m2_{g:.0f}g"] = fig8_metrics(lg)
            print(f"[figure 8, setpoints] m2={g:3.0f}g {name:6s} completed {m['completed']}  rms {m['rms_err_cm']:.1f} cm  "
                  f"max {m['max_err_cm']:.1f} cm  max swing {m['max_swing_deg']:.1f} deg", flush=True)
    kw_path = out / "env_kwargs.json"
    trained_on_paths = json.loads(kw_path.read_text()).get("traj_prob", 0.5) > 0 if kw_path.exists() else True
    if trained_on_paths:  # full reference: same information Rian's tracking controllers get
        env8.ref_feedforward = env8_pd.ref_feedforward = True
        for g in [float(x) for x in args.video_m2.split(",")]:
            for name, e, pol in CTRL8:
                lg = rollout(e, pol, dict(m2=max(g, 1e-3) / 1000, state=REST,
                                             ref=Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0)))
                m = res2[f"{name}_fullref_m2_{g:.0f}g"] = fig8_metrics(lg)
                print(f"[figure 8, full ref ] m2={g:3.0f}g {name:6s} completed {m['completed']}  rms {m['rms_err_cm']:.1f} cm  "
                      f"max {m['max_err_cm']:.1f} cm  max swing {m['max_swing_deg']:.1f} deg", flush=True)
        env8.ref_feedforward = env8_pd.ref_feedforward = False
    results["figure8"] = res2
    # 3. Hard start (theta1 = 50 deg, theta2 = +120 deg, from rest): settle time
    res3 = {}
    for g in [float(x) for x in args.video_m2.split(",")]:
        for name, e, pol in CTRL:
            lg = rollout(e, pol, dict(m2=max(g, 1e-3) / 1000, state=HARD))
            res3[f"{name}_m2_{g:.0f}g"] = dict(settle_s=float(lg["settle"]), crashed=lg["crashed"])
            print(f"[hard start] m2={g:3.0f}g {name:6s} settle {lg['settle']:.2f}s", flush=True)
    results["hard_start"] = res3
    (out / "eval4.json").write_text(json.dumps(results, indent=2))

    if args.no_video:
        return
    renderer = mujoco.Renderer(env.model, 720, 1280)
    for e in (env, env8):
        e.model.site_rgba[e.model.site("target").id, 3] = 0.0
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 120.0, -15.0, 1.0

    def unseen(g):
        return not (TRAIN_M2[0] * 1000 - 1e-6 <= g <= TRAIN_M2[1] * 1000 + 1e-6)

    for g in [float(x) for x in args.video_m2.split(",")]:
        env.model.geom_rgba[env.model.geom("m2_geom").id, 3] = 0.0 if g == 0 else 1.0
        pd_log = rollout(env_pd, pd, dict(m2=max(g, 1e-3) / 1000, state=HARD))
        frames = []
        cam.lookat[:] = [0, 0, 4.9]
        lg = rollout(env, ppo, dict(m2=max(g, 1e-3) / 1000, state=HARD), frames, cam, renderer)
        fmt = lambda s: "crashed" if not np.isfinite(s) else f"{s:.2f} s"
        lines = [f"m2 = {g:.0f} g" + ("   (UNSEEN IN TRAINING)" if unseen(g) else "   (in training range 49-150 g)"),
                 f"Hard start: theta1 = 50 deg, theta2 = +120 deg (spec limits), released from rest",
                 f"PPO settle (<5 deg): {fmt(lg['settle'])}     PD baseline settle: {fmt(pd_log['settle'])}"]
        imageio.mimsave(out / f"hard_m2_{g:.0f}g.mp4", label(frames, lg, lines, unseen(g)), fps=50, quality=8)
        print("wrote", out / f"hard_m2_{g:.0f}g.mp4", flush=True)

    renderer8 = mujoco.Renderer(env8.model, 720, 1280)
    cam.distance, cam.elevation = 2.2, -25.0
    cam.lookat[:] = [0, 0, 4.8]
    env8.ref_feedforward = trained_on_paths
    tag = "fullref_" if trained_on_paths else ""
    for g in (100.0,):
        frames = []
        lg = rollout(env8, ppo, dict(m2=g / 1000, state=REST, ref=Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0)),
                     frames, cam, renderer8)
        m, mpd = res2[f"ppo_{tag}m2_{g:.0f}g"], res2[f"pd_{tag}m2_{g:.0f}g"]
        mode = "full reference" if trained_on_paths else "moving hold points"
        lines = [f"Figure 8, {mode} (Rian's: 1.0 x 0.5 m, 5 s period), m2 = {g:.0f} g",
                 f"PPO: RMS err {m['rms_err_cm']:.1f} cm, max swing {m['max_swing_deg']:.1f} deg",
                 f"PD:  RMS err {mpd['rms_err_cm']:.1f} cm, max swing {mpd['max_swing_deg']:.1f} deg"]
        lg["settle"] = 0.0
        imageio.mimsave(out / f"figure8_m2_{g:.0f}g.mp4", label(frames, lg, lines, False), fps=50, quality=8)
        print("wrote", out / f"figure8_m2_{g:.0f}g.mp4", flush=True)


if __name__ == "__main__":
    main()
