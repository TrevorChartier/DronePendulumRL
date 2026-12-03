"""Render a MuJoCo GIF of a tuned CEM model settling onto its target position."""
import argparse
import csv
import io
import json
import math
import subprocess
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models.SimpleModel.generate_data import (
    ACTION_LOWER, ACTION_UPPER, CONTROL_DT, DRONE_STATE_SIZE, observation,
)
from planners.CEM.planner import CrossEntropy
from planners.evaluate_point import from_case
from planners.gaussian_planner import SamplingConfig
from planners.RandomShooting.planner import Predictor
from planners.simulation import make_simulator


def load_case(commit, case_id):
    source = subprocess.check_output(["git", "show", commit + ":starting_configs.csv"], text=True)
    for row in csv.DictReader(io.StringIO(source)):
        if int(float(row["config_id"])) == case_id:
            return {k: float(v) for k, v in row.items()}
    raise ValueError(f"Case {case_id} not found in {commit}")


def add_target_marker(scene, target_pos, radius=0.020, rgba=(0.1, 0.95, 0.35, 0.75)):
    """Add a translucent green dot at target_pos plus a faint 0.1 m tolerance sphere."""
    if scene.ngeom + 2 > scene.maxgeom:
        return
    # Inner bright target dot
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0]),
        np.asarray(target_pos, dtype=float),
        np.eye(3).flatten(),
        np.array(rgba, dtype=np.float32),
    )
    scene.ngeom += 1
    # Outer faint 0.1 m tolerance sphere
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.10, 0.0, 0.0]),
        np.asarray(target_pos, dtype=float),
        np.eye(3).flatten(),
        np.array([0.1, 0.92, 0.35, 0.12], dtype=np.float32),
    )
    scene.ngeom += 1


def annotate_frame(frame, *, model_name, case_id, t, pos_err, max_ang_deg, settled_now, settled_time):
    """Draw a clean top HUD strip onto an RGB frame."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    draw.rectangle([(0, 0), (w, 46)], fill=(15, 20, 28, 205))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
        font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
    except OSError:
        font = font_bold = ImageFont.load_default()

    status = "SETTLED" if settled_now else "STABILIZING"
    badge_color = (34, 197, 94, 235) if settled_now else (245, 158, 11, 235)
    title = f"CEM ({model_name}) | Case #{case_id} | t={t:4.2f}s"
    metrics = f"max|dp|={pos_err:5.3f}m (<0.10)  max|ang|={max_ang_deg:5.1f}deg (<5.0)"
    draw.text((10, 5), title, fill=(240, 244, 248, 255), font=font_bold)
    draw.text((10, 24), metrics, fill=(203, 213, 225, 255), font=font)

    badge_text = f"{status}" if settled_time is None else f"SETTLED @ {settled_time:.2f}s"
    bbox = draw.textbbox((0, 0), badge_text, font=font_bold)
    bw = bbox[2] - bbox[0] + 18
    bx = w - bw - 10
    draw.rounded_rectangle([(bx, 9), (w - 10, 36)], radius=6, fill=badge_color)
    draw.text((bx + 9, 14), badge_text, fill=(10, 14, 20, 255), font=font_bold)
    return np.asarray(img)


def render_gif(model_name, selection_path, output_path, *, case_id=13, duration=4.5,
               fps=25, width=640, height=480, device="cuda"):
    selection = json.loads(Path(selection_path).read_text())
    entry = selection[model_name]
    cfg = SamplingConfig(**entry["config"])
    commit = subprocess.check_output(["git", "rev-parse", "origin/startingConfigs"], text=True).strip()
    row = load_case(commit, case_id)

    sim = make_simulator()
    from_case(sim, row)
    target = sim.drone_model.get_drone_position().copy()
    first_cmd = np.array([row[k] for k in ("thrust_n", "p_des_rad_s", "q_des_rad_s", "r_des_rad_s")],
                         dtype=np.float32)

    predictor = Predictor(model_name, device=device)
    hover_thrust = sim.drone_model.total_mass * -sim.model.opt.gravity[2]
    hover = np.array([hover_thrust, 0.0, 0.0, 0.0], dtype=np.float32)
    planner = CrossEntropy(
        predictor, cfg, hover_thrust, np.asarray(ACTION_LOWER), np.asarray(ACTION_UPPER), case_id,
    )

    k = predictor.k
    state = observation(sim)
    state_history = deque((state,), maxlen=k)
    action_history = deque(maxlen=k - 1)
    if getattr(predictor, "pad_initial_history", False):
        state_history.extend([state] * (k - 1))
        action_history.extend([np.zeros_like(hover)] * (k - 1))

    dt = sim.model.opt.timestep
    substeps = round(CONTROL_DT / dt)
    total_steps = math.ceil(duration / CONTROL_DT)
    frame_stride = max(1, round((1.0 / fps) / CONTROL_DT))

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Side-angled view looking at target so pendulum swing (X-Z plane) and 3D position are crystal clear
    cam.lookat[:] = target + np.array([0.0, 0.0, -0.07])
    cam.distance = 1.20
    cam.azimuth = 105.0
    cam.elevation = -12.0

    renderer = mujoco.Renderer(sim.model, height=height, width=width)
    frames = []
    last_action = hover
    settled_since = None

    def capture(step_idx):
        nonlocal settled_since
        s = observation(sim)
        pos_err = float(np.abs(sim.drone_model.get_drone_position() - target).max())
        angs = s[[0, 1, DRONE_STATE_SIZE, DRONE_STATE_SIZE + 1]]
        max_ang_deg = float(np.rad2deg(np.abs(np.arctan2(np.sin(angs), np.cos(angs))).max()))
        in_tol = (pos_err < 0.1) and (max_ang_deg < 5.0)
        if in_tol:
            if settled_since is None:
                settled_since = float(sim.data.time)
        else:
            settled_since = None
        if step_idx % frame_stride == 0:
            renderer.update_scene(sim.data, camera=cam)
            add_target_marker(renderer.scene, target)
            rgb = renderer.render()
            frames.append(annotate_frame(
                rgb, model_name=model_name, case_id=case_id, t=float(sim.data.time),
                pos_err=pos_err, max_ang_deg=max_ang_deg, settled_now=in_tol,
                settled_time=settled_since,
            ))

    capture(0)
    for step in range(total_steps):
        if step == 0:
            command = first_cmd
        else:
            command, _, _ = planner.plan(
                np.stack(state_history)[:, :predictor.input_size],
                np.asarray(action_history, dtype=np.float32).reshape(k - 1, 4),
                last_action,
                sim.drone_model.get_drone_position(),
                target,
            )
        for _ in range(substeps):
            sim.step(command)
        state = observation(sim)
        last_action = command
        state_history.append(state)
        action_history.append(command)
        capture(step + 1)

    renderer.close()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Hold the last frame slightly longer so the settled state is easy to inspect
    durations = [1.0 / fps] * len(frames)
    durations[-1] = 1.0
    imageio.mimsave(output_path, frames, duration=durations, loop=0)
    print(f"Saved {output_path} ({len(frames)} frames, settled_since={settled_since})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="simple", choices=("simple", "advanced", "advanced2", "advanced3"))
    parser.add_argument("--selection", type=Path, default=Path("planners/runs/cem_four_models/selection.json"))
    parser.add_argument("--output", type=Path, default=Path("results/cem_200_eval/cem_settling.gif"))
    parser.add_argument("--case", type=int, default=13)
    parser.add_argument("--duration", type=float, default=4.5)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    render_gif(args.model, args.selection, args.output, case_id=args.case,
               duration=args.duration, fps=args.fps, device=args.device)


if __name__ == "__main__":
    main()
