"""MPC experiments for the progress report; adds results["mpc"] and figures/mpc.pdf.

Run from the report/ folder after make_report_results.py (it merges into results.json):
    python scripts/make_mpc_results.py

Same original 3D model and trajectory settings as make_report_results.py.
"""

import json
import time
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import drone_pendulum  # noqa: F401
from drone_pendulum.controllers.mpc_3d import LinearMPC3D
from drone_pendulum.controllers.trajectories import Circle, make_trajectory
from drone_pendulum.controllers.tracking_3d import TrackingController3D, bare_drone_params
from drone_pendulum.envs.registration import ENV_ID

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 1.1})
SECONDS = 12.0
TRAJ_KW = {"circle": dict(radius=0.5, period=5.0), "figure8": dict(width=1.0, height=0.5, period=5.0),
           "waypoints": {}}


def link_swing_3d(sim):
    out = []
    for b in ("link1", "link2"):
        z = sim.data.xmat[sim.model.body(b).id].reshape(3, 3)[:, 2]
        out.append(np.rad2deg(np.arccos(np.clip(z[2], -1, 1))))
    return max(out)


def make_ctrl(kind, env, traj):
    if kind == "mpc":
        return LinearMPC3D(env, traj)
    if kind == "geometric":
        return TrackingController3D(env, traj)
    if kind == "regular":
        m, J = bare_drone_params(env.unwrapped.simulator.model)
        return TrackingController3D(env, traj, ki=(1.0, 1.0, 3.0), mass=m, inertia=J)
    raise ValueError(kind)


def run(kind, traj):
    env = gym.make(ENV_ID, episode_limit=int(round(SECONDS / 0.02)))
    ctrl = make_ctrl(kind, env, traj)
    obs, info = env.reset(seed=0)
    ctrl.reset()
    T, P, Rf, S, ms, con = [], [], [], [], [], []
    term = False
    while True:
        t0 = time.perf_counter()
        a = ctrl.act(obs, info)
        ms.append(1000 * (time.perf_counter() - t0))
        con.append(bool(getattr(ctrl, "last_debug", {}).get("constrained", False)))
        obs, _, term, trunc, info = env.step(a)
        T.append(ctrl.t); P.append(np.asarray(obs["drone_position_delta"], float))
        Rf.append(traj(ctrl.t).pos); S.append(link_swing_3d(env.unwrapped.simulator))
        if term or trunc:
            break
    env.close()
    T, P, Rf, S = map(np.array, (T, P, Rf, S))
    e = np.linalg.norm(P - Rf, axis=1)
    k = np.searchsorted(T, 3.0)
    summary = {"completed": not term, "duration_s": float(T[-1]),
               "rms_err_cm": float(np.sqrt(np.mean(e[k:] ** 2)) * 100) if not term else None,
               "max_err_cm": float(e.max() * 100), "max_swing_deg": float(S.max()),
               "mean_ms": float(np.mean(ms)), "max_ms": float(np.max(ms)),
               "constrained_frac": float(np.mean(con))}
    return summary, (T, P, Rf, S)


res = {"tracking": {}, "fast_circle": {}}
traces = {}
for name, kw in TRAJ_KW.items():
    traj = make_trajectory(name, planar=False, **kw)
    for kind in ("geometric", "regular", "mpc"):
        s, tr = run(kind, traj)
        res["tracking"].setdefault(kind, {})[name] = s
        if name == "figure8":
            traces[("figure8", kind)] = tr
fast = Circle(radius=0.5, period=2.0)
for kind in ("geometric", "mpc"):
    s, tr = run(kind, fast)
    res["fast_circle"][kind] = s
    traces[("fast", kind)] = tr

path = ROOT / "results.json"
results = json.loads(path.read_text()) if path.exists() else {}
results["mpc"] = res
path.write_text(json.dumps(results, indent=2))
print(json.dumps(res, indent=1))

# ------------------------------------------------------------------ figure
colors = {"geometric": "C0", "mpc": "C2"}
labels = {"geometric": "geometric tracker", "mpc": "linear MPC"}
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.0), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
for kind in ("geometric", "mpc"):
    T, P, Rf, S = traces[("figure8", kind)]
    axes[0].plot(T, np.linalg.norm(P - Rf, axis=1) * 100, color=colors[kind], label=labels[kind])
    axes[1].plot(T, S, color=colors[kind], label=labels[kind])
    T, P, Rf, S = traces[("fast", kind)]
    k = np.searchsorted(T, 4.0)
    axes[2].plot(P[k:, 0], P[k:, 1], color=colors[kind], lw=0.9)
lap = np.searchsorted(T, T[-1] - 2.0)  # one lap of the reference
axes[2].plot(Rf[lap:, 0], Rf[lap:, 1], "k--", lw=0.8)
axes[0].set_title("figure-8: tracking error"); axes[0].set_ylabel("error [cm]")
axes[1].set_title("figure-8: max link swing"); axes[1].set_ylabel("angle from vertical [deg]")
axes[2].set_title("2 s circle (t > 4 s)"); axes[2].set_xlabel("$x$ [m]"); axes[2].set_ylabel("$y$ [m]")
axes[2].set_aspect("equal", adjustable="datalim")
for ax in axes[:2]:
    ax.set_xlabel("time [s]")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.08))
for ax in axes:
    ax.grid(alpha=0.3)
fig.subplots_adjust(wspace=0.45)
fig.savefig(FIG / "mpc.pdf")
plt.close(fig)
