"""Generate publication-quality CoRL figures from unified/results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"

# Ordered display metadata: (result_key, display_label, color, linestyle, linewidth)
SERIES = [
    ("mpc_full",           "Linear MPC (full state)",       "#1f77b4", "-",  2.1),
    ("mpc_kf",             "Linear MPC (drone-only KF)",    "#1f77b4", "--", 1.7),
    ("ppo_res_full",       "Residual PPO (full state)",     "#d62728", "-",  2.2),
    ("ppo_res_obs",        "Residual PPO (drone-only)*",    "#d62728", "--", 1.8),
    ("ppo_direct_full",    "Direct PPO (full state)",       "#ff7f0e", "-",  1.8),
    ("mbrl_full",          "MBRL + CEM (full state)",       "#2ca02c", "-",  2.1),
    ("mbrl_obs",           "MBRL + CEM (drone-only)",       "#2ca02c", "--", 1.8),
    ("geometric",          "Geometric tracker",             "#7f7f7f", "-",  1.5),
    ("pd",                 "PD tracker",                    "#7f7f7f", ":",  1.5),
]


def load_all() -> dict[str, dict]:
    out = {}
    for key, *_ in SERIES:
        p = RESULTS_DIR / f"{key}.json"
        if p.is_file():
            out[key] = json.loads(p.read_text())
    return out


def make_point_plot(data: dict[str, dict]) -> Path:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 200,
    })
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for key, label, color, ls, lw in SERIES:
        if key not in data:
            continue
        pt = data[key]["point"]
        t = np.asarray(pt["settled_curve_t"])
        frac = 100.0 * np.asarray(pt["settled_curve_frac"])
        med = pt["median_settle_s"]
        med_str = f"{med:.2f}s" if med is not None else "--"
        ax.plot(t, frac, label=f"{label} ({pt['settled']}/200, {med_str})", color=color, linestyle=ls, linewidth=lw)

    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(-2.0, 104.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Starts settled [%]")
    ax.set_title("Point Settling (200 Starts, Unified HW-LR Sim)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        fontsize=6.9,
        handlelength=1.8,
        labelspacing=0.22,
        borderpad=0.35,
    )
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "sim_point.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def make_traj_plot(data: dict[str, dict]) -> Path:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 9,
        "figure.dpi": 200,
    })
    short_names = {
        "mpc_full": "MPC (full)",
        "mpc_kf": "MPC (drone KF)",
        "ppo_res_full": "Res. PPO (full)",
        "ppo_res_obs": "Res. PPO (drone)*",
        "ppo_direct_full": "Dir. PPO (full)",
        "mbrl_full": "MBRL (full)",
        "mbrl_obs": "MBRL (drone)",
        "geometric": "Geometric",
        "pd": "PD",
    }
    keys = [k for k, *_ in SERIES if k in data]
    labels = [short_names[k] for k in keys]
    f8_means = [data[k]["figure8"]["mean_rmse_cm"] or np.nan for k in keys]
    f8_stds = [data[k]["figure8"]["std_rmse_cm"] or 0.0 for k in keys]
    wp_means = [data[k]["waypoints"]["mean_rmse_cm"] or np.nan for k in keys]
    wp_stds = [data[k]["waypoints"]["std_rmse_cm"] or 0.0 for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    b1 = ax.bar(x - w / 2, f8_means, w, yerr=f8_stds, capsize=2.5, label="Figure-eight", color="#2b6cb0", alpha=0.92, error_kw={"lw": 0.9})
    b2 = ax.bar(x + w / 2, wp_means, w, yerr=wp_stds, capsize=2.5, label="Waypoints", color="#dd6b20", alpha=0.92, error_kw={"lw": 0.9})

    ax.set_yscale("log")
    ax.set_ylim(0.2, max(np.nanmax(f8_means + wp_means) * 2.2, 40.0))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Position RMSE [cm] (log scale)")
    ax.set_title("Trajectory Tracking (10 Starts/Path, Unified HW-LR Sim)")
    ax.grid(True, which="major", axis="y", alpha=0.35, linestyle="--")
    ax.grid(True, which="minor", axis="y", alpha=0.15, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.annotate(f"{h:.1f}" if h >= 1.0 else f"{h:.2f}",
                            xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.8)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "sim_traj.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main():
    data = load_all()
    p1 = make_point_plot(data)
    p2 = make_traj_plot(data)
    print(f"Wrote {p1} and {p2} ({len(data)} methods)", flush=True)


if __name__ == "__main__":
    main()
