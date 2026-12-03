"""Generate a publication-ready multi-page PDF report from the cached 200-case CEM evaluation."""
import csv
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path("results/cem_200_eval")
OUT_PDF = ROOT / "CEM_Evaluation_Report.pdf"

ORDER = ("simple", "advanced3", "advanced2", "advanced")
LABELS = {
    "simple": "SimpleModel",
    "advanced3": "AdvancedModel3",
    "advanced2": "AdvancedModel2",
    "advanced": "AdvancedModel",
}
ROLES = {
    "simple": "Full 14D state (k=1)",
    "advanced3": "Drone 10D (k=5) -> world energy",
    "advanced2": "Drone 10D (k=10) -> joint angles/rates",
    "advanced": "Drone 10D (k=5) -> drone only",
}
COLORS = {
    "simple": "#0d6e6e",
    "advanced3": "#1d4ed8",
    "advanced2": "#b45309",
    "advanced": "#64748b",
}
MODEL_TEST_JSONS = {
    "simple": Path("models/SimpleModel/runs/prefixes/test.json"),
    "advanced3": Path("models/AdvancedModel3/runs/prefixes/test.json"),
    "advanced2": Path("models/AdvancedModel2/runs/prefixes/test.json"),
    "advanced": Path("models/AdvancedModel/runs/prefixes/test.json"),
}


def add_header_footer(fig, title, subtitle, page_no, total_pages=3):
    fig.text(0.055, 0.925, title, fontsize=20, fontweight="bold", color="#183a48")
    fig.text(0.055, 0.878, subtitle, fontsize=10, color="#334155", linespacing=1.4)
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.862, 0.862], color="#cbd5e1", linewidth=1.0))
    fig.text(0.055, 0.032, "DronePendulumRL  •  mbrl branch  •  50 Hz physical CAD dynamics (500 Hz implicitfast)",
             fontsize=8.5, color="#64748b")
    fig.text(0.945, 0.032, f"Page {page_no} / {total_pages}", fontsize=8.5, color="#64748b", ha="right")


def style_table(table, font_size=9.0, col_widths=None):
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)
        if col_widths is not None and c < len(col_widths):
            cell.set_width(col_widths[c])
        if r == 0:
            cell.set_facecolor("#245369")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#eaf1f4" if r % 2 == 1 else "#f8fafc")
            if c == 0:
                cell.set_text_props(fontweight="bold", color="#0f172a")
            else:
                cell.set_text_props(color="#1e293b")


def build_page1(pdf, summary, rows):
    fig = plt.figure(figsize=(11, 8.5), facecolor="white")
    add_header_footer(
        fig,
        "Tuned CEM Point-Settling Evaluation (200 Held-Out Cases)",
        f"800 MuJoCo episodes (200 startingConfigs @ {summary['commit'][:10]} × 4 models)  •  "
        "8.0 s @ 50 Hz  •  800/800 settled, 0 crashes, 0 NaNs",
        page_no=1,
    )

    # KPI callout cards
    kpis = [
        ("Best Overall (Full State)", "SimpleModel", "1.30 s mean  •  200/200 settled  •  max 2.05 s", "#0d6e6e"),
        ("Best Sensorless (No Encoders)", "AdvancedModel3", "1.89 s mean  •  200/200 settled  •  R²=0.975 energy", "#1d4ed8"),
        ("Safety & Stability", "800 / 800", "0 floor contacts  •  0 NaN instabilities", "#15803d"),
    ]
    for idx, (k_top, k_big, k_sub, col) in enumerate(kpis):
        x0 = 0.055 + idx * 0.305
        ax_card = fig.add_axes([x0, 0.725, 0.285, 0.112])
        ax_card.set_facecolor("#f8fafc")
        for sp in ax_card.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(1.0)
        ax_card.spines["left"].set_edgecolor(col)
        ax_card.spines["left"].set_linewidth(4.0)
        ax_card.set_xticks([])
        ax_card.set_yticks([])
        ax_card.text(0.06, 0.76, k_top, fontsize=8.5, fontweight="bold", color="#475569", transform=ax_card.transAxes)
        ax_card.text(0.06, 0.38, k_big, fontsize=15, fontweight="bold", color=col, transform=ax_card.transAxes)
        ax_card.text(0.06, 0.10, k_sub, fontsize=8.0, color="#334155", transform=ax_card.transAxes)

    # Main 200-case results table
    fig.text(0.055, 0.692, "1. Held-Out Point-Settling Results (200 Cases per Model)",
             fontsize=12, fontweight="bold", color="#183a48")
    ax_t1 = fig.add_axes([0.055, 0.445, 0.89, 0.235])
    ax_t1.axis("off")
    headers1 = [
        "Model", "Inputs / Prediction", "Settled", "Mean\n(s)", "Median\n(s)",
        "SD\n(s)", "p90\n(s)", "p95\n(s)", "Max\n(s)", "Mean\nEntry (s)", "Med.\nClosest", "Crash /\nNaN",
    ]
    tdata1 = []
    for m in ORDER:
        st = summary["results"][m]["metrics"]
        vals = np.array([float(r["settling_s"]) for r in rows if r["model"] == m and r["settling_s"]])
        tdata1.append([
            LABELS[m], ROLES[m], f"{st['settled']}/{st['cases']}",
            f"{st['mean_settled_s']:.2f}", f"{st['median_settled_s']:.2f}",
            f"{np.std(vals, ddof=1):.2f}", f"{np.percentile(vals, 90):.2f}",
            f"{np.percentile(vals, 95):.2f}", f"{np.max(vals):.2f}",
            f"{st['mean_first_entry_s']:.2f}", f"{st['median_closest_ratio']:.3f}",
            f"{st['contacts']} / {st['invalid']}",
        ])
    t1 = ax_t1.table(cellText=tdata1, colLabels=headers1, cellLoc="center", bbox=[0, 0, 1, 1])
    style_table(t1, font_size=8.6, col_widths=[0.13, 0.23, 0.075, 0.055, 0.06, 0.05, 0.05, 0.05, 0.055, 0.075, 0.065, 0.065])

    # Retrained model accuracy table
    fig.text(0.055, 0.405, "2. Dynamics Model Held-Out Prediction Accuracy (53,993 Test Transitions @ 50 Hz)",
             fontsize=12, fontweight="bold", color="#183a48")
    ax_t2 = fig.add_axes([0.055, 0.195, 0.89, 0.195])
    ax_t2.axis("off")
    headers2 = ["Model", "History k", "MLP Arch", "Output Dim", "Best Epoch", "1-Step Test\nnRMSE", "10-Step Test\nnRMSE", "Notes"]
    notes_map = {
        "simple": "Exact full-state Markov dynamics (14D)",
        "advanced3": "World energy R² = 0.975 (age ≥ 5, 4.5 mJ RMSE)",
        "advanced2": "1-step θ₁ = 8.0°, θ₂ = 23.3°, ω₂ = 156°/s",
        "advanced": "Drone-only 10D IMU + linear velocity dynamics",
    }
    arch_map = {
        "simple": "tanh 256×3",
        "advanced3": "SiLU 256×3",
        "advanced2": "tanh 256×4",
        "advanced": "tanh 256×3",
    }
    k_map = {"simple": "1", "advanced3": "5", "advanced2": "10", "advanced": "5"}
    out_map = {"simple": "14", "advanced3": "11", "advanced2": "14 (16 enc)", "advanced": "10"}
    tdata2 = []
    for m in ORDER:
        p = MODEL_TEST_JSONS[m]
        if p.is_file():
            tj = json.loads(p.read_text())
            be = str(tj["best_epoch"])
            n1 = f"{tj['test'][0]['normalized_rmse']:.4f}"
            n10 = f"{tj['test'][-1]['normalized_rmse']:.4f}"
        else:
            be = n1 = n10 = "—"
        tdata2.append([LABELS[m], k_map[m], arch_map[m], out_map[m], be, n1, n10, notes_map[m]])
    t2 = ax_t2.table(cellText=tdata2, colLabels=headers2, cellLoc="center", bbox=[0, 0, 1, 1])
    style_table(t2, font_size=8.6, col_widths=[0.13, 0.075, 0.095, 0.09, 0.08, 0.09, 0.095, 0.345])

    notes = textwrap.fill(
        "Methodology: Each startingConfigs case initializes the drone at its prescribed 3D pose, velocity, and pendulum state, applies the "
        "prescribed first command for one 0.02 s step, and sets the initial world XYZ as target. Settling is the earliest time after which "
        "max(|dx|, |dy|, |dz|) < 0.10 m and max(|roll|, |pitch|, |θ₁|, |θ₂|) < 5.0° hold on every 2 ms physics tick through t = 8.0 s. "
        "Closest ratio = min_t max(max|dp|/0.10 m, max|ang|/5.0°). All CEM hyperparameters were tuned strictly on 12 independent seeds (50001–50012).",
        width=126,
    )
    fig.text(0.055, 0.165, notes, fontsize=8.6, color="#334155", va="top", linespacing=1.45)
    pdf.savefig(fig)
    plt.close(fig)


def build_page2(pdf, summary, rows):
    fig = plt.figure(figsize=(11, 8.5), facecolor="white")
    add_header_footer(
        fig,
        "Settling Time Distributions & Per-Case Comparisons",
        "All 200 held-out startingConfigs cases  •  CEM with tuned 50 Hz hyperparameters per dynamics model",
        page_no=2,
    )

    by_model = {
        m: {int(r["case"]): r for r in rows if r["model"] == m}
        for m in ORDER
    }
    settle = {m: np.array([float(by_model[m][c]["settling_s"]) for c in range(1, 201)]) for m in ORDER}
    closest = {m: np.array([float(by_model[m][c]["closest_ratio"]) for c in range(1, 201)]) for m in ORDER}

    # 1. Empirical CDF
    ax1 = fig.add_axes([0.075, 0.505, 0.39, 0.315])
    for m in ORDER:
        xs = np.sort(settle[m])
        ys = np.arange(1, len(xs) + 1) / len(xs) * 100.0
        ax1.step(xs, ys, where="post", lw=2.2, color=COLORS[m],
                 label=f"{LABELS[m]} (mean {xs.mean():.2f}s)")
    ax1.set_title("Empirical CDF of Terminal Settling Time", fontsize=11, fontweight="bold", color="#183a48")
    ax1.set_xlabel("Terminal settling time (s)", fontsize=9.5)
    ax1.set_ylabel("Cases settled (%)", fontsize=9.5)
    ax1.set_xlim(0.0, 5.2)
    ax1.set_ylim(0, 104)
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    # 2. Box + strip plot of settling times
    ax2 = fig.add_axes([0.555, 0.505, 0.39, 0.315])
    rng = np.random.default_rng(0)
    bp = ax2.boxplot([settle[m] for m in ORDER], positions=range(1, 5), widths=0.45,
                     showfliers=False, patch_artist=True,
                     medianprops=dict(color="#0f172a", lw=2.0),
                     whiskerprops=dict(color="#475569"), capprops=dict(color="#475569"))
    for idx, (m, box) in enumerate(zip(ORDER, bp["boxes"]), 1):
        box.set_facecolor(COLORS[m])
        box.set_alpha(0.32)
        box.set_edgecolor(COLORS[m])
        jitter = rng.uniform(-0.14, 0.14, size=len(settle[m]))
        ax2.scatter(idx + jitter, settle[m], s=7, alpha=0.35, color=COLORS[m], edgecolors="none")
        ax2.scatter([idx], [settle[m].mean()], marker="D", s=34, color="#0f172a", zorder=5)
    ax2.set_xticks(range(1, 5), [LABELS[m] for m in ORDER], fontsize=8.8)
    ax2.set_ylabel("Terminal settling time (s)", fontsize=9.5)
    ax2.set_title("Settling Time Spread Across 200 Cases (◆ = mean)", fontsize=11, fontweight="bold", color="#183a48")
    ax2.set_ylim(0, 5.3)
    ax2.grid(axis="y", alpha=0.25)

    # 3. Closest approach ratio box plot
    ax3 = fig.add_axes([0.075, 0.105, 0.39, 0.305])
    bp3 = ax3.boxplot([closest[m] for m in ORDER], positions=range(1, 5), widths=0.45,
                      showfliers=False, patch_artist=True,
                      medianprops=dict(color="#0f172a", lw=2.0),
                      whiskerprops=dict(color="#475569"), capprops=dict(color="#475569"))
    for idx, (m, box) in enumerate(zip(ORDER, bp3["boxes"]), 1):
        box.set_facecolor(COLORS[m])
        box.set_alpha(0.35)
        box.set_edgecolor(COLORS[m])
        jitter = rng.uniform(-0.14, 0.14, size=len(closest[m]))
        ax3.scatter(idx + jitter, closest[m], s=7, alpha=0.32, color=COLORS[m], edgecolors="none")
    ax3.set_xticks(range(1, 5), [LABELS[m] for m in ORDER], fontsize=8.8)
    ax3.set_ylabel("Closest-approach ratio (< 1.0 = inside tol.)", fontsize=9.0)
    ax3.set_title("Steady-State Precision (Lower = Tighter Hold)", fontsize=11, fontweight="bold", color="#183a48")
    ax3.set_ylim(0, 0.36)
    ax3.grid(axis="y", alpha=0.25)

    # 4. Paired scatter: AdvancedModel3 vs AdvancedModel2 and AdvancedModel
    ax4 = fig.add_axes([0.555, 0.105, 0.39, 0.305])
    ax4.scatter(settle["advanced2"], settle["advanced3"], s=18, alpha=0.65, color="#b45309",
                label=f"vs AdvancedModel2 (Adv3 faster on {(settle['advanced3'] < settle['advanced2']).sum()}/200)")
    ax4.scatter(settle["advanced"], settle["advanced3"], s=18, alpha=0.45, color="#64748b", marker="^",
                label=f"vs AdvancedModel  (Adv3 faster on {(settle['advanced3'] < settle['advanced']).sum()}/200)")
    ax4.plot([0, 5.2], [0, 5.2], "--", color="#0f172a", lw=1.1, alpha=0.7)
    ax4.set_xlim(0.5, 5.2)
    ax4.set_ylim(0.5, 3.5)
    ax4.set_xlabel("Baseline sensorless model settling time (s)", fontsize=9.2)
    ax4.set_ylabel("AdvancedModel3 settling time (s)", fontsize=9.2)
    ax4.set_title("Per-Case Win Rate: Sensorless AdvancedModel3", fontsize=11, fontweight="bold", color="#183a48")
    ax4.grid(alpha=0.25)
    ax4.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=8.2, loc="upper left")

    pdf.savefig(fig)
    plt.close(fig)


def build_page3(pdf, summary, selection):
    fig = plt.figure(figsize=(11, 8.5), facecolor="white")
    add_header_footer(
        fig,
        "Tuned CEM Hyperparameters & Generalization Check",
        "Stage 1 (12 horizon/cost configs) -> Stage 2 (5 CEM/cost refinements) on seeds 50001–50012, verified on 200 held-out cases",
        page_no=3,
    )

    # Table 1: Tuned CEM hyperparameters
    fig.text(0.055, 0.825, "1. Selected CEM Planner Hyperparameters per Model",
             fontsize=12, fontweight="bold", color="#183a48")
    ax_t1 = fig.add_axes([0.055, 0.585, 0.89, 0.225])
    ax_t1.axis("off")
    headers1 = [
        "Model", "Tuned Variant", "Horizon\n(steps / s)", "Samples ×\nIters", "Noise /\nElite",
        "γ", "Energy\nWt.", "Q_drone\n(tilt, vxy, vz, ω)", "Q_pend\n(θ₁, θ₂, ω₁, ω₂)", "U (XYZ)", "T (slew)",
    ]
    tdata1 = []
    for m in ORDER:
        e = summary["results"][m]
        c = e["config"]
        q = c["q"]
        q_drone = f"({q[0]:g}, {q[3]:g}, {q[5]:g}, {q[6]:g})"
        q_pend = f"({q[9]:g}, {q[10]:g}, {q[11]:g}, {q[12]:g})"
        u_str = f"({c['u'][0]:g}, {c['u'][1]:g}, {c['u'][2]:g})"
        t_str = f"({c['t'][0]:g}, {c['t'][1]:g})"
        tdata1.append([
            LABELS[m], e["variant"], f"{c['horizon']} ({c['horizon']*0.02:.2f}s)",
            f"{c['samples']} × {c['iterations']}", f"{c['noise']:.2f} / {c['elite_fraction']:.2f}",
            f"{c['gamma']:.2f}", f"{c['energy_weight']:g}", q_drone, q_pend, u_str, t_str,
        ])
    t1 = ax_t1.table(cellText=tdata1, colLabels=headers1, cellLoc="center", bbox=[0, 0, 1, 1])
    style_table(t1, font_size=7.6, col_widths=[0.115, 0.165, 0.082, 0.068, 0.072, 0.038, 0.052, 0.118, 0.110, 0.102, 0.078])

    # Left bottom: Tuning -> Held-out generalization bar chart
    ax_bar = fig.add_axes([0.075, 0.135, 0.43, 0.36])
    x = np.arange(len(ORDER))
    w = 0.25
    s1_vals = [selection[m]["stage1"][0]["metrics"]["penalized_mean_s"] for m in ORDER]
    s2_vals = [selection[m]["tuning_metrics"]["penalized_mean_s"] for m in ORDER]
    ho_vals = [summary["results"][m]["metrics"]["mean_settled_s"] for m in ORDER]
    b1 = ax_bar.bar(x - w, s1_vals, width=w, color="#94a3b8", label="Stage 1 tune (12 seeds)")
    b2 = ax_bar.bar(x, s2_vals, width=w, color="#3b82f6", label="Stage 2 tune (12 seeds)")
    b3 = ax_bar.bar(x + w, ho_vals, width=w, color="#0d6e6e", label="Held-out eval (200 cases)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=7.5, color="#1e293b")
    ax_bar.set_xticks(x, [LABELS[m] for m in ORDER], fontsize=8.8)
    ax_bar.set_ylabel("Mean settling time (s)", fontsize=9.5)
    ax_bar.set_ylim(0, 3.55)
    ax_bar.set_title("Tuning vs. 200-Case Generalization", fontsize=11, fontweight="bold", color="#183a48")
    ax_bar.grid(axis="y", alpha=0.25)
    ax_bar.legend(frameon=False, fontsize=8.3, loc="upper left")

    # Right bottom: AdvancedModel3 & simulation configuration summary box
    ax_box = fig.add_axes([0.555, 0.135, 0.39, 0.36])
    ax_box.set_facecolor("#f8fafc")
    for sp in ax_box.spines.values():
        sp.set_edgecolor("#cbd5e1")
    ax_box.set_xticks([])
    ax_box.set_yticks([])
    info_text = (
        "Physics & Control Setup (Matched to cad-model)\n"
        "• MuJoCo: 500 Hz (dt = 0.002 s), implicitfast, no fluid drag\n"
        "• Bearing friction: damping = 0.0003, frictionloss = 1e-3 / 5e-4\n"
        "• Actuation: physical proportional rate torque (rate_gain = 0.1)\n"
        "• Control rate: 50 Hz (CONTROL_DT = 0.02 s, execution = 1)\n"
        "• Action bounds: T ∈ [0, 15] N, p/q ∈ ±100°/s, r ∈ ±60°/s\n\n"
        "AdvancedModel3 MLP Training Hyperparameters\n"
        "• History k = 5 (0.10 s), 10D drone -> 10D drone + energy\n"
        "• MLP: 3 × 256 SiLU, 71 inputs (10 + 1 pad + 4×10 + 5×4)\n"
        "• AdamW: lr = 3e-3 (cosine -> 1.5e-4), wd = 0.01, bs = 512\n"
        "• Loss: valid_prefix_mse (120 ep), λ_E = 0.05, age_boost = 2.0\n"
        "• Effort R = (0.04, 0.02, 0.02, 0.02), CEM min std = 0.03×scale"
    )
    ax_box.text(0.04, 0.94, info_text, fontsize=8.1, color="#1e293b", va="top", linespacing=1.45,
                transform=ax_box.transAxes)

    pdf.savefig(fig)
    plt.close(fig)


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    selection = json.loads((ROOT / "selection.json").read_text())
    with (ROOT / "cases.csv").open() as f:
        rows = list(csv.DictReader(f))

    with PdfPages(OUT_PDF, metadata={"Title": "DronePendulumRL — Tuned CEM 200-Case Evaluation"}) as pdf:
        build_page1(pdf, summary, rows)
        build_page2(pdf, summary, rows)
        build_page3(pdf, summary, selection)
    print(f"Wrote {OUT_PDF}", flush=True)


if __name__ == "__main__":
    main()
