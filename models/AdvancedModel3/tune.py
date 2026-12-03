"""Multi-stage hyperparameter tuning for AdvancedModel3 on bounded valid prefixes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.AdvancedModel3.train import fit_model, save_checkpoint
from models.SimpleModel.train import Trial


HISTORY_LENGTHS = (1, 2, 3, 4, 5, 10)
ENERGY_WEIGHTS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
ENERGY_TRANSFORMS = ("none", "sqrt", "log1p")
ENERGY_LOSS_TYPES = ("mse", "huber")
AGE_ENERGY_BOOSTS = (1.0, 2.0, 4.0)

ARCH_SWEEPS = (
    ("Hidden layers", "depth", (2, 3, 4, 5)),
    ("Units per hidden layer", "width", (128, 256, 384, 512)),
    ("Activation", "activation", ("tanh", "silu", "gelu", "relu")),
    ("Initial learning rate", "learning_rate", (3e-4, 1e-3, 3e-3)),
    ("Batch size", "batch_size", (256, 512, 1024, 2048)),
    ("AdamW weight decay", "weight_decay", (0.0, 1e-5, 1e-4, 1e-3, 1e-2)),
)


def plot_history_comparison(initial, final, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for reports, label, style in ((initial, "Baseline arch", "o--"), (final, "Tuned arch", "s-")):
        ks = [r["k"] for r in reports]
        axes[0].plot(ks, [r["score"] for r in reports], style, label=label)
        axes[1].plot(ks, [r["validation"][0]["drone_normalized_rmse"] for r in reports], style, label=label)
        axes[2].plot(ks, [r["validation_energy_stratified"]["age_ge1"]["rmse_j"] * 1000 for r in reports], style, label=label)
    axes[0].set_title("Balanced selection score")
    axes[1].set_title("Drone 1-step norm RMSE")
    axes[2].set_title("Energy 1-step RMSE (age >= 1, mJ)")
    for ax in axes:
        ax.set_xlabel("History length k")
        ax.set_xticks(HISTORY_LENGTHS)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("AdvancedModel3 · History length comparison")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_energy_weight_tradeoff(weight_reports, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    ws = [r["energy_loss_weight"] for r in weight_reports]
    d1 = [r["validation"][0]["drone_normalized_rmse"] for r in weight_reports]
    e_all = [r["validation"][0]["rmse"][-1] * 1000 for r in weight_reports]
    e_age1 = [r["validation_energy_stratified"]["age_ge1"]["rmse_j"] * 1000 for r in weight_reports]
    sc = [r["score"] for r in weight_reports]

    axes[0].plot(ws, d1, "o-")
    axes[0].set_xscale("log")
    axes[0].set_title("Drone 1-step norm RMSE")
    axes[0].set_xlabel("Energy loss weight λ_E")
    axes[0].grid(alpha=0.25)

    axes[1].plot(ws, e_all, "o-", label="All (age >= 0)")
    axes[1].plot(ws, e_age1, "s-", label="History (age >= 1)")
    axes[1].set_xscale("log")
    axes[1].set_title("Energy 1-step RMSE (mJ)")
    axes[1].set_xlabel("Energy loss weight λ_E")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    axes[2].plot(ws, sc, "o-")
    axes[2].set_xscale("log")
    axes[2].set_title("Balanced selection score")
    axes[2].set_xlabel("Energy loss weight λ_E")
    axes[2].grid(alpha=0.25)

    fig.suptitle("AdvancedModel3 · Energy loss weight sweep")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_arch_sweeps(baseline_report, variations, k, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, layout="constrained")
    fig.suptitle(f"AdvancedModel3 · Validation score curves · k={k}")
    for ax, (label, field, values) in zip(axes.flat, ARCH_SWEEPS):
        default = baseline_report["trial"][field]
        for value in values:
            rep = baseline_report if value == default else variations[(field, value)]
            rows = rep["history"]
            ax.plot(
                [r["epoch"] for r in rows],
                [r["score"] for r in rows],
                "--" if value == default else "-",
                label=f"{value:g}" if isinstance(value, (int, float)) else str(value),
            )
        ax.set_title(label, loc="left")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(title="Dashed = baseline", frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Selection score")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/SimpleModel/runs/prefixes/data.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("models/AdvancedModel/runs/prefixes/best.pt"))
    parser.add_argument("--tuning-dir", type=Path, default=Path("models/AdvancedModel3/runs/tuning"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/AdvancedModel3/runs/prefixes"))
    parser.add_argument("--screen-epochs", type=int, default=100)
    parser.add_argument("--final-epochs", type=int, nargs="+", default=[100, 150, 200])
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Tuning AdvancedModel3 on {device}", flush=True)
    baseline_ckpt = torch.load(args.baseline, map_location="cpu")
    base_trial = Trial(**baseline_ckpt["trial"])
    args.tuning_dir.mkdir(parents=True, exist_ok=True)
    study_path = args.tuning_dir / "study.json"

    study = {
        "device": device,
        "seed": args.seed,
        "screen_epochs": args.screen_epochs,
        "final_epochs": args.final_epochs,
        "baseline_checkpoint": str(args.baseline),
        "stage1_history": [],
        "stage2_energy": [],
        "stage3_arch": [],
        "stage4_combine": [],
        "stage5_final_history": [],
        "stage6_refit": [],
    }

    def save_study():
        study_path.write_text(json.dumps(study, indent=2) + "\n")

    with np.load(args.data) as archive:
        # Stage 1: History length sweep with AdvancedModel baseline architecture
        print("\n=== Stage 1: History length sweep ===", flush=True)
        for k in HISTORY_LENGTHS:
            _, rep = fit_model(
                archive, base_trial, k, args.screen_epochs, device,
                energy_loss_weight=0.25, seed=args.seed, eval_every=2,
            )
            study["stage1_history"].append(rep)
            save_study()
        best_s1 = min(study["stage1_history"], key=lambda r: r["score"])
        best_k = best_s1["k"]
        print(f"Stage 1 winner: k={best_k} (score={best_s1['score']:.5f})", flush=True)

        # Stage 2: Energy supervision sweep at best_k
        print(f"\n=== Stage 2: Energy loss weight & representation sweep (k={best_k}) ===", flush=True)
        weight_reports = []
        for lam in ENERGY_WEIGHTS:
            if lam == 0.25:
                rep = best_s1
            else:
                _, rep = fit_model(
                    archive, base_trial, best_k, args.screen_epochs, device,
                    energy_loss_weight=lam, seed=args.seed, eval_every=2,
                )
                study["stage2_energy"].append(rep)
                save_study()
            weight_reports.append(rep)
        plot_energy_weight_tradeoff(weight_reports, args.tuning_dir / "energy_loss_tradeoff.png")
        best_lam_rep = min(weight_reports, key=lambda r: r["score"])
        best_lam = best_lam_rep["energy_loss_weight"]
        print(f"Best energy_loss_weight: {best_lam} (score={best_lam_rep['score']:.5f})", flush=True)

        # Sweep energy transform, loss type, and age_energy_boost at best_lam
        best_e_cfg = dict(
            energy_loss_weight=best_lam,
            energy_transform="none",
            energy_loss_type="mse",
            age_energy_boost=1.0,
        )
        best_e_rep = best_lam_rep

        tf_reps = [best_lam_rep]
        for tf in ENERGY_TRANSFORMS:
            if tf == "none":
                continue
            _, rep = fit_model(
                archive, base_trial, best_k, args.screen_epochs, device,
                **{**best_e_cfg, "energy_transform": tf}, seed=args.seed, eval_every=2,
            )
            study["stage2_energy"].append(rep)
            tf_reps.append(rep)
            save_study()
        best_tf = min(tf_reps, key=lambda r: r["score"])["energy_transform"]

        lt_reps = [best_lam_rep]
        for lt in ENERGY_LOSS_TYPES:
            if lt == "mse":
                continue
            _, rep = fit_model(
                archive, base_trial, best_k, args.screen_epochs, device,
                **{**best_e_cfg, "energy_loss_type": lt}, seed=args.seed, eval_every=2,
            )
            study["stage2_energy"].append(rep)
            lt_reps.append(rep)
            save_study()
        best_lt = min(lt_reps, key=lambda r: r["score"])["energy_loss_type"]

        boost_reps = [best_lam_rep]
        for boost in AGE_ENERGY_BOOSTS:
            if boost == 1.0:
                continue
            _, rep = fit_model(
                archive, base_trial, best_k, args.screen_epochs, device,
                **{**best_e_cfg, "age_energy_boost": boost}, seed=args.seed, eval_every=2,
            )
            study["stage2_energy"].append(rep)
            boost_reps.append(rep)
            save_study()
        best_boost = min(boost_reps, key=lambda r: r["score"])["age_energy_boost"]

        # Test combined energy config if multiple non-default settings won
        candidates_s2 = [best_lam_rep, *tf_reps[1:], *lt_reps[1:], *boost_reps[1:]]
        combined_e_cfg = dict(
            energy_loss_weight=best_lam,
            energy_transform=best_tf,
            energy_loss_type=best_lt,
            age_energy_boost=best_boost,
        )
        if sum([best_tf != "none", best_lt != "mse", best_boost != 1.0]) >= 2:
            _, rep = fit_model(
                archive, base_trial, best_k, args.screen_epochs, device,
                **combined_e_cfg, seed=args.seed, eval_every=2,
            )
            study["stage2_energy"].append(rep)
            candidates_s2.append(rep)
            save_study()
        best_e_rep = min(candidates_s2, key=lambda r: r["score"])
        best_e_cfg = {
            key: best_e_rep[key]
            for key in ("energy_loss_weight", "energy_transform", "energy_loss_type", "age_energy_boost")
        }
        print(f"Stage 2 winner: {best_e_cfg} (score={best_e_rep['score']:.5f})", flush=True)

        # Stage 3: One-at-a-time architecture and optimizer sweep
        print(f"\n=== Stage 3: Architecture & optimizer sweep (k={best_k}) ===", flush=True)
        variations = {}
        best_per_field = {}
        for _, field, values in ARCH_SWEEPS:
            field_reps = []
            for value in values:
                if value == getattr(base_trial, field):
                    field_reps.append((value, best_e_rep))
                    continue
                trial = replace(base_trial, name=f"{field}_{value}", **{field: value})
                _, rep = fit_model(
                    archive, trial, best_k, args.screen_epochs, device,
                    **best_e_cfg, seed=args.seed, eval_every=2,
                )
                variations[(field, value)] = rep
                study["stage3_arch"].append(rep)
                field_reps.append((value, rep))
                save_study()
            best_val, best_f_rep = min(field_reps, key=lambda pair: pair[1]["score"])
            best_per_field[field] = (best_val, best_f_rep["score"])
            print(f"  Best {field}: {best_val} (score={best_f_rep['score']:.5f})", flush=True)
        plot_arch_sweeps(best_e_rep, variations, best_k, args.tuning_dir / "hyperparameters.png")

        # Stage 4: Greedy coordinate combination of Stage-3 improvements
        print("\n=== Stage 4: Combining best architecture & optimizer hyperparameters ===", flush=True)
        # Order fields by their individual improvement over baseline
        ordered_improvements = sorted(
            [(field, val, sc) for field, (val, sc) in best_per_field.items() if val != getattr(base_trial, field)],
            key=lambda item: item[2],
        )
        current_trial = base_trial
        current_best_rep = best_e_rep
        for field, val, _ in ordered_improvements:
            cand_trial = replace(current_trial, name=f"comb_{field}_{val}", **{field: val})
            _, rep = fit_model(
                archive, cand_trial, best_k, args.screen_epochs, device,
                **best_e_cfg, seed=args.seed, eval_every=2,
            )
            study["stage4_combine"].append(rep)
            save_study()
            if rep["score"] < current_best_rep["score"]:
                print(f"  Accepted {field}={val}: {current_best_rep['score']:.5f} -> {rep['score']:.5f}", flush=True)
                current_trial = cand_trial
                current_best_rep = rep
            else:
                print(f"  Rejected {field}={val}: {rep['score']:.5f} >= {current_best_rep['score']:.5f}", flush=True)

        # Also check a quick second pass on lr and weight_decay around the combined architecture
        for lr in (3e-4, 1e-3, 3e-3):
            if lr == current_trial.learning_rate:
                continue
            cand_trial = replace(current_trial, name=f"refine_lr_{lr}", learning_rate=lr)
            _, rep = fit_model(
                archive, cand_trial, best_k, args.screen_epochs, device,
                **best_e_cfg, seed=args.seed, eval_every=2,
            )
            study["stage4_combine"].append(rep)
            save_study()
            if rep["score"] < current_best_rep["score"]:
                print(f"  Accepted refined lr={lr}: {current_best_rep['score']:.5f} -> {rep['score']:.5f}", flush=True)
                current_trial = cand_trial
                current_best_rep = rep

        for lam in (0.1, 0.25, 0.5, 1.0):
            if lam == best_e_cfg["energy_loss_weight"]:
                continue
            _, rep = fit_model(
                archive, current_trial, best_k, args.screen_epochs, device,
                **{**best_e_cfg, "energy_loss_weight": lam}, seed=args.seed, eval_every=2,
            )
            study["stage4_combine"].append(rep)
            save_study()
            if rep["score"] < current_best_rep["score"]:
                print(f"  Accepted refined λE={lam}: {current_best_rep['score']:.5f} -> {rep['score']:.5f}", flush=True)
                best_e_cfg = {**best_e_cfg, "energy_loss_weight": lam}
                current_best_rep = rep

        tuned_trial = replace(
            current_trial,
            name=f"{current_trial.activation}_{current_trial.width}x{current_trial.depth}_lr{current_trial.learning_rate:g}_bs{current_trial.batch_size}_wd{current_trial.weight_decay:g}",
        )
        print(f"Stage 4 winner: {tuned_trial} | energy_cfg={best_e_cfg} (score={current_best_rep['score']:.5f})", flush=True)

        # Stage 5: Final history length re-check with tuned architecture
        print("\n=== Stage 5: Final history length sweep with tuned settings ===", flush=True)
        for k in HISTORY_LENGTHS:
            if k == best_k:
                rep = current_best_rep
            else:
                _, rep = fit_model(
                    archive, tuned_trial, k, args.screen_epochs, device,
                    **best_e_cfg, seed=args.seed, eval_every=2,
                )
            study["stage5_final_history"].append(rep)
            save_study()
        plot_history_comparison(
            study["stage1_history"], study["stage5_final_history"], args.tuning_dir / "history_length.png"
        )
        best_s5 = min(study["stage5_final_history"], key=lambda r: r["score"])
        final_k = best_s5["k"]
        print(f"Stage 5 winner: k={final_k} (score={best_s5['score']:.5f})", flush=True)

        # Stage 6: Full-budget refit (compare epoch budgets, select best on validation)
        print(f"\n=== Stage 6: Full-budget refit at k={final_k} ===", flush=True)
        best_final_model = None
        best_final_rep = None
        for epochs in args.final_epochs:
            model, rep = fit_model(
                archive, tuned_trial, final_k, epochs, device,
                **best_e_cfg, seed=args.seed, eval_every=1,
            )
            study["stage6_refit"].append(rep)
            save_study()
            if best_final_rep is None or rep["score"] < best_final_rep["score"]:
                best_final_model, best_final_rep = model, rep

        summary = save_checkpoint(best_final_model, best_final_rep, archive, args.output_dir, device)
        study["selected"] = {
            "k": final_k,
            "trial": best_final_rep["trial"],
            **best_e_cfg,
            "epochs": best_final_rep["epochs"],
            "best_epoch": best_final_rep["best_epoch"],
            "validation_score": best_final_rep["score"],
            "test_step1": summary["test"][0],
            "test_energy_stratified": summary["test_energy_stratified"],
        }
        save_study()

        print("\n=== FINAL SELECTED ADVANCED3 ===", flush=True)
        print(json.dumps(study["selected"], indent=2), flush=True)


if __name__ == "__main__":
    main()
