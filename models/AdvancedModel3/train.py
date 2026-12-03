"""Train a history-only model of observable drone state and total pendulum swing energy."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from models.AdvancedModel.train import pack_context
from models.SimpleModel.train import DynamicsMLP, Trial
from models.SimpleModel.train_prefixes import Windows
from planners.pendulum_energy import swing_energy


PENDULUM_STATE_COUNT = 4
ENERGY_SIZE = 1


def drone_schema(archive):
    """Infer observable drone field names and size from a dataset archive."""
    names = tuple(archive["state_names"].tolist())
    if len(names) <= PENDULUM_STATE_COUNT or names[-PENDULUM_STATE_COUNT:] != ("theta1", "theta2", "omega1", "omega2"):
        raise ValueError(f"Expected full state ending in pendulum joints, got {names}")
    drone_names = names[:-PENDULUM_STATE_COUNT]
    return drone_names, len(drone_names)


def transform_energy(energy, mode="none"):
    """Map nonnegative energy in joules to the regression space."""
    energy = energy.clamp_min(0.0)
    if mode == "none":
        return energy
    if mode == "sqrt":
        return energy.sqrt()
    if mode == "log1p":
        return torch.log1p(energy / 0.025)
    raise ValueError(f"Unknown energy_transform: {mode}")


def invert_energy(value, mode="none"):
    """Map predicted energy back to nonnegative joules."""
    if mode == "none":
        return value.clamp_min(0.0)
    if mode == "sqrt":
        return value.clamp_min(0.0).square()
    if mode == "log1p":
        return (torch.expm1(value.clamp_min(0.0)) * 0.025).clamp_min(0.0)
    raise ValueError(f"Unknown energy_transform: {mode}")


def encode_targets(states, drone_size, energy_transform="none"):
    """Build (drone_size + 1)D targets: observable drone state plus transformed pendulum energy."""
    energy = transform_energy(swing_energy(states), energy_transform)
    return torch.cat((states[..., :drone_size], energy.unsqueeze(-1)), dim=-1)


def decode_predictions(encoded, energy_transform="none"):
    """Convert raw model outputs to physical drone state and nonnegative energy in joules."""
    energy = invert_energy(encoded[..., -1], energy_transform)
    return torch.cat((encoded[..., :-1], energy.unsqueeze(-1)), dim=-1)


def predict_encoded(model, current, context):
    """Predict the next encoded (drone_size + 1)D state from drone history and commands."""
    return model.predict(F.pad(current, (0, ENERGY_SIZE)), context)


def predict_next(model, states, actions, energy_transform="none"):
    """Predict next drone state and pendulum swing energy in joules.

    Parameters
    ----------
    model : DynamicsMLP
        Fitted (drone_size + 1)-output AdvancedModel3 predictor.
    states : torch.Tensor, shape (..., k, D)
        Drone observations from oldest through current.
    actions : torch.Tensor, shape (..., k, 4)
        Aligned commands ending with the command applied now.
    energy_transform : str
        Energy target transform stored in the checkpoint.

    Returns
    -------
    torch.Tensor, shape (..., D + 1)
        Predicted next drone state and nonnegative pendulum energy in joules.
    """
    encoded = predict_encoded(model, states[..., -1, :], pack_context(states, actions))
    return decode_predictions(encoded, energy_transform)


def rollout_errors(model, data, ids, horizon, drone_size, energy_transform="none"):
    """Yield (encoded_pred, encoded_target, physical_pred, physical_target) over a horizon."""
    history, commands = data.history(ids, drone_size)
    for step in range(horizon):
        pred_enc = predict_encoded(model, history[:, -1], pack_context(history, commands))
        truth = data.states[data.state_index[ids] + step + 1]
        target_enc = encode_targets(truth, drone_size, energy_transform)
        pred_phys = decode_predictions(pred_enc, energy_transform)
        target_phys = encode_targets(truth, drone_size, "none")
        yield pred_enc, target_enc, pred_phys, target_phys
        if step + 1 == horizon:
            break
        keep = data.remaining[ids] > step + 1
        ids = ids[keep]
        if not len(ids):
            break
        history = torch.cat((history[keep, 1:], pred_phys[keep, None, :drone_size]), dim=1)
        commands = torch.cat((commands[keep, 1:], data.actions[ids + step + 1, None]), dim=1)


@torch.no_grad()
def evaluate(model, data, drone_size, horizon=10, energy_transform="none"):
    """Evaluate per-horizon normalized and physical errors on a prefix dataset split."""
    model.eval()
    norm_all = np.zeros(horizon)
    norm_drone = np.zeros(horizon)
    norm_energy = np.zeros(horizon)
    counts = np.zeros(horizon, dtype=np.int64)
    physical_sq = np.zeros((horizon, drone_size + ENERGY_SIZE))
    energy_abs = np.zeros(horizon)

    e_preds_1, e_trues_1, ages_1 = [], [], []

    for ids in data.index.split(2048):
        for step, (pred_enc, target_enc, pred_phys, target_phys) in enumerate(
            rollout_errors(model, data, ids, horizon, drone_size, energy_transform)
        ):
            norm_err_sq = ((pred_enc - target_enc) / model.delta_std).square()
            norm_all[step] += norm_err_sq.mean(dim=1).sum().item()
            norm_drone[step] += norm_err_sq[:, :drone_size].mean(dim=1).sum().item()
            norm_energy[step] += norm_err_sq[:, drone_size].sum().item()
            counts[step] += len(pred_enc)

            phys_res = pred_phys - target_phys
            physical_sq[step] += phys_res.square().sum(dim=0).cpu().numpy()
            energy_abs[step] += phys_res[:, drone_size].abs().sum().item()

            if step == 0:
                e_preds_1.append(pred_phys[:, drone_size].cpu().numpy())
                e_trues_1.append(target_phys[:, drone_size].cpu().numpy())
                ages_1.append(data.age[ids].cpu().numpy())

    per_step = []
    for i, n in enumerate(counts):
        if not n:
            continue
        per_step.append({
            "steps": i + 1,
            "count": int(n),
            "normalized_rmse": float(np.sqrt(norm_all[i] / n)),
            "drone_normalized_rmse": float(np.sqrt(norm_drone[i] / n)),
            "energy_normalized_rmse": float(np.sqrt(norm_energy[i] / n)),
            "energy_mae_j": float(energy_abs[i] / n),
            "rmse": np.sqrt(physical_sq[i] / n).tolist(),
        })

    e_pred = np.concatenate(e_preds_1)
    e_true = np.concatenate(e_trues_1)
    ages = np.concatenate(ages_1)
    stratified = {}
    for label, mask in (
        ("all", np.ones_like(ages, dtype=bool)),
        ("age0", ages == 0),
        ("age_ge1", ages >= 1),
        ("age_ge2", ages >= 2),
        ("age_ge5", ages >= 5),
        ("age_ge10", ages >= 10),
    ):
        if mask.any():
            err = e_pred[mask] - e_true[mask]
            var = np.mean((e_true[mask] - np.mean(e_true[mask])) ** 2)
            mse = float(np.mean(err ** 2))
            stratified[label] = {
                "count": int(mask.sum()),
                "rmse_j": float(np.sqrt(mse)),
                "mae_j": float(np.mean(np.abs(err))),
                "r2": float(1.0 - mse / var) if var > 0 else 0.0,
            }

    return per_step, stratified


def selection_score(per_step, stratified, energy_std_j):
    """Balanced scale-invariant score combining drone dynamics and pendulum energy accuracy.

    Drone component: 1-step drone normalized RMSE + 0.1 * count-weighted multi-step (2..10)
    drone normalized RMSE.
    Energy component: blends overall 1-step energy error, history-conditioned (age >= 1)
    1-step energy error, and count-weighted multi-step (2..10) rollout energy error
    (all scaled by training energy std in joules so transforms compare apples-to-apples).
    Final score: geometric mean of the drone and energy components.
    """
    drone_1 = per_step[0]["drone_normalized_rmse"]
    energy_1 = per_step[0]["rmse"][-1] / energy_std_j
    energy_age1 = stratified["age_ge1"]["rmse_j"] / energy_std_j if "age_ge1" in stratified else energy_1
    multi = per_step[1:]
    if multi:
        total_n = sum(row["count"] for row in multi)
        drone_m = math.sqrt(sum(row["drone_normalized_rmse"] ** 2 * row["count"] for row in multi) / total_n)
        energy_m = math.sqrt(
            sum((row["rmse"][-1] / energy_std_j) ** 2 * row["count"] for row in multi) / total_n
        )
    else:
        drone_m, energy_m = drone_1, energy_1
    drone_part = drone_1 + 0.1 * drone_m
    energy_part = 0.4 * energy_1 + 0.4 * energy_age1 + 0.2 * energy_m
    return float(math.sqrt(drone_part * energy_part)), float(drone_part), float(energy_part)


def fit_model(
    archive,
    trial,
    k,
    epochs,
    device,
    *,
    energy_loss_weight=1.0,
    energy_transform="none",
    energy_loss_type="mse",
    age_energy_boost=1.0,
    seed=7,
    eval_every=1,
    verbose=True,
):
    """Fit one AdvancedModel3 configuration on the valid-prefix dataset."""
    drone_names, drone_size = drone_schema(archive)
    train = Windows(archive, "train", k, device)
    val = Windows(archive, "validation", k, device)

    hist, cmds = train.history(train.index, drone_size)
    current = F.pad(hist[:, -1], (0, ENERGY_SIZE))
    truth_next = train.states[train.state_index + 1]
    targets_enc = encode_targets(truth_next, drone_size, energy_transform)
    energy_std_j = float(swing_energy(truth_next).std(unbiased=False).clamp_min(1e-6).item())
    context = pack_context(hist, cmds)
    inputs = torch.cat((current, context), dim=1)
    delta = targets_enc - current

    torch.manual_seed(seed)
    model = DynamicsMLP(drone_size + ENERGY_SIZE, context.shape[-1], trial).to(device)
    for prefix, values in (("input", inputs), ("delta", delta)):
        getattr(model, prefix + "_mean").copy_(values.mean(0))
        getattr(model, prefix + "_std").copy_(values.std(0, unbiased=False).clamp_min(1e-6))

    train_curr = current.contiguous()
    train_ctx = context.contiguous()
    train_norm_target = ((delta - model.delta_mean) / model.delta_std).contiguous()
    train_has_hist = (train.age >= 1).to(torch.float32)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=trial.learning_rate, weight_decay=trial.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.05 * trial.learning_rate
    )

    best_score = math.inf
    best_epoch = 0
    best_weights = None
    best_val = None
    best_strat = None
    history = []
    start = time.monotonic()

    n_train = len(train.index)
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = torch.zeros((), device=device)
        for ids in torch.randperm(n_train, device=device).split(trial.batch_size):
            optimizer.zero_grad(set_to_none=True)
            pred_norm = model(train_curr[ids], train_ctx[ids])
            diff = pred_norm - train_norm_target[ids]
            drone_mse = diff[:, :drone_size].square().mean(dim=1)
            e_diff = diff[:, drone_size]
            if energy_loss_type == "huber":
                e_loss = F.smooth_l1_loss(
                    pred_norm[:, drone_size], train_norm_target[ids, drone_size],
                    reduction="none", beta=1.0,
                )
            else:
                e_loss = e_diff.square()
            if age_energy_boost != 1.0:
                sample_e_w = 1.0 + (age_energy_boost - 1.0) * train_has_hist[ids]
                e_loss = e_loss * sample_e_w
            loss = ((drone_size * drone_mse + energy_loss_weight * e_loss) / (drone_size + energy_loss_weight)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            epoch_loss += loss.detach() * len(ids)
        scheduler.step()

        if epoch % eval_every == 0 or epoch == epochs or epoch == 1:
            per_step, strat = evaluate(model, val, drone_size, horizon=10, energy_transform=energy_transform)
            score, drone_part, energy_part = selection_score(per_step, strat, energy_std_j)
            history.append({
                "epoch": epoch,
                "train_loss": float(epoch_loss.item() / n_train),
                "score": score,
                "drone_1step_nrmse": per_step[0]["drone_normalized_rmse"],
                "drone_score": drone_part,
                "energy_1step_rmse_j": per_step[0]["rmse"][-1],
                "energy_age1_rmse_j": strat["age_ge1"]["rmse_j"],
                "energy_score": energy_part,
            })
            if math.isfinite(score) and score < best_score:
                best_score = score
                best_epoch = epoch
                best_weights = {name: val_t.detach().cpu().clone() for name, val_t in model.state_dict().items()}
                best_val = per_step
                best_strat = strat
            if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == epochs):
                e5 = strat["age_ge5"]["rmse_j"] if "age_ge5" in strat else strat["age_ge1"]["rmse_j"]
                print(
                    f"  [k={k} {trial.name} λE={energy_loss_weight:g} tf={energy_transform}] "
                    f"ep {epoch:3d}: score={score:.4f} | drone1={per_step[0]['drone_normalized_rmse']:.4f} "
                    f"| E1={per_step[0]['rmse'][-1]:.5f}J (age>=5: {e5:.5f}J)",
                    flush=True,
                )

    model.load_state_dict(best_weights)
    model.eval()
    report = {
        "k": k,
        "drone_names": list(drone_names),
        "trial": asdict(trial),
        "energy_loss_weight": energy_loss_weight,
        "energy_transform": energy_transform,
        "energy_loss_type": energy_loss_type,
        "age_energy_boost": age_energy_boost,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "score": best_score,
        "energy_std_j": energy_std_j,
        "seconds": time.monotonic() - start,
        "validation": best_val,
        "validation_energy_stratified": best_strat,
        "history": history,
    }
    return model, report


def save_checkpoint(model, report, archive, output_dir, device):
    """Save checkpoint and test evaluation to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    drone_names, drone_size = drone_schema(archive)
    k = report["k"]
    energy_transform = report["energy_transform"]
    val = Windows(archive, "validation", k, device)
    test = Windows(archive, "test", k, device)
    val_steps, val_strat = evaluate(model, val, drone_size, horizon=10, energy_transform=energy_transform)
    test_steps, test_strat = evaluate(model, test, drone_size, horizon=10, energy_transform=energy_transform)

    metadata = {
        "input_state_names": list(drone_names),
        "state_names": [*drone_names, "pendulum_energy"],
        "action_names": archive["action_names"].tolist(),
        "control_dt": float(archive["control_dt"]),
        "rollout_steps": 1,
        "k": k,
        "trial": report["trial"],
        "best_epoch": report["best_epoch"],
        "objective": "valid_prefix_mse",
        "energy_loss_weight": report["energy_loss_weight"],
        "energy_transform": energy_transform,
        "energy_loss_type": report["energy_loss_type"],
        "age_energy_boost": report["age_energy_boost"],
    }
    torch.save(
        {**metadata, "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()}},
        output_dir / "best.pt",
    )
    summary = {
        **metadata,
        "validation": val_steps,
        "validation_energy_stratified": val_strat,
        "test": test_steps,
        "test_energy_stratified": test_strat,
    }
    (output_dir / "test.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/SimpleModel/runs/prefixes/data.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/AdvancedModel3/runs/prefixes"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--activation", default="silu", choices=("tanh", "silu", "gelu", "relu"))
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--energy-loss-weight", type=float, default=0.1)
    parser.add_argument("--energy-transform", default="none", choices=("none", "sqrt", "log1p"))
    parser.add_argument("--energy-loss-type", default="mse", choices=("mse", "huber"))
    parser.add_argument("--age-energy-boost", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trial = Trial(
        name=f"{args.activation}_{args.width}x{args.depth}",
        width=args.width,
        depth=args.depth,
        activation=args.activation,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
    )
    with np.load(args.data) as archive:
        model, report = fit_model(
            archive, trial, args.k, args.epochs, device,
            energy_loss_weight=args.energy_loss_weight,
            energy_transform=args.energy_transform,
            energy_loss_type=args.energy_loss_type,
            age_energy_boost=args.age_energy_boost,
            seed=args.seed,
        )
        summary = save_checkpoint(model, report, archive, args.output, device)
    print(f"Saved {args.output / 'best.pt'} (best_epoch={summary['best_epoch']})", flush=True)


if __name__ == "__main__":
    main()
