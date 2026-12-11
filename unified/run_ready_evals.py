"""Build HW-LR MPC matrices and evaluate all immediately ready controllers."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from pathlib import Path
import numpy as np

from unified.controllers import (
    FullStatePPOController,
    GeometricTracker,
    LinearMPCController,
    ObsV3LRController,
    PDController,
    build_hw_mpc_matrices,
)
from unified.eval_benchmark import run_benchmark

ROOT = Path(__file__).resolve().parent
MPC_NPZ = ROOT / "checkpoints" / "mpc_hw_lr.npz"
OBS_V3_NPZ = ROOT / "checkpoints" / "obs_v3_lr" / "policy.npz"
V7_NPZ = ROOT / "checkpoints" / "v7" / "policy.npz"
V5_NPZ = ROOT / "checkpoints" / "v5" / "policy.npz"

_MPC_MATS = None


def _load_mpc():
    global _MPC_MATS
    if _MPC_MATS is None:
        _MPC_MATS = dict(np.load(MPC_NPZ))
    return _MPC_MATS


def make_pd():
    return PDController()


def make_geometric():
    return GeometricTracker()


def make_mpc_full():
    return LinearMPCController(_load_mpc(), full_state=True, align_yaw=True)


def make_mpc_kf():
    return LinearMPCController(_load_mpc(), full_state=False, align_yaw=True)


def make_obs_v3_lr():
    return ObsV3LRController(OBS_V3_NPZ)


def make_v7_rot90():
    return FullStatePPOController(V7_NPZ, preview=True, residual_scale=0.5, rot90_adapter=True)


def make_v5_rot90():
    return FullStatePPOController(V5_NPZ, preview=False, residual_scale=0.0, rot90_adapter=True)


def main():
    print("Building 27-state HW-LR Linear MPC matrices...", flush=True)
    mats = build_hw_mpc_matrices()
    MPC_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MPC_NPZ, **mats)
    print(f"Saved {MPC_NPZ} (H={mats['H'].shape}, N={int(mats['N'])})", flush=True)

    run_benchmark("pd", make_pd, workers=16)
    run_benchmark("geometric", make_geometric, workers=16)
    run_benchmark("mpc_full", make_mpc_full, workers=16)
    run_benchmark("mpc_kf", make_mpc_kf, workers=16)
    run_benchmark("ppo_res_obs", make_obs_v3_lr, workers=16)
    run_benchmark("ppo_res_full_rot90_zs", make_v7_rot90, workers=16)
    run_benchmark("ppo_direct_full_rot90_zs", make_v5_rot90, workers=16)


if __name__ == "__main__":
    main()
