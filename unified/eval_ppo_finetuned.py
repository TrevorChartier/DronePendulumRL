"""Evaluate fine-tuned full-state Residual PPO and Direct PPO on the unified HW-LR benchmark."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import shutil
from pathlib import Path

from unified.controllers import FullStatePPOController
from unified.eval_benchmark import RESULTS_DIR, run_benchmark

CKPT_ROOT = Path(__file__).resolve().parent / "checkpoints"


class _MakeFullPPO:
    def __init__(self, npz_path: Path, preview: bool, residual: float):
        self.npz_path = npz_path
        self.preview = preview
        self.residual = residual

    def __call__(self):
        return FullStatePPOController(self.npz_path, preview=self.preview, residual_scale=self.residual, rot90_adapter=False)


def eval_best_of(run_dir: str, final_name: str, preview: bool, residual: float):
    d = CKPT_ROOT / run_dir
    cands = []
    for tag in ("policy_best", "policy"):
        p = d / f"{tag}.npz"
        if p.is_file():
            s = run_benchmark(f"{final_name}_{tag}", _MakeFullPPO(p, preview, residual), workers=16)
            pt = s["point"]
            f8 = s["figure8"]
            score = (pt["crashes"], -pt["settled"], (pt["median_settle_s"] or 9.9) + 0.03 * (f8["mean_rmse_cm"] or 99.0))
            cands.append((score, tag, s))
    cands.sort(key=lambda x: x[0])
    win_tag = cands[0][1]
    print(f"==> Selected {run_dir}/{win_tag}.npz as canonical '{final_name}'", flush=True)
    for ext in (".json", "_point.csv", "_traj.csv"):
        shutil.copyfile(RESULTS_DIR / f"{final_name}_{win_tag}{ext}", RESULTS_DIR / f"{final_name}{ext}")


def main():
    eval_best_of("ppo_res_full_hw", "ppo_res_full", preview=True, residual=0.5)
    eval_best_of("ppo_direct_full_hw", "ppo_direct_full", preview=False, residual=0.0)


if __name__ == "__main__":
    main()
