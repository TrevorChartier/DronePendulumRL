# Simple Starling dynamics model

The [bounded-prefix workflow](../../README.md) trains the current planner checkpoints and retains valid transitions from interrupted episodes. The commands below describe the earlier fixed-length experiments.


Train an MLP to predict the next drone and pendulum state over one 0.1 s control interval. The Starling flies in 3D and both pendulum hinges rotate about body Y, so the links swing in the drone's X–Z plane. The MuJoCo training scene uses the geometry and inertias from `urdf/drone_pendulum_description`. The drone weighs 600 g, and the 100 mm upper and 75 mm lower link assemblies weigh 164.6 g and 67 g, respectively. Regenerate the dataset when these simulation assets change before retraining.

The input is the state s and the output is the predicted next state s'.

The state is defined as: postions and velocities [roll, pitch, cos(yaw), sin(yaw), vx, vy, vz, theta1, theta2, omega1, omega2] and control values [T, p_des, q_des, r_des]

## Run from the repository root

The generator uses the root `requirements.txt`. The trainer additionally needs PyTorch. The dataset is a NumPy file, so generation and training can run under different Python interpreters. On this workstation the existing `rob831` environment provides CUDA-enabled PyTorch.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python models/SimpleModel/generate_data.py --train 500000 --workers 12
python models/SimpleModel/train.py --epochs 120
```

If PyTorch is installed only in `rob831`, use its interpreter for the last command.

```bash
~/miniconda3/envs/rob831/bin/python models/SimpleModel/train.py --epochs 120
```

Training selects CUDA automatically when available. Use `--device cpu` to override it, `--trials` to run specific configurations, or `--help` to see the available flags.

## Dataset and evaluation

- Start each sample at 5 m and independently randomize x/y position, attitude, world velocity, and pendulum angles and rates within the root README's bounds. Hold one random command for ten MuJoCo ticks to generate the target.
- The model sees `[roll, pitch, cos(yaw), sin(yaw), vx, vy, vz, theta1, theta2, omega1, omega2]` and `[T, p_des, q_des, r_des]`. Angles and rates use radians and radians per second. Velocity is in m/s and thrust in newtons. The ideal controller makes the next body rates equal to the commanded rates, so they can be filled in directly.
- Fit normalized state changes with mean squared error. Validation and test each include independently reset one-step samples and separate 10-step trajectories. Rollout predictions feed back into the model for the full second, using the same action sequence as MuJoCo.
- Select the checkpoint using validation one-step normalized RMSE plus 0.1 times 10-step normalized RMSE. Normalized errors use the standard deviation of training changes for each component. Per-component RMSE is reported in the state vector's original units.
- `models/SimpleModel/runs/sweep/best.pt` stores the weights, normalization statistics, architecture, and state/action ordering. `trials.json` contains validation metrics and convergence histories. `test.json` contains test metrics for the selected checkpoint. Local datasets and training outputs under `runs/` are ignored by Git.

Load the checkpoint and call `predict` with float32 tensors to obtain the next state in physical units.

```python
import torch
from models.SimpleModel.train import DynamicsMLP, Trial

checkpoint = torch.load("models/SimpleModel/runs/sweep/best.pt", map_location="cpu")
model = DynamicsMLP(len(checkpoint["state_names"]), len(checkpoint["action_names"]),
                    Trial(**checkpoint["trial"]))
model.load_state_dict(checkpoint["state_dict"])
model.eval()
```

## Hyperparameter comparisons

Run the study with a Python environment that has PyTorch, NumPy, and Matplotlib.

```bash
~/miniconda3/envs/rob831/bin/python models/SimpleModel/compare_hyperparameters.py
```

The study varies one setting at a time around the three-layer, 256-unit tanh model. Each configuration uses the same dataset, seed, epoch budget, and cosine learning-rate schedule. The batch-size comparison uses equal epochs, so smaller batches make more optimizer updates.

The plots and per-epoch metrics are saved under `models/SimpleModel/runs/hyperparameters/`. Training MSE is the sample-weighted mean of the mini-batch losses during each epoch. Validation curves show normalized RMSE at 0.1 s and 1 s.
