# AdvancedModel2

The [bounded-prefix workflow](../../README.md) trains the current planner checkpoints and retains valid transitions from interrupted episodes. The commands below describe the earlier fixed-length experiments.


Predict the drone state and pendulum motion one control interval (0.1 s) ahead from the same history AdvancedModel uses. The inputs are drone observations `[roll, pitch, cos_yaw, sin_yaw, vx, vy, vz]` and commands `[thrust, p_des, q_des, r_des]`, ordered oldest first. The last command is the one being applied now.

The model returns the seven drone fields followed by `[theta1, theta2, omega1, omega2]`. MuJoCo supplies those four pendulum fields as training labels. The predictor does not receive measured or previously predicted pendulum values. In a rollout, append only the first seven predicted fields to the drone history. Use the pendulum predictions separately when scoring the trajectory.

The MLP internally predicts sine and cosine for each pendulum angle. The inference helper converts each pair to its principal angle in radians. Joint rates are in radians per second. Angle errors in the test report use shortest angular distance. The returned angles do not track full turns.

## Reproduce the run

From the repository root, using the same environments as AdvancedModel:

```bash
PYTHONPATH=src python -m models.AdvancedModel2.generate_data
~/miniconda3/envs/rob831/bin/python -m models.AdvancedModel2.train
```

The generator discards the entire episode as soon as a physics step exceeds twice a configured starting magnitude. Roll and pitch are limited to ±60°, velocity components to ±2 m/s, joint angles to ±100° and ±240°, and both joint rates to ±120°/s. Position limits are ±2 m horizontally and 0.7–10 m vertically, including the existing floor margin. Yaw spans the full circle. Training checks recorded episodes and requires physics-step-verified data. By default, training reads the saved AdvancedModel architecture and history length and fits fresh weights for up to 300 epochs. Checkpoint selection uses one-step normalized validation RMSE plus 0.1 times ten-step normalized validation RMSE in the encoded representation. The training history and physical-unit test results are in `models/AdvancedModel2/runs/sweep/`.

## Pendulum-focused tuning

```bash
~/miniconda3/envs/rob831/bin/python -m models.AdvancedModel2.tune
```

The tuner screens all five history lengths, then varies width, depth, activation, initial learning rate, batch size, and weight decay at the best k. It runs 80 epochs per screening configuration and retrains the winner for 300 epochs. It ranks models by scaled one-step pendulum RMSE plus 0.1 times scaled ten-step pendulum RMSE. Scaling uses 1 rad for each angle and 10 rad/s for each rate. The candidate weights, study, and test results go under `models/AdvancedModel2/runs/tuning/`.

## Load the model

```python
import torch

from models.AdvancedModel2.train import predict_next
from models.SimpleModel.train import DynamicsMLP, Trial

checkpoint = torch.load("models/AdvancedModel2/runs/sweep/best.pt", map_location="cpu")
k = checkpoint["k"]
inputs = len(checkpoint["input_state_names"])
outputs = len(checkpoint["encoded_state_names"])
actions = len(checkpoint["action_names"])
model = DynamicsMLP(outputs, (k - 1) * inputs + k * actions, Trial(**checkpoint["trial"]))
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# drone_history and command_history are float32 tensors of shape (k, 7) and (k, 4).
with torch.no_grad():
    next_state = predict_next(model, drone_history, command_history)
```

## Ten-step rollout training

Run `python -m models.AdvancedModel2.train_rollout` from the repository root to fit a fresh network using the architecture and history length of the tuned checkpoint. Normalization uses the accepted training episodes. The model starts each rollout with measured drone history and feeds its predicted drone observations back for ten commands. The loss averages squared normalized errors over all ten steps and all 13 encoded outputs. Gradients propagate through the entire rollout and their norm is clipped to 1 before each optimizer step.

The trainer selects the checkpoint with the lowest validation rollout MSE and writes it and the held-out metrics to `models/AdvancedModel2/runs/rollout/`. Pass `--model advanced2 --checkpoint models/AdvancedModel2/runs/rollout/best.pt` to the planner viewer to use it.

## Joint-rate and delayed-generalization study

Run `python -m models.AdvancedModel2.tune_rates` to train five fresh AdvancedModel2 networks on the revised dataset. The three full-data configurations vary the joint-rate weight, learning rate, and AdamW decay in a ten-step Huber rollout loss. Training statistics use per-field values clipped to the 0.1 and 99.9 percentiles. The loss and metrics use the original labels.

Two longer runs use the same 512 training episodes, initialization, and constant learning rate, with weight decay set to 0.00001 or 1. Their histories record training and validation joint-rate RMSE to check for delayed generalization. All runs use the same validation episodes. Checkpoint selection minimizes the sum of the upper- and lower-joint validation RMSE across ten steps. The selected configuration and its held-out comparison with both previous checkpoints are in `models/AdvancedModel2/runs/rate_study/comparison.json`.
