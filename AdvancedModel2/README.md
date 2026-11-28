# AdvancedModel2

Predict the drone state and pendulum motion one control interval (0.1 s) ahead from the same history AdvancedModel uses. The inputs are drone observations `[roll, pitch, cos_yaw, sin_yaw, vx, vy, vz]` and commands `[thrust, p_des, q_des, r_des]`, ordered oldest first. The last command is the one being applied now.

The model returns the seven drone fields followed by `[theta1, theta2, omega1, omega2]`. MuJoCo supplies those four pendulum fields as training labels. The predictor does not receive measured or previously predicted pendulum values. In a rollout, append only the first seven predicted fields to the drone history. Use the pendulum predictions separately when scoring the trajectory.

The MLP internally predicts sine and cosine for each pendulum angle. The inference helper converts each pair to its principal angle in radians. Joint rates are in radians per second. Angle errors in the test report use shortest angular distance. The returned angles do not track full turns.

## Reproduce the run

From the repository root, using the same environments as AdvancedModel:

```bash
PYTHONPATH=src python -m AdvancedModel2.generate_data
~/miniconda3/envs/rob831/bin/python -m AdvancedModel2.train
```

Data generation reproduces AdvancedModel's seeded trajectories and stores the extra labels. By default, training reads the saved AdvancedModel architecture and history length and fits fresh weights for up to 300 epochs. Checkpoint selection uses one-step normalized validation RMSE plus 0.1 times ten-step normalized validation RMSE in the encoded representation. The training history and physical-unit test results are in `AdvancedModel2/runs/sweep/`.

## Pendulum-focused tuning

```bash
~/miniconda3/envs/rob831/bin/python -m AdvancedModel2.tune
```

The tuner screens all five history lengths, then varies width, depth, activation, initial learning rate, batch size, and weight decay at the best k. It runs 80 epochs per screening configuration and retrains the winner for 300 epochs. It ranks models by scaled one-step pendulum RMSE plus 0.1 times scaled ten-step pendulum RMSE. Scaling uses 1 rad for each angle and 10 rad/s for each rate. The candidate weights, study, and test results go under `AdvancedModel2/runs/tuning/`.

## Load the model

```python
import torch

from AdvancedModel2.train import predict_next
from SimpleModel.train import DynamicsMLP, Trial

checkpoint = torch.load("AdvancedModel2/runs/sweep/best.pt", map_location="cpu")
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
