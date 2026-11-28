# AdvancedModel

Predict the next observable Starling state over one 0.1 s control interval from a history of states and actions. Each state is `[roll, pitch, cos_yaw, sin_yaw, vx, vy, vz]`. Each command is `[thrust, p_des, q_des, r_des]`. The pendulum evolves in MuJoCo while the network receives only the drone observations and commands. The network can infer changes in velocity from its history.

## Generate data and train

Run from the repository root with the same simulation dependencies as SimpleModel. Training additionally uses PyTorch, NumPy, and Matplotlib.

```bash
PYTHONPATH=src python -m AdvancedModel.generate_data
~/miniconda3/envs/rob831/bin/python -m AdvancedModel.train
```

Generation uses the SimpleModel reset and command distributions and the 3D MuJoCo scene. The default dataset contains 25,000 training episodes and 2,048 episodes in each held-out split. Each episode lasts 29 control steps. An episode is resampled if the drone drops below 0.7 m. This conditions the dataset on trajectories that stay above the floor for the full collection window.

The first prediction starts at timestep 19 for every configuration. Each eligible timestep supplies one training example, giving 250,000 windows with identical targets across history lengths. The validation and test sets use separate episodes. During each ten-step rollout the model starts with true history, then shifts in its own predictions while following the reference command sequence.

The training script runs three sweeps.

1. Compare `k = 1, 2, 5, 10, 20` using the settings from the saved SimpleModel checkpoint. Each history starts with freshly initialized weights.
2. At the winning k, vary one setting at a time using the SimpleModel grids for depth, width, initial learning rate, activation, batch size, and AdamW weight decay.
3. Retrain all five history lengths using the winning settings. Evaluate the final validation winner on the test split.

Each trial uses 60 epochs by default. Checkpoint selection minimizes one-step normalized validation RMSE plus 0.1 times final ten-step normalized validation RMSE. Training state-change standard deviations set the normalization scale. Error is computed over the seven visible components.

## Saved results

`AdvancedModel/runs/sweep/` contains `best.pt`, `study.json`, `test.json`, and four plots. The checkpoint stores k, feature names, time step, trial parameters, weights, and normalization buffers.

```python
import torch

from AdvancedModel.train import predict_next
from SimpleModel.train import DynamicsMLP, Trial

checkpoint = torch.load("AdvancedModel/runs/sweep/best.pt", map_location="cpu")
k = checkpoint["k"]
state_size = len(checkpoint["state_names"])
action_size = len(checkpoint["action_names"])
context_size = (k - 1) * state_size + k * action_size
model = DynamicsMLP(state_size, context_size, Trial(**checkpoint["trial"]))
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# states and actions are float32 tensors of shape (k, 7) and (k, 4),
# oldest first. actions[-1] is the command applied to states[-1].
with torch.no_grad():
    next_state = predict_next(model, states, actions)
```
