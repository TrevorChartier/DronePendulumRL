# Random-shooting MPC

At each 0.1 s control step, the planner samples bounded action sequences, simulates them in a batch with the selected dynamics model, and executes the first command of the lowest-cost sequence. The next plan starts from fresh MuJoCo measurements. Each batch includes constant hover and, after the first plan, the previous best sequence shifted forward and padded with hover.

The three checkpoint adapters use the same planning loop:

| Model | Measurements | State terms scored |
|---|---|---|
| `simple` | Current drone and pendulum state | Drone and pendulum |
| `advanced` | Drone and command history | Drone |
| `advanced2` | Drone and command history | Drone and predicted pendulum |

History models collect their first k − 1 commands at hover thrust before planning starts. The adapters prefer each completed bounded-prefix run. The `--checkpoint` option overrides the default for any model.

## Cost

The stage cost is the sum of four diagonal quadratic penalties. Each component is divided by its physical scale before squaring. Q, R, T, and U supply separate relative weights.

- **State Q** weights predicted roll, pitch, world velocity, wrapped relative joint angles, and joint rates where available. Yaw has zero state cost for all configurations. The default joint angle weights are zero. The default joint rate weights are 0.036 and 0.012 for the upper and lower joints, respectively.
- **Effort R** scores thrust relative to weight and body rates relative to zero.
- **Slew T** scores changes from the previous command. At the start of each candidate, that is the last command actually applied.
- **Displacement U** scores predicted world-frame XYZ displacement from the episode's initial position. At every replan, start from the measured position and integrate the average of each step's current and predicted world velocity. The XYZ scales are 1 m, 1 m, and 0.5 m, with equal relative weights by default.

The planner sums the stage costs with discount γ. Defaults are defined in [planner.py](planner.py). Use `--q`, `--r`, `--t`, and `--u` to override the 10 state weights, four effort weights, four slew weights, and three XYZ weights in the order above. Use `--u 0 0 0` to reproduce the cost before displacement was added. Effort and slew use half the sampling range of each action as their scale. The default horizon is 5 commands, with 512 candidates and γ = 0.98. Sampling uses the training bounds on thrust and body rates.

## Viewer

Use a single Python environment with PyTorch and Matplotlib. On this workstation, activate `rob831` and install the simulation dependencies from the repository root before running the viewer. The older MuJoCo 2.2.1 in `rob831` cannot read the scene's `autolimits` attribute.

```bash
conda activate rob831
python -m pip install --only-binary=mujoco -r requirements.txt
```

```bash
PYTHONPATH=src python -m planners.RandomShooting.visualize --model simple
PYTHONPATH=src python -m planners.RandomShooting.visualize --model advanced --seed 100
PYTHONPATH=src python -m planners.RandomShooting.visualize --model advanced2 --samples 1024 --horizon 15
```

Planner episodes start 1 m above the floor, including evaluation runs. The viewer prints the randomly chosen seed and runs until floor contact, an invalid state, or window closure. Pass `--seed` to replay a start, or `--duration` to set a test limit. Pass `--no-render` for headless execution.

## Evaluate SimpleModel

```bash
PYTHONPATH=src python -m planners.RandomShooting.evaluate
```

The default evaluation pairs 24 random resets across fixed hover thrust and shooting horizons of 5, 10, and 20 commands. Each trial runs for 20 seconds or until floor contact. The five-step horizon was selected from these results. The results under `planners/RandomShooting/runs/simple/` include run-level metrics, complete traces, survival and drift comparisons, a matched flight trace, and learned-model diagnostics. Input coverage is computed against each training feature's marginal 1st–99th percentile. The learned-model error graph uses one-step predictions from actual flight states and skips any shortened final interval at contact.

## Diagnose pendulum damping with exact dynamics

```bash
PYTHONPATH=src python -m planners.RandomShooting.evaluate_damping
```

Fixed hover, SimpleModel MPC, and exact MuJoCo MPC start from the same stationary, level pose. One joint starts displaced and both rates start at zero. Exact MPC copies the full live MuJoCo integration state for every candidate and advances it with the same simulator used for execution. Both planners use the same CPU sampling seed and cost weights. The default budget is 128 candidates, a five-step horizon, and eight seconds of flight. A run counts as settled if both joint angles stay within 5° and both rates stay within 15°/s throughout the final second. The measured traces and summary are under `planners/RandomShooting/runs/damping/`.

## Point-mode evaluation

Run `PYTHONPATH=.:src python -m planners.evaluate_point` from the repository root. It reads `starting_configs.csv` directly from `origin/startingConfigs`, restores each case at its stated altitude, and applies its supplied command for the first 0.1 s. The hover target is the case's initial world position. Subsequent commands use the planner's normal history warm-up.

Every MuJoCo tick, the evaluator checks all three absolute position errors against 0.1 m and both tilt and both wrapped joint-angle magnitudes against 5°. The inequalities are strict. First entry is the first simultaneous pass. Terminal settling is the earliest time from which every remaining tick passes through the 8 s horizon. A floor contact or invalid simulation ends the run and prevents terminal settling.

Six settings per model/planner pair are screened on the same ten seeded cases generated separately from the CSV. Selection minimizes mean first-entry time with misses charged 8 s. Ties use capped terminal settling time and then median closest approach (maximum error divided by its tolerance). The selected settings are run on all 200 CSV cases. The script saves `cases.csv`, `tuning.json`, and `summary.json` under `planners/runs/point_four_planners/`. Random shooting and beam search serve as baselines. Cross-entropy MPC (CEM) updates the mean and spread of elite command sequences. The bounded MPPI variant updates the nominal sequence with temperature-weighted rollout costs and a Gaussian importance correction. Both shift the previous solution forward at each replan. Their tuning grid varies horizon, sample count, refinement iterations, exploration scale, objective weights, and elite fraction or temperature.

## Figure-eight tracking

Both planners accept `--trajectory figure8` in their viewer. From the repo root, run
`PYTHONPATH=.:src python -m planners.evaluate_figure8` to compare the six combinations on the 15 s reference. The reference uses the 3D `Figure8` from `cad-model` (width 1 m, height 0.5 m, period 5 s, ramp time 2 s). The vehicle starts at rest, with the trajectory origin at its hover position. The history-based planners collect their usual initial hover commands.

Each horizon step scores endpoint position relative to spawn and world velocity against their references. Predicted average acceleration is the change in velocity divided by the control period. Its reference is the interval average of the trajectory's acceleration using Simpson quadrature. The squared acceleration error is scaled by gravity squared and weighted by `--acceleration-weight` (default 1). Point mode retains its fixed-target objective. The evaluation reports RMS Euclidean position error at post-step timestamps and the actual end time for each run.
