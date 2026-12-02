# DronePendulumRL

Reinforcement learning for stabilizing a double pendulum suspended from a drone.

## Setup

Use Python 3.11. From the repository root, choose either setup:

With pip:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

With uv (creates the environment automatically):

```bash
uv sync --python 3.11
```

Both install the project in editable mode, so source changes take effect without reinstalling.

## Dependencies

Dependencies are listed in `pyproject.toml`. After dependency changes, run
`pip install -e .` in your activated environment, or `uv sync`.
If you change dependencies using pip, also refresh `uv.lock` with `uv lock`
before committing. The lockfile is used by uv; pip ignores it.

## Project Structure

See `docs/architecture.md`

## Planar (2D) model — stage 1

A planar version of the system (drone moves in the Y-Z plane, rolls about X; both links
swing in the same plane) for validating the training pipeline and reward before 3D.

| File | What it is | Status |
| --- | --- | --- |
| `simulation/assets/drone_pendulum_2d.xml` | MJCF (same masses/lengths as 3D) | done |
| `simulation/model_2d.py` | state accessors, 10-dim state vector | done |
| `simulation/actuation_2d.py` | `[thrust, roll_rate]` → wrench, P rate loop | done |
| `simulation/simulator_2d.py` | reset / step / `apply_disturbance` | done |
| `envs/planar_drone_pendulum_env.py` | Gymnasium env `PlanarDronePendulum-v0` | reward, termination, reset distribution, disturbance schedule are **TODO** |
| `controllers/lqr_2d.py` | LQR baseline | done |
| `controllers/cascaded_pd_2d.py` | payload-unaware baseline | **TODO** (superseded by `tracking_2d.py` with a `Hover()` reference) |
| `controllers/tracking_2d.py`, `tracking_3d.py` | trajectory tracking (planar / 3D) | done, see below |
| `evaluation/rollout.py`, `metrics.py` | rollouts / metrics | rollout done, metrics **TODO** |
| `scripts/run_planar.py` | run + view + plot any controller | done |
| `scripts/train_planar.py` | training entry point | **TODO** |

State vector: `x = [y, z, roll, q1, q2, y_dot, z_dot, roll_dot, q1_dot, q2_dot]`, with
`q1, q2` relative joint angles (absolute link angles: `phi1 = roll + q1`, `phi2 = phi1 + q2`).
A zero action is hover thrust.

```bash
python scripts/run_planar.py --render --push 3.0
```

```bash
python -m pytest -q
```

## Trajectory tracking (planar and 3D)

Payload-unaware, differential-flatness tracking controllers that output the envs' own
`[thrust, body rates]` actions. They use only the drone's state, so with a `Hover()`
reference they double as the proposal's payload-unaware baseline, and their output can
be summed with a residual RL policy for trajectory following.

| File | What it is |
| --- | --- |
| `controllers/trajectories.py` | `Hover`, `Circle`, `Figure8`, `MinJerkWaypoints`: pos/vel/acc/jerk/yaw vs. time, relative to spawn |
| `controllers/tracking_2d.py` | `PlanarTrackingController`: position PD + accel/jerk feedforward → thrust, roll, roll rate |
| `controllers/tracking_3d.py` | `TrackingController3D`: SE(3) geometric controller at body-rate level (Lee / Mellinger) |
| `scripts/run_tracking.py` | run either one, plot reference vs. actual, optional video |

```bash
python scripts/run_tracking.py --model planar --traj figure8
```

```bash
python scripts/run_tracking.py --model 3d --traj circle --plot-file circle.png
```

Typical RMS tracking error with the default trajectories: about 1 cm planar, under 1 cm
3D. Turning off the feedforward (`--no-ff`) makes it 10–20x worse.

Both controllers take `mass=` (and the 3D one `inertia=`) to set what they assume about
the vehicle, plus optional integral gains `ki=`. Passing `bare_drone_mass(env)` /
`bare_drone_params(model)` gives a "regular drone" controller tuned without the payload.
Even with an integrator, that one tracks 4–8x worse in planar and tips over in 3D on
every moving trajectory, because it underestimates the pitch inertia with the payload
attached.

**Single-axis hinges and the 3D rate loop.** As on the real drone (bearings, not a ball
joint), the pendulum joints in `drone_pendulum.xml` only rotate about the body x-axis.
The payload swings freely in roll but is rigidly attached in pitch, so the drone's
effective pitch inertia is about 11x its roll inertia (0.13 vs 0.012 kg m²). The env's
inner rate loop applies the same proportional gain on every axis, so plain body-rate
commands are tracked far too slowly in pitch and the drone can't move along x.
`TrackingController3D` therefore computes the effective inertia from the MuJoCo model
(`effective_rotational_inertia`) and scales its rate commands so the P loop produces
the torque the desired rate response needs (`--no-rate-comp` shows the failure without
it). On hardware, the flight controller's own rate loop replaces this P loop: turn the
compensation off, or set `rate_loop_gain` / `k_rate` to match it.

## Linear MPC (3D)

`controllers/mpc_3d.py` (`LinearMPC3D`) is a payload-aware tracking controller for the 3D
env. Unlike the geometric tracker, its prediction model includes the pendulum, and it
previews the reference over the horizon.

- **Model:** 16 states (position, attitude rotation vector, joint angles, and their
  rates) and the env's 4 normalized actions. `linearize_3d` builds it by finite
  differences of one control step through the env's own simulator about hover,
  including the inner rate loop.
- **Problem:** quadratic tracking cost with an LQR terminal cost, a penalty on input
  changes, and the hard action limits [-1, 1]. Horizon 40 steps (0.8 s), with move
  blocking down to 11 input blocks.
- **Solver:** condensed QP. The unconstrained optimum is used when it is feasible;
  otherwise `scipy.optimize.lsq_linear` (BVLS) solves it exactly. About 3–6 ms per
  step, 15 ms worst case with constraints active.
- **Reference:** position and velocity from the trajectory; attitude and rates from
  differential flatness; zero joint angles (the payload hangs along the thrust axis).
- **Offsets:** a disturbance estimate on the rate states removes steady offsets.

```bash
python scripts/run_tracking.py --model 3d --traj figure8 --controller mpc
```

RMS tracking error on 12 s runs, default trajectories (`make_trajectory` defaults):

| | Geometric (orig / CAD) | MPC (orig / CAD) |
| --- | --- | --- |
| Circle | 0.64 / 1.30 cm | 0.28 / 0.09 cm |
| Figure-8 | 0.58 / 0.97 cm | 0.46 / 0.05 cm |
| Waypoints | 0.76 / 0.84 cm | 0.58 / 0.08 cm |

The MPC also roughly halves the payload swing. On a 2 s lap of a 0.5 m circle the action
limits bind: the MPC holds 13 cm RMS on the original model, while the geometric tracker
drifts to 60 cm. The model is linearized at hover with yaw near zero, so it is only
accurate up to about 20–25° of tilt.

### Running without link-angle sensors (deployment)

The real drone measures its own pose, velocity (motion capture) and body rates (gyro),
but not the link angles. Which controllers need them:

| Controller | Needs link angles? |
| --- | --- |
| Geometric trackers (`tracking_2d.py`, `tracking_3d.py`) | no |
| LQR (`lqr_2d.py`), linear MPC (`mpc_3d.py`) | yes, unless the MPC uses the filter below |
| PPO policies (`hover_env`, `ppo_3d`) | yes (joint sin/cos and rates in the observation) |

`controllers/estimator_3d.py` (`PendulumKalmanFilter`) estimates the joint angles and
rates from the drone measurements alone. The swing pushes back on the drone, so the
joint states are observable through the model. It uses the MPC's 16-state linear model
plus a 6-dim disturbance on the velocity and rate states, which absorbs steady model
errors, and a steady-state gain. `LinearMPC3D(..., estimate_pendulum=True)` runs the MPC
on it and never reads the joint observations.

The MPC also has two weight presets: `objective="tracking"` (default) and
`objective="damping"`. The damping preset penalizes absolute link angles, as the planar
LQR does. With the tracking preset the original model barely damps a large swing.

```bash
python scripts/run_tracking.py --model 3d --traj hover --controller mpc \
    --objective damping --estimate --sensor-noise 1
```

`--sensor-noise 1` adds mocap/IMU-like noise: 1 mm, 0.3°, 1 cm/s and 0.6°/s.

Results on 10 s runs, with that sensor noise:

| | Original | CAD |
| --- | --- | --- |
| Joint-angle estimate error, tracking | 0.4° | 0.5° |
| Circle RMS, MPC on estimate vs. true joint states | 0.46 vs. 0.35 cm | 0.27 vs. 0.09 cm |
| Push recovery, MPC (damping) on estimate: settle / residual | 7.2 s / 2.1° | 1.9 s / 1.0° |
| Push recovery, geometric tracker: settle / residual | 7.8 s / 4.3° | 2.6 s / 0.1° |

The pushes are 3 N (original) and 1 N (CAD) on the lower mass, along the swing
direction. Settling means both joints stay within 2°. Without noise, the MPC on the
estimate settles the original model in 3.3 s with no residual swing.

Limits:
- A force on the payload itself, such as a push, is invisible to the filter until it
  moves the drone. The estimate is 12–14° off for about a second after a push.
- Sensor noise leaves 1–2° of jitter in hover.
- The estimate is only as good as the model. Identify the real rate loop and thrust map
  first; the CAD payload is light, so its swing shows up in the drone's motion about
  10× more weakly than on the original model.

## Hardware CAD models

`drone_pendulum_cad.xml` (3D) and `drone_pendulum_2d_cad.xml` (planar) are built from the
hardware CAD (URDF and STL meshes from the `mbrl` branch). The original models remain
the defaults, so existing training runs are unaffected. The CAD models use the same body
and joint names, so pass them as `model_path`:

```python
from drone_pendulum.envs.registration import CAD_MODEL_PATH, PLANAR_CAD_MODEL_PATH
env3d = gym.make(ENV_ID, model_path=str(CAD_MODEL_PATH))
env2d = PlanarDronePendulumEnv(PlanarEnvConfig(model_path=str(PLANAR_CAD_MODEL_PATH)))
```

| | Original models | CAD models |
| --- | --- | --- |
| Drone + payload mass | 1.0 + 0.25 kg | 0.6 + 0.23 kg |
| Links | 0.5 m + 0.5 m | 100 mm + 75 mm |
| Pendulum swing modes (drone held) | 0.56 / 1.18 Hz | 1.4 / 2.35 Hz |
| Hinge (bearing) axis | body x | body y (CAD frame) |
| Rigid-axis inertia vs. bare drone | 11x (pitch) | 2.6x (roll) |

Run the demos on the CAD models with `--cad`:

```bash
python scripts/run_tracking.py --model 3d --traj figure8 --cad
```

```bash
python scripts/run_planar.py --cad --controller lqr --push 1.0 --render
```

`--cad` in `run_tracking.py` also enables integral action (`ki`), which removes a small
steady offset caused by the CAD links' slightly off-axis centres of mass. Typical RMS
tracking error: 0.2–0.3 cm planar, 0.8–1.6 cm 3D. The LQR builds on the CAD planar model
and damps pushes completely. `lqr_2d.solve_dare` falls back to Riccati iteration because
`scipy.linalg.solve_discrete_are` returns a wrong solution for this badly conditioned
system.

**Bearing friction.** The CAD pendulum joints (`cad_pendulum.xml`) have viscous damping
(3e-4 N m s/rad) and Coulomb friction (1e-3 N m on joint1, 5e-4 N m on joint2). These are
estimates, not identified values: with the drone held still, a 30° release dies out in
about 10 s. To identify them, hold the drone, release the payload, and fit the decay
(exponential part → damping, linear part and final resting angle → Coulomb friction).
`simulation/friction.py` reads and overrides them at runtime (`set_pendulum_friction`),
e.g. for domain randomization. `lqr_2d.linearize` switches Coulomb friction off while
differencing, since a joint at rest would stick and look heavily damped. The original
models keep their viscous damping only.

**Check the hinge axis.** In the CAD frame the bearings rotate about body +y, so the
payload swings along body x. Confirm this matches the flight controller's body frame
before testing on hardware.

## Planar PPO training and evaluation

Run from the repository root after installing the project. With pip, activate your
virtual environment and run:

```bash
python scripts/train_hover.py --num-envs 8 --timesteps 1000000 --run-dir runs/hover_ppo
```

Use a new run directory for each training run. The policy and observation
normalization statistics are saved there.

Evaluate the trained policy:

```bash
python scripts/evaluate_hover.py runs/hover_ppo --episodes 10
```

Evaluate recovery from a 3 N push:

```bash
python scripts/evaluate_hover.py runs/hover_ppo --episodes 10 --push 3
```

Evaluation prints results/video and saves a JSON report in the run directory.
With uv, prefix these commands with `uv run`.
