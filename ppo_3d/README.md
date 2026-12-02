# PPO stabilization of the drone + double pendulum

PPO policies that damp a passive double pendulum hanging under a Starling 2 Max class
quadrotor, compared with a PD baseline. MuJoCo + Stable-Baselines3. Self-contained (does not
import the rest of this repo).

**Use v7.** It damps about 1.5 to 2× faster than PD, never crashed in evaluation, and
matches the best PD on figure-8 tracking.

<p><img src="media/v7_vs_pd_hard_start.gif" width="640"><br>
<img src="media/v7_vs_pd_figure8.gif" width="640"><br>
<sub>Left: v7. Right: PD that is given the true mass. Top: hard start (θ1 = 50°, θ2 = +120°, from rest), m2 = 100 g. Bottom: Rian's figure 8, m2 = 200 g (unseen in training); green = reference, orange = flown trail.</sub></p>

## Model

| | |
|---|---|
| Geometry | Percy's SolidWorks export (`mbrl` branch). Rotors placed from the mesh at x = ±0.13, y = ±0.095 m |
| Masses | drone 600 g, link 1 164.6 g (100 mm, includes m1), link 2 67 g (75 mm), m2 point mass at link-2 tip |
| Pendulum | two parallel hinges about body +Y. Viscous and Coulomb joint friction (Rian's estimates) |
| Propulsion | Starling D0012: kT = 3.96e-6, 2000–12000 RPM, motor τ 55 ms up / 85 ms down |
| Flight stack | policy at 50 Hz → collective thrust + body rates → PX4-like rate PI loop → mixer → rotors. Physics at 500 Hz |

v4 onward uses the team spec: **15 N max thrust** (0.6 per-rotor cap, 3.76 N), body rates
**±100 / ±100 / ±60 °/s**, starts at 5 m with Percy's ranges (roll/pitch ±30°, any yaw,
±1 m/s, θ1 ±50°, θ2 ±120°, ±60 °/s).

Domain randomization: m2 49–150 g (never observed), body masses ±10%, per-rotor thrust 0.9 to 1.08×,
motor τ, rate-loop gains ±30%, joint friction 0 to 2× nominal, 0–60 ms latency, sensor noise.

## PD baseline

A cascaded PD tracker that ignores the pendulum. Each step, given the reference position,
velocity and acceleration (p_ref, v_ref, a_ref):

```
a_des  = -2.5 (p - p_ref) - 2.5 (v - v_ref) + a_ref + g      # P, D, feedforward, gravity
thrust = m * a_des · z_body                                   # clipped to 0..15 N
rates  = 6 * (z_body × a_des/|a_des|) in body frame            # tilt toward a_des, yaw rate 0
```

Two variants: **PD (nominal)** uses the nominal mass (m2 = 100 g), which is what you'd deploy.
**PD (true)** is given each episode's true mass including m2, its best case. There's no
integral term. "Setpoints only" means v_ref = a_ref = 0 (just a moving position).

## Versions

| | Spec | Key change | Steps |
|---|---|---|---|
| v1 | old* | first PPO. Links 38/19 g + separate m1 79 g. P-only rate loop | 30M |
| v2 | old* | Percy's masses (link 1 164.6 g incl. m1, link 2 67 g) | 30M |
| v3 | old* | adds a rate-loop integral term (fixes crashes from rotor thrust imbalance) | 30M |
| v4 | team | new spec + 15 N cap. Trains 50% hover / 50% random figure 8, circle and waypoint paths. Full reference (p, v, a) in the observation | 40M |
| v5 | team | no 3 m episode cutoff, position error clipped to 2 m, reward that pulls it home from far away, more velocity tracking | 60M |
| v6 | team | adds a 0.25 s / 0.5 s reference preview, swing measured relative to the acceleration-tilted hang direction, near-rest path starts | 60M |
| **v7** | team | **residual RL**: applied action = PD(nominal) + 0.5 × policy, with the PD action in the observation | 40M |

*Old spec: 25 N max thrust, ±344 °/s rates, starts near hover with up to ±69° pendulum angles.
v1–v3 results aren't comparable with v4+.

All versions use the same PPO settings: 32 parallel envs, 2×256 tanh MLP, n_steps 512, batch 4096, 5 epochs, γ 0.99, lr 3e-4.

## Results (v4–v7, team spec)

**Percy's 200 starting configs** (`assets/starting_configs.csv`). 10 s, the target is the start
position, and only floor contact counts as a crash. Settle = both links stay within 5° of vertical.

| Median settle (floor crashes, all 600 runs) | m2 = 49 g | 100 g | 150 g |
|---|---|---|---|
| v4 | 2.56 s (33) | 2.58 s | 2.66 s |
| v5 | 2.49 s (4) | 2.39 s | 2.35 s |
| v6 | 2.90 s (23) | 2.94 s | 2.98 s |
| **v7** | **1.92 s (0)** | **1.86 s** | **1.78 s** |
| PD (nominal) | 3.13 s (0) | 2.84 s | 2.62 s |
| PD (true) | 3.24 s (0) | 2.84 s | 2.56 s |

All 200 configs reach Percy's "settled in last second" criterion for v7 and both PDs.

**Rian's figure 8** (`Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0)`, starting at rest).
RMS tracking error after 3 s, full reference:

| RMS error (max swing) | m2 = 0 g* | 50 g | 100 g | 150 g | 200 g* |
|---|---|---|---|---|---|
| v4 | 27.5 cm | 26.8 | 26.5 | 26.7 | 27.3 |
| v5 | 30.0 | 24.3 | 20.5 | 18.9 | 19.8 |
| v6 | 31.3 | 24.6 | 19.4 | 16.2 | 15.4 |
| **v7** | **12.6 (14.8°)** | **10.6** | **9.5 (15.7°)** | **9.6** | **10.6 (16.5°)** |
| PD (nominal) | 39.0 | 18.8 | 10.7 | 28.2 | 49.1 |
| PD (true) | 10.5 (13.8°) | 10.5 | 10.6 (14.4°) | 10.6 | 10.6 (15.0°) |

*Outside the training range. With setpoints only, every controller lags about 41 to 67 cm (v7 44 cm, PD 46 to 67 cm).

**Hard start** (θ1 = 50°, θ2 = +120°, from rest), settle time:

| | 0 g | 50 g | 100 g | 150 g | 200 g |
|---|---|---|---|---|---|
| v5 | 2.18 s | 2.16 | 2.22 | 1.86 | 1.92 |
| **v7** | **2.22** | 2.30 | **1.58** | **1.62** | **1.88** |
| PD (true) | 3.38 | 4.20 | 3.86 | 3.50 | 3.10 |

Full numbers for each version are in `versions/v*/eval4.json`.

**Videos** (v# on the left, PD with true mass on the right):
[v7 hard start 0 g](media/v7_vs_pd_hard_start_0g.mp4) ·
[v7 hard start 200 g](media/v7_vs_pd_hard_start_200g.mp4) ·
[v7 figure 8 100 g](media/v7_vs_pd_figure8_100g.mp4) ·
[v5 hard start 100 g](media/v5_vs_pd_hard_start_100g.mp4) ·
[v5 figure 8 100 g](media/v5_vs_pd_figure8_100g.mp4) ·
[v3 hard start, old spec](media/v3_hard_start_100g.mp4)

## Deploying v7

`versions/v7/policy.npz` is numpy-only (`NumpyPolicy` in `export_policy.py`) and matches SB3 to about 1e-7.
Observation layout and action conversion: `dp/env4.py` (`build_obs4`, `action_to_setpoint`, `pd_action`)
and the docstring of `export_policy4.py`. Applied action = clip(PD + 0.5 × policy). Thrust = 7.5 (a0 + 1) N,
rates = a[1:] × [100, 100, 60] °/s in FLU (PX4 FRD: p, −q, −r).

## Usage

```bash
uv sync
OMP_NUM_THREADS=1 PYTHONPATH=. uv run python train.py --env v4 --env-kwargs "$(cat versions/v7/env_kwargs.json)" --name v8
DP_MODEL=versions/v7/model.xml PYTHONPATH=. uv run python evaluate4.py --version v7 --no-video
DP_MODEL=versions/v7/model.xml MUJOCO_GL=egl PYTHONPATH=. uv run python compare_videos.py --version v7
```

## Caveats

- The PD has no integral term. A full PID would close much of the gap to PD (true) at off-nominal m2.
- Rian's reported figure-8 error came from his own sim and controller. It hasn't been checked against this 15 N cap and these rate limits.
- The drone mass is a round 0.6 kg CAD override, and the rotor order and spin directions haven't been checked against the real ESC layout.
