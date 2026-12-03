# Tuned CEM Point-Settling Evaluation (200 `startingConfigs` Cases)

Evaluated at **50 Hz** (`CONTROL_DT = 0.02 s`, 500 Hz `implicitfast` MuJoCo physics, physical proportional body-rate torque `rate_gain = 0.1`, CAD bearing friction) over an **8.0 s** horizon on all 200 held-out cases from `origin/startingConfigs` (`e96d10f539`).

Settling requires all three position errors `< 0.10 m` and `|roll|, |pitch|, |theta1|, |theta2| < 5.0°` continuously through the end of the 8 s episode. Hyperparameters were tuned strictly on 12 independent seeded resets (`50001–50012`) before running the 200 held-out cases.

## Overall Results (200 Held-Out Cases per Model)

| Model | Observation / Prediction | Tuned Variant | Settled | Mean Settle (s) | Median (s) | p90 (s) | p95 (s) | Max (s) | Mean Entry (s) | Median Closest Ratio | Crashes | NaN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **simple** | Full 14D state (`k=1`) | `h30_energy_mid_s2_u15` | **200/200** | **1.30** | 1.30 | 1.80 | 1.86 | 2.05 | 1.22 | 0.033 | 0 | 0 |
| **advanced3** | Drone-only 10D (`k=5`) -> drone + world energy | `h20_e_100_s2_u15` | **200/200** | **1.89** | 1.84 | 2.58 | 2.69 | 3.09 | 1.53 | 0.050 | 0 | 0 |
| **advanced2** | Drone-only 10D (`k=10`) -> drone + pendulum angles/rates | `h25_light_pend_s2_smooth` | **200/200** | **2.19** | 2.13 | 2.85 | 3.29 | 4.17 | 1.54 | 0.113 | 0 | 0 |
| **advanced** | Drone-only 10D (`k=5`) -> drone only | `h25_stiff_sm_s2_u15` | **200/200** | **2.56** | 2.45 | 3.66 | 4.30 | 4.92 | 1.42 | 0.131 | 0 | 0 |

## Tuned CEM Hyperparameters

| Model | Horizon (steps / s) | Samples × Iters | Noise | Elite Frac | `gamma` | `energy_weight` | `u` (XYZ) | `t` (slew) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **simple** | 30 (0.60 s) | 96 × 4 | 0.30 | 0.12 | 0.98 | 40 | `(90.0, 90.0, 37.5)` | `(0.08, 0.04, 0.04, 0.04)` |
| **advanced3** | 20 (0.40 s) | 96 × 4 | 0.30 | 0.12 | 0.98 | 100 | `(112.5, 112.5, 45.0)` | `(0.08, 0.04, 0.04, 0.04)` |
| **advanced2** | 25 (0.50 s) | 96 × 4 | 0.30 | 0.12 | 0.99 | 0 | `(75.0, 75.0, 30.0)` | `(0.16, 0.08, 0.08, 0.08)` |
| **advanced** | 25 (0.50 s) | 96 × 4 | 0.30 | 0.12 | 0.98 | 0 | `(180.0, 180.0, 67.5)` | `(0.15, 0.08, 0.08, 0.08)` |

## Visualizations

![Tuned CEM (SimpleModel) settling on case #13](cem_settling.gif)

![Tuned CEM (AdvancedModel3, sensorless) settling on case #13](cem_advanced3_settling.gif)

## Cached Artifacts
- `summary.json`: aggregated metrics, tuned configs, and checkpoint SHA-256 digests
- `cases.csv`: full 800-row per-case results (200 cases × 4 models)
- `selection.json`: Stage 1 and Stage 2 tuning metrics on seeds `50001–50012`
- `cem_settling.gif` & `cem_advanced3_settling.gif`: MuJoCo settling animations on `startingConfigs` case #13
