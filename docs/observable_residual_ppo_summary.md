# Observable Residual PPO — Hardware Calibration, Training & Live Flight Summary

**Branch:** `ObservableResidualPPO`  
**Platform:** ModalAI Starling 2 Max (VOXL 2 `M0054`, SKU `MRB-D0012-4-V2-C29-T9-M28-X0`) carrying a passive double pendulum with **no pendulum sensors** (drone-only state + IMU history).

---

## 1. Hardware Calibration

Calibrated directly from scale measurements, PX4 ULog (`01_35_28.ulg`, 22,076 airborne samples flown with `m2 = 24 g`), live manual flight telemetry (`HIGHRES_IMU`), and a hand-held bearing drop test:

| Parameter | Value | Source |
|---|---|---|
| Bare drone + battery | `468 g + 207 g = 675 g` | Scale |
| Pendulum assembly (`m2 = 24 g`) | `262 g` (`link1 = 169.15 g`, `link2 = 68.85 g`, `m2 = 24 g`) | Scale + CAD mass split |
| Total takeoff mass | `935–937 g` | Scale / sum |
| Thrust constant `KT_REAL` | `4.262052e-6 N/(rad/s)^2` (`0.43 N` RMSE, battery-sag invariant `15.0 V → 12.6 V`) | PX4 ULog ESC RPM fit |
| PX4 thrust curve | `THR_MDL_FAC = 0.90`, `VOXL_ESC_RPM = 2000..12000`, `MPC_THR_MAX = 0.60` (`17.3 N`) | PX4 ULog params |
| Hover throttle (`9.17 N`) | `0.275` (`px4_rpm` model; `0.505` at `15 N`) | Calibrated `thrust_N → thrust_sp` |
| In-flight `HIGHRES_IMU` accel noise | `[0.53, 0.23, 0.18]` to `[0.72, 0.22, 0.33] m/s^2` (body FLU) | Dec 3 ULog + Dec 6 manual flight |
| Real bearing friction | **`~0.65×` CAD nominal** (`dof_damping = 1.95e-4 N·m·s/rad`, `dof_frictionloss = [6.5e-4, 3.25e-4] N·m`) | Drop test: `θ1 = 45°, θ2 = 0°` → `< ±1°` in `~25 s` |
| Physical pendulum swing plane | **Left ↔ Right (body Y–Z, hinge along body X)** | Verified on physical rig (CAD `model.xml` was fwd–back X–Z) |

---

## 2. Policy Architecture & Evolution

All observable policies share the same **259-dim yaw-invariant body-FLU observation** (`ppo_3d/dp/obs_env.py`, mirrored in pure NumPy in `deploy/ppo_controller.py`):
- **15-step history × 16 dims** (`0.30 s` at `50 Hz`): `[v_body, g_body, gyro_flu, acc_flu, a_prev]`
- **19-dim tracking/preview context**: `[R^T e_pos, R^T e_vel, R^T a_ref, R^T ahead_0.25s, R^T ahead_0.50s, a_PD]`
- **Residual action**: `a_applied = clip(a_PD + 0.5 * pi(obs), -1, 1)` → `[thrust_N, wx, wy, wz]`
- **Actor network**: `2 × 256` tanh MLP exported to `.npz` (~527 KB), Python 3.6 + NumPy only.

| Version | Training Method | Model / Friction | Key Result |
|---|---|---|---|
| `obs_v1_dagger` | 10-round DAgger (`1.6M` steps) from privileged `v7` teacher + auxiliary pendulum estimator (`1.9° / 3.3°` MAE) | Forward–back (`drone_pendulum_hw.xml`), `1.0×` CAD friction | Initial drone-only student |
| `obs_v2_asym_ppo` | Asymmetric PPO (`4.4M` steps; critic sees true pendulum state, actor sees 259-dim drone-only obs) | Forward–back (`drone_pendulum_hw.xml`), `1.0×` CAD friction | `0/200` crashes, `2.32 s` med settle on fwd–back sim; first live autonomous flights (`115.8 s` total, `0` aborts/overruns), which exposed the physical left–right axis mismatch |
| **`obs_v3_lr`** | **Asymmetric PPO (`2.85M` steps, `24.5 min`)** warm-started from exact 90°-permuted `obs_v2_asym_ppo` | **Left–right (`drone_pendulum_hw_lr.xml`)**, low-friction DR (`0.2–1.2×` CAD, `0.65×` eval), `m2 ∈ [0, 60 g]` | **`0/200` crashes, `200/200` settled, `2.88 s` med settle** (`2×` faster than PD, `3×` faster than `obs_v2` on left–right rig) |

---

## 3. Simulation & Closed-Loop SIL Benchmarks (`drone_pendulum_hw_lr.xml`, `m2 = 24 g`)

### 200 Starting Configs (`ppo_3d/assets/starting_configs.csv`)

| Policy | Clean (`0.65×` friction) | VOXL IMU Noise (`0.65×` friction) | Zero Friction (`0.00×`) |
|---|---|---|---|
| `obs_v2_asym_ppo` (old fwd–back) | `0/200` cr · `0/200` settled · `8.83 s` med · `4.53°` tail | `8.85 s` med · `4.47°` tail | `0/200` cr · `330.9` ret |
| `pd_hw` (baseline) | `0/200` cr · `174/200` settled · `5.88 s` med · `0.11°` tail | `6.00 s` med · `1.23°` tail | `0/200` cr · `412.1` ret |
| `obs_v3_lr/policy_best.npz` | `0/200` cr · `200/200` settled · `3.00 s` med · `0.17°` tail | `3.12 s` med · `1.24°` tail | `0/200` cr · `492.0` ret |
| **`obs_v3_lr/policy.npz` (deployed)** | **`0/200` cr · `200/200` settled · `2.88 s` med · `0.09°` tail** | **`2.98 s` med · `1.00°` tail** | **`0/200` cr · `527.2` ret** |

### Closed-Loop MuJoCo SIL via Exact `deploy/core.py`
Tested with `DeployCore` + `ObservablePPOController` + `StateEstimator` + `px4_rpm` thrust mapping + real flight initial states (24 diverse states from manual flight) + `45°/+90°` initial swing + measured VOXL 2 IMU noise `[0.53, 0.23, 0.18] m/s^2`:
- **`0.65×` friction:** `0/24` crashes, `0/24` aborts, `3.89 s` med settle (`p90 4.85 s`), `7.5 cm` final pos, `0.92°` final swing, `0.277` med throttle.
- **Hard start (`50°/+120°`, `0.65×` friction):** `0` crashes, `4.32 s` settle, `1.89°` final swing, `8.4 cm` pos.
- **`0.00×` zero friction:** `0/24` crashes, `0/24` aborts.

---

## 4. VOXL 2 Deployment Stack & Flight-Day Fixes

Integrated into `deploy/` (strictly **Python 3.6.9 + NumPy 1.19.5** compatible):
- **`deploy/ppo_controller.py`**: Pure-NumPy `ObservablePPOController` matching `obs_env.py` to `< 1e-6`.
- **`deploy/px4_link.py`**: Subscribed to `HIGHRES_IMU` (MAVLink ID `105`) for body-FLU specific force (`acc_px4_imu`).
- **`deploy/core.py` & `deploy/config.py`**: Added `controller.type = "ppo"`, `thrust_model = "px4_rpm"`, trajectory lookahead (`0.25 s` / `0.50 s`), and continuous idle history-buffer warming before OFFBOARD engage.
- **`deploy/run.py`**: Forces `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` before importing NumPy (prevents 10× OpenBLAS thread-thrashing slowdown on ARM); logs `imu_age, acc_fx, acc_fy, acc_fz` in `record()`.
- **`deploy/cage.json`**:
  - OptiTrack Motive **Unicast** (`"multicast": false`), `rigid_body_id = 73`, `up_axis = "z"`, **`yaw_offset_deg = 180.0`** (verified via backward-translation + right-tilt tests against PX4 IMU roll/pitch and gravity vector on all 3 axes).
  - `mass_kg = 0.935`, `hover_throttle = 0.275`, `max_throttle = 0.60`, `thrust_model = "px4_rpm"`, `policy_path = "deploy/policies/obs_v3_lr.npz"`.

### Critical Operational Findings on VOXL 2
1. **Wi-Fi interference:** 2.4 GHz Wi-Fi suffered `300–1,495 ms` RC-transmitter stalls. Switching to a dedicated **5 GHz WPA2-Personal** hotspot (`5240 MHz` Ch 48, `434 MBit/s` — note Ubuntu 18.04 `wpa_supplicant` 2.6 rejects WPA2/WPA3 transition mode) with `iw dev wlan0 set power_save off` and Motive **Unicast** cut mocap latency to **`1.2–8.2 ms` median**.
2. **CPU pinning & VIO:** Stopping unused VIO services (`systemctl stop voxl-open-vins-server voxl-camera-server`, kept enabled for next boot) and pinning the loop to big Cortex-A77 cores **`taskset -c 4-6`** (avoiding core 7 which `voxl-cpu-monitor` can offline) improved loop timing from `19.2 ms` (96 overruns on LITTLE cores) to **`2.06 ms` mean (`487 Hz`), `0` overruns**.

```bash
# Pre-flight prep on VOXL 2
systemctl stop voxl-open-vins-server voxl-camera-server
iw dev wlan0 set power_save off

# Launch live controller (never arms or switches modes; waits for RC OFFBOARD)
cd /home/root/DronePendulumRL/DronePendulumRL_deploy_65df7cd
taskset -c 4-6 python3 -m deploy.run run --config deploy/cage.json --send --no-forward-mocap
```

---

## 5. Live Autonomous Flight Results (Dec 6, 2026)

Both policies flew autonomously in the OptiTrack cage with **zero aborts, zero fence holds, and zero loop overruns**:

| Flight | Policy | Engagements | Total OFFBOARD Time | Step Timing (VOXL 2) | Mocap Latency | Key Observations |
|---|---|---:|---:|---|---|---|
| Flight 1 (`deploy_20261206_224146.csv`) | `obs_v2_asym_ppo` (fwd–back) | 5 (longest `50.5 s`) | `115.8 s` | `2.09 ms` (`479 Hz`), `0` overruns | `6.4 ms` med | Stable hover (`med_thr = 0.274`), Z error `+2.7 cm`, exposed physical left–right pendulum orientation |
| Flight 2 (`deploy_20261206_233446.csv`) | **`obs_v3_lr` (left–right, `0.65×` fric)** | **10** | **`40.5 s`** | **`2.06 ms` (`487 Hz`), `0` overruns** | **`1.2–8.2 ms` med** (`6.5–12.5 ms` p95) | Active left–right roll damping (`wx std` dropped up to `3×` in `< 6 s`, e.g., `0.31 → 0.10 rad/s` in Seg 10), `med_thr = 0.274–0.281` |

---

## 6. Key Files Added / Modified on This Branch

- `ppo_3d/assets/drone_pendulum_hw.xml` & `ppo_3d/assets/drone_pendulum_hw_lr.xml` — hardware-calibrated MuJoCo models (fwd–back and true left–right pendulum)
- `ppo_3d/dp/obs_env.py` — 259-dim observable hardware env with IMU noise DR, calibrated thrust curve, and low-friction DR
- `ppo_3d/train_dagger.py`, `ppo_3d/train_asym_ppo.py`, `ppo_3d/train_asym_ppo_lr.py` — DAgger + Asymmetric PPO training pipelines
- `ppo_3d/evaluate_obs.py`, `ppo_3d/deploy_obs_policy.py` — evaluation & pure-NumPy deployment parity verification
- `ppo_3d/versions/obs_v1_dagger/`, `obs_v2_asym_ppo/`, `obs_v3_lr/` — trained checkpoints and metadata
- `deploy/ppo_controller.py`, `deploy/policies/obs_v2_asym_ppo.npz`, `deploy/policies/obs_v3_lr.npz`, `deploy/core.py`, `deploy/config.py`, `deploy/px4_link.py`, `deploy/run.py`, `deploy/cage.json` — VOXL 2 real-time deployment stack
