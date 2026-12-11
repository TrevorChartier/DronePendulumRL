# Real-drone flights, 6-7 December 2026

VOXL 2 quadrotor (PX4 v1.14) with the double-pendulum payload, 935 g in all. OptiTrack mocap was
streamed to the drone over WiFi. Code: `deploy/` at commit `4084b05`.

Each flight was flown by the pilot: taking off, switching to autonomous (OFFBOARD), and taking back manual.
None of them had a safety abort.

| Folder | Controller | Path | Time in autonomous |
|---|---|---|---|
| `2026-12-06_geometric` | geometric | hover | 5 stretches, 7-12 s each |
| `2026-12-06_figure8` | geometric | figure-8 | 39 s |
| `2026-12-06_ppo_figure8` | PPO (`obs_v3_lr`) | figure-8 | 97 s |
| `2026-12-07_mpc_hover` | MPC | hover | 24 s and 31 s |
| `2026-12-07_mpc_figure8` | MPC | figure-8 | 76 s |
| `2026-12-07_ppo_hover` | PPO (`obs_v3_lr`) | hover | 4 stretches of 7-9 s, and one of 3 s |

The figure-8 is 1.0 m along Motive x by 0.5 m along y, 12 s per lap, reaching 0.37 m/s.

## Results

Errors are from mocap against the reference, measured from 5 s after each switch to autonomous.

| | Sideways rms | Sideways max | Height rms | Heading change |
|---|---|---|---|---|
| Hover, geometric | 1.2-8.0 cm | 1.6-9.1 cm | 1.1-2.8 cm | under 1 deg |
| Hover, MPC | **1.6-1.9 cm** | **3.0-3.8 cm** | **0.3-0.5 cm** | under 0.5 deg |
| Hover, PPO | 5.9-10.2 cm | 7.7-11.2 cm | 3.6-5.4 cm | 9-19 deg |
| Figure-8, geometric | 8.8 cm | 15.8 cm | 1.6 cm | 0.7 deg |
| Figure-8, MPC | **3.2 cm** | **7.6 cm** | **0.5 cm** | 0.8 deg |
| Figure-8, PPO | 9.1 cm | 19.0 cm | 5.5 cm | 91 deg |

Hover ranges span the separate stretches in autonomous. The geometric and PPO stretches were short,
so their hover numbers cover only 2-7 s each.

**The conditions weren't the same for all three:**
- The MPC flew on the drone's 5 GHz WiFi. The others flew on 2.4 GHz, where mocap sometimes arrived
  up to 100 ms late.
- The geometric flights were before the fix that stopped mocap poses arriving up to 60 ms late.
- The PPO holds no fixed heading and can't cancel a steady push. It settled 5-7 cm toward -x,
  3-8 cm toward -y and 4-5 cm high.

## Files in each folder

- `deploy_*.csv`: the controller's log at 50 Hz: state, reference, commands, and the age of mocap and PX4 data.
- `deploy_*_events.txt`: engage, disengage and safety events.
- `flight.txt`: the controller's console output.
- `*.ulg`: PX4's own flight log (stored with Git LFS).
- `cage.json`: the config it flew with.
- `*.png`: plots, where made.

One more PX4 log, `2026-12-07/03_44_11.ulg` (a manual flight), is still only on the drone.
