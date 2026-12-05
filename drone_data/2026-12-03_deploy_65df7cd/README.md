# Drone Flight Data — 2026-12-03 (`deploy-geometric` @ `65df7cd`)

Pulled from VOXL 2 drone (`adb` device `b5603f06`) on 2026-12-05.

## Source & Provenance

- **Deploy code:** branch `deploy-geometric`, commit `65df7cd` (see `DEPLOYED_FROM.txt`)
- **On-drone deploy logs:** `/home/root/DronePendulumRL_deploy_65df7cd/runs/deploy/`
- **On-drone PX4 log:** `/data/px4/log/2026-12-03/01_35_28.ulg`

## Files

### `deploy/`
- **`record_20261203_013244.csv`** (1,338,026 bytes, 2,979 rows, `0.00–59.96 s`, UTC start `2026-12-03 01:32:44`)
  - Disarmed throughout (`armed = 0`); no mocap packets received (`valid_mocap = 0`, `vision_sent = 0`).
  - No corresponding PX4 ULog (PX4 logs on arm).
- **`record_20261203_013436.csv`** (1,640,919 bytes, 3,728 rows, `0.00–89.99 s`, UTC start `2026-12-03 01:34:36`)
  - Armed from `t = 51.41 s` (`~01:35:27 UTC`) through the end of the recording (`t = 89.99 s`, `~01:36:06 UTC`, 2,002 armed rows); `valid_mocap = 0`, `vision_sent = 0`.

### `px4/`
- **`01_35_28.ulg`** (81,206,752 bytes, UTC `2026-12-03 01:35:28` – `~01:43`)
  - PX4 flight log started immediately when the drone armed during `record_20261203_013436.csv` and continued through the remainder of that flight.
