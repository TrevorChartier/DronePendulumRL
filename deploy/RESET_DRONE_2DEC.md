# Reset the drone to its 2 December settings

This puts the drone's settings back to how we left them at the end of 2 December 2026.
To go back to before we changed anything that day, also do part B.

Compared on 7 December, using the PX4 parameters saved in the flight logs and the drone's own files:

| Setting | Before our 2 Dec changes | End of 2 Dec | Now (7 Dec) | Part |
|---|---|---|---|---|
| `voxl-camera-server`, `voxl-open-vins-server`, `voxl-mini-tof-server` | start at boot | start at boot | disabled | A |
| WiFi | a `10.173.x.x` network | AIMSnet | AIMSnet | - |
| `en_localhost_mavlink_udp` | `false` | `true` | `true` | B |
| `en_vio` | `true` | `false` | `false` | B |
| `NAV_RCL_ACT` (on RC loss) | 2, Return | 3, Land | 3, Land | B |
| `MPC_LAND_SPEED` | 1.2 m/s | 0.2 m/s | 0.2 m/s | B |
| RC and level calibration | old | old | redone 6 Dec | C |

- We only recorded `voxl-open-vins-server` as running on 2 December. The other two were set to
  start at boot when we next checked, on 6 December.
- No other PX4 parameter differs between the 2 December flight log and the latest one, apart from
  PX4's own flight counters.

Run the `powershell` blocks on the laptop, connected to AIMSnet. If WiFi doesn't work, plug in USB
and replace `ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56` with
`& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell`.

## Before you start

Land, disarm, and turn the kill switch on. This should print `arming_state: 1`. If not, stop:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "timeout 5 px4-listener vehicle_status | grep arming_state"
```

## A. Back to the end of 2 December

Turn the three services back on. They start at the next boot:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "systemctl enable voxl-camera-server voxl-open-vins-server voxl-mini-tof-server"
```

Leave WiFi as it is. Skip to "Restart and check" unless you also want B or C.

## B. Optional: back to before our 2 December changes

**Our flight code, and Percy's, won't work after this.** It can't reach PX4 with
`en_localhost_mavlink_udp` off. On RC loss the drone would also try to fly home instead of landing.

Restore the original `voxl-vision-hub` settings from the backup on the drone. The two settings
above are the only differences:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "cp -p /etc/modalai/voxl-vision-hub.conf.bak_20261202_201630 /etc/modalai/voxl-vision-hub.conf"
```

Restore the two PX4 parameters:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "px4-param set NAV_RCL_ACT 2; px4-param set MPC_LAND_SPEED 1.2; px4-param save"
```

We don't have the name of the `10.173.x.x` WiFi network. If you know it, set it last: open a shell on
the drone over USB and run `voxl-wifi station <name> '<password>'`.

To undo part B:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "sed -i -e '/en_localhost_mavlink_udp.*:/s/false,/true,/' -e '/en_vio.*:/s/true,/false,/' /etc/modalai/voxl-vision-hub.conf; px4-param set NAV_RCL_ACT 3; px4-param set MPC_LAND_SPEED 0.2; px4-param save; grep -nE 'en_(vio|localhost_mavlink_udp).*(true|false),' /etc/modalai/voxl-vision-hub.conf"
```

It should end by showing `en_localhost_mavlink_udp` as `true` and `en_vio` as `false`. Then restart the drone.

## C. Not recommended: the old RC and level calibration

Someone recalibrated these on 6 December, at about 15:03-15:08, before our tests. **Keep the new
calibration unless you know it's wrong.** All of the 6-7 December evening flights used it, and so did
the mocap alignment in `cage.json`. Going back tilts PX4's idea of level by about 0.8 degrees.

| Parameter | 2 Dec | Now |
|---|---|---|
| `SENS_BOARD_X_OFF` | 0.77406 | 0.15 |
| `SENS_BOARD_Y_OFF` | 0.95062 | 0.5 |
| `RC1_TRIM` | 1500 | 1502 |
| `RC2_TRIM` | 1500 | 1505 |
| `RC4_TRIM` | 1500 | 1492 |
| `RC4_DZ` | 10 | 25 |

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "px4-param set SENS_BOARD_X_OFF 0.77406; px4-param set SENS_BOARD_Y_OFF 0.95062; px4-param set RC1_TRIM 1500; px4-param set RC2_TRIM 1500; px4-param set RC4_TRIM 1500; px4-param set RC4_DZ 10; px4-param save"
```

## Restart and check

Shut down. This also deletes our flight code in `/tmp`:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "sync; poweroff"
```

Wait 15 seconds, then unplug USB if it's connected, then the battery. Wait 10 seconds, plug in a
charged battery, and give it a full minute to start.

Services. You should see `enabled` three times:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "systemctl is-enabled voxl-camera-server voxl-open-vins-server voxl-mini-tof-server"
```

PX4 and `voxl-vision-hub` settings. Compare them with the table at the top:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "px4-param show NAV_RCL_ACT | grep NAV_RCL; px4-param show MPC_LAND_SPEED | grep MPC_LAND; grep -nE 'en_(vio|localhost_mavlink_udp).*(true|false),' /etc/modalai/voxl-vision-hub.conf"
```

If you did part B or C, fly a short manual test before anything autonomous.

## After part A

PX4 data can arrive late while the three services run. Before an autonomous flight, stop them until
the next boot:

```powershell
ssh -i $HOME\.ssh\drone_deploy root@192.168.1.56 "systemctl stop voxl-camera-server voxl-open-vins-server voxl-mini-tof-server"
```

## Left alone

These instructions don't touch flight logs, the code in `/home/root/DronePendulumRL` (which includes
Percy's), or the laptop's SSH key on the drone.
