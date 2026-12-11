# Reset the drone to before the 6 December tests

This puts the drone back to how we found it at about 20:48 on 6 December 2026, when it was
first plugged in over USB that evening. Percy's flights earlier that day came before this point.

| | Before | Now | Step |
|---|---|---|---|
| `voxl-camera-server`, `voxl-open-vins-server`, `voxl-mini-tof-server` | start at boot | disabled | 2 |
| WiFi | joins `George` | joins `AIMSnet` | 3 |
| Our flight code | not there | `/tmp/deploy_dev` | 4 (power-off deletes it) |
| PX4 flight logs | none for 2026-12-07 (UTC) | several (four when this was written) | optional |

We changed no PX4 parameters that day, so there are none to reset.

Run the `powershell` blocks on the laptop. They use USB, because step 3 takes the drone off AIMSnet.

## 1. Get ready

1. Land, disarm, and turn the kill switch on.
2. Plug the drone into the laptop by USB, with its battery connected.
3. Get the password for `George`. Setting up AIMSnet replaced it, and we have no copy.

Check that the drone is connected. You should see `b5603f06   device`:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" devices
```

Check that it's disarmed. You should see `arming_state: 1`. If not, stop here:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "timeout 5 px4-listener vehicle_status | grep arming_state"
```

## 2. Turn the three services back on

They start at the next boot:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "systemctl enable voxl-camera-server voxl-open-vins-server voxl-mini-tof-server"
```

## 3. Put WiFi back on George

Open a shell on the drone:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell
```

At the drone's prompt, type this with the real password, keeping the single quotes:

```
voxl-wifi station George 'the password'
```

It should print "Station Mode Setup Complete!". Then leave the drone's shell:

```
exit
```

## 4. Power-cycle

Use a full power cycle. After a `reboot` on 6 December, the drone got stuck and didn't start normally.

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "sync; poweroff"
```

1. Wait about 15 seconds, then unplug USB, then the battery.
2. Wait 10 seconds, then plug in the battery only.
3. Wait a full minute, then plug USB back in.

## 5. Check it

Services. You should see `enabled` three times:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "systemctl is-enabled voxl-camera-server voxl-open-vins-server voxl-mini-tof-server"
```

WiFi. You should see `station` and `George`:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "voxl-wifi getmode"
```

Flight code. You should see "No such file or directory":

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "ls /tmp/deploy_dev"
```

- The drone only connects if `George` is in range. It wasn't when we started that evening.
- `voxl-mini-tof-server` may keep restarting, and `voxl-camera-server` may crash. Both did before.

## What changes after the reset

- **Our controllers won't get mocap** until the drone is back on the Motive PC's network.
  `192.168.1.56` won't reach the drone either.
- **PX4 data can arrive late again**, by up to 2 s while `voxl-camera-server` was crashing.
  Before any autonomous flight, stop the services until the next boot:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "systemctl stop voxl-camera-server voxl-open-vins-server voxl-mini-tof-server"
```

## Optional: delete the flight logs

They do no harm, and **deleting them can't be undone**. Three are already in `runs/flights/`.
The fourth, `03_44_11.ulg` (a manual flight), is only on the drone, so copy it first:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" pull /data/px4/log/2026-12-07/03_44_11.ulg D:\F26\16831\Project\DronePendulumRL\runs\flights\
```

Once that says "1 file pulled", delete the four logs:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" shell "cd /data/px4/log/2026-12-07 && rm 03_28_52.ulg 03_44_11.ulg 03_47_02.ulg 04_04_37.ulg"
```

## Optional: Motive

This is on the Motive PC, not the drone. Transmission was Multicast when we started and is now
**Unicast**. Leave it on Unicast unless someone needs Multicast: our code and Percy's both use Unicast.

## Leave these alone: changes from 2 December

They were already in place before the 6 December tests:

| Setting | Originally | Since 2 December |
|---|---|---|
| `en_localhost_mavlink_udp` in `/etc/modalai/voxl-vision-hub.conf` | `false` | `true` (the flight code needs it) |
| `en_vio` in the same file | `true` | `false` |
| PX4 `NAV_RCL_ACT` (on RC loss) | 2, Return | 3, Land |
| PX4 `MPC_LAND_SPEED` | 1.2 m/s | 0.2 m/s |

The laptop's `drone_deploy` SSH key and the code folders in `/home/root/DronePendulumRL` also
date from before these tests. That folder includes Percy's code and logs, so don't delete it.

## What this can't restore

- Small values PX4 saves by itself, such as flight time and sensor calibration offsets.
- Anything someone else changed on the drone that we didn't see.
