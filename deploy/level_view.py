"""Live PX4 level indicator, for creating the mocap rigid body with the drone level.

Run on the drone (Python 3.6+), from the repository root:
    python3 -m deploy.level_view [seconds]

Prints PX4's roll, pitch and total tilt 5 times a second, from its calibrated IMU.
Read-only: it only listens to PX4's attitude.
"""

import sys
import time

import numpy as np

from deploy import config as C
from deploy.px4_link import PX4Link


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
    p = C.load("deploy/cage.json")["px4"]
    link = PX4Link(p["url"], expect_system=p["expect_system"],
                   expect_component=p["expect_component"]).connect(timeout=8)
    print("PX4 level indicator (Ctrl+C to stop). Hold the drone until it says LEVEL,")
    print("nose along Motive +X, then create the rigid body in Motive.\n")
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < secs:
            a = link.get_attitude()
            if a is None:
                line = "waiting for PX4 attitude..."
            else:
                r, pt = np.degrees(a["rpy_frd"][:2])
                tilt = np.degrees(np.arccos(np.clip(np.cos(a["rpy_frd"][0]) * np.cos(a["rpy_frd"][1]), -1, 1)))
                hint = []
                if abs(r) >= 1.0:   # PX4 roll > 0: right side down, so lower the left
                    hint.append("lower the %s side" % ("left" if r > 0 else "right"))
                if abs(pt) >= 1.0:
                    hint.append("lower the %s" % ("nose" if pt > 0 else "tail"))
                state = ">>> LEVEL <<<" if tilt < 1.0 else ("close" if tilt < 2.5 else "not level")
                line = "roll %+5.1f  pitch %+5.1f  tilt %4.1f deg   %-13s %s" % (r, pt, tilt, state, ", ".join(hint))
            sys.stdout.write("\r" + line.ljust(100))
            sys.stdout.flush()
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print()


if __name__ == "__main__":
    main()
