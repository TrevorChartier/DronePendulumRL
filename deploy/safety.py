"""Safety checks for each control step.

    OK     normal control
    HOLD   outside the fence: the reference is frozen at the nearest point inside it
    ABORT  mocap stale/invalid or tilt beyond the abort limit: level the drone with
           PX4's attitude for `abort_grace_s`, then stop streaming so PX4's offboard-loss
           failsafe (COM_OBL_RC_ACT) takes over. The pilot can switch out at any time.
ABORT latches until the controller is disengaged (pilot leaves OFFBOARD).

Every trigger sets `reason` (a short tag) and `detail` (a sentence with the measured
value and the limit), which run.py shows to the operator and writes to the events log.
"""

import numpy as np

OK, HOLD, ABORT = "OK", "HOLD", "ABORT"
AXES = "xyz"


def tilt_angle(quat_wxyz):
    """Angle between body z and world z."""
    w, x, y, z = quat_wxyz
    bz_z = 1.0 - 2.0 * (x * x + y * y)
    return float(np.arccos(np.clip(bz_z, -1.0, 1.0)))


class Safety(object):
    def __init__(self, fence_min=(-1.0, -1.0, -0.3), fence_max=(1.0, 1.0, 0.8),
                 abort_tilt_deg=35.0, mocap_timeout_s=0.3, abort_grace_s=0.5):
        self.fence_min = np.asarray(fence_min, float)
        self.fence_max = np.asarray(fence_max, float)
        self.abort_tilt = np.deg2rad(abort_tilt_deg)
        self.mocap_timeout_s = float(mocap_timeout_s)
        self.abort_grace_s = float(abort_grace_s)
        self.reset()

    def reset(self):
        self.status = OK
        self.reason = ""
        self.detail = ""
        self.abort_t = None

    def mocap_problem(self, now, sample):
        """(reason, detail) if the mocap sample can't be used, else None."""
        if sample is None:
            return ("no mocap", "no pose received for the rigid body yet "
                    "(check the Streaming ID and that Motive is streaming)")
        age = now - sample["t"]
        if age > self.mocap_timeout_s:
            return ("mocap stale", "newest mocap pose is %.0f ms old (limit %.0f ms): "
                    "stream interrupted, WiFi dropout, or rigid body out of view"
                    % (1000 * age, 1000 * self.mocap_timeout_s))
        if not sample.get("valid", True):
            return ("rigid body lost", "Motive reports the rigid body as not tracked "
                    "(markers occluded or out of the cameras' view)")
        return None

    def check(self, now, sample, rel_pos=None):
        """Update the status. sample: latest mocap dict or None; rel_pos: position
        relative to the engage point."""
        if self.status == ABORT:
            return self.status
        problem = self.mocap_problem(now, sample)
        if problem:
            return self._abort(now, *problem)
        tilt = tilt_angle(sample["quat"])
        if tilt > self.abort_tilt:
            return self._abort(now, "tilt limit", "tilt is %.1f deg (limit %.1f deg)"
                               % (np.degrees(tilt), np.degrees(self.abort_tilt)))
        if rel_pos is not None:
            out = [("%s = %+.2f m, beyond %+.2f m" % (AXES[i], rel_pos[i], self.fence_min[i]))
                   for i in range(3) if rel_pos[i] < self.fence_min[i]]
            out += [("%s = %+.2f m, beyond %+.2f m" % (AXES[i], rel_pos[i], self.fence_max[i]))
                    for i in range(3) if rel_pos[i] > self.fence_max[i]]
            if out:
                self.status, self.reason = HOLD, "outside fence"
                self.detail = "outside the fence (relative to the engage point): " + "; ".join(out)
                return self.status
        self.status, self.reason, self.detail = OK, "", ""
        return self.status

    def clamp_to_fence(self, rel_pos):
        return np.clip(rel_pos, self.fence_min, self.fence_max)

    def stream_allowed(self, now):
        """False once an abort's grace period is over: stop sending setpoints."""
        return self.status != ABORT or now - self.abort_t < self.abort_grace_s

    def _abort(self, now, reason, detail):
        self.status, self.reason, self.detail, self.abort_t = ABORT, reason, detail, now
        return self.status
