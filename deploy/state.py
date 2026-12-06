"""Controller state from motion capture (and PX4's gyro).

Position and attitude come from mocap. Velocity is the least-squares slope of the last
few mocap positions (a short window keeps the lag small). Body rates come from PX4's
gyro when it is fresh, otherwise from the change in mocap attitude.
"""

import collections

import numpy as np


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def body_rates_from_quats(q_prev, q_now, dt):
    """Body angular velocity (FLU) taking q_prev to q_now in dt seconds."""
    q_prev = np.asarray(q_prev, float)
    dq = _quat_mul(q_prev * np.array([1, -1, -1, -1]), np.asarray(q_now, float))
    if dq[0] < 0:
        dq = -dq
    s = np.linalg.norm(dq[1:])
    if s < 1e-12:
        return np.zeros(3)
    angle = 2.0 * np.arctan2(s, dq[0])
    return dq[1:] / s * angle / dt


class StateEstimator(object):
    def __init__(self, velocity_window=6, gyro_timeout_s=0.05):
        self.window = int(velocity_window)
        self.gyro_timeout_s = float(gyro_timeout_s)
        self.reset()

    def reset(self):
        self._hist = collections.deque(maxlen=self.window)
        self._last_frame = None
        self._prev_quat = None
        self._prev_t = None
        self._mocap_rates = np.zeros(3)
        self.rate_source = None

    def update(self, sample, gyro_flu=None, gyro_t=None, now=None):
        """sample: dict(t, frame, pos, quat) from NatNetClient.get().

        Returns dict(t, pos, vel, quat, omega) or None before the first sample.
        """
        if sample is None:
            return None
        if sample["frame"] != self._last_frame:
            self._last_frame = sample["frame"]
            self._hist.append((sample["t"], np.asarray(sample["pos"], float)))
            if self._prev_quat is not None and sample["t"] > self._prev_t:
                self._mocap_rates = body_rates_from_quats(self._prev_quat, sample["quat"],
                                                          sample["t"] - self._prev_t)
            self._prev_quat, self._prev_t = np.asarray(sample["quat"], float), sample["t"]
        vel = np.zeros(3)
        if len(self._hist) >= 2:
            ts = np.array([h[0] for h in self._hist])
            ps = np.array([h[1] for h in self._hist])
            tc = ts - ts.mean()
            den = float(tc @ tc)
            if den > 0:
                vel = tc @ (ps - ps.mean(axis=0)) / den
        now = sample["t"] if now is None else now
        if gyro_flu is not None and gyro_t is not None and now - gyro_t < self.gyro_timeout_s:
            omega, self.rate_source = np.asarray(gyro_flu, float), "px4"
        else:
            omega, self.rate_source = self._mocap_rates, "mocap"
        return {"t": sample["t"], "pos": np.asarray(sample["pos"], float), "vel": vel,
                "quat": np.asarray(sample["quat"], float), "omega": omega}
