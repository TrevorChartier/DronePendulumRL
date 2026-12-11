"""Reference trajectories, Python 3.6 port of drone_pendulum.controllers.trajectories.

Positions are relative to the point where the controller was engaged (z up). Each
trajectory returns a RefPoint with pos, vel, acc, jerk (3-vectors), yaw, yaw_rate.
tests/test_deploy.py checks these against the originals.
"""

import collections

import numpy as np

RefPoint = collections.namedtuple("RefPoint", "pos vel acc jerk yaw yaw_rate")


def _z():
    return np.zeros(3)


def _quintic_blend(tau):
    tau = float(np.clip(tau, 0.0, 1.0))
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    dds = 60 * tau - 180 * tau**2 + 120 * tau**3
    ddds = 60 - 360 * tau + 360 * tau**2
    return s, ds, dds, ddds


class Hover(object):
    def __init__(self, point=(0.0, 0.0, 0.0), yaw=0.0):
        self.point = np.asarray(point, dtype=float)
        self.yaw = float(yaw)

    def __call__(self, t):
        return RefPoint(self.point.copy(), _z(), _z(), _z(), self.yaw, 0.0)


class _RampedPhase(object):
    def __init__(self, omega, ramp_time):
        self.omega, self.T = float(omega), float(ramp_time)

    def __call__(self, t):
        w, T = self.omega, self.T
        if T <= 0.0:
            return w * t, w, 0.0, 0.0
        if t < T:
            tau = max(t, 0.0) / T
            s = w * T * (2.5 * tau**4 - 3 * tau**5 + tau**6)
            sig, dsig, ddsig, _ = _quintic_blend(tau)
            return s, w * sig, w * dsig / T, w * ddsig / T**2
        return w * T * 0.5 + w * (t - T), w, 0.0, 0.0


def _axes(axes):
    e1, e2 = np.zeros(3), np.zeros(3)
    e1[axes[0]], e2[axes[1]] = 1.0, 1.0
    return e1, e2


class _PhasedPath(object):
    def __init__(self, period, ramp_time, center=(0.0, 0.0, 0.0), yaw=0.0):
        if period <= 0:
            raise ValueError("period must be positive")
        self.phase = _RampedPhase(2 * np.pi / period, ramp_time)
        self.offset = np.asarray(center, dtype=float)
        self.yaw = float(yaw)

    def __call__(self, t):
        s, sd, sdd, sddd = self.phase(t)
        p, dp, ddp, dddp = self._path(s)
        return RefPoint(self.offset + p, dp * sd, ddp * sd**2 + dp * sdd,
                        dddp * sd**3 + 3 * ddp * sd * sdd + dp * sddd, self.yaw, 0.0)


class Circle(_PhasedPath):
    def __init__(self, radius=0.5, period=4.0, axes=(0, 1), ramp_time=2.0, **kw):
        super(Circle, self).__init__(period, ramp_time, **kw)
        self.r = float(radius)
        self.e1, self.e2 = _axes(axes)

    def _path(self, s):
        r, e1, e2 = self.r, self.e1, self.e2
        c, sn = np.cos(s), np.sin(s)
        return (r * ((c - 1) * e1 + sn * e2), r * (-sn * e1 + c * e2),
                r * (-c * e1 - sn * e2), r * (sn * e1 - c * e2))


class Figure8(_PhasedPath):
    def __init__(self, width=1.0, height=0.5, period=6.0, axes=(0, 1), ramp_time=2.0, **kw):
        super(Figure8, self).__init__(period, ramp_time, **kw)
        self.A, self.B = 0.5 * float(width), float(height)
        self.e1, self.e2 = _axes(axes)

    def _path(self, s):
        A, B, e1, e2 = self.A, self.B, self.e1, self.e2
        return (A * np.sin(s) * e1 + 0.5 * B * np.sin(2 * s) * e2,
                A * np.cos(s) * e1 + B * np.cos(2 * s) * e2,
                -A * np.sin(s) * e1 - 2 * B * np.sin(2 * s) * e2,
                -A * np.cos(s) * e1 - 4 * B * np.cos(2 * s) * e2)


class MinJerkWaypoints(object):
    def __init__(self, waypoints, segment_time=2.0, start=(0.0, 0.0, 0.0), yaw=0.0):
        self.points = [np.asarray(start, float)] + [np.asarray(w, float) for w in waypoints]
        if any(p.shape != (3,) for p in self.points):
            raise ValueError("waypoints must be 3D points")
        if segment_time <= 0:
            raise ValueError("segment_time must be positive")
        self.T, self.yaw = float(segment_time), float(yaw)

    def __call__(self, t):
        n = len(self.points) - 1
        if n == 0 or t >= n * self.T:
            return RefPoint(self.points[-1].copy(), _z(), _z(), _z(), self.yaw, 0.0)
        k = int(max(t, 0.0) // self.T)
        p0, p1 = self.points[k], self.points[k + 1]
        s, ds, dds, ddds = _quintic_blend((t - k * self.T) / self.T)
        d, T = p1 - p0, self.T
        return RefPoint(p0 + s * d, d * ds / T, d * dds / T**2, d * ddds / T**3, self.yaw, 0.0)


# `run --trajectory NAME`: sizes and speeds checked in simulation with the pendulum.
PRESETS = {
    "hover": {"name": "hover", "hold_s": 3.0},
    "circle": {"name": "circle", "radius": 0.4, "period": 8.0, "hold_s": 5.0, "ramp_time": 4.0},
    "figure8": {"name": "figure8", "width": 1.0, "height": 0.5, "period": 12.0, "hold_s": 5.0, "ramp_time": 4.0},
}


def extent(traj, seconds=60.0, dt=0.02):
    """(min corner, max corner, peak speed) of a trajectory, relative to the engage point."""
    refs = [traj(k * dt) for k in range(int(seconds / dt))]
    p = np.array([r.pos for r in refs])
    return p.min(axis=0), p.max(axis=0), max(float(np.linalg.norm(r.vel)) for r in refs)


def make(cfg):
    """Build a trajectory from the config's "trajectory" section."""
    name = cfg.get("name", "hover")
    ramp = float(cfg.get("ramp_time", 3.0))
    if name == "hover":
        return Hover()
    if name == "circle":
        return Circle(radius=cfg.get("radius", 0.3), period=cfg.get("period", 8.0), ramp_time=ramp)
    if name == "figure8":
        return Figure8(width=cfg.get("width", 0.6), height=cfg.get("height", 0.3),
                       period=cfg.get("period", 10.0), ramp_time=ramp)
    if name == "waypoints":
        return MinJerkWaypoints(cfg.get("waypoints", [[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                                segment_time=cfg.get("segment_time", 3.0))
    raise ValueError("unknown trajectory %r" % name)
