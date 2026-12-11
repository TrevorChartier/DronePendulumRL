"""Shared reference trajectories for the unified HW-LR benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RefPoint:
    pos: np.ndarray        # (3,) m
    vel: np.ndarray        # (3,) m/s
    acc: np.ndarray        # (3,) m/s^2
    jerk: np.ndarray       # (3,) m/s^3
    yaw: float = 0.0       # rad
    yaw_rate: float = 0.0  # rad/s


def _zeros() -> np.ndarray:
    return np.zeros(3, dtype=float)


class Trajectory:
    def sample(self, t: float) -> RefPoint:
        raise NotImplementedError

    def __call__(self, t: float) -> RefPoint:
        return self.sample(t)


class Hover(Trajectory):
    def __init__(self, point=(0.0, 0.0, 0.0), yaw: float = 0.0):
        self.point = np.asarray(point, dtype=float)
        self.yaw = float(yaw)

    def sample(self, t: float) -> RefPoint:
        return RefPoint(self.point.copy(), _zeros(), _zeros(), _zeros(), self.yaw, 0.0)


def _quintic_blend(tau: float) -> tuple[float, float, float, float]:
    tau = float(np.clip(tau, 0.0, 1.0))
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    dds = 60 * tau - 180 * tau**2 + 120 * tau**3
    ddds = 60 - 360 * tau + 360 * tau**2
    return s, ds, dds, ddds


class _RampedPhase:
    def __init__(self, omega: float, ramp_time: float):
        self.omega = float(omega)
        self.T = float(ramp_time)

    def __call__(self, t: float):
        w, T = self.omega, self.T
        if T <= 0.0:
            return w * t, w, 0.0, 0.0
        if t < T:
            tau = max(t, 0.0) / T
            s = w * T * (2.5 * tau**4 - 3 * tau**5 + tau**6)
            sig, dsig, ddsig, _ = _quintic_blend(tau)
            return s, w * sig, w * dsig / T, w * ddsig / T**2
        return w * T * 0.5 + w * (t - T), w, 0.0, 0.0


class _PhasedPath(Trajectory):
    def __init__(self, period: float, ramp_time: float, center=(0.0, 0.0, 0.0), yaw: float = 0.0):
        self.phase = _RampedPhase(2 * np.pi / period, ramp_time)
        self.offset = np.asarray(center, dtype=float)
        self.yaw = float(yaw)

    def _path(self, s: float):
        raise NotImplementedError

    def sample(self, t: float) -> RefPoint:
        s, sd, sdd, sddd = self.phase(t)
        p, dp, ddp, dddp = self._path(s)
        vel = dp * sd
        acc = ddp * sd**2 + dp * sdd
        jerk = dddp * sd**3 + 3 * ddp * sd * sdd + dp * sddd
        return RefPoint(self.offset + p, vel, acc, jerk, self.yaw, 0.0)


def _axis_vectors(axes) -> tuple[np.ndarray, np.ndarray]:
    a, b = axes
    e1, e2 = np.zeros(3), np.zeros(3)
    e1[a], e2[b] = 1.0, 1.0
    return e1, e2


class Circle(_PhasedPath):
    def __init__(self, radius=0.5, period=4.0, axes=(0, 1), ramp_time=2.0, **kw):
        super().__init__(period, ramp_time, **kw)
        self.r = float(radius)
        self.e1, self.e2 = _axis_vectors(axes)

    def _path(self, s):
        r, e1, e2 = self.r, self.e1, self.e2
        c, sn = np.cos(s), np.sin(s)
        return (
            r * ((c - 1) * e1 + sn * e2),
            r * (-sn * e1 + c * e2),
            r * (-c * e1 - sn * e2),
            r * (sn * e1 - c * e2),
        )


class Figure8(_PhasedPath):
    """p(s) = (0.5*width*sin(s), 0.5*height*sin(2s), 0)."""
    def __init__(self, width=1.0, height=0.5, period=5.0, axes=(0, 1), ramp_time=2.0, **kw):
        super().__init__(period, ramp_time, **kw)
        self.A, self.B = 0.5 * float(width), float(height)
        self.e1, self.e2 = _axis_vectors(axes)

    def _path(self, s):
        A, B, e1, e2 = self.A, self.B, self.e1, self.e2
        return (
            A * np.sin(s) * e1 + 0.5 * B * np.sin(2 * s) * e2,
            A * np.cos(s) * e1 + B * np.cos(2 * s) * e2,
            -A * np.sin(s) * e1 - 2 * B * np.sin(2 * s) * e2,
            -A * np.cos(s) * e1 - 4 * B * np.cos(2 * s) * e2,
        )


class MinJerkWaypoints(Trajectory):
    def __init__(self, waypoints, segment_time=2.0, start=(0.0, 0.0, 0.0), yaw=0.0):
        pts = [np.asarray(start, dtype=float)] + [np.asarray(w, dtype=float) for w in waypoints]
        self.points = pts
        self.T = float(segment_time)
        self.yaw = float(yaw)

    def sample(self, t: float) -> RefPoint:
        n_seg = len(self.points) - 1
        if n_seg == 0 or t >= n_seg * self.T:
            return RefPoint(self.points[-1].copy(), _zeros(), _zeros(), _zeros(), self.yaw, 0.0)
        k = int(max(t, 0.0) // self.T)
        p0, p1 = self.points[k], self.points[k + 1]
        s, ds, dds, ddds = _quintic_blend((t - k * self.T) / self.T)
        d, T = p1 - p0, self.T
        return RefPoint(p0 + s * d, d * ds / T, d * dds / T**2, d * ddds / T**3, self.yaw, 0.0)


def benchmark_figure8(yaw: float = 0.0) -> Figure8:
    return Figure8(width=1.0, height=0.5, period=5.0, ramp_time=2.0, yaw=yaw)


def benchmark_waypoints(yaw: float = 0.0) -> MinJerkWaypoints:
    return MinJerkWaypoints(
        waypoints=[(0.5, 0.0, 0.0), (0.5, 0.5, 0.3), (0.0, 0.0, 0.0)],
        segment_time=2.0,
        yaw=yaw,
    )
