"""Pendulum link angles from the link rigid bodies (Python 3.6+, numpy only).

Each link is its own Motive rigid body (LINK1, LINK2). A joint angle is the rotation of
a link relative to its parent (LINK1 relative to the drone, LINK2 relative to LINK1)
about the hinge axis, measured from a calibrated zero pose:

    R_rel(t)  = R_parent(t)^T R_child(t)
    R_rel0    = R_rel in the zero pose (drone level, links hanging still), see
                `calibrate`; identity if the rigid bodies were created in that pose
    Rot(t)    = R_rel(t) R_rel0^T          (the hinge rotation, in the parent frame)
    q         = twist of Rot(t) about the hinge axis
    wobble    = the rest of Rot(t) (rotation off the hinge axis), a diagnostic

The calibration means a link's rigid body can be created with any orientation; only
its zero pose matters. The hinge axis (`hinge_axis` in the config) is in the parent's
body frame. On the real drone the hinge bolts run nose to tail, so cage.json sets body
+x (FLU) and the payload swings sideways, in the body y-z plane. The team's URDF has the
hinges along +y, which is also the default here.

Angle signs follow the right-hand rule about the hinge axis. About +x, a positive angle
swings a hanging link's lower end toward +y (left); about +y, toward -x (backward).
q2 is relative to link 1, matching the simulator's relative joint angles.
"""

import collections

import numpy as np


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def relative(q_parent, q_child):
    """Child orientation in the parent's frame: q_parent^-1 * q_child."""
    return quat_normalize(quat_mul(quat_conj(q_parent), q_child))


def twist_angle(q, axis):
    """Swing-twist split of q about `axis`: (twist angle [rad], swing angle [rad])."""
    q = quat_normalize(q)
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    proj = (q[1:] @ a) * a
    twist = np.array([q[0], proj[0], proj[1], proj[2]])
    n = np.linalg.norm(twist)
    if n < 1e-12:                       # 180 deg swing: twist undefined
        return 0.0, np.pi
    twist /= n
    angle = 2.0 * np.arctan2(twist[1:] @ a, twist[0])
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    swing = quat_mul(q, quat_conj(twist))
    swing_angle = 2.0 * np.arccos(np.clip(abs(swing[0]), 0.0, 1.0))
    return float(angle), float(swing_angle)


def average_quat(quats):
    """Mean of nearby unit quaternions (sign-aligned, normalized sum)."""
    qs = np.array([quat_normalize(q) for q in quats])
    ref = qs[0]
    qs = np.array([q if q @ ref >= 0 else -q for q in qs])
    return quat_normalize(qs.sum(axis=0))


class LinkAngles(object):
    """Joint angles q1, q2 (and rates) from drone, LINK1 and LINK2 orientations."""

    def __init__(self, hinge_axis=(0.0, 1.0, 0.0), link1_zero=None, link2_zero=None,
                 rate_window=6):
        self.axis = np.asarray(hinge_axis, dtype=float)
        self.zero1 = quat_normalize(link1_zero) if link1_zero is not None else np.array([1.0, 0, 0, 0])
        self.zero2 = quat_normalize(link2_zero) if link2_zero is not None else np.array([1.0, 0, 0, 0])
        self._hist = collections.deque(maxlen=int(rate_window))

    def angles(self, q_drone, q_link1, q_link2):
        """(q1, q2, wobble1, wobble2) in radians.

        Link 2's hinge axis is defined in link 1's *aligned* frame (link 1's rigid-body
        frame rotated by its zero offset, so it coincides with the drone's axes when
        q1 = 0), not in link 1's raw rigid-body frame, which can point anywhere.
        """
        r1 = quat_mul(relative(q_drone, q_link1), quat_conj(self.zero1))
        link1_aligned = quat_mul(q_link1, quat_conj(self.zero1))
        r2 = quat_mul(relative(link1_aligned, q_link2), quat_conj(self.zero2))
        q1, w1 = twist_angle(r1, self.axis)
        q2, w2 = twist_angle(r2, self.axis)
        return q1, q2, w1, w2

    def update(self, t, q_drone, q_link1, q_link2):
        """Angles plus rates (least-squares slope of the last few samples)."""
        q1, q2, w1, w2 = self.angles(q_drone, q_link1, q_link2)
        if not self._hist or t > self._hist[-1][0]:
            self._hist.append((t, q1, q2))
        rates = np.zeros(2)
        if len(self._hist) >= 2:
            ts = np.array([h[0] for h in self._hist])
            qs = np.unwrap(np.array([[h[1], h[2]] for h in self._hist]), axis=0)
            tc = ts - ts.mean()
            den = float(tc @ tc)
            if den > 0:
                rates = tc @ (qs - qs.mean(axis=0)) / den
        return {"q": np.array([q1, q2]), "q_dot": rates, "wobble": np.array([w1, w2])}


def calibrate(samples_drone, samples_link1, samples_link2):
    """Zero-pose offsets from orientation samples taken with the links hanging still.

    Returns (link1_zero, link2_zero) as (w, x, y, z) lists for the config.
    """
    z1 = average_quat([relative(d, l1) for d, l1 in zip(samples_drone, samples_link1)])
    # link 2's zero is measured in link 1's aligned frame (see LinkAngles.angles)
    z2 = average_quat([relative(quat_mul(l1, quat_conj(z1)), l2)
                       for l1, l2 in zip(samples_link1, samples_link2)])
    return [float(v) for v in z1], [float(v) for v in z2]
