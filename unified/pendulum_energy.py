"""World-frame two-link pendulum swing energy for the calibrated HW-LR model.

In drone_pendulum_hw_lr.xml:
  - Both hinges rotate about body +X (swings left-right in body Y-Z).
  - At joint angle alpha = theta1 (or theta1 + theta2), the link unit vector in body FLU is:
        d_body(alpha) = [0, +sin(alpha), -cos(alpha)]
  - World +Z expressed in body FLU (for R = Rz(yaw) Ry(pitch) Rx(roll)) is:
        z_body = R^T e_z = [-sin(pitch), cos(pitch)*sin(roll), cos(pitch)*cos(roll)]
  - Therefore the vertical projection of link unit vector d_body onto world +Z is:
        dz(alpha) = d_body . z_body = cos(pitch) * (sin(roll)*sin(alpha) - cos(roll)*cos(alpha))
                  = -cos(pitch) * cos(roll + alpha)
  - Potential energy above hanging straight down (dz = -1):
        V = g1 * (1 + dz1) + g2 * (1 + dz2)
  - Rotational kinetic energy in the swing plane (about body +X, adding body roll rate p):
        w1 = p + omega1,  w2 = w1 + omega2
        T = 0.5 * (A * w1^2 + B * w2^2) + C * cos(theta2) * w1 * w2
  - Link 2 composite mass includes the nominal m2 = 24 g tip payload at distance 0.075 m.
"""

from __future__ import annotations

from functools import lru_cache
from xml.etree import ElementTree

import torch

from unified.sim import HW_LR_XML, NOM_M2


@lru_cache(None)
def energy_coefficients(m2_tip: float = NOM_M2) -> tuple[float, float, float, float, float]:
    """Compute planar double-pendulum inertia & gravity coefficients from HW_LR_XML."""
    root = ElementTree.parse(HW_LR_XML)
    b1 = root.find(".//body[@name='link1']")
    b2 = root.find(".//body[@name='link2']")
    in1 = b1.find("inertial")
    in2 = b2.find("inertial")

    m1 = float(in1.get("mass"))
    m2_arm = float(in2.get("mass"))
    l1 = -float(b2.get("pos").split()[1])       # 0.100 m
    l2 = 0.075                                   # tip distance from pivot2
    c1 = -float(in1.get("pos").split()[1])       # 0.06122 m
    c2_arm = -float(in2.get("pos").split()[1])   # 0.0375 m
    # Hinge axis in link local frame is local +Z -> 3rd diagonal element of fullinertia
    i1_com = float(in1.get("fullinertia").split()[2])
    i2_arm_com = float(in2.get("fullinertia").split()[2])

    # Composite link 2 = lower arm + m2 tip sphere (r = 0.012 m)
    m2_tot = m2_arm + float(m2_tip)
    c2 = (m2_arm * c2_arm + float(m2_tip) * l2) / m2_tot
    i2_tip_com = 0.4 * float(m2_tip) * (0.012 ** 2)
    # Parallel-axis about pivot2 for composite link 2
    i2_piv2 = (i2_arm_com + m2_arm * c2_arm ** 2) + (i2_tip_com + float(m2_tip) * l2 ** 2)

    a = i1_com + m1 * c1 ** 2 + m2_tot * l1 ** 2
    b = i2_piv2
    coupling = m2_tot * l1 * c2
    g1 = 9.81 * (m1 * c1 + m2_tot * l1)
    g2 = 9.81 * (m2_tot * c2)
    return a, b, coupling, g1, g2


def swing_energy(state: torch.Tensor) -> torch.Tensor:
    """Kinetic + gravitational swing energy above world-vertical hanging rest [J].

    Expects 14-D state:
      [roll, pitch, cos_yaw, sin_yaw, vx, vy, vz, p, q, r, theta1, theta2, omega1, omega2]
    """
    a, b, coupling, g1, g2 = energy_coefficients()
    roll = state[..., 0]
    pitch = state[..., 1]
    roll_rate = state[..., 7]
    theta1 = state[..., 10]
    theta2 = state[..., 11]
    rel_w1 = state[..., 12]
    rel_w2 = state[..., 13]

    w1 = roll_rate + rel_w1
    w2 = w1 + rel_w2
    kinetic = 0.5 * (a * w1.square() + b * w2.square()) + coupling * theta2.cos() * w1 * w2

    # dz = d_body . z_body = -cos(pitch) * cos(roll + alpha)
    cos_p = pitch.cos()
    alpha2 = theta1 + theta2
    dz1 = -cos_p * (roll + theta1).cos()
    dz2 = -cos_p * (roll + alpha2).cos()
    potential = g1 * (1.0 + dz1).clamp_min(0.0) + g2 * (1.0 + dz2).clamp_min(0.0)
    return kinetic + potential
