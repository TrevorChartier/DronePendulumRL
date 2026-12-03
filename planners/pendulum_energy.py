"""World-frame two-link pendulum swing energy above hanging rest."""
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree


@lru_cache(None)
def energy_coefficients():
    """Read CAD masses, hinge-axis inertias, and in-plane dimensions in SI units."""
    path = Path(__file__).resolve().parents[1] / "src/drone_pendulum/simulation/assets/cad_pendulum.xml"
    root = ElementTree.parse(path)
    first = root.find(".//body[@name='link1']/inertial")
    second_body = root.find(".//body[@name='link2']")
    second = second_body.find("inertial")
    m1, m2 = float(first.get("mass")), float(second.get("mass"))
    l1 = -float(second_body.get("pos").split()[1])
    c1, c2 = (-float(link.get("pos").split()[1]) for link in (first, second))
    i1, i2 = (float(link.get("fullinertia").split()[2]) for link in (first, second))
    return (i1 + m1*c1**2 + m2*l1**2, i2 + m2*c2**2, m2*l1*c2,
            9.81*(m1*c1 + m2*l1), 9.81*m2*c2)


def swing_energy(state):
    """Kinetic plus gravitational energy above world-vertical hanging rest, in joules.

    Uses the drone's 3D attitude (roll, pitch) to project each link direction onto world
    vertical and adds the drone's body pitch rate ``q`` to the relative hinge rates so
    tilting the drone with the pendulum cannot disguise swing energy.
    """
    a, b, coupling, g1, g2 = energy_coefficients()
    roll, pitch = state[..., 0], state[..., 1]
    if state.shape[-1] >= 14:
        pitch_rate = state[..., 8]
        theta1, theta2, rel_w1, rel_w2 = state[..., 10:14].unbind(-1)
    else:
        pitch_rate = 0.0
        theta1, theta2, rel_w1, rel_w2 = state[..., 7:11].unbind(-1)

    # World-frame swing-plane angular velocities (both hinges rotate about body +Y).
    w1 = pitch_rate + rel_w1
    w2 = w1 + rel_w2
    kinetic = 0.5 * (a * w1.square() + b * w2.square()) + coupling * theta2.cos() * w1 * w2

    # Link unit vectors in body frame are [-sin(alpha), 0, -cos(alpha)].
    # World +Z expressed in body frame (ZYX Euler) is [-sin(pitch), cos(pitch)*sin(roll), cos(pitch)*cos(roll)].
    sin_p = pitch.sin()
    cos_p_cos_r = pitch.cos() * roll.cos()
    alpha2 = theta1 + theta2
    dz1 = sin_p * theta1.sin() - cos_p_cos_r * theta1.cos()
    dz2 = sin_p * alpha2.sin() - cos_p_cos_r * alpha2.cos()
    potential = g1 * (1.0 + dz1).clamp_min(0.0) + g2 * (1.0 + dz2).clamp_min(0.0)
    return kinetic + potential
