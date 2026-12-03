"""Pendulum bearing friction: read, override and temporarily disable it.

The pendulum joints have two friction terms (set per joint in the MJCF):
  damping       viscous torque, -c * qdot              [N m s/rad]
  frictionloss  Coulomb (dry) friction, up to +-tau_f  [N m]
"""

from contextlib import contextmanager

import mujoco

PENDULUM_JOINTS = ("joint1", "joint2")


def _dof(model: mujoco.MjModel, joint: str) -> int:
    return int(model.jnt_dofadr[model.joint(joint).id])


def get_pendulum_friction(model: mujoco.MjModel) -> dict:
    """{joint: (damping, frictionloss)} for the pendulum joints."""
    return {j: (float(model.dof_damping[_dof(model, j)]),
                float(model.dof_frictionloss[_dof(model, j)])) for j in PENDULUM_JOINTS}


def set_pendulum_friction(model: mujoco.MjModel, damping=None, frictionloss=None) -> None:
    """Override pendulum friction in place.

    Each argument is a scalar (applied to both joints), a (joint1, joint2) pair, or
    None to leave it unchanged. Useful for system identification and for domain
    randomization during training.
    """
    for values, field in ((damping, model.dof_damping), (frictionloss, model.dof_frictionloss)):
        if values is None:
            continue
        if not hasattr(values, "__len__"):
            values = (values,) * len(PENDULUM_JOINTS)
        for joint, v in zip(PENDULUM_JOINTS, values):
            field[_dof(model, joint)] = float(v)


@contextmanager
def without_frictionloss(model: mujoco.MjModel):
    """Temporarily zero all Coulomb friction (e.g. for finite-difference linearization).

    Dry friction is not differentiable at zero velocity: a finite-difference step from
    rest would see the joint stick and report a huge spurious damping. Linear models
    should keep the viscous term and treat Coulomb friction as a disturbance.
    """
    saved = model.dof_frictionloss.copy()
    model.dof_frictionloss[:] = 0.0
    try:
        yield
    finally:
        model.dof_frictionloss[:] = saved
