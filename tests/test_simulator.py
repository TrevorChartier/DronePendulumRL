
"""Basic tests for the drone-pendulum simulator."""

from pathlib import Path

import numpy as np

from drone_pendulum.envs.registration import STARLING_MODEL_PATH
from drone_pendulum.simulation.friction import get_pendulum_friction, set_pendulum_friction
from drone_pendulum.simulation.ideal_rate_simulator import IdealRateSimulator
from drone_pendulum.simulation.simulator import DronePendulumSimulator


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "drone_pendulum"
    / "simulation"
    / "assets"
    / "drone_pendulum.xml"
)


def test_simulator_initialization():
    """Check that the model loads, the drone has mass, and the hinges have the expected
    axes.

    Returns
    -------
    None
        Raises an assertion on failure.
    """
    simulator = DronePendulumSimulator(str(MODEL_PATH))

    assert simulator.model is not None
    assert simulator.data is not None
    assert simulator.drone_model.total_mass > 0
    for name in ("joint1", "joint2"):
        assert np.allclose(simulator.model.joint(name).axis, [0, 0, 1])
        assert np.allclose(simulator.data.joint(name).xaxis, [0, 1, 0])


def test_state_retrieval():
    """Check that physical state entries have the expected keys and shapes and contain
    finite values.

    Returns
    -------
    None
        Raises an assertion on failure.
    """
    simulator = DronePendulumSimulator(str(MODEL_PATH))

    state = simulator.get_state()

    expected_shapes = {
        "drone_position": (3,),
        "drone_orientation": (4,),
        "drone_linear_velocity": (3,),
        "drone_angular_velocity": (3,),
        "joint_positions": (2,),
        "joint_velocities": (2,),
    }

    assert state.keys() == expected_shapes.keys()

    for key, shape in expected_shapes.items():
        assert state[key].shape == shape
        assert np.all(np.isfinite(state[key]))


def test_simulation_step():
    """Check that applying an action advances the expected number of physics steps.

    Returns
    -------
    None
        Raises an assertion on failure.
    """
    simulator = DronePendulumSimulator(str(MODEL_PATH))

    initial_time = simulator.data.time

    action = np.zeros(4)
    n_substeps = 10

    simulator.step(action, n_substeps=n_substeps)

    expected_time = initial_time + (
        n_substeps * simulator.model.opt.timestep
    )

    assert np.isclose(simulator.data.time, expected_time)

    state = simulator.get_state()

    for value in state.values():
        assert np.all(np.isfinite(value))


def test_simulation_reset():
    """Check that reset clears simulation time and velocity and leaves finite state.

    Returns
    -------
    None
        Raises an assertion on failure.
    """
    simulator = DronePendulumSimulator(str(MODEL_PATH))

    simulator.step(np.zeros(4), n_substeps=10)
    simulator.reset()

    assert simulator.data.time == 0.0
    assert np.allclose(simulator.data.qvel, 0.0)

    state = simulator.get_state()

    for value in state.values():
        assert np.all(np.isfinite(value))


def test_state_is_independent_of_simulator():
    """Check that editing a returned state array leaves the simulator state intact.

    Returns
    -------
    None
        Raises an assertion on failure.
    """
    simulator = DronePendulumSimulator(str(MODEL_PATH))

    state = simulator.get_state()
    original_position = simulator.drone_model.get_drone_position()

    state["drone_position"][:] = 100.0

    assert np.allclose(
        simulator.drone_model.get_drone_position(),
        original_position,
    )


def test_starling_scene_matches_cad_model_physics_options():
    """Starling scene should use 500 Hz implicitfast integration and CAD bearing friction."""
    sim = IdealRateSimulator(str(STARLING_MODEL_PATH), drone_body_name="starling2max")
    assert np.isclose(sim.model.opt.timestep, 0.002)
    assert sim.model.opt.density == 0.0
    assert sim.model.opt.viscosity == 0.0
    friction = get_pendulum_friction(sim.model)
    assert np.allclose(friction["joint1"], (0.0003, 0.001))
    assert np.allclose(friction["joint2"], (0.0003, 0.0005))


def test_ideal_rate_simulator_uses_physical_torque_and_preserves_pendulum_inertia():
    """Rate commands must apply physical torque without teleporting pendulum angular momentum."""
    sim = IdealRateSimulator(str(STARLING_MODEL_PATH), drone_body_name="starling2max")
    set_pendulum_friction(sim.model, damping=0.0, frictionloss=0.0)
    sim.reset()
    qpos_start = sim.model.jnt_qposadr[sim.drone_model.drone_free_id]
    sim.data.qpos[qpos_start + 2] = 2.0
    sim.drone_model.set_pendulum_state(np.deg2rad([20.0, 0.0]), np.zeros(2))
    hover_thrust = sim.drone_model.total_mass * -sim.model.opt.gravity[2]

    # Hover with zero commanded rates for 2 s: drone should stay near 2 m without sinking
    # and without artificial energy blow-up.
    for _ in range(1000):
        sim.step(np.array([hover_thrust, 0.0, 0.0, 0.0]))
    z_end = sim.drone_model.get_drone_position()[2]
    assert abs(z_end - 2.0) < 0.05

    # Stepping pitch rate from rest must not instantaneously teleport the drone or pendulum rate.
    sim.reset()
    sim.data.qpos[qpos_start + 2] = 2.0
    sim.drone_model.set_pendulum_state(np.zeros(2), np.zeros(2))
    sim.step(np.array([hover_thrust, 0.0, 1.5, 0.0]), n_substeps=1)
    drone_q = sim.drone_model.get_drone_angular_velocity("body")[1]
    rel_w1 = sim.drone_model.get_joint_velocities()[0]
    assert 0.0 < drone_q < 0.5
    assert abs(drone_q + rel_w1) < 0.05  # world link-1 angular velocity starts near 0

