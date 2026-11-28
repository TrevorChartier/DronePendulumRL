"""Quadratic propeller model for the Starling 2 Max (D0012).

Thrust and reaction torque follow the dynamometer fit in
agent_assets/starling2max_prop_coeffs.md. RPM limits come from
agent_assets/D0012_Starling_2_Max.params (VOXL_ESC_RPM_MIN/MAX).

The sim uses an instantaneous map: desired thrust → implied ω → RPM clip
→ actual F = kT·ω². Controllers still command thrust in N; dynamics backends
call `thrust_commands_to_rotor_thrusts` before writing MuJoCo ctrl.
"""

from __future__ import annotations

import numpy as np

# Dynamometer coefficients (N/(rad/s)^2 and N·m/(rad/s)^2).
THRUST_COEFF: float = 3.964738e-6
TORQUE_COEFF: float = 5.38697e-8

# ESC RPM limits from D0012.
RPM_MIN: float = 2000.0
RPM_MAX: float = 12000.0

# Prop angular velocity limits (rad/s).
OMEGA_MIN: float = RPM_MIN * (2.0 * np.pi / 60.0)
OMEGA_MAX: float = RPM_MAX * (2.0 * np.pi / 60.0)

# Constant τ/F ratio for the k·ω² model (used as MJCF motor yaw gear).
YAW_GEAR_RATIO: float = TORQUE_COEFF / THRUST_COEFF

# PX4 motor thrust model factor (THR_MDL_FAC in D0012 params).
PX4_THR_MDL_FAC: float = 0.9

# First-order rotor-speed time constants from D0012 / Gazebo motor model (seconds).
MOTOR_TIME_CONSTANT_UP_S: float = 0.055
MOTOR_TIME_CONSTANT_DOWN_S: float = 0.085


def max_thrust_per_rotor() -> float:
    """Evaluate the thrust curve at maximum rotor speed.

    Returns
    -------
    float
        Maximum thrust per rotor in N.
    """
    return float(THRUST_COEFF * OMEGA_MAX**2)


def hover_thrust_per_rotor(mass: float, g: float = 9.81) -> float:
    """Divide the vehicle weight equally across four rotors.

    Parameters
    ----------
    mass : float
        Take-off mass in kg.
    g : float
        Gravity magnitude in m/s².

    Returns
    -------
    float
        Hover thrust per rotor in N.
    """
    return float(mass * g / 4.0)


def rpm_to_omega(rpm: np.ndarray) -> np.ndarray:
    """Convert propeller RPM to angular speed.

    Parameters
    ----------
    rpm : array-like, any shape
        Propeller speed in RPM.

    Returns
    -------
    numpy.ndarray or NumPy scalar
        Speed in rad/s with the input shape.
    """
    return np.asarray(rpm, dtype=float) * (2.0 * np.pi / 60.0)


def omega_to_rpm(omega: np.ndarray) -> np.ndarray:
    """Convert propeller angular speed to RPM.

    Parameters
    ----------
    omega : array-like, any shape
        Propeller speed in rad/s.

    Returns
    -------
    numpy.ndarray or NumPy scalar
        Speed in RPM with the input shape.
    """
    return np.asarray(omega, dtype=float) * (60.0 / (2.0 * np.pi))


def omega_to_thrust(omega: np.ndarray) -> np.ndarray:
    """Apply the quadratic propeller thrust curve.

    Parameters
    ----------
    omega : array-like, any shape
        Propeller speed in rad/s.

    Returns
    -------
    numpy.ndarray or NumPy scalar
        Thrust in N with the input shape.
    """
    omega = np.asarray(omega, dtype=float)
    return THRUST_COEFF * omega**2


def omega_to_torque(omega: np.ndarray) -> np.ndarray:
    """Apply the quadratic propeller reaction-torque curve.

    Parameters
    ----------
    omega : array-like, any shape
        Propeller speed in rad/s.

    Returns
    -------
    numpy.ndarray or NumPy scalar
        Torque magnitude in N·m with the input shape.
    """
    omega = np.asarray(omega, dtype=float)
    return TORQUE_COEFF * omega**2


def thrust_to_omega(thrust: np.ndarray) -> np.ndarray:
    """Invert the thrust curve and enforce rotor speed limits on positive commands.
    Nonpositive commands leave the motor off.

    Parameters
    ----------
    thrust : array-like, any shape
        Desired thrust in N.

    Returns
    -------
    numpy.ndarray
        Angular speed in rad/s with the input shape.
    """
    thrust = np.asarray(thrust, dtype=float)
    is_on = thrust > 0.0
    omega = np.zeros_like(thrust, dtype=float)
    omega[is_on] = np.sqrt(thrust[is_on] / THRUST_COEFF)
    omega[is_on] = np.clip(omega[is_on], OMEGA_MIN, OMEGA_MAX)
    return omega


def thrust_commands_to_rotor_thrusts(thrust_cmd: np.ndarray) -> np.ndarray:
    """Convert commanded thrust through the instantaneous rotor model, including its idle
    floor and upper speed limit.

    Parameters
    ----------
    thrust_cmd : numpy.ndarray, shape (4,) or (N, 4)
        Commanded per-rotor thrust in N.

    Returns
    -------
    numpy.ndarray
        Realized thrust in N with the input shape.
    """
    omega = thrust_to_omega(thrust_cmd)
    return omega_to_thrust(omega)


def normalized_thrust_to_signal(
    normalized_thrust: np.ndarray,
    k: float = PX4_THR_MDL_FAC,
) -> np.ndarray:
    """Invert the PX4 quadratic thrust model after sanitizing and clipping the input to [0,
    1].

    Parameters
    ----------
    normalized_thrust : array-like, any shape
        Normalized thrust, with NaN mapped to zero.
    k : float
        PX4 THR_MDL_FAC coefficient.

    Returns
    -------
    numpy.ndarray or NumPy scalar
        Normalized actuator signal in [0, 1] with the input shape.
    """
    thrust = np.asarray(normalized_thrust, dtype=float)
    thrust = np.nan_to_num(thrust, nan=0.0, posinf=1.0, neginf=0.0)
    thrust = np.clip(thrust, 0.0, 1.0)
    one_minus_k = 1.0 - k
    discriminant = one_minus_k**2 + 4.0 * k * thrust
    return (-one_minus_k + np.sqrt(discriminant)) / (2.0 * k)


def signal_to_rpm(signal: np.ndarray) -> np.ndarray:
    """Map the clipped actuator signal linearly across the ESC speed range.

    Parameters
    ----------
    signal : array-like, any shape
        Normalized actuator signal.

    Returns
    -------
    numpy.ndarray or NumPy scalar
        ESC speed command in RPM with the input shape.
    """
    u = np.clip(np.asarray(signal, dtype=float), 0.0, 1.0)
    return RPM_MIN + u * (RPM_MAX - RPM_MIN)


def px4_normalized_thrust_to_omega(
    normalized_thrust: np.ndarray,
    k: float = PX4_THR_MDL_FAC,
) -> np.ndarray:
    """Convert PX4 normalized thrust to rotor speed through the actuator signal and ESC RPM
    model.

    Parameters
    ----------
    normalized_thrust : numpy.ndarray, shape (4,) or (N, 4)
        Normalized thrust per rotor.
    k : float
        PX4 THR_MDL_FAC coefficient.

    Returns
    -------
    numpy.ndarray
        Angular speed in rad/s with the input shape.
    """
    signal = normalized_thrust_to_signal(normalized_thrust, k=k)
    rpm = signal_to_rpm(signal)
    return rpm_to_omega(rpm)


def first_order_motor_filter_step(
    previous_state: np.ndarray,
    commanded_state: np.ndarray,
    dt: float,
    time_constant_up: float = MOTOR_TIME_CONSTANT_UP_S,
    time_constant_down: float = MOTOR_TIME_CONSTANT_DOWN_S,
) -> np.ndarray:
    """Advance the asymmetric rotor-speed filter by one timestep. A nonpositive timestep
    leaves the speed unchanged.

    Parameters
    ----------
    previous_state : numpy.ndarray, broadcastable shape
        Previous filtered rotor speed in rad/s.
    commanded_state : numpy.ndarray, broadcastable shape
        Target rotor speed in rad/s.
    dt : float
        Elapsed time in s.
    time_constant_up : float
        Spin-up time constant in s.
    time_constant_down : float
        Spin-down time constant in s.

    Returns
    -------
    numpy.ndarray or NumPy scalar
        Updated rotor speed in rad/s with the broadcast shape, or a copy of
        previous_state for nonpositive dt.
    """
    if dt <= 0.0:
        return np.asarray(previous_state, dtype=float).copy()

    previous = np.asarray(previous_state, dtype=float)
    commanded = np.asarray(commanded_state, dtype=float)
    is_spinning_up = commanded > previous
    alpha_up = np.exp(-dt / time_constant_up)
    alpha_down = np.exp(-dt / time_constant_down)
    alpha = np.where(is_spinning_up, alpha_up, alpha_down)
    return alpha * previous + (1.0 - alpha) * commanded


def apply_first_order_motor_filter(
    commanded_omega: np.ndarray,
    times: np.ndarray,
    time_constant_up: float = MOTOR_TIME_CONSTANT_UP_S,
    time_constant_down: float = MOTOR_TIME_CONSTANT_DOWN_S,
    initial_omega: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the asymmetric rotor-speed filter along a timestamped series.

    Parameters
    ----------
    commanded_omega : numpy.ndarray, shape (N,) or (N, R)
        Target speeds in rad/s at N samples for one or R rotors.
    times : numpy.ndarray, shape (N,)
        Sample times in s.
    time_constant_up : float
        Spin-up time constant in s.
    time_constant_down : float
        Spin-down time constant in s.
    initial_omega : numpy.ndarray, shape (R,) or (1, R), or None
        Initial speed per rotor in rad/s, defaulting to zero.

    Returns
    -------
    numpy.ndarray
        Filtered speeds in rad/s with the shape of commanded_omega.
    """
    commanded = np.asarray(commanded_omega, dtype=float)
    sample_times = np.asarray(times, dtype=float)
    if commanded.shape[0] != sample_times.shape[0]:
        raise ValueError("commanded_omega and times must have the same length")
    if commanded.ndim == 1:
        commanded = commanded.reshape(-1, 1)

    filtered = np.empty_like(commanded)
    if initial_omega is None:
        state = np.zeros(commanded.shape[1], dtype=float)
    else:
        initial = np.asarray(initial_omega, dtype=float)
        state = initial.reshape(-1) if initial.ndim == 1 else initial[0].copy()
        if state.size != commanded.shape[1]:
            raise ValueError("initial_omega must have one value per rotor")

    filtered[0] = state
    for index in range(1, commanded.shape[0]):
        dt = float(sample_times[index] - sample_times[index - 1])
        state = first_order_motor_filter_step(
            state,
            commanded[index],
            dt,
            time_constant_up=time_constant_up,
            time_constant_down=time_constant_down,
        )
        filtered[index] = state

    if np.asarray(commanded_omega, dtype=float).ndim == 1:
        return filtered[:, 0]
    return filtered


def px4_normalized_thrust_to_rotor_thrusts(
    normalized_thrust: np.ndarray,
    k: float = PX4_THR_MDL_FAC,
) -> np.ndarray:
    """Convert PX4 motor commands to physical thrust using the actuator signal, ESC, and
    propeller models.

    Parameters
    ----------
    normalized_thrust : numpy.ndarray, shape (4,) or (N, 4)
        Normalized thrust per rotor.
    k : float
        PX4 THR_MDL_FAC coefficient.

    Returns
    -------
    numpy.ndarray
        Per-rotor thrust in N with the input shape.
    """
    return omega_to_thrust(px4_normalized_thrust_to_omega(normalized_thrust, k=k))


def px4_normalized_thrust_to_rotor_thrusts_with_dynamics(
    normalized_thrust: np.ndarray,
    times: np.ndarray,
    k: float = PX4_THR_MDL_FAC,
    time_constant_up: float = MOTOR_TIME_CONSTANT_UP_S,
    time_constant_down: float = MOTOR_TIME_CONSTANT_DOWN_S,
    initial_omega: np.ndarray | None = None,
) -> np.ndarray:
    """Convert PX4 motor commands to thrust after filtering the rotor speed over time.

    Parameters
    ----------
    normalized_thrust : numpy.ndarray, shape (N, 4)
        Per-rotor normalized thrust over N samples.
    times : numpy.ndarray, shape (N,)
        Sample times in s.
    k : float
        PX4 THR_MDL_FAC coefficient.
    time_constant_up : float
        Spin-up time constant in s.
    time_constant_down : float
        Spin-down time constant in s.
    initial_omega : numpy.ndarray, shape (4,) or (1, 4), or None
        Initial rotor speeds in rad/s, defaulting to zero.

    Returns
    -------
    numpy.ndarray, shape (N, 4)
        Filtered per-rotor thrust in N.
    """
    target_omega = px4_normalized_thrust_to_omega(normalized_thrust, k=k)
    filtered_omega = apply_first_order_motor_filter(
        target_omega,
        times,
        time_constant_up=time_constant_up,
        time_constant_down=time_constant_down,
        initial_omega=initial_omega,
    )
    return omega_to_thrust(filtered_omega)
