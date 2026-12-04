"""Simulated 6-axis IMU (3-axis gyroscope + 3-axis accelerometer).

Generates a known "true" roll/pitch trajectory and the noisy sensor readings
an IMU would produce while following it. Because the truth is known, any
attitude filter can be scored against it.

Conventions
-----------
- Angles in radians; roll = phi (about x), pitch = theta (about y), yaw = 0.
- Body axes: x forward, y right, z down is NOT used here; instead the
  accelerometer at rest reads +g on z when level, so that:
      roll  = atan2(ay, az)
      pitch = atan2(-ax, sqrt(ay^2 + az^2))
- Accelerometer measures specific force (gravity seen from the body frame
  plus any linear acceleration), in m/s^2.
- Gyroscope measures body angular rates p, q, r in rad/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.80665  # standard gravity, m/s^2


@dataclass
class SimConfig:
    duration_s: float = 60.0
    dt: float = 0.01                      # 100 Hz
    roll_amp_deg: float = 30.0            # amplitude of the true roll motion
    pitch_amp_deg: float = 20.0           # amplitude of the true pitch motion
    gyro_noise_std: float = 0.01          # rad/s, white noise
    gyro_bias: tuple[float, float, float] = (0.02, -0.015, 0.01)  # rad/s, constant
    accel_noise_std: float = 0.3          # m/s^2, white noise
    disturbance_amp: float = 2.0          # m/s^2, linear-acceleration bursts
    seed: int = 42


@dataclass
class SimData:
    t: np.ndarray           # (N,) time, s
    gyro: np.ndarray        # (N, 3) measured body rates p, q, r, rad/s
    accel: np.ndarray       # (N, 3) measured specific force ax, ay, az, m/s^2
    roll_true: np.ndarray   # (N,) rad
    pitch_true: np.ndarray  # (N,) rad
    dt: float


def true_attitude(t: np.ndarray, cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """Smooth reference motion: two sine waves at different frequencies."""
    roll = np.deg2rad(cfg.roll_amp_deg) * np.sin(2 * np.pi * 0.10 * t)
    pitch = np.deg2rad(cfg.pitch_amp_deg) * np.sin(2 * np.pi * 0.07 * t + 0.5)
    return roll, pitch


def simulate(cfg: SimConfig | None = None) -> SimData:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)

    n = int(round(cfg.duration_s / cfg.dt))
    t = np.arange(n) * cfg.dt
    roll, pitch = true_attitude(t, cfg)

    # Euler-angle rates (yaw is held at zero, so yaw rate = 0).
    roll_rate = np.gradient(roll, cfg.dt)
    pitch_rate = np.gradient(pitch, cfg.dt)

    # Convert Euler rates to body rates (exact for yaw rate = 0):
    #   p = roll_rate
    #   q = pitch_rate * cos(roll)
    #   r = -pitch_rate * sin(roll)
    p = roll_rate
    q = pitch_rate * np.cos(roll)
    r = -pitch_rate * np.sin(roll)
    gyro_true = np.column_stack([p, q, r])

    # Gravity as seen in the body frame.
    accel_true = G * np.column_stack([
        -np.sin(pitch),
        np.sin(roll) * np.cos(pitch),
        np.cos(roll) * np.cos(pitch),
    ])

    # Short bursts of linear acceleration (e.g. manoeuvres, vibration).
    # These fool an accelerometer-only angle estimate.
    disturbance = np.zeros_like(accel_true)
    if cfg.disturbance_amp > 0:
        burst = (np.sin(2 * np.pi * 0.05 * t) > 0.9).astype(float)
        disturbance[:, 0] = cfg.disturbance_amp * burst * np.sin(2 * np.pi * 1.5 * t)
        disturbance[:, 1] = cfg.disturbance_amp * burst * np.cos(2 * np.pi * 1.1 * t)

    gyro = (gyro_true
            + np.asarray(cfg.gyro_bias)
            + rng.normal(0.0, cfg.gyro_noise_std, size=gyro_true.shape))
    accel = (accel_true
             + disturbance
             + rng.normal(0.0, cfg.accel_noise_std, size=accel_true.shape))

    return SimData(t=t, gyro=gyro, accel=accel,
                   roll_true=roll, pitch_true=pitch, dt=cfg.dt)


def ideal_config(**overrides) -> SimConfig:
    """A noise-free, bias-free, disturbance-free configuration for unit tests."""
    base = dict(gyro_noise_std=0.0, gyro_bias=(0.0, 0.0, 0.0),
                accel_noise_std=0.0, disturbance_amp=0.0)
    base.update(overrides)
    return SimConfig(**base)
