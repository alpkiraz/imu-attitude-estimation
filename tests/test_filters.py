"""Tests for YOUR filters. They fail until you write src/filters.py."""

import numpy as np

from src.filters import accel_angles, complementary_filter
from src.imu_sim import ideal_config, simulate
from src.metrics import rmse_deg


# ---- Task 1: accel_angles -------------------------------------------------

def test_accel_angles_exact_without_noise():
    d = simulate(ideal_config())
    roll, pitch = accel_angles(d.accel)
    assert np.allclose(roll, d.roll_true, atol=1e-9)
    assert np.allclose(pitch, d.pitch_true, atol=1e-9)


def test_accel_angles_level_and_tilted():
    level = np.array([[0.0, 0.0, 9.81]])
    roll, pitch = accel_angles(level)
    assert np.allclose([roll[0], pitch[0]], [0.0, 0.0])

    # Rolled right by 90 degrees: gravity appears on +y.
    rolled = np.array([[0.0, 9.81, 0.0]])
    roll, _ = accel_angles(rolled)
    assert np.isclose(roll[0], np.pi / 2)


# ---- Task 2: complementary_filter ----------------------------------------

def test_complementary_beats_each_sensor_alone():
    d = simulate()  # noisy, biased, with disturbances
    roll_acc, pitch_acc = accel_angles(d.accel)
    roll_gyro = np.cumsum(d.gyro[:, 0]) * d.dt  # naive gyro integration
    roll_cf, pitch_cf = complementary_filter(d.gyro, d.accel, d.dt)

    cf = rmse_deg(roll_cf, d.roll_true)
    assert cf < rmse_deg(roll_acc, d.roll_true)
    assert cf < rmse_deg(roll_gyro, d.roll_true)
    assert rmse_deg(pitch_cf, d.pitch_true) < rmse_deg(pitch_acc, d.pitch_true)


def test_complementary_alpha_extremes():
    d = simulate()
    roll_acc, _ = accel_angles(d.accel)
    # alpha = 0 means "trust only the accelerometer".
    roll_cf, _ = complementary_filter(d.gyro, d.accel, d.dt, alpha=0.0)
    assert np.allclose(roll_cf, roll_acc)
