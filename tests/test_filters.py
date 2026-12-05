"""Tests for YOUR filters. They fail until you write src/filters.py."""

import numpy as np

from src.filters import accel_angles, complementary_filter, kalman_1axis, kalman_filter
from src.imu_sim import SimConfig, ideal_config, simulate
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


# ---- Task 3: Kalman filter -----------------------------------------------

def test_kalman_tracks_truth_and_finds_bias_without_noise():
    # No noise, no disturbances, only a constant gyro bias on roll.
    d = simulate(ideal_config(gyro_bias=(0.02, 0.0, 0.0)))
    roll_acc, _ = accel_angles(d.accel)
    angle, bias = kalman_1axis(d.gyro[:, 0], roll_acc, d.dt)
    assert np.max(np.abs(angle - d.roll_true)) < 2e-3
    assert np.isclose(bias[-1000:].mean(), 0.02, atol=1e-3)


def test_kalman_estimates_gyro_bias_with_noise():
    d = simulate()  # true bias: roll 0.02, pitch -0.015 rad/s
    roll_acc, pitch_acc = accel_angles(d.accel)
    _, bias_roll = kalman_1axis(d.gyro[:, 0], roll_acc, d.dt)
    _, bias_pitch = kalman_1axis(d.gyro[:, 1], pitch_acc, d.dt)
    assert np.isclose(bias_roll[-1000:].mean(), 0.02, atol=2e-3)
    assert np.isclose(bias_pitch[-1000:].mean(), -0.015, atol=2e-3)


def test_kalman_beats_complementary():
    for seed in (42, 1, 2):
        d = simulate(SimConfig(seed=seed))
        roll_cf, pitch_cf = complementary_filter(d.gyro, d.accel, d.dt)
        roll_kf, pitch_kf = kalman_filter(d.gyro, d.accel, d.dt)
        assert roll_kf.shape == d.roll_true.shape
        assert rmse_deg(roll_kf, d.roll_true) < rmse_deg(roll_cf, d.roll_true)
        assert rmse_deg(pitch_kf, d.pitch_true) < rmse_deg(pitch_cf, d.pitch_true)
