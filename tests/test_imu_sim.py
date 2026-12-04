import numpy as np

from src.imu_sim import G, SimConfig, ideal_config, simulate


def test_shapes_and_time_step():
    d = simulate(SimConfig(duration_s=2.0, dt=0.01))
    assert d.t.shape == (200,)
    assert d.gyro.shape == (200, 3)
    assert d.accel.shape == (200, 3)
    assert np.allclose(np.diff(d.t), 0.01)


def test_ideal_accel_magnitude_is_gravity():
    d = simulate(ideal_config())
    assert np.allclose(np.linalg.norm(d.accel, axis=1), G)


def test_ideal_gyro_integrates_to_true_roll():
    d = simulate(ideal_config())
    roll_from_gyro = d.roll_true[0] + np.cumsum(d.gyro[:, 0]) * d.dt
    # Integration error stays small without noise or bias.
    assert np.max(np.abs(roll_from_gyro - d.roll_true)) < np.deg2rad(0.5)


def test_same_seed_same_data():
    a, b = simulate(), simulate()
    assert np.array_equal(a.gyro, b.gyro)
    assert np.array_equal(a.accel, b.accel)
