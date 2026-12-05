"""Tests for YOUR grid search in src/tuning.py."""

from src.filters import complementary_filter, kalman_filter
from src.imu_sim import SimConfig, simulate
from src.metrics import rmse_deg
from src.tuning import grid_search_kalman, kalman_score

# Small grid so the tests stay fast (2 x 2 x 2 = 8 combinations).
Q_ANGLES = [1e-4, 1e-3]
Q_BIASES = [1e-4, 1e-3]
R_VALUES = [0.03, 1.0]


def test_grid_search_tries_every_combination():
    d = simulate()
    best, best_score, results = grid_search_kalman(d, Q_ANGLES, Q_BIASES, R_VALUES)

    assert len(results) == 8
    assert set(best) == {"q_angle", "q_bias", "r_meas"}
    assert best["q_angle"] in Q_ANGLES
    assert best["q_bias"] in Q_BIASES
    assert best["r_meas"] in R_VALUES
    # best_score must really be the smallest score, and match its params.
    assert best_score == min(row[3] for row in results)
    assert abs(kalman_score(d, **best) - best_score) < 1e-12


def test_tuned_kalman_beats_default_and_generalizes():
    tune = simulate()  # seed 42: used for tuning
    best, best_score, _ = grid_search_kalman(tune, Q_ANGLES, Q_BIASES, R_VALUES)
    assert best_score < kalman_score(tune, 1e-3, 1e-4, 0.03)

    # Validation on data the search never saw (different seed).
    check = simulate(SimConfig(seed=1))
    roll_kf, pitch_kf = kalman_filter(check.gyro, check.accel, check.dt, **best)
    roll_cf, pitch_cf = complementary_filter(check.gyro, check.accel, check.dt)
    assert rmse_deg(roll_kf, check.roll_true) < rmse_deg(roll_cf, check.roll_true)
    assert rmse_deg(pitch_kf, check.pitch_true) < rmse_deg(pitch_cf, check.pitch_true)
