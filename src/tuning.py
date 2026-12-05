"""Kalman filter tuning. YOU write grid_search_kalman.

The filter has three knobs (q_angle, q_bias, r_meas). Instead of guessing,
we try every combination from a list of candidates and keep the one with
the lowest error. This is called a grid search.
"""

from __future__ import annotations

from src.filters import kalman_filter
from src.imu_sim import SimData
from src.metrics import rmse_deg


def kalman_score(data: SimData, q_angle: float, q_bias: float,
                 r_meas: float) -> float:
    """Total error of one setting: roll RMSE + pitch RMSE, in degrees."""
    roll, pitch = kalman_filter(data.gyro, data.accel, data.dt,
                                q_angle, q_bias, r_meas)
    return rmse_deg(roll, data.roll_true) + rmse_deg(pitch, data.pitch_true)


def grid_search_kalman(data: SimData, q_angles: list[float],
                       q_biases: list[float], r_values: list[float]
                       ) -> tuple[dict, float, list[tuple]]:
    """Try every (q_angle, q_bias, r_meas) combination on `data`.

    Returns:
        best_params: dict with keys "q_angle", "q_bias", "r_meas"
        best_score:  the lowest score found
        results:     list of (q_angle, q_bias, r_meas, score), one per combination
    """
    results = []
    best_params = None
    best_score = float("inf")     # sonsuz: ilk denenen ayar mutlaka daha iyi olur

    for q_angle in q_angles:
        for q_bias in q_biases:
            for r_meas in r_values:
                score = kalman_score(data, q_angle, q_bias, r_meas)
                results.append((q_angle, q_bias, r_meas, score))

                if score < best_score:
                    best_score = score
                    best_params = {"q_angle": q_angle, "q_bias": q_bias, "r_meas": r_meas}

    return best_params, best_score, results
