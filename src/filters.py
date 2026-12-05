"""Attitude filters. YOU write these functions.

Each function has a test in tests/test_filters.py. Run `pytest` to see
which ones still fail. Start with accel_angles, then complementary_filter.
"""

from __future__ import annotations

import numpy as np


def accel_angles(accel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roll and pitch (rad) from accelerometer readings alone.

    accel: (N, 3) array of ax, ay, az in m/s^2.
    Returns (roll, pitch), each an (N,) array.

    Hint: the conventions are documented at the top of src/imu_sim.py.
    Use np.arctan2, not np.arctan (why? think about the signs of the inputs).
    """
    ax = accel[:,0]
    ay = accel[:,1]
    az = accel[:,2]

    roll = np.arctan2(ay,az)
    pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))
    return roll, pitch

def complementary_filter(gyro: np.ndarray, accel: np.ndarray, dt: float,
                         alpha: float = 0.98) -> tuple[np.ndarray, np.ndarray]:
    """Fuse gyro and accelerometer into roll and pitch (rad).

    gyro:  (N, 3) body rates p, q, r in rad/s
    accel: (N, 3) specific force in m/s^2
    dt:    sample period in s
    alpha: weight of the gyro path (0..1)

    For each sample k:
        angle_gyro  = previous_estimate + rate * dt
        angle_accel = accel-only angle at sample k
        estimate_k  = alpha * angle_gyro + (1 - alpha) * angle_accel

    For the rates, use p for roll and q for pitch (a small-angle
    simplification; we will discuss its error together).
    Start from the accel-only angle at k = 0.
    """
       # 1. İvmeölçer açılarını Görev 1'deki fonksiyonunla hesapla
    roll_acc, pitch_acc = accel_angles(accel)

    # 2. Sonuçlar için boş diziler hazırla
    n = len(gyro)
    roll = np.zeros(n)
    pitch = np.zeros(n)

    # 3. Başlangıç: ilk adımda ivmeölçere güven
    roll[0] = roll_acc[0]
    pitch[0] = pitch_acc[0]

    # 4. Her adımda filtreyi uygula
    for k in range(1, n):
        p = gyro[k, 0]    # roll hızı
        q = gyro[k, 1]  # pitch hızı

        roll[k] = alpha * (roll[k - 1] + p * dt) + (1 - alpha) * roll_acc[k]
        pitch[k] = alpha * (pitch[k-1] +  q * dt) + (1 - alpha) * pitch_acc[k]

    return roll, pitch


def kalman_1axis(rate: np.ndarray, angle_meas: np.ndarray, dt: float,
                 q_angle: float = 1e-3, q_bias: float = 1e-4,
                 r_meas: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    
    """Kalman filter for ONE axis. Estimates the angle AND the gyro bias.

    rate:       (N,) gyro rate for this axis, rad/s (bias included)
    angle_meas: (N,) accel-only angle for this axis, rad
    dt:         sample period in s
    q_angle:    process noise of the angle   (how much we distrust the model)
    q_bias:     process noise of the bias    (how fast the bias may wander)
    r_meas:     measurement noise variance   (how much we distrust the accel)

    State x = [angle, bias]. Returns (angle, bias), each an (N,) array.
    """
    n = len(rate)
    angle = np.zeros(n)
    bias = np.zeros(n)

    # Model: angle_k = angle_{k-1} + (rate_k - bias) * dt ;  bias_k = bias_{k-1}
    F = np.array([[1.0, -dt],
                  [0.0, 1.0]])          # state transition
    B = np.array([dt, 0.0])             # how the gyro rate enters the state
    H = np.array([[1.0, 0.0]])          # we only measure the angle
    Q = np.diag([q_angle, q_bias]) * dt # process noise
    R = r_meas                          # measurement noise
    I = np.eye(2)

    x = np.array([angle_meas[0], 0.0])  # start: accel angle, zero bias
    P = np.eye(2)                       # start: we are quite unsure
    angle[0], bias[0] = x

    for k in range(1, n):
                # --- TAHMİN (predict) ---
        x = F @ x + B * rate[k]                    # jiroskopla ilerlet
        P = F @ P @ F.T + Q                 # belirsizlik büyür

        # --- DÜZELTME (update) ---
        y = angle_meas[k] - (H @ x)[0]         # ölçüm - tahmin = sürpriz
        S = (H @ P @ H.T)[0, 0] + r_meas          # toplam belirsizlik
        K = (P @ H.T)[:, 0] / S                # Kalman kazancı
        x = x + K * y                        # sürprizin K kadarını uygula
        P = (I - np.outer(K, H[0])) @ P        # belirsizlik küçülür

        angle[k], bias[k] = x

    return angle, bias


def kalman_filter(gyro: np.ndarray, accel: np.ndarray, dt: float,
                  q_angle: float = 1e-3, q_bias: float = 1e-4,
                  r_meas: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Roll and pitch (rad) from two independent kalman_1axis filters.

    Use p with the accel roll, and q with the accel pitch (same
    simplification as the complementary filter).
    """
    roll_acc, pitch_acc = accel_angles(accel)
    roll, _ = kalman_1axis(gyro[:, 0], roll_acc, dt, q_angle, q_bias, r_meas)
    pitch, _ = kalman_1axis(gyro[:, 1], pitch_acc, dt, q_angle, q_bias, r_meas)
    return roll, pitch
