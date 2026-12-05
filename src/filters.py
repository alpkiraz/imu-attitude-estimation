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
