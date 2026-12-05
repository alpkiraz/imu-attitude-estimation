"""The C++ filter must give the same numbers as the Python one.

Build the C++ code first (see README), otherwise this test is skipped.
On CI (where the CI environment variable is set) a missing build is a
failure instead, so the check can never be skipped silently.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.filters import accel_angles, kalman_1axis
from src.imu_sim import simulate

BUILD = Path(__file__).resolve().parent.parent / "cpp" / "build"
CLI = next((p for p in (BUILD / "kalman_cli.exe", BUILD / "kalman_cli") if p.exists()), None)


def run_cpp(rate, angle_meas, dt, q_angle, q_bias, r_meas):
    lines = "\n".join(f"{r:.17g},{m:.17g}" for r, m in zip(rate, angle_meas))
    out = subprocess.run(
        [str(CLI), repr(dt), repr(q_angle), repr(q_bias), repr(r_meas)],
        input=lines, capture_output=True, text=True, check=True,
    ).stdout
    data = np.loadtxt(out.splitlines(), delimiter=",")
    return data[:, 0], data[:, 1]


@pytest.mark.skipif(CLI is None and not os.environ.get("CI"),
                    reason="C++ not built: cmake --build cpp/build")
@pytest.mark.parametrize("params", [
    (1e-3, 1e-4, 0.03),   # default settings
    (1e-5, 1e-3, 1.0),    # tuned settings from scripts/compare_filters.py
])
def test_cpp_matches_python(params):
    assert CLI is not None, "C++ CLI not built: run cmake --build cpp/build"
    d = simulate()
    roll_acc, _ = accel_angles(d.accel)
    rate = d.gyro[:, 0]

    angle_py, bias_py = kalman_1axis(rate, roll_acc, d.dt, *params)
    angle_cpp, bias_cpp = run_cpp(rate, roll_acc, d.dt, *params)

    assert angle_cpp.shape == angle_py.shape
    assert np.max(np.abs(angle_cpp - angle_py)) < 1e-9
    assert np.max(np.abs(bias_cpp - bias_py)) < 1e-9
