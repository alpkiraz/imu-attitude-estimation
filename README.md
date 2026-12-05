# IMU Attitude Estimation

[![tests](https://github.com/alpkiraz/imu-attitude-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/alpkiraz/imu-attitude-estimation/actions/workflows/ci.yml)

Estimating roll and pitch from a simulated 6-axis IMU (gyroscope + accelerometer),
comparing a complementary filter and a Kalman filter against known ground truth.


## Plan

- [x] IMU simulator with noise, gyro bias and linear-acceleration disturbances
- [x] Accelerometer-only angles
- [x] Complementary filter
- [x] Kalman filter (roll/pitch + gyro bias)
- [x] Comparison and tuning (RMSE vs. ground truth)
- [x] C++ port of the filter core, verified against the Python version

## Results

The Kalman settings (`q_angle`, `q_bias`, `r_meas`) were chosen by a grid search
over 120 combinations on one simulation (seed 42), then checked on 5 simulations
the search never saw. The best setting sits inside the grid, not on its edge.
Mean RMSE against ground truth on those 5 runs:

| Method | Roll RMSE | Pitch RMSE |
|---|---|---|
| Accelerometer only | 3.68 deg | 3.39 deg |
| Complementary filter (alpha=0.98) | 1.14 deg | 0.84 deg |
| Kalman, default settings | 1.01 deg | 0.74 deg |
| Kalman, tuned settings | 0.48 deg | 0.56 deg |

The Kalman filter also estimates the gyro bias it was never told: on seed 42 it
finds 0.0208 rad/s for roll (true 0.0200) and -0.0149 rad/s for pitch (true -0.0150).

Reproduce: `python -m scripts.compare_filters` (writes `results_compare.png`).

**Limits.** All data is simulated: Gaussian noise, a constant gyro bias, yaw held
at zero. Pitch uses the body rate q directly instead of the exact Euler-rate
conversion, which is a small-angle simplification. Real sensor data is the next test.

## C++ port

`cpp/` holds the Kalman filter as a C++17 class (`Kalman1D`) that processes one
sample per `step()` call, the way it would run on a device. It has no
dependencies: the 2x2 covariance is written out as four numbers.

`tests/test_cpp_port.py` feeds the same 6000 samples to both versions. With the
default and the tuned settings, the largest difference between the C++ and
Python outputs is about 1e-15 rad (floating-point rounding); the test requires
below 1e-9.

```bash
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
python -m pytest  # includes the C++ vs Python check
```

## Continuous integration

Every push runs `.github/workflows/ci.yml` on GitHub Actions (Ubuntu): it builds
the C++ code, runs the C++ tests, then all Python tests, including the C++ vs
Python check.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
python -m pytest
python -m scripts.explore_sim
python -m scripts.compare_filters
```
