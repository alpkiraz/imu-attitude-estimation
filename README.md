# IMU Attitude Estimation

Estimating roll and pitch from a simulated 6-axis IMU (gyroscope + accelerometer),
comparing a complementary filter and a Kalman filter against known ground truth.

> Work in progress.

## Plan

- [x] IMU simulator with noise, gyro bias and linear-acceleration disturbances
- [ ] Accelerometer-only angles
- [ ] Complementary filter
- [ ] Kalman filter (roll/pitch + gyro bias)
- [ ] Comparison and tuning (RMSE vs. ground truth)
- [ ] C++ port of the filter core, verified against the Python version

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pytest
python -m scripts.explore_sim
```
