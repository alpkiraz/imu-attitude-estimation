"""Step 1: look at the problem before solving it.

Plots the true roll angle against two naive estimates:
- integrating the gyroscope (smooth, but drifts because of bias)
- the accelerometer alone (no drift, but noisy and fooled by disturbances)

Run from the project folder:  python -m scripts.explore_sim
"""

import matplotlib.pyplot as plt
import numpy as np

from src.imu_sim import simulate

d = simulate()

roll_gyro = d.roll_true[0] + np.cumsum(d.gyro[:, 0]) * d.dt
roll_accel = np.arctan2(d.accel[:, 1], d.accel[:, 2])

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
axes[0].plot(d.t, np.rad2deg(d.roll_true), "k", lw=2, label="true roll")
axes[0].plot(d.t, np.rad2deg(roll_gyro), label="gyro only (integrated)")
axes[0].plot(d.t, np.rad2deg(roll_accel), alpha=0.5, label="accelerometer only")
axes[0].set_ylabel("roll [deg]")
axes[0].legend()
axes[0].set_title("Why fuse sensors? Gyro drifts, accelerometer is noisy")

axes[1].plot(d.t, np.rad2deg(roll_gyro - d.roll_true), label="gyro error")
axes[1].plot(d.t, np.rad2deg(roll_accel - d.roll_true), alpha=0.5, label="accel error")
axes[1].set_ylabel("error [deg]")
axes[1].set_xlabel("time [s]")
axes[1].legend()

plt.tight_layout()
plt.savefig("results_explore.png", dpi=120)
print("Saved results_explore.png")
plt.show()
