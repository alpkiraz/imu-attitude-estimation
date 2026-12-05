"""Step 4: tune the Kalman filter, then compare all methods.

1. Grid-search the Kalman settings on one simulation (seed 42).
2. Check the chosen settings on 5 simulations the search never saw.
3. Print a markdown table for the README and save results_compare.png.

Run from the project folder:  python -m scripts.compare_filters
"""

import matplotlib.pyplot as plt
import numpy as np

from src.filters import accel_angles, complementary_filter, kalman_filter
from src.imu_sim import SimConfig, simulate
from src.metrics import rmse_deg
from src.tuning import grid_search_kalman

Q_ANGLES = [1e-5, 1e-4, 1e-3, 1e-2]
Q_BIASES = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
R_VALUES = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
DEFAULT = dict(q_angle=1e-3, q_bias=1e-4, r_meas=0.03)
VALIDATION_SEEDS = [1, 2, 3, 7, 11]

# ---- 1. Tune ------------------------------------------------------------
n = len(Q_ANGLES) * len(Q_BIASES) * len(R_VALUES)
print(f"Grid search over {n} combinations (about 20-30 s)...")
tune = simulate()
best, best_score, results = grid_search_kalman(tune, Q_ANGLES, Q_BIASES, R_VALUES)
print("Best settings:", best, f"score {best_score:.3f} deg")
print("Top 5:")
for qa, qb, r, s in sorted(results, key=lambda row: row[3])[:5]:
    print(f"  q_angle={qa:g}  q_bias={qb:g}  r_meas={r:g}  ->  {s:.3f} deg")


# ---- 2. Validate on unseen data -----------------------------------------
def all_methods(d):
    """RMSE (roll, pitch) of every method on one simulation."""
    ra, pa = accel_angles(d.accel)
    rc, pc = complementary_filter(d.gyro, d.accel, d.dt)
    rk, pk = kalman_filter(d.gyro, d.accel, d.dt, **DEFAULT)
    rt, pt = kalman_filter(d.gyro, d.accel, d.dt, **best)
    pairs = {"Accelerometer only": (ra, pa),
             "Complementary filter (alpha=0.98)": (rc, pc),
             "Kalman, default settings": (rk, pk),
             "Kalman, tuned settings": (rt, pt)}
    return {name: (rmse_deg(r, d.roll_true), rmse_deg(p, d.pitch_true))
            for name, (r, p) in pairs.items()}


runs = [all_methods(simulate(SimConfig(seed=s))) for s in VALIDATION_SEEDS]
print(f"\nMean RMSE over {len(VALIDATION_SEEDS)} unseen simulations "
      f"(seeds {VALIDATION_SEEDS}):\n")
print("| Method | Roll RMSE | Pitch RMSE |")
print("|---|---|---|")
for name in runs[0]:
    roll = np.mean([run[name][0] for run in runs])
    pitch = np.mean([run[name][1] for run in runs])
    print(f"| {name} | {roll:.2f} deg | {pitch:.2f} deg |")

# ---- 3. Plot (seed 1, first 30 s) ---------------------------------------
d = simulate(SimConfig(seed=1))
ra, _ = accel_angles(d.accel)
rc, _ = complementary_filter(d.gyro, d.accel, d.dt)
rt, _ = kalman_filter(d.gyro, d.accel, d.dt, **best)
m = d.t <= 30

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
axes[0].plot(d.t[m], np.rad2deg(ra[m]), color="0.75", lw=1, label="accelerometer only")
axes[0].plot(d.t[m], np.rad2deg(d.roll_true[m]), "k", lw=2, label="true roll")
axes[0].plot(d.t[m], np.rad2deg(rc[m]), label="complementary")
axes[0].plot(d.t[m], np.rad2deg(rt[m]), label="Kalman (tuned)")
axes[0].set_ylabel("roll [deg]")
axes[0].set_title("Roll estimate on unseen data (seed 1)")
axes[0].legend(loc="upper right")

axes[1].plot(d.t[m], np.rad2deg(rc[m] - d.roll_true[m]), label="complementary error")
axes[1].plot(d.t[m], np.rad2deg(rt[m] - d.roll_true[m]), label="Kalman error")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_ylabel("error [deg]")
axes[1].set_xlabel("time [s]")
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig("results_compare.png", dpi=120)
print("\nSaved results_compare.png")
plt.show()
