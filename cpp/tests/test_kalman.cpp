// Minimal C++ tests, no framework. Exit code 0 = all passed.
#include <cmath>
#include <cstdio>

#include "kalman.hpp"

static int failures = 0;

#define CHECK(cond)                                                  \
    do {                                                             \
        if (!(cond)) {                                               \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                              \
        }                                                            \
    } while (0)

// Standing still with a perfect, bias-free sensor: nothing should move.
static void test_stays_at_zero() {
    Kalman1D kf(1e-3, 1e-4, 0.03);
    kf.init(0.0);
    for (int k = 0; k < 1000; ++k) kf.step(0.0, 0.0, 0.01);
    CHECK(std::fabs(kf.angle()) < 1e-12);
    CHECK(std::fabs(kf.bias()) < 1e-12);
}

// Rotating at 0.1 rad/s, gyro reads 0.02 rad/s too much, accel is exact.
// The filter should follow the angle and discover the 0.02 bias.
static void test_finds_constant_bias() {
    const double dt = 0.01, true_rate = 0.1, true_bias = 0.02;
    Kalman1D kf(1e-3, 1e-4, 0.03);
    kf.init(0.0);
    double true_angle = 0.0;
    for (int k = 1; k <= 6000; ++k) {
        true_angle = true_rate * k * dt;
        kf.step(true_rate + true_bias, true_angle, dt);
    }
    CHECK(std::fabs(kf.angle() - true_angle) < 2e-3);
    CHECK(std::fabs(kf.bias() - true_bias) < 1e-3);
}

int main() {
    test_stays_at_zero();
    test_finds_constant_bias();
    if (failures == 0) std::printf("All C++ tests passed\n");
    return failures == 0 ? 0 : 1;
}
