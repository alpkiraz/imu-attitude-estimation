// One-axis Kalman filter: estimates an angle and the gyro bias.
// C++ port of kalman_1axis in src/filters.py. Same model, same equations,
// but written for one sample at a time, the way it runs on a real device:
// every time the sensor delivers a new reading, call step() once.
#pragma once

class Kalman1D {
public:
    Kalman1D(double q_angle, double q_bias, double r_meas);

    // Start from a known angle (the first accelerometer angle), bias = 0.
    void init(double angle);

    // One predict + update step. Returns the new angle estimate.
    double step(double rate, double angle_meas, double dt);

    double angle() const { return angle_; }
    double bias() const { return bias_; }

private:
    // Tuning (same meaning as in Python).
    double q_angle_;
    double q_bias_;
    double r_meas_;

    // State x = [angle, bias].
    double angle_ = 0.0;
    double bias_ = 0.0;

    // Covariance P (2x2), written out as four numbers.
    double p00_ = 1.0, p01_ = 0.0;
    double p10_ = 0.0, p11_ = 1.0;
};
