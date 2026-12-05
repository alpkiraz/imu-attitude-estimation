#include "kalman.hpp"

Kalman1D::Kalman1D(double q_angle, double q_bias, double r_meas)
    : q_angle_(q_angle), q_bias_(q_bias), r_meas_(r_meas) {}

void Kalman1D::init(double angle) {
    angle_ = angle;
    bias_ = 0.0;
    p00_ = 1.0; p01_ = 0.0;
    p10_ = 0.0; p11_ = 1.0;
}

double Kalman1D::step(double rate, double angle_meas, double dt) {
           // --- TAHMİN (predict) ---
    // Python: x = F @ x + B * rate   (bias aynı kalır)
    angle_ += dt * (rate - bias_);

    // Python: P = F @ P @ F.T + Q   (4 sayıya açılmış hali)
    const double a00 = p00_ - dt * p10_ - dt * (p01_ - dt * p11_) + q_angle_ * dt;
    const double a01 = p01_ - dt * p11_;
    const double a10 = p10_ - dt * p11_;
    const double a11 = p11_ + q_bias_ * dt;
    p00_ = a00; p01_ = a01; p10_ = a10; p11_ = a11;

    // --- DÜZELTME (update) ---
    const double y = angle_meas - angle_;  // sürpriz: ölçüm - tahmin
    const double s = p00_ + r_meas_;       // toplam belirsizlik
    const double k0 = p00_ / s;            // açının kazancı
    const double k1 = p10_ / s;            // bias'ın kazancı
    angle_ += k0 * y;
    bias_  += k1 * y;

    // Python: P = (I - K H) @ P
    const double old00 = p00_, old01 = p01_;
    p00_ = (1.0 - k0) * old00;
    p01_ = (1.0 - k0) * old01;
    p10_ = p10_ - k1 * old00;
    p11_ = p11_ - k1 * old01;

    return angle_;

    }
    