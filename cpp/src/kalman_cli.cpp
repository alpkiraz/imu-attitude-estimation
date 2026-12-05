// Usage: kalman_cli DT Q_ANGLE Q_BIAS R_MEAS  < input.csv  > output.csv
// Input lines:  rate,angle_meas
// Output lines: angle,bias
// The first line only initialises the filter (like k = 0 in Python).
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "kalman.hpp"

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: kalman_cli DT Q_ANGLE Q_BIAS R_MEAS < input.csv\n";
        return 2;
    }
    const double dt = std::atof(argv[1]);
    Kalman1D kf(std::atof(argv[2]), std::atof(argv[3]), std::atof(argv[4]));

    std::cout << std::setprecision(17);
    std::string line;
    bool first = true;
    while (std::getline(std::cin, line)) {
        double rate = 0.0, meas = 0.0;
        if (std::sscanf(line.c_str(), "%lf,%lf", &rate, &meas) != 2) continue;
        if (first) {
            kf.init(meas);
            first = false;
        } else {
            kf.step(rate, meas, dt);
        }
        std::cout << kf.angle() << ',' << kf.bias() << '\n';
    }
    return 0;
}
