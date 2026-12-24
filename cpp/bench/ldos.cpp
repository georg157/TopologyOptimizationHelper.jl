// Time of one LDOS and gradient evaluation on the problem of bench/ldos.jl:
//     cpp/build/bench_ldos RESOLUTION...
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "uriel.hpp"

using namespace uriel;

int main(int argc, char** argv) {
    const double omega = 2 * std::acos(-1.0);
    for (int arg = 1; arg < argc; ++arg) {
        Grid grid({4, 4}, std::atof(argv[arg]));
        ScalarHelmholtz physics(grid, omega);
        Field b = grid.point_source({2, 0.3});
        std::vector<double> times;
        double ldos = 0;
        for (int k = 0; k <= 10; ++k) {
            Field eps = grid.sample([&](double x, double y) {
                bool inside = std::abs(x - 2) < 1.5 && std::abs(y - 2) < 1.5;
                return inside ? Complex(1 + 2.5 * (1 + std::sin(7 * x + 0.1 * k) * std::cos(5 * y)), 1e-4) : Complex(1);
            });
            auto start = std::chrono::steady_clock::now();
            ldos = physics.ldos_gradient(eps, omega, b).ldos;
            std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            if (k > 0) times.push_back(elapsed.count());  // the first one includes the symbolic analysis
        }
        std::sort(times.begin(), times.end());
        std::printf("C++ UMFPACK, %zu nodes: %.0f ms, LDOS %.12g\n", grid.length(), times[times.size() / 2], ldos);
    }
}
