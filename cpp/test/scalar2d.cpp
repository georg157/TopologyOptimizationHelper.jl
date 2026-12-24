// Checks the port against values from Uriel.jl (reference.txt) and its gradient against finite differences.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "uriel.hpp"

using namespace uriel;

const double pi = std::acos(-1.0);

void expect_close(double ours, double expected, double tolerance, const char* what) {
    if (std::abs(ours - expected) <= tolerance) return;
    std::cerr.precision(17);
    std::cerr << what << ": " << ours << " is not " << expected << "\n";
    std::exit(1);
}

int main() {
    const double omega0 = 2 * pi;
    Grid grid({1.5, 1.0}, 12);
    ScalarHelmholtz physics(grid, omega0);
    Field eps = grid.sample([](double x, double y) {
        bool inside = std::abs(x - 0.75) < 0.45 && std::abs(y - 0.5) < 0.25;
        return inside ? Complex(1 + 2.5 * (1 + std::sin(7 * x) * std::cos(5 * y)), 0.01) : Complex(1);
    });
    Field real = grid.point_source({0.6, 0.4}), complex = real, second = grid.point_source({0.9, 0.7});
    Field direction(eps.size());
    for (std::size_t k = 0; k < eps.size(); ++k) {
        complex[k] += Complex(0, 0.5) * second[k];
        direction[k] = {std::sin(double(k)), std::cos(1.7 * k)};
    }
    std::ifstream reference(REFERENCE);

    for (bool first : {true, false}) {
        Complex omega = first ? Complex(omega0) : Complex(omega0, 0.025 * omega0);
        const Field& b = first ? real : complex;
        LdosGradient r = physics.ldos_gradient(eps, omega, b);

        // Uriel.jl, to 10 digits
        std::string name;
        double ldos, omega_re, omega_im, re, im, largest = 0;
        reference >> name >> ldos >> omega_re >> omega_im;
        expect_close(r.ldos, ldos, 1e-10 * ldos, "LDOS");
        expect_close(physics.ldos(eps, omega, b), ldos, 1e-10 * ldos, "LDOS alone");
        expect_close(r.omega_re, omega_re, 1e-10 * std::abs(omega_re), "derivative in Re ω");
        expect_close(r.omega_im, omega_im, 1e-10 * std::abs(omega_im), "derivative in Im ω");
        for (Complex g : r.eps) largest = std::max(largest, std::abs(g));
        for (Complex g : r.eps) {
            reference >> re >> im;
            expect_close(g.real(), re, 1e-10 * largest, "gradient, real part");
            expect_close(g.imag(), im, 1e-10 * largest, "gradient, imaginary part");
        }
        if (!reference) return std::cerr << "reference.txt is too short\n", 1;

        // central differences along a complex direction in ε, and along ω
        const double t = 1e-5;
        auto along = [&](double s) {
            Field moved = eps;
            for (std::size_t k = 0; k < eps.size(); ++k) moved[k] += s * direction[k];
            return physics.ldos(moved, omega, b);
        };
        auto at = [&](Complex w) { return physics.ldos(eps, w, b); };
        double expected = 0;
        for (std::size_t k = 0; k < eps.size(); ++k) expected += (r.eps[k] * direction[k]).real();
        expect_close((along(t) - along(-t)) / (2 * t), expected, 1e-6 * std::abs(expected), "finite difference in ε");
        expect_close((at(omega + t) - at(omega - t)) / (2 * t), r.omega_re, 1e-6 * std::abs(r.omega_re),
                     "finite difference in Re ω");
        const Complex it(0, t);
        expect_close((at(omega + it) - at(omega - it)) / (2 * t), r.omega_im, 1e-6 * std::abs(r.omega_im),
                     "finite difference in Im ω");
    }
    std::cout << "agrees with Uriel.jl and with finite differences\n";
}
