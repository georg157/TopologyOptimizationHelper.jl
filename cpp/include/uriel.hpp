// Local density of states (LDOS) and its gradient for 2D scalar waves, −∇²v − ω²εv = b.
//
// A trial port of part of Uriel.jl. It uses the same discretization, so the numbers agree to round-off.
// Conventions: e^{-iωt}, c = 1. Fields are vectors with the x index running fastest.
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

namespace uriel {

using Complex = std::complex<double>;
using Field = std::vector<Complex>;

// Uniform 2D grid with a perfectly matched layer (PML) of thickness dpml on every side.
//
// The box [0, L + 2 dpml] has Dirichlet walls and n interior nodes per axis. Coordinates are shifted by -dpml, so the
// domain without the PML is [0, L].
struct Grid {
    std::array<double, 2> size;
    double dpml, rpml;  // rpml: round-trip power reflection of the PML
    std::array<int, 2> n;
    std::array<double, 2> h;

    // resolution: nodes per unit length
    Grid(std::array<double, 2> size, double resolution, double dpml = 0.5, double rpml = 1e-8);

    std::size_t length() const { return std::size_t(n[0]) * n[1]; }
    std::size_t index(int i, int j) const { return i + std::size_t(j) * n[0]; }
    std::array<double, 2> coordinates(int i, int j) const { return {(i + 1) * h[0] - dpml, (j + 1) * h[1] - dpml}; }

    // The function f(x, y) at every node
    template <class F>
    Field sample(F f) const {
        Field values;
        values.reserve(length());
        for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i) {
                auto [x, y] = coordinates(i, j);
                values.push_back(f(x, y));
            }
        return values;
    }

    // Unit point source, shared among the four surrounding nodes by bilinear interpolation
    Field point_source(std::array<double, 2> point) const;
};

struct LdosGradient {
    double ldos;
    Field eps;        // gradient with respect to ε: δL = Re(Σ g δε) for a complex change δε
    double omega_re;  // derivative with respect to the real part of ω, with the PML held fixed
    double omega_im;  // and to its imaginary part
};

// The operator A(ω) = K − ω² diag(ε), with K = −∇² including the PML evaluated at omega_pml.
//
// K is complex symmetric (Kᵀ = K), so the adjoint solve is a solve with A itself. Not safe to share between threads.
class ScalarHelmholtz {
public:
    ScalarHelmholtz(const Grid& grid, double omega_pml);
    ~ScalarHelmholtz();
    ScalarHelmholtz(ScalarHelmholtz&&) noexcept;
    ScalarHelmholtz& operator=(ScalarHelmholtz&&) noexcept;

    const Grid& grid() const;

    // Local density of states Im(b† A(ω)⁻¹ b) of the source b, not normalized to vacuum
    double ldos(const Field& eps, Complex omega, const Field& b) const;

    // The LDOS and its derivatives: one factorization, and one solve for a real source or two for a complex one
    LdosGradient ldos_gradient(const Field& eps, Complex omega, const Field& b) const;

private:
    struct Matrix;
    std::unique_ptr<Matrix> matrix_;
};

}  // namespace uriel
