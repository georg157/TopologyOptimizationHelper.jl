#include "uriel.hpp"

#include <umfpack.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace uriel {

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

void check(int status) {
    if (status != UMFPACK_OK) throw std::runtime_error("UMFPACK failed with status " + std::to_string(status));
}

const double* reals(const Field& x) { return reinterpret_cast<const double*>(x.data()); }
double* reals(Field& x) { return reinterpret_cast<double*>(x.data()); }

// PML conductivity at the distance xi from the wall, along axis a
double sigma(const Grid& g, int a, double xi) {
    double d = g.dpml, total = g.size[a] + 2 * d;
    double strength = -3 * std::log(g.rpml) / (4 * d * d * d);
    double depth = std::max({d - xi, xi - (total - d), 0.0});
    return strength * depth * depth;
}

struct Tridiagonal {
    Field diagonal, off;
};

// −∂²/∂x² along one axis with the PML: √S Dᵀ S′ D √S for S = 1/(1 + iσ/ω_pml) on the nodes and S′ midway between them.
// The factors √S make it symmetric.
Tridiagonal second_derivative(const Grid& g, int axis, double omega_pml) {
    int n = g.n[axis];
    double h = g.h[axis];
    auto s = [&](double xi) { return 1.0 / Complex(1, sigma(g, axis, xi) / omega_pml); };
    Field node(n), middle(n + 1);
    for (int i = 0; i < n; ++i) node[i] = s((i + 1) * h);
    for (int i = 0; i <= n; ++i) middle[i] = s((i + 0.5) * h) / (h * h);
    Tridiagonal t{Field(n), Field(n - 1)};
    for (int i = 0; i < n; ++i) t.diagonal[i] = node[i] * (middle[i] + middle[i + 1]);
    for (int i = 0; i + 1 < n; ++i) t.off[i] = -std::sqrt(node[i]) * middle[i + 1] * std::sqrt(node[i + 1]);
    return t;
}

}  // namespace

Grid::Grid(std::array<double, 2> size, double resolution, double dpml, double rpml)
    : size(size), dpml(dpml), rpml(rpml) {
    require(size[0] > 0 && size[1] > 0, "lengths must be positive");
    require(resolution > 0, "resolution must be positive");
    require(dpml > 0, "dpml must be positive");
    require(rpml > 0 && rpml < 1, "rpml must lie in (0, 1)");
    for (int a : {0, 1}) {
        n[a] = int(std::nearbyint((size[a] + 2 * dpml) * resolution));
        require(n[a] >= 2, "the grid needs at least two nodes per axis");
        h[a] = (size[a] + 2 * dpml) / (n[a] + 1);
    }
}

Field Grid::point_source(std::array<double, 2> point) const {
    std::array<int, 2> below;
    std::array<double, 2> f;
    for (int a : {0, 1}) {
        // the node below (from 1) and the fraction toward the next, snapped to 0, ½ or 1 within round-off
        double t = std::clamp((point[a] + dpml) / h[a], 1.0, double(n[a]));
        below[a] = std::min(int(std::floor(t)), n[a] - 1);
        f[a] = t - below[a];
        for (double s : {0.0, 0.5, 1.0})
            if (std::abs(f[a] - s) < 1e-9) f[a] = s;
    }
    int i = below[0] - 1, j = below[1] - 1;
    Field b(length());
    b[index(i, j)] = (1 - f[0]) * (1 - f[1]);
    b[index(i + 1, j)] = f[0] * (1 - f[1]);
    b[index(i, j + 1)] = (1 - f[0]) * f[1];
    b[index(i + 1, j + 1)] = f[0] * f[1];
    return b;
}

// K in compressed columns, and the factors of A(ω) = K − ω² diag(ε)
struct ScalarHelmholtz::Matrix {
    Grid grid;
    std::vector<int> starts{0}, rows;
    Field k, a;
    std::vector<int> diagonal;                      // positions of the diagonal entries in k
    double control[UMFPACK_CONTROL];
    void *symbolic = nullptr, *numeric = nullptr;   // the symbolic analysis is the same for every ε and ω

    Matrix(const Grid& g, double omega_pml) : grid(g) {
        auto [nx, ny] = g.n;
        Tridiagonal dx = second_derivative(g, 0, omega_pml), dy = second_derivative(g, 1, omega_pml);
        auto add = [&](std::size_t row, Complex value) { rows.push_back(int(row)), k.push_back(value); };
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                std::size_t c = g.index(i, j);
                if (j > 0) add(c - nx, dy.off[j - 1]);
                if (i > 0) add(c - 1, dx.off[i - 1]);
                diagonal.push_back(int(k.size()));
                add(c, dx.diagonal[i] + dy.diagonal[j]);
                if (i + 1 < nx) add(c + 1, dx.off[i]);
                if (j + 1 < ny) add(c + nx, dy.off[j]);
                starts.push_back(int(k.size()));
            }
        umfpack_zi_defaults(control);
        control[UMFPACK_IRSTEP] = 0;  // no iterative refinement, as in Julia
    }
    ~Matrix() {
        umfpack_zi_free_symbolic(&symbolic);
        umfpack_zi_free_numeric(&numeric);
    }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    void factorize(const Field& eps, Complex omega) {
        require(eps.size() == grid.length(), "eps needs one value per grid node");
        a = k;
        for (std::size_t i = 0; i < eps.size(); ++i) a[diagonal[i]] -= omega * omega * eps[i];
        int n = int(grid.length());
        if (!symbolic)
            check(umfpack_zi_symbolic(n, n, starts.data(), rows.data(), reals(a), nullptr, &symbolic, control, nullptr));
        umfpack_zi_free_numeric(&numeric);
        check(umfpack_zi_numeric(starts.data(), rows.data(), reals(a), nullptr, symbolic, &numeric, control, nullptr));
    }

    Field solve(const Field& b) const {
        require(b.size() == grid.length(), "the source needs one value per grid node");
        Field x(b.size());
        check(umfpack_zi_solve(UMFPACK_A, starts.data(), rows.data(), reals(a), nullptr, reals(x), nullptr, reals(b),
                               nullptr, numeric, control, nullptr));
        return x;
    }
};

ScalarHelmholtz::ScalarHelmholtz(const Grid& grid, double omega_pml)
    : matrix_(std::make_unique<Matrix>(grid, omega_pml)) {}
ScalarHelmholtz::~ScalarHelmholtz() = default;
ScalarHelmholtz::ScalarHelmholtz(ScalarHelmholtz&&) noexcept = default;
ScalarHelmholtz& ScalarHelmholtz::operator=(ScalarHelmholtz&&) noexcept = default;

const Grid& ScalarHelmholtz::grid() const { return matrix_->grid; }

double ScalarHelmholtz::ldos(const Field& eps, Complex omega, const Field& b) const {
    matrix_->factorize(eps, omega);
    Field v = matrix_->solve(b);
    Complex z = 0;
    for (std::size_t i = 0; i < b.size(); ++i) z += std::conj(b[i]) * v[i];
    return z.imag();
}

LdosGradient ScalarHelmholtz::ldos_gradient(const Field& eps, Complex omega, const Field& b) const {
    matrix_->factorize(eps, omega);
    Field v = matrix_->solve(b);
    // z = b†v is holomorphic in ε and ω; its adjoint field is A⁻ᵀ conj(b) = A⁻¹ conj(b)
    Field conj_b(b);
    for (Complex& x : conj_b) x = std::conj(x);
    Field adjoint = conj_b == b ? v : matrix_->solve(conj_b);
    Complex z = 0, dz_domega = 0;
    Field gradient(eps.size());
    // L = Im z, so its gradient is −i dz/dε = −i ω² av
    Complex factor = Complex(0, -1) * omega * omega;
    for (std::size_t i = 0; i < eps.size(); ++i) {
        Complex product = adjoint[i] * v[i];
        z += conj_b[i] * v[i];
        dz_domega += 2.0 * omega * product * eps[i];
        gradient[i] = factor * product;
    }
    return {z.imag(), std::move(gradient), dz_domega.imag(), dz_domega.real()};
}

}  // namespace uriel
