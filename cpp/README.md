# C++ trial port

↑ [Repository root](../README.md)

A small part of Uriel.jl in C++, written to find out whether a full port is worthwhile. It computes the local density of
states (LDOS) of a point source and its gradient with the same discretization as the Julia package.

Covered: the 2D scalar wave equation (E_z polarization) with its perfectly matched layer, point sources, the LDOS at a real
or complex frequency, and its gradient with respect to ε and ω.

Not covered: 1D and 3D, the other wave equations, design regions with filter and projection, resonances and Q, symmetry
reduction, the optimizers and the upper bounds. Use the Julia package for those.

## Build and test

`make test-cpp`. It needs CMake 3.20, a C++17 compiler and UMFPACK (on Ubuntu: `libsuitesparse-dev`, with
`libopenblas-dev` for speed).

The test compares the LDOS, its gradient at all 720 nodes and its frequency derivatives with values from Uriel.jl, for a real
source and for a complex source at a complex frequency. They agree to a relative 10⁻¹⁰. It also checks the gradient against
finite differences.

## Example

```cpp
#include "uriel.hpp"
using namespace uriel;

double omega = 2 * std::acos(-1.0);  // the wavelength is 1
Grid grid({4, 4}, 20);               // size, resolution
Field eps = grid.sample([](double x, double y) { return Complex(std::hypot(x - 2, y - 2) < 1 ? 6 : 1); });
ScalarHelmholtz physics(grid, omega);
LdosGradient r = physics.ldos_gradient(eps, omega, grid.point_source({2, 0.3}));
std::cout << r.ldos;                 // r.eps is the gradient, x index fastest
```

The benchmark is `cpp/build/bench_ldos 20 30 60` (resolutions). Set `OPENBLAS_NUM_THREADS=1` for one thread.

## Is a full port worth it?

Not for speed. Nearly all the time goes into the sparse factorization, which a library does in every language. Milliseconds
for one evaluation (assembly, factorization, solve, gradient) on a 4 × 4 domain, median of 10, lowest and highest of two or
more runs on the same 4-core Xeon at 2.1 GHz:

| | threads | 10 000 nodes | 22 500 nodes | 90 000 nodes |
|:---|---:|---:|---:|---:|
| C++ with UMFPACK | 1 | 18–32 | 62–85 | 353–451 |
| Rust with faer 0.24 | 1 | 26–34 | 84–93 | 369–464 |
| Rust with faer 0.24 | 4 | 41–44 | 123–128 | 577–591 |
| Julia with UMFPACK (default) | 1 | 21–31 | 55–96 | 388–461 |
| Julia with MKL Pardiso, `MKL_NUM_THREADS=1` (one run) | 1 | 13 | 32 | 169 |
| Julia with MKL Pardiso | 4 | 7–8 | 17–19 | 77–98 |

Timings on this shared machine vary by up to a factor of 1.8, so the single-threaded UMFPACK and faer rows are
equal within the noise. The choice of solver matters more than the language: Pardiso uses the symmetry of the matrix, which UMFPACK and faer's LU do not.

## License

This code is under the repository's MIT license, but UMFPACK is under the GPL. A program distributed with both has to follow
the GPL.
