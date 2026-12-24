# Rust trial port

↑ [Repository root](../README.md)

A small part of Uriel.jl in Rust, written to find out whether a full port is worthwhile. It computes the local density of
states (LDOS) of a point source and its gradient with the same discretization as the Julia package.

Covered: the 2D scalar wave equation (E_z polarization) with its perfectly matched layer, point sources, the LDOS at a real
or complex frequency, and its gradient with respect to ε and ω.

Not covered: 1D and 3D, the other wave equations, design regions with filter and projection, resonances and Q, symmetry
reduction, the optimizers and the upper bounds. Use the Julia package for those.

## Build and test

`make test-rust`, or `cargo test --release` in this folder. It needs Rust 1.95 or newer; the solver is
[faer](https://crates.io/crates/faer), which is written in Rust and needs no system library.

The test compares the LDOS, its gradient at all 720 nodes and its frequency derivatives with values from Uriel.jl, for a real
source and for a complex source at a complex frequency. They agree to a relative 10⁻¹⁰. It also checks the gradient against
finite differences.

## Example

```rust
use uriel::{c64, Grid, ScalarHelmholtz};

let omega = std::f64::consts::TAU; // the wavelength is 1
let grid = Grid::new([4.0, 4.0], 20.0, 0.5, 1e-8); // size, resolution, PML thickness and reflection
let source: Vec<c64> = grid.point_source([2.0, 0.3]).iter().map(|&b| c64::new(b, 0.0)).collect();
let eps = grid.sample(|x, y| c64::new(if (x - 2.0).hypot(y - 2.0) < 1.0 { 6.0 } else { 1.0 }, 0.0));
let physics = ScalarHelmholtz::new(grid, omega);
let r = physics.ldos_gradient(&eps, c64::new(omega, 0.0), &source)?;
println!("{}", r.ldos); // r.eps is the gradient, x index fastest
```

The benchmark is `cargo run --release --example bench_ldos -- 1 20 30 60`: threads, then resolutions.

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

faer's LU runs slower on 4 threads than on 1 at these sizes. A 3D problem, with larger dense blocks, was not tried.
