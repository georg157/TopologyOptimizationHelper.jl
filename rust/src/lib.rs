//! Local density of states (LDOS) and its gradient for 2D scalar waves, −∇²v − ω²εv = b.
//!
//! A trial port of part of [Uriel.jl](https://github.com/georg157/Uriel.jl). It uses the same discretization, so the
//! numbers agree to round-off. Conventions: e^{-iωt}, c = 1. Fields are vectors with the x index running fastest.

mod grid;
mod helmholtz;

pub use faer::c64;
pub use grid::Grid;
pub use helmholtz::{LdosGradient, ScalarHelmholtz, SolverError};
