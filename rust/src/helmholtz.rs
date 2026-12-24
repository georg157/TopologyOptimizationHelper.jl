use std::sync::Mutex;

use faer::linalg::solvers::{ShapeCore, Solve};
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{c64, Mat};

use crate::Grid;

/// The sparse factorization failed, for example because the matrix is singular.
#[derive(Clone, Debug)]
pub struct SolverError(String);

impl std::fmt::Display for SolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sparse LU factorization failed: {}", self.0)
    }
}
impl std::error::Error for SolverError {}

/// The LDOS with its derivatives.
#[derive(Clone, Debug)]
pub struct LdosGradient {
    pub ldos: f64,
    /// Gradient with respect to ε: δL = Re(Σ g δε) for a complex change δε.
    pub eps: Vec<c64>,
    /// Derivative with respect to the real part of ω, with the PML held fixed.
    pub omega_re: f64,
    /// Derivative with respect to the imaginary part of ω.
    pub omega_im: f64,
}

/// The operator A(ω) = K − ω² diag(ε), with K = −∇² including the PML evaluated at `omega_pml`.
///
/// K is complex symmetric (Kᵀ = K), so the adjoint solve is a solve with A itself.
pub struct ScalarHelmholtz {
    pub grid: Grid,
    k: SparseColMat<usize, c64>,
    /// Positions of the diagonal entries in the values of K.
    diagonal: Vec<usize>,
    /// Fill-reducing ordering and pattern of the factors, the same for every ε and ω.
    symbolic: Mutex<Option<SymbolicLu<usize>>>,
}

impl ScalarHelmholtz {
    pub fn new(grid: Grid, omega_pml: f64) -> Self {
        let [nx, ny] = grid.n;
        let [dx, dy] = [0, 1].map(|a| second_derivative(&grid, a, omega_pml));
        let mut entries = Vec::with_capacity(5 * grid.len());
        for j in 0..ny {
            for i in 0..nx {
                let k = grid.index(i, j);
                entries.push(Triplet::new(k, k, dx.0[i] + dy.0[j]));
                if i + 1 < nx {
                    entries.push(Triplet::new(k, k + 1, dx.1[i]));
                    entries.push(Triplet::new(k + 1, k, dx.1[i]));
                }
                if j + 1 < ny {
                    entries.push(Triplet::new(k, k + nx, dy.1[j]));
                    entries.push(Triplet::new(k + nx, k, dy.1[j]));
                }
            }
        }
        let n = grid.len();
        let k = SparseColMat::try_new_from_triplets(n, n, &entries).expect("indices are in range");
        let (starts, rows) = (k.symbolic().col_ptr(), k.symbolic().row_idx());
        let diagonal = (0..n)
            .map(|c| starts[c] + rows[starts[c]..starts[c + 1]].binary_search(&c).expect("K has a full diagonal"))
            .collect();
        Self { grid, k, diagonal, symbolic: Mutex::new(None) }
    }

    fn factorize(&self, eps: &[c64], omega: c64) -> Result<Lu<usize, c64>, SolverError> {
        assert_eq!(eps.len(), self.grid.len(), "eps needs one value per grid node");
        let mut a = self.k.clone();
        let values = a.val_mut();
        for (&d, &e) in self.diagonal.iter().zip(eps) {
            values[d] -= omega * omega * e;
        }
        let mut cached = self.symbolic.lock().unwrap();
        if cached.is_none() {
            *cached = Some(SymbolicLu::try_new(a.symbolic()).map_err(|e| SolverError(format!("{e:?}")))?);
        }
        let symbolic = cached.clone().unwrap();
        drop(cached);
        Lu::try_new_with_symbolic(symbolic, a.as_ref()).map_err(|e| SolverError(format!("{e:?}")))
    }

    /// Local density of states Im(b† A(ω)⁻¹ b) of the source `b`, not normalized to vacuum.
    pub fn ldos(&self, eps: &[c64], omega: c64, b: &[c64]) -> Result<f64, SolverError> {
        let v = solve(&self.factorize(eps, omega)?, b);
        Ok(b.iter().zip(&v).map(|(b, v)| b.conj() * v).sum::<c64>().im)
    }

    /// The LDOS and its derivatives: one factorization, and one solve for a real source or two for a complex one.
    pub fn ldos_gradient(&self, eps: &[c64], omega: c64, b: &[c64]) -> Result<LdosGradient, SolverError> {
        let lu = self.factorize(eps, omega)?;
        let v = solve(&lu, b);
        // z = b†v is holomorphic in ε and ω; its adjoint field is A⁻ᵀ conj(b) = A⁻¹ conj(b)
        let conj_b: Vec<c64> = b.iter().map(|b| b.conj()).collect();
        let adjoint = if b.iter().all(|b| b.im == 0.0) { v.clone() } else { solve(&lu, &conj_b) };
        let z: c64 = conj_b.iter().zip(&v).map(|(b, v)| b * v).sum();
        let product: Vec<c64> = adjoint.iter().zip(&v).map(|(a, v)| a * v).collect();
        let dz_domega = omega * 2.0 * product.iter().zip(eps).map(|(p, e)| p * e).sum::<c64>();
        // L = Im z, so its gradient is −i dz/dε = −i ω² av
        let factor = c64::new(0.0, -1.0) * omega * omega;
        let eps = product.iter().map(|p| factor * p).collect();
        Ok(LdosGradient { ldos: z.im, eps, omega_re: dz_domega.im, omega_im: dz_domega.re })
    }
}

fn solve(lu: &Lu<usize, c64>, b: &[c64]) -> Vec<c64> {
    assert_eq!(b.len(), lu.nrows(), "the source needs one value per grid node");
    let x = lu.solve(Mat::from_fn(b.len(), 1, |i, _| b[i]));
    x.col_as_slice(0).to_vec()
}

/// Diagonal and off-diagonal of −∂²/∂x² along one axis with the PML, √S Dᵀ S′ D √S for S = 1/(1 + iσ/ω_pml) on the
/// nodes and S′ midway between them. The factors √S make it symmetric.
fn second_derivative(grid: &Grid, axis: usize, omega_pml: f64) -> (Vec<c64>, Vec<c64>) {
    let (n, h) = (grid.n[axis], grid.h[axis]);
    let s = |xi: f64| c64::new(1.0, grid.sigma(axis, xi) / omega_pml).inv();
    let node: Vec<c64> = (1..=n).map(|i| s(i as f64 * h)).collect();
    let middle: Vec<c64> = (0..=n).map(|i| s((i as f64 + 0.5) * h) / (h * h)).collect();
    let diagonal = (0..n).map(|i| node[i] * (middle[i] + middle[i + 1])).collect();
    let off = (0..n - 1).map(|i| -node[i].sqrt() * middle[i + 1] * node[i + 1].sqrt()).collect();
    (diagonal, off)
}
