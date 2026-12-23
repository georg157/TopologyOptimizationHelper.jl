# MKL Pardiso as the sparse factorization behind every solve: selected when Pardiso is
# loaded on a multi-core machine; set_linear_solver!(:umfpack) / (:pardiso; threads) to change
#
# Not part of the `Solve` module: Pardiso is optional, so this file is included by the package extension
# ext/TopologyOptimizationHelperPardisoExt.jl, which Julia loads together with Pardiso.

using TopologyOptimizationHelper, Pardiso, SparseArrays, LinearAlgebra
const TOH = TopologyOptimizationHelper

# A Pardiso LDLᵀ of a complex-symmetric A (its lower triangle; A = Aᵀ by the physics).
mutable struct PardisoFactorization
    ps::MKLPardisoSolver
    L::SparseMatrixCSC{ComplexF64, Int}
end

function _factorize(A, old, threads, dense_block)
    L = SparseMatrixCSC{ComplexF64, Int}(tril(A))
    if old isa PardisoFactorization && old.L.colptr == L.colptr && old.L.rowval == L.rowval
        old.L = L                                  # same pattern: numerical phase only
        set_phase!(old.ps, Pardiso.NUM_FACT)
        pardiso(old.ps, ComplexF64[], L, ComplexF64[])
        return old
    end
    ps = _solver(threads)
    # Nested dissection (the default) splits a dense block among its separators. Minimum degree
    # keeps it whole: 1.2-2× faster on every condensed problem, 2× slower on full grids.
    dense_block && set_iparm!(ps, 2, 0)
    set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    pardiso(ps, ComplexF64[], L, ComplexF64[])
    F = PardisoFactorization(ps, L)
    finalizer(F -> _release(F.ps), F)
    F
end

function _solver(threads)
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.COMPLEX_SYM)
    set_nprocs!(ps, threads)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    # iparm 8 = 0: MKL refines (two steps) only after perturbing small pivots. Not seen on our
    # systems (1D Q 4e7, 2D Q 7e4, 3D Maxwell to resolution 18: backward errors ~3e-16).
    set_iparm!(ps, 8, 0)
    ps
end
_release(ps) = (set_phase!(ps, Pardiso.RELEASE_ALL); pardiso(ps))

# The backend `set_linear_solver!(:pardiso)` selects
struct Backend
    threads::Int
end
(P::Backend)(A, F; dense_block = false) = _factorize(A, F, P.threads, dense_block)

# Pardiso can stop its factorization at the last unknowns and return their Schur complement,
# −A_IE A_EE⁻¹ A_EI once A_II is set to zero: about twice as fast as solving for every column
function TOH.Solve._eliminated(P::Backend, A, n)
    N, nr = size(A, 1), size(A, 1) - n
    (n == 0 || nr == 0) && return zeros(ComplexF64, nr, nr)
    L = SparseMatrixCSC{ComplexF64, Int}(tril(A))
    L.nzval[L.colptr[n + 1]:end] .= 0
    S, ps = zeros(ComplexF64, nr, nr), _solver(P.threads)
    set_iparm!(ps, 36, 1)
    set_perm!(ps, [i > n for i in 1:N])
    set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    # not `pardiso(...)`, which wants S to be N long
    Pardiso.ccall_pardiso(ps, N, L.nzval, L.colptr, L.rowval, 1, zeros(ComplexF64, N), S)
    _release(ps)
    -S
end

# one or many right-hand sides (many at once are several times cheaper each)
function Base.:\(F::PardisoFactorization, b::AbstractVecOrMat)
    x = zeros(ComplexF64, size(b))
    set_phase!(F.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    pardiso(F.ps, x, F.L, ComplexF64.(b))
    x
end

function TOH.Solve._factorizer(::Val{:pardiso}, threads::Int)
    BLAS.set_num_threads(1)
    Backend(threads)
end

# Loading Pardiso selects it on a multi-core machine (single-threaded it is slower than UMFPACK).
__init__() = Sys.CPU_THREADS > 1 && TOH.set_linear_solver!(:pardiso; threads = Sys.CPU_THREADS)
