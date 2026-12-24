# MKL Pardiso as the sparse factorization behind every solve: `set_linear_solver!(:pardiso; threads)`.

import Pardiso
using Pardiso:
    MKLPardisoSolver, fix_iparm!, pardiso, pardisoinit, set_iparm!, set_matrixtype!, set_nprocs!, set_perm!, set_phase!

# A Pardiso LDLᵀ of a complex-symmetric A: its lower triangle (A = Aᵀ by the physics) with MKL's integer type, since the
# wrapper converts any other one at every call. `lower` holds the triangle's positions among the stored entries of A.
mutable struct PardisoFactorization
    ps::MKLPardisoSolver
    L::SparseMatrixCSC{ComplexF64, Pardiso.MklInt}
    lower::Vector{Int}
    colptr::Vector{Int}                # the pattern of A
    rowval::Vector{Int}
end
_same_pattern(F, A) = (F.colptr === A.colptr || F.colptr == A.colptr) && (F.rowval === A.rowval || F.rowval == A.rowval)

function _factorize(A, old, threads, dense_block)
    if old isa PardisoFactorization && _same_pattern(old, A)
        map!(k -> A.nzval[k], old.L.nzval, old.lower)      # numerical phase only
        set_phase!(old.ps, Pardiso.NUM_FACT)
        pardiso(old.ps, ComplexF64[], old.L, ComplexF64[])
        return old
    end
    L = SparseMatrixCSC{ComplexF64, Pardiso.MklInt}(tril(A))
    lower = [k for j in axes(A, 2) for k in nzrange(A, j) if A.rowval[k] >= j]
    ps = _solver(threads)
    # Nested dissection (the default) splits a dense block among its separators. Minimum degree
    # keeps it whole: 1.2-2× faster on every condensed problem, 2× slower on full grids.
    dense_block && set_iparm!(ps, 2, 0)
    set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    pardiso(ps, ComplexF64[], L, ComplexF64[])
    F = PardisoFactorization(ps, L, lower, A.colptr, A.rowval)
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
(solver::Backend)(A, F; dense_block = false) = _factorize(A, F, solver.threads, dense_block)

# Pardiso can stop its factorization at the last unknowns and return their Schur complement,
# −A_IE A_EE⁻¹ A_EI once A_II is set to zero: about twice as fast as solving for every column
function _eliminated(P::Backend, A, n, old = nothing)
    N, nr = size(A, 1), size(A, 1) - n
    (n == 0 || nr == 0) && return zeros(ComplexF64, nr, nr), old
    L = SparseMatrixCSC{ComplexF64, Pardiso.MklInt}(tril(A))
    L.nzval[L.colptr[n + 1]:end] .= 0
    S, ps = zeros(ComplexF64, nr, nr), old
    if ps === nothing
        ps = _solver(P.threads)
        set_iparm!(ps, 36, 1)
        set_perm!(ps, [i > n for i in 1:N])
        set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    else
        set_phase!(ps, Pardiso.NUM_FACT)
    end
    # not `pardiso(...)`, which wants S to be N long
    Pardiso.ccall_pardiso(ps, N, L.nzval, L.colptr, L.rowval, 1, zeros(ComplexF64, N), S)
    -S, ps
end
_discard(ps::MKLPardisoSolver) = _release(ps)

# one or many right-hand sides (many at once are several times cheaper each)
function Base.:\(F::PardisoFactorization, b::AbstractVecOrMat)
    x = zeros(ComplexF64, size(b))
    set_phase!(F.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    pardiso(F.ps, x, F.L, ComplexF64.(b))
    x
end

function _factorizer(::Val{:pardiso}, threads::Int)
    Pardiso.mkl_is_available() ||
        throw(ArgumentError("the :pardiso linear solver needs MKL, which exists only for x86-64 Linux and Windows"))
    BLAS.set_num_threads(1)
    # `set_nprocs!` limits Pardiso but not the MKL routines it calls: with one thread, those would still start one per
    # core for every small block (whole optimizations measured 4× slower in 2D, 7× in 3D)
    ccall((:MKL_Set_Num_Threads, Pardiso.libmkl_rt), Cvoid, (Cint,), threads)
    Backend(threads)
end
