# --------------------------------------------------------------------------------------
# Sparse direct solvers

# The sparse factorization behind every solve: (A, previous factorization or nothing) -> F
# with F \\ r. The previous one is reused for its symbolic analysis (A's pattern is fixed).
# `dense_block` tells that A holds one (the rim of a condensed problem), for the ordering.
_umfpack(A, F; dense_block = false) = F isa SparseArrays.UMFPACK.UmfpackLU ? lu!(F, A) : lu(A)
const _FACTORIZE = Ref{Any}(_umfpack)
# a fresh factorization with the selected backend (see set_linear_solver!)
_factor(A) = _FACTORIZE[](A, nothing)

"""
    set_linear_solver!(backend = :umfpack; threads = Sys.CPU_THREADS) -> backend

Choose the sparse direct solver behind every factorization:

* `:umfpack` (default): SparseArrays' UMFPACK LU, single-threaded.
* `:pardiso`: MKL Pardiso, a complex-symmetric LDLᵀ of the lower triangle (A = Aᵀ, see the
  physics invariants) on `threads` threads. Needs `import Pardiso` (a package extension;
  MKL, x86-64). It also sets BLAS to one thread: MKL's and OpenBLAS's threads otherwise
  compete for the same cores (measured 3× slower). On a 2D problem at 22 500 unknowns it
  factorizes 6× faster than UMFPACK on 4 threads; whole optimizations ran 3× faster.

Loading Pardiso (`import Pardiso`) on a machine with more than one core selects
`:pardiso` with all cores; call `set_linear_solver!(:umfpack)` to go back. The setting is
global and stays until changed.
"""
function set_linear_solver!(backend::Symbol = :umfpack; threads::Integer = Sys.CPU_THREADS)
    _FACTORIZE[] = backend == :umfpack ? _umfpack : _factorizer(Val(backend), Int(threads))
    backend
end
_factorizer(::Val{B}, threads) where {B} = throw(
    ArgumentError(
        B == :pardiso ? "the :pardiso linear solver needs `import Pardiso` (MKL, x86-64)" :
        "unknown linear solver :$B (use :umfpack or :pardiso)",
    ),
)
