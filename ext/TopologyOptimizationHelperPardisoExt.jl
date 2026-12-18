# MKL Pardiso as the sparse factorization behind ShiftedSolver: selected when Pardiso is
# loaded on a multi-core machine; set_linear_solver!(:umfpack) / (:pardiso; threads) to change
module TopologyOptimizationHelperPardisoExt

using TopologyOptimizationHelper, Pardiso, SparseArrays, LinearAlgebra
const TOH = TopologyOptimizationHelper

# A Pardiso LDLᵀ of a complex-symmetric A (its lower triangle; A = Aᵀ by the physics).
mutable struct PardisoFactorization
    ps::MKLPardisoSolver
    L::SparseMatrixCSC{ComplexF64, Int}
end

function _factorize(A, old, threads)
    L = SparseMatrixCSC{ComplexF64, Int}(tril(A))
    if old isa PardisoFactorization && old.L.colptr == L.colptr && old.L.rowval == L.rowval
        old.L = L                                  # same pattern: numerical phase only
        set_phase!(old.ps, Pardiso.NUM_FACT)
        pardiso(old.ps, ComplexF64[], L, ComplexF64[])
        return old
    end
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.COMPLEX_SYM)
    set_nprocs!(ps, threads)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    set_iparm!(ps, 8, 0)        # no internal refinement: ShiftedSolver refines to its own target
    set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    pardiso(ps, ComplexF64[], L, ComplexF64[])
    F = PardisoFactorization(ps, L)
    finalizer(F) do F
        set_phase!(F.ps, Pardiso.RELEASE_ALL)
        pardiso(F.ps)
    end
    F
end

function Base.:\(F::PardisoFactorization, b::AbstractVector)
    x = zeros(ComplexF64, length(b))
    set_phase!(F.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    pardiso(F.ps, x, F.L, ComplexF64.(b))
    x
end

function TOH._factorizer(::Val{:pardiso}, threads::Int)
    BLAS.set_num_threads(1)
    (A, F) -> _factorize(A, F, threads)
end

# Loading Pardiso selects it on a multi-core machine (single-threaded it is slower than UMFPACK).
__init__() = Sys.CPU_THREADS > 1 && TOH.set_linear_solver!(:pardiso; threads = Sys.CPU_THREADS)

end
