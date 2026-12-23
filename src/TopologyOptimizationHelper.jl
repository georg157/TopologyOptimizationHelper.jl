"""
    TopologyOptimizationHelper

The code of *Eigenvalue-accelerated LDOS optimization of high-Q optical resonances*
(Optics Express 34(5), 7629): maximize the LDOS at a resonance's own frequency Re ω₀ under a
frequency constraint, in 1D and 2D, with NLopt's CCSAQ. The code as published is
commit 8a0b588; this release adds structure, tests and bug fixes only.
"""
module TopologyOptimizationHelper
using SparseArrays
using LinearAlgebra
using NLopt
using KrylovKit
using Statistics
using Zygote
using FFTW

include("physics.jl")
include("design.jl")
include("solve.jl")
include("optimize.jl")
include("references.jl")

end
