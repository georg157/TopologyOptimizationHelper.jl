# Verbatim copy of the paper-v1 implementation (src/ at tag paper-v1), minus PyPlot,
# kept ONLY so benchmarks/paper comparisons can run old vs. new side by side. Do not use.
module Legacy
using SparseArrays, LinearAlgebra, NLopt, KrylovKit, Statistics, Zygote, FFTW
##### functions.jl 


# Approximate the operator A that solves Au = b
function Maxwell1d(L, ε, ω; dpml=0.5, resolution=20, Rpml=1e-20, ω_pml=ω)
    # PML σ = σ₀ x², with σ₀ chosen so that the round-trip reflection is Rpml
    σ₀ = -log(Rpml) / (4dpml^3/3)
    M = round(Int, (L+2dpml) * resolution)
    dx = (L+2dpml) / (M+1)
    x = (1:M) * dx # x grid
    
    # 1st derivative matrix
    o = ones(M)/dx
    D = spdiagm(M+1,M, -1 => -o, 0 => o)
    
    # Need PML scale factors 1/(1+iσ/ω) at x and x' points
    σ = [ξ < dpml ? σ₀*(dpml-ξ)^2 : ξ > L+dpml ? σ₀*(ξ-(L+dpml))^2 : 0.0 for ξ in x]
    sqrtΣ = spdiagm(@. sqrt(inv(1 + (im/ω_pml)*σ)))
    x′ = ((0:M) .+ 0.5) .* dx # 1st-derivative grid points
    σ′ = [ξ < dpml ? σ₀*(dpml-ξ)^2 : ξ > L+dpml ? σ₀*(ξ-(L+dpml))^2 : 0.0 for ξ in x′]
    Σ′ = spdiagm(@. inv(1 + (im/ω_pml)*σ′))

    # 2nd derivative matrix and PML layer
    # Adjusting layer to make the matrix A symmetric
    x = x .- dpml
    A = sqrtΣ * D' * Σ′ * D * sqrtΣ - spdiagm(ω^2 .* ε)

    return A, x  
end
export Maxwell1d


function LDOS_Optimize(L, ε, ω, b; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, design_width=L, fixed_width=0)
    A, x = Maxwell1d(L, ε, ω; dpml, resolution, Rpml)
    D² = A + spdiagm(ω^2 .* ε)
    M = length(x)
    LDOS_vals = Float64[]
    omegas = ComplexF64[]
    
    function LDOS_obj(ε, grad)
        A = D² - spdiagm(ω^2 .* ε)
        LDOS, ∇LDOS = ∇_ε_LDOS(A, ω, b)
        grad .= ∇LDOS
        push!(LDOS_vals, LDOS)

        A_now, _ = Maxwell1d(L, ε, ω; resolution, dpml, Rpml)
        ω₀_now = sqrt(Arnoldi_eig(A_now, ε, ω, b)[1])
        push!(omegas, ω₀_now)
        
        return LDOS
    end

    design_indices = (-design_width/2 .< x .- mean(x) .< design_width/2) .& .!(-fixed_width/2 .< x .- mean(x) .< fixed_width/2)
    ub = copy(ε)
    lb = copy(ε)
    ub[design_indices] .= 12
    lb[design_indices] .= 1
    opt = Opt(:LD_CCSAQ, M)
    opt.lower_bounds = lb
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = LDOS_obj

    (LDOS_opt, ε_opt, ret) = optimize(opt, ε)
    A_opt, _ = Maxwell1d(L, ε_opt, ω; resolution, dpml, Rpml)
    ω₀_opt = sqrt(Arnoldi_eig(A_opt, ε_opt, ω, b)[1])
    Q_opt = -real(ω₀_opt) / 2imag(ω₀_opt)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀_opt
    @show Q_opt
    
    return LDOS_opt, ε_opt, LDOS_vals, omegas, x
end
export LDOS_Optimize


# Our proposed theoretical, near optimal solution to the system above
function Fabry_Perot_epsilon(L, x; λ=1, n=round(2*L/λ - 2))
    if x > L || x < 0 || abs(x - L/2) < λ/4
        return 1 
    end

    d1 = λ/4
    d12 = d1/sqrt(12)
    period = d1 + d12

    for k in 0:n
        s_k = λ/4 + k * period

        if s_k < abs(x - L/2) <= s_k + d12
            return 12
        end
    end

    return 1
end
export Fabry_Perot_epsilon


function mod_LDOS_Optimize(L, ε, ω, b, x₀; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, ω_pml=ω, design_width=L)
    A, x = Maxwell1d(L, ε, ω; dpml, resolution, Rpml)
    D² = A + ω^2 .* spdiagm(ε)
    M = length(x)
    LDOS_vals = Float64[]
    omegas = ComplexF64[]
    
    function mod_LDOS_obj(ε, grad)
        E = spdiagm(ε)
        E⁻¹ = spdiagm(1 ./ ε)
        A = D² - real(ω)^2 .* E
        C = E⁻¹ * A
        LU = lu(C)
        vals, vecs, _ = eigsolve(z -> LU \ z, x₀, 1, :LM, Arnoldi())
        vals = sqrt.(1 ./ vals .+ ω^2)
        ω₀, u₀ = vals[1], vecs[1]
        A₀ = D² - real(ω₀)^2 .* E
        v = A₀ \ b
        w = conj.(v)
        LDOS = -imag(v' * b)

        if !isempty(grad) 
            ∂LDOS_∂ε = real(ω₀)^2 * imag.(v.^2)
            ∂LDOS_∂ω = -2real(ω₀) * imag(v' * E * w)
            ∂ω_∂ε = -ω₀ .* u₀.^2 ./ 2sum(u₀.^2 .* ε)
            ∇LDOS = ∂LDOS_∂ε .+  ∂LDOS_∂ω .* real.(∂ω_∂ε)

            grad .= ∇LDOS
        end

        push!(LDOS_vals, LDOS)
        push!(omegas, ω₀)
        
        return LDOS
    end

    function freq_constraint(ε, grad)
        ω₀, ∂ω_∂ε = Eigengradient(A, ε, ω, x₀)
        if !isempty(grad) 
            grad .= -real.(∂ω_∂ε)
        end

        return ω - real(ω₀)
    end

    design_indices = -design_width / 2 .< x .- mean(x) .< design_width / 2
    ub = ones(M)
    ub[design_indices] .= 12
    
    opt = Opt(:LD_CCSAQ, M)
    # opt.params["verbosity"] = 1
    opt.lower_bounds = 1
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = mod_LDOS_obj
    # opt.initial_step = 1e-3
    inequality_constraint!(opt, freq_constraint)


    (LDOS_opt, ε_opt, ret) = optimize(opt, ε)
    ω₀ = omegas[end]
    Q = -real(ω₀) / 2imag(ω₀)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀
    @show Q
    
    return LDOS_opt, ε_opt, LDOS_vals, omegas, x
end
export mod_LDOS_Optimize
##### functions2d.jl

function Maxwell2d(Lx, Ly, ε, ω; dpml=0.5, resolution=20, Rpml=1e-20, ω_pml=ω)
    ε = vec(ε)
    # PML σ = σ₀ x²/dpml², with σ₀ chosen so that the round-trip reflection is Rpml
    σ₀ = -log(Rpml) / (4dpml/3)
    
    M = round(Int, (Lx+2dpml) * resolution)
    N = round(Int, (Ly+2dpml) * resolution)
    dx = (Lx+2dpml) / (M+1)
    dy = (Ly+2dpml) / (N+1)
    x = (1:M) * dx # x grid
    y = (1:N) * dy # y grid
    x′ = @. ((0:M) + 0.5) * dx # 1st-derivative grid points
    y′ = @. ((0:N) + 0.5) * dy
    
    # 1st-derivative matrices
    ox = ones(M) / dx
    oy = ones(N) / dy
    Dx = spdiagm(M+1,M, -1 => -ox, 0 => ox)
    Dy = spdiagm(N+1,N, -1 => -oy, 0 => oy)
    
    # PML complex "stretch" factors 1/(1+iσ/ω_pml) at both x and x' points:
    σx = [ξ < dpml ? σ₀*(dpml-ξ)^2 : ξ > Lx+dpml ? σ₀*(ξ-(Lx+dpml))^2 : 0.0 for ξ in x]
    sqrtΣx = spdiagm(@. sqrt(inv(1 + (im/ω_pml)*σx)))
    σx′ = [ξ < dpml ? σ₀*(dpml-ξ)^2 : ξ > Lx+dpml ? σ₀*(ξ-(Lx+dpml))^2 : 0.0 for ξ in x′]
    Σx′ = spdiagm(@. inv(1 + (im/ω_pml)*σx′))
    # similarly for y and y':
    σy = [ξ < dpml ? σ₀*(dpml-ξ)^2 : ξ > Ly+dpml ? σ₀*(ξ-(Ly+dpml))^2 : 0.0 for ξ in y]
    sqrtΣy = spdiagm(@. sqrt(inv(1 + (im/ω_pml)*σy)))
    σy′ = [ξ < dpml ? σ₀*(dpml-ξ)^2 : ξ > Ly+dpml ? σ₀*(ξ-(Ly+dpml))^2 : 0.0 for ξ in y′]
    Σy′ = spdiagm(@. inv(1 + (im/ω_pml)*σy′))
    
    # stretched 2nd-derivative matrices
    D2x = sqrtΣx * Dx' * Σx′ * Dx * sqrtΣx
    D2y = sqrtΣy * Dy' * Σy′ * Dy * sqrtΣy
    
    # combine x and y with Kronecker products
    Ix = spdiagm(ones(M))
    Iy = spdiagm(ones(N))
    x = x .- dpml
    y = y .- dpml
    return kron(Ix, D2y) + kron(D2x, Iy) - spdiagm(ω^2 .* ε), x, y
end
export Maxwell2d


function LDOS_Optimize2d(Lx, Ly, ρ, ω, b; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, design_dimensions=(Lx, Ly), max_mat=11, mat_loss=0)
    ε = (max_mat + mat_loss * im) * ρ .+ 1
    A, x, y = Maxwell2d(Lx, Ly, ε, ω; dpml, resolution, Rpml)
    ε = vec(ε)
    ρ = vec(ρ)
    b = vec(b)
    D² = A + spdiagm(ω^2 .* ε)
    M, N = length(x), length(y)
    LDOS_vals = Float64[]
    omegas = ComplexF64[]
    iter = 1
    
    function LDOS_obj(ρ, grad)
        ε = (max_mat + mat_loss * im) * ρ .+ 1
        A = D² - spdiagm(ω^2 .* ε)
        LDOS, ∇LDOS = ∇_ε_LDOS(A, ω, b)
        grad .= ∇LDOS
        push!(LDOS_vals, LDOS)

        A_now, _, _ = Maxwell2d(Lx, Ly, reshape(ε, N,M), ω; resolution)
        ω₀_now = sqrt(Arnoldi_eig(A_now, ε, ω, vec(b))[1])
        push!(omegas, ω₀_now)
        @show iter, LDOS
        iter += 1
        return LDOS
    end

    design_x, design_y = design_dimensions
    x_indices = -design_x / 2 .< x .- mean(x) .< design_x / 2
    y_indices = -design_y / 2 .< y .- mean(y) .< design_y / 2
    ub = zeros(N,M)
    ub[y_indices, x_indices] .= 1
    ub = vec(ub)
    
    opt = Opt(:LD_CCSAQ, M * N)
    opt.lower_bounds = 0
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = LDOS_obj

    (LDOS_opt, ρ_opt, ret) = optimize(opt, ρ)
    ε_opt = (max_mat + mat_loss * im) * ρ_opt .+ 1
    A_opt, _, _ = Maxwell2d(Lx, Ly, ε_opt, ω; resolution)
    ω₀_opt = sqrt(Arnoldi_eig(A_opt, vec(ε_opt), ω, vec(b))[1])
    Q_opt = -real(ω₀_opt) / 2imag(ω₀_opt)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀_opt
    @show Q_opt
    
    return LDOS_opt, reshape(ε_opt, N,M), LDOS_vals, omegas, x, y
end
export LDOS_Optimize2d


function mod_LDOS_Optimize2d(Lx, Ly, ρ, ω, b, x₀; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, design_dimensions=(Lx,Ly), max_mat=11, mat_loss=0)
    ε = (max_mat + mat_loss * im) * ρ .+ 1
    A, x, y = Maxwell2d(Lx, Ly, ε, ω; dpml, resolution, Rpml)
    ε = vec(ε)
    ρ = vec(ρ)
    b = vec(b)
    D² = A + ω^2 .* spdiagm(ε)
    M, N = length(x), length(y)
    mod_LDOS_vals = Float64[]
    mod_omegas = ComplexF64[]
    iter = 1
    
    function mod_LDOS_obj(ρ, grad)
        ε = (max_mat + mat_loss * im) * ρ .+ 1 
        E = spdiagm(ε)
        E⁻¹ = spdiagm(1 ./ ε)
        A = D² - real(ω)^2 .* E
        C = E⁻¹ * A
        LU = lu(C)
        vals, vecs, _ = eigsolve(z -> LU \ z, x₀, 1, :LM, Arnoldi())
        vals = sqrt.(1 ./ vals .+ ω^2)
        ω₀, u₀ = vals[1], vecs[1]
        A₀ = D² - real(ω₀)^2 .* E
        v = A₀ \ b
        w = conj.(v)
        LDOS = -imag(v' * b)
        
        reals = real.(vals)
        imaginaries = imag.(vals)
        if !isempty(grad) 
            ∂LDOS_∂ε = -imag.(real(ω₀)^2 .* w.^2)
            ∂LDOS_∂ω = -imag(2real(ω₀) .* sum(w.^2 .* conj.(ε)))
            ∂ω_∂ε = -ω₀ .* u₀.^2 ./ 2sum(u₀.^2 .* ε)
            ∇LDOS = ∂LDOS_∂ε .+  ∂LDOS_∂ω .* real.(∂ω_∂ε)

            grad .= ∇LDOS
        end

        push!(mod_LDOS_vals, LDOS)
        push!(mod_omegas, ω₀)
        @show iter, LDOS
        iter += 1
        return LDOS
    end

    function freq_constraint(ρ, grad)
        ε = (max_mat + mat_loss * im) * ρ .+ 1
        ω₀, ∂ω_∂ε = Eigengradient(A, ε, ω, x₀)
        if !isempty(grad) 
            grad .= -real.(∂ω_∂ε)
        end

        return ω - real(ω₀)
    end

    design_x, design_y = design_dimensions
    x_indices = -design_x / 2 .< x .- mean(x) .< design_x / 2
    y_indices = -design_y / 2 .< y .- mean(y) .< design_y / 2
    ub = zeros(N,M)
    ub[y_indices, x_indices] .= 1
    ub = vec(ub)
    
    opt = Opt(:LD_CCSAQ, M * N)
    # opt.params["verbosity"] = 1
    opt.lower_bounds = 0
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = mod_LDOS_obj
    # opt.initial_step = 1e-3
    inequality_constraint!(opt, freq_constraint)

    (mod_LDOS_opt, mod_ρ_opt, ret) = optimize(opt, ρ)
    mod_ε_opt = (max_mat + mat_loss * im) * mod_ρ_opt .+ 1
    A_opt, _, _ = Maxwell2d(Lx, Ly, mod_ε_opt, ω; resolution)
    ω₀_opt = sqrt(Arnoldi_eig(A_opt, vec(mod_ε_opt), ω, vec(b))[1])
    Q_opt = -real(ω₀_opt) / 2imag(ω₀_opt)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀_opt
    @show Q_opt
    
    return mod_LDOS_opt, reshape(mod_ε_opt, N,M), mod_LDOS_vals, mod_omegas, x, y
end
export mod_LDOS_Optimize2d
##### gradients.jl


# Compute the LDOS and gradient of a system given a matrix A, vector b, and frequency ω
function ∇_ε_LDOS(A, ω, b; α=0)
    # derivative of matrix A with respect to vector ε
    v = A \ b
    w = conj.(A) \ b

    LDOS = -imag(v' * b)
    ∇_epsilon_LDOS = ω^2 * imag.(v.^2)

    return LDOS, ∇_epsilon_LDOS
end
export ∇_ε_LDOS


# Compute LDOS given the necessary parameters to compute the operator A
function Just_LDOS(L, ε, ω, b; resolution=20, dpml=2, Rpml=1e-20, ω_pml=ω)
    A, x = Maxwell1d(L, ε, ω; resolution, dpml, Rpml, ω_pml)
    LDOS, _ = ∇_ε_LDOS(A, ω, b)
    
    return LDOS
end
export Just_LDOS


# Use Krylov subspace methods to solve for eigenvalues
function Arnoldi_eig(A, ε, ω, x₀)
    # Recall that we have Au = b
    ##### A(ω) = -(∇² + ω²E)
    ##### E = spdiagm(ε)

    # We want to solve for ωₖ² in -∇²xₖ = ωₖ²Ex
    # i.e. solve E⁻¹(-∇²)xₖ = ωₖ²xₖ
    # Given design ω, we solve for [E⁻¹(-∇²) - ω²I]⁻¹yₖ = [E⁻¹A(ω)]⁻¹yₖ = M⁻¹yₖ = λₖyₖ
    ##### M = E⁻¹A
    # After manipulating, this will give us the ωₖ closest to ω
    ##### yₖ = λₖMyₖ => Myₖ = λₖ⁻¹yₖ => -E⁻¹∇²yₖ = (ω² + λₖ⁻¹)yₖ = μₖyₖ

    # Return μₖ and yₖ
    E⁻¹ = spdiagm(1 ./ ε)
    M = E⁻¹ * A
    LU = lu(M)
    vals, vecs, info = eigsolve(z -> LU \ z, x₀, 1, :LM, Arnoldi())
    # If the optimizer ignores the constraint, use
    # EigSorter(λ -> real(sqrt(1 / λ + ω^2)) <= ω ? abs(λ) : -Inf, rev=true)
    # instead of :LM
    λₖ, yₖ = vals[1], vecs[1]
    return 1 / λₖ + ω^2, yₖ
end
export Arnoldi_eig


function Eigengradient(A, ε, ω, x₀)
    # We solve for ω₀² := μₖ and u₀ := yₖ
    ω₀², u₀ = Arnoldi_eig(A, ε, ω, x₀)
    ω₀ = sqrt(ω₀²)
    # Return gradient ∂ω₀/∂ε
    
    return ω₀, -ω₀ .* u₀.^2 ./ 2sum(u₀.^2 .* ε)
end
export Eigengradient


function ∇_ω_LDOS(A, ε, ω, b)
    E = spdiagm(ε)
    v = A \ b
    w = conj.(A) \ b

    return -imag(2ω .* v' * E * w)
end
export ∇_ω_LDOS


function Improved_∇_ε_LDOS(D², ε, ω, b, x₀)
    E = spdiagm(ε)
    A = D² - ω^2 .* E
    ω₀², u₀ = Arnoldi_eig(A, ε, ω, x₀)
    ω₀ = sqrt(ω₀²)
    A₀ = D² - real(ω₀)^2 .* E
    v = A₀ \ b
    w = conj.(A₀) \ b

    LDOS = -imag(v' * b)
    ∂LDOS_∂ε = -imag.(real(ω₀)^2 .* conj.(v) .* w)
    ∂LDOS_∂ω = -imag(2real(ω₀) .* v' * E * w)
    ∂ω_∂ε = -ω₀ .* u₀.^2 ./ 2sum(u₀.^2 .* ε)
    ∇LDOS = ∂LDOS_∂ε .+  ∂LDOS_∂ω .* real.(∂ω_∂ε)

    return LDOS, ∇LDOS, ω₀

    # E = spdiagm(ε)
    # A = D² - ω^2 .* E
    # ω₀, ∂ω_∂ε = Eigengradient(A, ε, ω, x₀)
    # @show real(ω₀) - ω
    # Libc.flush_cstdio()
    # A₀ = D² - real(ω₀)^2 .* E
    # LDOS, ∂LDOS_∂ε = ∇_ε_LDOS(A₀, b, real(ω₀))

    # if !isempty(grad) 
    #     ∂LDOS_∂ω = ∇_ω_LDOS(A₀, b, ε, real(ω₀))
    #     ∇LDOS = ∂LDOS_∂ε .+  ∂LDOS_∂ω .* real.(∂ω_∂ε)

    #     grad .= ∇LDOS
end


function Just_Improved_LDOS(L, ε, ω, b; resolution=20, dpml=2, Rpml=1e-20, ω_pml=ω)
    A, x = Maxwell1d(L, ε, ω; resolution, dpml, Rpml, ω_pml)
    ω₀ = Maxwell_omega(L, ε, ω, b)
    A₀, _ = Maxwell1d(L, ε, real(ω₀); ω_pml=ω)
    LDOS, _ = ∇_ε_LDOS(A₀, real(ω₀), b)
    
    return LDOS
end
export Just_Improved_LDOS


function Maxwell_omega(L, ε, ω, x₀; resolution=20, dpml=2, Rpml=1e-20, ω_pml=ω)
    A, _ = Maxwell1d(L, ε, ω; resolution, dpml, Rpml, ω_pml)
    eigval, _ = Arnoldi_eig(A, ε, ω, x₀)
    
    return sqrt(eigval)
end
export Maxwell_omega
##### further_refinements.jl

function log_LDOS_Optimize2d(Lx, Ly, ε, ω, b; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, design_dimensions=(Lx, Ly), α=0)
    A, x, y = Maxwell2d(Lx, Ly, ε, ω; dpml, resolution, Rpml)
    ε = vec(ε)
    b = vec(b)
    D² = A + spdiagm(ω^2 .* ε)
    M, N = length(x), length(y)
    log_LDOS_vals = Float64[]
    log_omegas = ComplexF64[]
    
    function log_LDOS_obj(ε, grad)
        A = D² - spdiagm(ω^2 .* ε .* (1 + α * im))
        LDOS, ∇LDOS = ∇_ε_LDOS(A, ω, b; α)
        log_LDOS = log(abs(LDOS))
        grad .= ∇LDOS / LDOS
        push!(log_LDOS_vals, log_LDOS)

        A_now, _, _ = Maxwell2d(Lx, Ly, reshape(ε, N,M), ω; resolution)
        ω₀_now = sqrt(Arnoldi_eig(A_now, ε, ω, vec(b))[1])
        push!(log_omegas, ω₀_now)
        return log_LDOS
    end

    design_x, design_y = design_dimensions
    x_indices = -design_x / 2 .< x .- mean(x) .< design_x / 2
    y_indices = -design_y / 2 .< y .- mean(y) .< design_y / 2
    ub = ones(N,M)
    ub[y_indices, x_indices] .= 12
    ub = vec(ub)
    
    opt = Opt(:LD_CCSAQ, M * N)
    opt.lower_bounds = 1
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = log_LDOS_obj

    (log_LDOS_opt, log_ε_opt, ret) = optimize(opt, ε)
    A_opt, _, _ = Maxwell2d(Lx, Ly, log_ε_opt, ω; resolution)
    ω₀_opt = sqrt(Arnoldi_eig(A_opt, vec(log_ε_opt), ω, vec(b))[1])
    Q_opt = -real(ω₀_opt) / 2imag(ω₀_opt)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀_opt
    @show Q_opt
    
    return log_LDOS_opt, reshape(log_ε_opt, N,M), log_LDOS_vals, log_omegas, x, y
end
export log_LDOS_Optimize2d


function mod_log_LDOS_Optimize2d(Lx, Ly, ε, ω, b, x₀; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, design_dimensions=(Lx,Ly))
    A, x, y = Maxwell2d(Lx, Ly, ε, ω; dpml, resolution, Rpml)
    ε = vec(ε)
    b = vec(b)
    D² = A + ω^2 .* spdiagm(ε)
    M, N = length(x), length(y)
    mod_log_LDOS_vals = Float64[]
    mod_log_omegas = ComplexF64[]
    
    function mod_log_LDOS_obj(ε, grad)
        E = spdiagm(ε)
        E⁻¹ = spdiagm(1 ./ ε)
        A = D² - ω^2 .* E
        C = E⁻¹ * A
        LU = lu(C)
        vals, vecs, _ = eigsolve(z -> LU \ z, x₀, 1, :LM, Arnoldi(tol=1e-4, maxiter=5000))
        vals = sqrt.(1 ./ vals .+ ω^2)
        ω₀, u₀ = vals[1], vecs[1]
        A₀ = D² - real(ω₀)^2 .* E
        v = A₀ \ b
        w = conj.(v)
        LDOS = -imag(v' * b)
        log_LDOS = log(abs(LDOS))
        
        reals = real.(vals)
        imaginaries = imag.(vals)
        if !isempty(grad) 
            ∂log_LDOS_∂ε = -imag.(real(ω₀)^2 .* w.^2) / LDOS
            ∂log_LDOS_∂ω = -imag(2real(ω₀) .* sum(w.^2 .* ε)) / LDOS
            ∂ω_∂ε = -ω₀ .* u₀.^2 ./ 2sum(u₀.^2 .* ε)
            ∇LDOS = ∂log_LDOS_∂ε .+  ∂log_LDOS_∂ω .* real.(∂ω_∂ε)

            grad .= ∇LDOS
        end

        push!(mod_log_LDOS_vals, log_LDOS)
        push!(mod_log_omegas, ω₀)

        return log_LDOS
    end

    function freq_constraint(ε, grad)
        ω₀, ∂ω_∂ε = Eigengradient(A, ε, ω, x₀)
        if !isempty(grad) 
            grad .= -real.(∂ω_∂ε)
        end

        return ω - real(ω₀)
    end

    design_x, design_y = design_dimensions
    x_indices = -design_x / 2 .< x .- mean(x) .< design_x / 2
    y_indices = -design_y / 2 .< y .- mean(y) .< design_y / 2
    ub = ones(N,M)
    ub[y_indices, x_indices] .= 12
    ub = vec(ub)
    
    opt = Opt(:LD_CCSAQ, M * N)
    # opt.params["verbosity"] = 1
    opt.lower_bounds = 1
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = mod_log_LDOS_obj
    opt.initial_step = 1e-3
    inequality_constraint!(opt, freq_constraint)

    (mod_log_LDOS_opt, mod_log_ε_opt, ret) = optimize(opt, ε)
    A_opt, _, _ = Maxwell2d(Lx, Ly, mod_log_ε_opt, ω; resolution)
    ω₀_opt = sqrt(Arnoldi_eig(A_opt, vec(mod_log_ε_opt), ω, vec(b))[1])
    Q_opt = -real(ω₀_opt) / 2imag(ω₀_opt)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀_opt
    @show Q_opt
    
    return mod_log_LDOS_opt, reshape(mod_log_ε_opt, N,M), mod_log_LDOS_vals, mod_log_omegas, x, y
end
export mod_log_LDOS_Optimize2d


function smooth_LDOS_Optimize2d(Lx, Ly, ε, ω, b; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, design_dimensions=(Lx, Ly), fR=0.1, β=5, η=0.5)
    A, x, y = Maxwell2d(Lx, Ly, ε, ω; dpml, resolution, Rpml)
    ε = vec(ε)
    b = vec(b)
    D² = A + spdiagm(ω^2 .* ε)
    M, N = length(x), length(y)
    smooth_LDOS_vals = Float64[]
    smooth_omegas = ComplexF64[]
    
    design_x, design_y = design_dimensions
    size_x,size_y = design_dimensions .* resolution

    x_indices = -design_x / 2 .< x .- mean(x) .< design_x / 2
    y_indices = -design_y / 2 .< y .- mean(y) .< design_y / 2
    ub = ones(N,M)
    ub[y_indices, x_indices] .= 12
    ub = vec(ub)
    design_inds = findall(ub .== 12)

    pad_x_dpml = Lx - design_x + 2dpml
    pad_y_dpml = Ly - design_y + 2dpml

    master_pad = ones(N*M)
    
    function LDOS_obj(ε, grad)
        ε = ε[design_inds]
        ζ, back = Zygote.pullback(z -> my_smoother(size_x, size_y, z; resolution, fR, β, η), ε)
        master_pad[design_inds] = ζ
        ζ_padded = master_pad
        
        A = D² - spdiagm(ω^2 .* ζ_padded)
        LDOS, ∇LDOS = ∇_ε_LDOS(A, ω, b)
        ∇LDOS = ∇LDOS[design_inds]
        grad .= 0.0
        grad[design_inds] .= back(∇LDOS)[1]
        push!(smooth_LDOS_vals, LDOS)

        A_now, _, _ = Maxwell2d(Lx, Ly, reshape(ζ_padded, N,M), ω; resolution)
        ω₀_now = sqrt(Arnoldi_eig(A_now, ζ_padded, ω, vec(b))[1])
        push!(smooth_omegas, ω₀_now)

        return LDOS
    end
    
    opt = Opt(:LD_CCSAQ, M * N)
    opt.lower_bounds = 1
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = LDOS_obj

    (smooth_LDOS_opt, ε_opt, ret) = optimize(opt, ε)
    ε_opt = ε_opt[design_inds]
    smooth_ε_opt = my_smoother(size_x, size_y, ε_opt; resolution, fR, β, η)
    # smooth_ε_opt = reshape(smooth_ε_opt, size_y,size_x)
    # smooth_ε_opt = vec(pad_matrix(smooth_ε_opt, pad_x_dpml, pad_y_dpml, 1; resolution))
    master_pad[design_inds] = smooth_ε_opt
    A_opt, _, _ = Maxwell2d(Lx, Ly, master_pad, ω; resolution)
    ω₀_opt = sqrt(Arnoldi_eig(A_opt, vec(master_pad), ω, vec(b))[1])
    Q_opt = -real(ω₀_opt) / 2imag(ω₀_opt)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀_opt
    @show Q_opt
    
    return smooth_LDOS_opt, reshape(master_pad, N,M), smooth_LDOS_vals, smooth_omegas, x, y
end
export smooth_LDOS_Optimize2d


function mod_smooth_Optimize2d(Lx, Ly, ε, ω, b, x₀; dpml=0.5, resolution=20, Rpml=1e-20, ftol=1e-4, max_eval=500, design_dimensions=(Lx,Ly), fR=0.1, β=5, η=0.5, sgn=1)   
    A, x, y = Maxwell2d(Lx, Ly, ε, ω; dpml, resolution, Rpml)
    ε = vec(ε)
    b = vec(b)
    D² = A + ω^2 .* spdiagm(ε)
    M, N = length(x), length(y)
    mod_smooth_LDOS_vals = Float64[]
    mod_smooth_omegas = ComplexF64[]

    design_x, design_y = design_dimensions
    size_x,size_y = design_dimensions .* resolution   

    x_indices = -design_x / 2 .< x .- mean(x) .< design_x / 2
    y_indices = -design_y / 2 .< y .- mean(y) .< design_y / 2
    ub = ones(N,M)
    ub[y_indices, x_indices] .= 12
    ub = vec(ub)
    design_inds = findall(ub .== 12)

    pad_x_dpml = Lx - design_x + 2dpml
    pad_y_dpml = Ly - design_y + 2dpml

    master_pad = ones(N*M)

    function mod_smooth_LDOS_obj(ε, grad)
        ε = ε[design_inds]
        ζ, back = Zygote.pullback(z -> my_smoother(size_x, size_y, z; resolution, fR, β, η), ε)
        # ζ = reshape(ζ, size_y,size_x)
        # ζ_padded = pad_matrix(ζ, pad_x_dpml, pad_y_dpml, 1; resolution)
        # ζ_padded = vec(ζ_padded)
        master_pad[design_inds] = ζ
        ζ_padded = master_pad

        E = spdiagm(ζ_padded)
        E⁻¹ = spdiagm(1 ./ ζ_padded)
        A = D² - ω^2 .* E
        C = E⁻¹ * A
        LU = lu(C)
        vals, vecs, _ = eigsolve(z -> LU \ z, x₀, 1, :LM, Arnoldi(tol=1e-4, maxiter=5000))
        vals = sqrt.(1 ./ vals .+ ω^2)
        ω₀, u₀ = vals[1], vecs[1]
        A₀ = D² - real(ω₀)^2 .* E
        v = A₀ \ b
        w = conj.(v)
        LDOS = -imag(b' * w)
        
        if !isempty(grad) 
            ∂LDOS_∂ζ = -imag.(real(ω₀)^2 .* w.^2)
            ∂LDOS_∂ω = -imag(2real(ω₀) .* sum(w.^2 .* ζ_padded))
            ∂ω_∂ζ = -ω₀ .* u₀.^2 ./ 2sum(u₀.^2 .* ζ_padded)
            ∇_ζLDOS = ∂LDOS_∂ζ .+  ∂LDOS_∂ω .* real.(∂ω_∂ζ) 

            ∇_ζLDOS = ∇_ζLDOS[design_inds]
            grad .= 0.0 
            grad[design_inds] .= back(∇_ζLDOS)[1]
        end

        push!(mod_smooth_LDOS_vals, LDOS)
        push!(mod_smooth_omegas, ω₀)
        
        return LDOS
    end

    function freq_constraint(ε, grad)
        ε = ε[design_inds]
        ζ, back = Zygote.pullback(z -> my_smoother(size_x, size_y, z; resolution, fR, β, η), ε)
        # ζ = reshape(ζ, size_y,size_x)
        # ζ_padded = pad_matrix(ζ, pad_x_dpml, pad_y_dpml, 1; resolution)
        # ζ_padded = vec(ζ_padded)
        master_pad[design_inds] = ζ
        ζ_padded = master_pad

        E = spdiagm(ζ_padded)
        A = D² - ω^2 .* E
        ω₀, ∂ω_∂ε = Eigengradient(A, ζ_padded, ω, x₀)

        if !isempty(grad)
            ∂ω_∂ε = ∂ω_∂ε[design_inds]
            grad .= 0.0
            grad[design_inds] .= -sgn * back(real.(∂ω_∂ε))[1]
        end

        return sgn * (ω - real(ω₀))
    end

    opt = Opt(:LD_CCSAQ, M * N)
    #opt.params["verbosity"] = 1
    opt.lower_bounds = 1
    opt.upper_bounds = ub
    opt.ftol_rel = ftol
    opt.maxeval = max_eval
    opt.max_objective = mod_smooth_LDOS_obj
    # opt.initial_step = 1e-3
    inequality_constraint!(opt, freq_constraint)

    (mod_smooth_LDOS_opt, mod_ε_opt, ret) = optimize(opt, ε)
    mod_ε_opt = mod_ε_opt[design_inds]
    mod_smooth_ε_opt = my_smoother(size_x, size_y, mod_ε_opt; resolution, fR, β, η)
    mod_smooth_ε_opt = reshape(mod_smooth_ε_opt, size_y,size_x)
    mod_smooth_ε_opt = vec(pad_matrix(mod_smooth_ε_opt, pad_x_dpml, pad_y_dpml, 1; resolution))
    A_opt, _, _ = Maxwell2d(Lx, Ly, mod_smooth_ε_opt, ω; resolution)
    ω₀_opt = sqrt(Arnoldi_eig(A_opt, vec(mod_smooth_ε_opt), ω, vec(b))[1])
    Q_opt = -real(ω₀_opt) / 2imag(ω₀_opt)

    @show numevals = opt.numevals # the number of function evaluations
    @show ω₀_opt
    @show Q_opt

    return mod_smooth_LDOS_opt, reshape(mod_smooth_ε_opt, N,M), mod_smooth_LDOS_vals, mod_smooth_omegas, x, y
end
export mod_smooth_Optimize2d
##### filter_and_threshold.jl
### THANKS IAN && BENAT ~~~

deflatten(pvec; gridx, gridy) = reshape(pvec,(length(gridx), length(gridy)))

function pad_matrix(X, pad_x, pad_y, pad_val; resolution=20)
    rows, cols = size(X)
    new_rows = round(Int, rows + pad_y * resolution)
    new_cols = round(Int, cols + pad_x * resolution)

    # Compute how much padding goes to each side
    pad_top = div(pad_y .* resolution, 2)
    pad_left = div(pad_x .* resolution, 2)

    # Create padded matrix filled with pad_val
    Y = ones(new_rows, new_cols) * pad_val

    # Copy X into the centered position
    top_edge = round(Int, pad_top + 1)
    bottom_edge = round(Int, pad_top + rows)
    left_edge = round(Int, pad_left + 1)
    right_edge = round(Int, pad_left + cols)
    
    Y[top_edge:bottom_edge,left_edge:right_edge] .= X

    return Y
end
export pad_matrix

function edgepad(arr, pad)
    # fill sides
    left = repeat(arr[1, 1:end], outer=(1, pad[1][1]))'  # left side
    right = repeat(arr[end, 1:end], outer=(1, pad[1][2]))'  # right side
    top = repeat(arr[1:end, 1], outer=(1, pad[2][1]))  # top side
    bottom = repeat(arr[1:end, end], outer=(1, pad[2][2]))  # bottom side)

    # fill corners
    top_left = repeat([arr[1, 1]], outer=(pad[2][1], pad[1][1]))'  # top left
    top_right = repeat([arr[end, 1]], outer=(pad[2][1], pad[1][2]))'  # top right
    bottom_left = repeat([arr[1, end]], outer=(pad[2][2], pad[1][1]))'  # bottom left
    bottom_right = repeat([arr[end, end]], outer=(pad[2][2], pad[1][2]))'  # bottom right

    if (pad[1][1] > 0) & (pad[1][2] > 0) & (pad[2][1] > 0) & (pad[2][2] > 0)
        return hcat(
            vcat(top_left, top, top_right),
            vcat(left, arr, right),
            vcat(bottom_left, bottom, bottom_right),
        )
    elseif (pad[1][1] == 0) & (pad[1][2] == 0) & (pad[2][1] > 0) & (pad[2][2] > 0)
        return hcat((top, arr, bottom))
    elseif (pad[1][1] > 0) & (pad[1][2] > 0) & (pad[2][1] == 0) & (pad[2][2] == 0)
        return hcat((left, arr, right))
    elseif (pad[1][1] == 0) & (pad[1][2] == 0) & (pad[2][1] == 0) & (pad[2][2] == 0)
        return arr
    else
        throw(ErrorException("Not Implemented"))
    end
end
export edgepad


function properpad(arr, pad_to)
    pad_size = pad_to .- (2 .* size(arr)) .+ 1

    top = zeros(pad_size[1], size(arr,2))
    bottom = zeros(pad_size[1], size(arr,2) - 1)
    middle = zeros(pad_to[1], pad_size[2])

    top_left = arr[1:end, 1:end]
    top_right = reverse(arr[2:end, 1:end], dims=1)
    bottom_left = reverse(arr[1:end, 2:end], dims=2)
    bottom_right = reverse(
        reverse(arr[2:end, 2:end], dims=2), dims=1
    )  

    return hcat(
        vcat(top_left, top, top_right),
        middle,
        vcat(bottom_left, bottom, bottom_right),
    )
end
export properpad


function centeredfft(arr, newshape)
    currshape = size(arr)
    startind = floor.((currshape .- newshape) ./ 2)
    endind = startind .+ newshape
    myslice = [Int(st)+1:Int(en) for (st, en) ∈ zip(startind, endind)]
    return arr[myslice...]
end
export centeredfft


function convolvefft(x; h)
    # Reshape image and kernel for fft convolution
    sx, sy = size(x)

    (kx, ky) = size(h)

    npx = Integer(
        ceil((2 * kx - 1) / sx)
    )  # 2*kx-1 is the size of a complete kernel in the x direction
    npy = Integer(
        ceil((2 * ky - 1) / sy)
    )  # 2*ky-1 is the size of a complete kernel in the y direction
    if npx % 2 == 0
        npx += 1  # Ensure npx is an odd number
    end
    if npy % 2 == 0
        npy += 1  # Ensure npy is an odd number
    end
    x = repeat(
        x, outer=(npx, npy)
    )
    x = edgepad(
        x, ((0, 0), (0, 0))
    )  
    h = properpad(
        h, (npx * sx, npy * sy),
    )

    h = h ./ sum(h)
    xout = centeredfft(
        real(ifft(fft(x) .* fft(h))), [sx, sy]
    )
end
export convolvefft


function conic_filter(radius, Lx, Ly, resolution)
    xv = 0: 1/resolution: ceil(2 * radius / Lx) * Lx / 2
    yv = 0: 1/resolution: ceil(2 * radius / Ly) * Ly / 2

    X = repeat(xv, 1, length(yv))
    Y = repeat(yv', length(xv), 1)
    mask = X.^2 + Y.^2 .< radius.^2
    iftruemask = (1 .- sqrt.(abs.(X.^2 .+ Y.^2)) ./ radius)
    iffalsemask = zeros(size(X))
    h = ifelse.(mask,iftruemask,iffalsemask)

    # Filter the response
    return h
end
export conic_filter


function filter_grid(x, fR, Lx, Ly, resolution)
    # Get filter

    h = conic_filter(fR, Lx, Ly, resolution)
    
    xout = convolvefft(x; h)

    return xout
end
export filter_grid


function threshold(x, β, η)
    """
    Application of a thresholding by means of a smoothed Heaviside-like function.
    """
    if β == Inf
        return ifelse.(x .> η, 1.0, 0.0) 
    end
    
    return ((tanh(β * η) .+ tanh.(β .* (x .- η))) ./
            (tanh(β * η) .+ tanh(β * (1.0 .- η))))
end
export threshold


function compute_gradient(input_array)
    # Compute gradients
    gradient_x = (input_array[3:end, :] .- input_array[1:end-2, :]) ./ 2.0
    gradient_x_left = reshape(input_array[2, :] .- input_array[1, :], 1, size(input_array, 2))
    gradient_x_right = reshape(input_array[end, :] .- input_array[end-1, :], 1, size(input_array, 2))
    gradient_x = vcat(gradient_x_left, gradient_x, gradient_x_right)

    gradient_y = (input_array[:, 3:end] .- input_array[:, 1:end-2]) ./ 2.0
    gradient_y_top = reshape(input_array[:, 2] .- input_array[:, 1], size(input_array, 1), 1)
    gradient_y_bottom = reshape(input_array[:, end] .- input_array[:, end-1], size(input_array, 1), 1)
    gradient_y = hcat(gradient_y_top, gradient_y, gradient_y_bottom)
    
    # Return gradients as a tuple
    return gradient_x, gradient_y
end
export compute_gradient


function my_smoother(size_x, size_y, ε; resolution=20, fR=0.1, β=5, η=0.5)
#     size_y, size_x = round(Int, size_y), round(Int, size_x) 
#     ε = reshape(ε, size_y,size_x)
#     dx = dy = 1 / resolution
#     pixel_radius = dx / 2

#     x_grad_x, x_grad_y = compute_gradient(ε)
#     x_grad_helper = (x_grad_x / dx) .^ 2 + (x_grad_y / dy) .^ 2
#     nonzero_norm = abs.(x_grad_helper) .> 0
#     x_grad_norm = sqrt.(ifelse.(nonzero_norm, x_grad_helper, 1))
#     x_grad_norm_eff = ifelse.(nonzero_norm, x_grad_norm, 1)

#     ρ = (ε .- 1) ./ 11
#     x_smoothed = filter_grid(ρ, fR, size_x/resolution, size_y/resolution, resolution)
#     x_projected = threshold(x_smoothed, β, η)

#     d = (η .- x_smoothed) ./ x_grad_norm_eff
#     needs_smoothing = nonzero_norm .& (abs.(d) .<= pixel_radius)

#     R = d ./ pixel_radius
#     fill_factor = ifelse.(
#         needs_smoothing,
#         0.5 .- 15/16 * R .+ 5/8 * R .^ 3 .- 3 / 16 * R .^ 5,
#         1,
#     )

#     x_minus = x_smoothed .- x_grad_norm * pixel_radius
#     x_plus = x_smoothed .+ x_grad_norm * pixel_radius
#     x_minus_eff_pert = (x_smoothed .* d .+ x_minus .* (pixel_radius .- d)) / pixel_radius
#     x_minus_eff = ifelse.((d .> 0), x_minus_eff_pert, x_minus)

#     x_plus_eff_pert = (-x_smoothed .* d + x_plus .* (pixel_radius .+ d)) / pixel_radius
#     x_plus_eff = ifelse.((d .> 0), x_plus, x_plus_eff_pert)

#     x_plus_eff_projected = threshold(x_plus_eff, β, η)
#     x_minus_eff_projected = threshold(x_minus_eff, β, η)

#     x_projected_smoothed = (1 .- fill_factor) .* x_minus_eff_projected .+ (fill_factor) .* x_plus_eff_projected
#     x_projected_smoothed = 11 * x_projected_smoothed .+ 1

#     x_projected = 11 * x_projected .+ 1

#     return vec(ifelse.(
#         needs_smoothing,
#         x_projected_smoothed,
#         x_projected,
#     ))    
# end

    size_y, size_x = round(Int, size_y), round(Int, size_x) 
    ε = reshape(ε, size_y,size_x)
    F₁ = (ε .- 1) ./ 11
    F₂ = filter_grid(F₁, fR, size_x/resolution, size_y/resolution, resolution)
    x_smoothed = reshape(F₂, size_y,size_x)

    dx = dy = 1 / resolution
    pixel_radius = 0.55dx
    # pixel_radius = fR
    x_projected = threshold(x_smoothed, β, η)

    x_grad_x, x_grad_y = compute_gradient(x_smoothed)
    x_grad_helper = (x_grad_x / dx) .^ 2 + (x_grad_y / dy) .^ 2
    nonzero_norm = abs.(x_grad_helper) .> 0
    x_grad_norm = sqrt.(ifelse.(nonzero_norm, x_grad_helper, 1))
    x_grad_norm_eff = ifelse.(nonzero_norm, x_grad_norm, 1)
    d = (η .- x_smoothed) ./ x_grad_norm_eff
    needs_smoothing = nonzero_norm .& (abs.(d) .<= pixel_radius)

    R = d ./ pixel_radius
    fill_factor = ifelse.(
        needs_smoothing,
        0.5 .- 15/16 * R .+ 5/8 * R .^ 3 .- 3 / 16 * R .^ 5,
        1,
    )
    x_minus = x_smoothed .- x_grad_norm * pixel_radius
    x_plus = x_smoothed .+ x_grad_norm * pixel_radius
    x_minus_eff_pert = (x_smoothed .* d .+ x_minus .* (pixel_radius .- d)) / pixel_radius
    x_minus_eff = ifelse.(
        (d .> 0),
        x_minus_eff_pert,
        x_minus,
    )
    x_plus_eff_pert = (-x_smoothed .* d + x_plus .* (pixel_radius .+ d)) / pixel_radius
    x_plus_eff = ifelse.(
        (d .> 0),
        x_plus,
        x_plus_eff_pert,
    )

    x_plus_eff_projected = threshold(x_plus_eff, β, η)
    x_minus_eff_projected = threshold(x_minus_eff, β, η)

    x_projected_smoothed = (1 .- fill_factor) .* x_minus_eff_projected .+ (fill_factor) .* x_plus_eff_projected
    final = vec(ifelse.(
        needs_smoothing,
        x_projected_smoothed,
        x_projected,
    ))

    return 11final .+ 1
end

# function my_smoother(size_x, size_y, ε; resolution=20, fR=0.5, β=5, η=0.5)
#     size_y, size_x = round(Int, size_y), round(Int, size_x) 
#     ε = reshape(ε, size_y,size_x)
#     F₁ = (ε .- 1) ./ 11
#     F₂ = filter_grid(F₁, fR, size_x/resolution, size_y/resolution, resolution)
#     F₃ = threshold(F₂, β, η)
#     ε_smooth = 11F₃ .+ 1
#     return vec(ε_smooth)
# end
export my_smoother
end # module Legacy
