g = Grid((2.0, 2.0); resolution = 10)
mask = box_mask(g, (1.0, 0.8))
d = DesignRegion(g, mask; ε_max = 12 + 0.1im, filter_radius = 0.25)
n = length(d)
@test n == count(mask)
@test all(sum(d.W; dims = 2) .≈ 1)                                # partition of unity
@test all(d.W .>= 0)

# no wrap-around: a node on the left edge of the mask only sees nodes near it
idx = d.indices
cart = CartesianIndices(size(g))
leftmost = argmin([cart[i][1] for i in idx])
nbrs = findall(!iszero, d.W[leftmost, :])
@test maximum(abs(cart[idx[j]][1] - cart[idx[leftmost]][1]) for j in nbrs) <= 3

p = rand(MersenneTwister(4), n)
ε = permittivity(d, p)
@test all(ε[.!vec(mask)] .== 1)
@test all(real.(ε[vec(mask)]) .>= 1 - 1e-12) && all(real.(ε[vec(mask)]) .<= 12 + 1e-12)

dnf = DesignRegion(g, mask)
@test density_from_permittivity(dnf, permittivity(dnf, p)) ≈ p

# fixed background structure survives
bg = ones(size(g));
bg[1:3, :] .= 4;
d2 = DesignRegion(g, mask; ε_background = bg)
@test all(permittivity(d2, p)[vec(bg .== 4) .& .!vec(mask)] .== 4)

@test threshold(0.7, Inf, 0.5) == 1 && threshold(0.3, Inf, 0.5) == 0
@test threshold(0.5, 8.0, 0.5) ≈ 0.5
@test_throws DimensionMismatch DesignRegion(g, trues(3, 3))
@test_throws ArgumentError DesignRegion(g, falses(size(g)))
