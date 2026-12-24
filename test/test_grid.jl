g = Grid(5.0; resolution = 50, dpml = 0.5)
@test size(g) == (300,)
@test g.h[1] ≈ 6 / 301
x = coordinates(g)[1]
@test center(g)[1] ≈ sum(x) / length(x)
@test nearest_index(g, center(g)) == CartesianIndex(150)

g2 = Grid((4.0, 3.0); resolution = 10, dpml = 1.0)
@test size(g2) == (60, 50)
@test length(g2) == 3000
m = box_mask(g2, (2.0, 1.0))
@test size(m) == size(g2)
xs, ys = coordinates(g2)
c = center(g2)
@test all(m[i, j] == (abs(xs[i] - c[1]) < 1 && abs(ys[j] - c[2]) < 0.5) for i in 1:60, j in 1:50)
@test count(ball_mask(g2, 0.5)) > 0
@test !any(box_mask(g2, (4.0, 3.0)) .& (pml_distance(g2) .< 0))
@test count(>=(0), pml_distance(g2)) == count(0 .<= xs .<= 4) * count(0 .<= ys .<= 3)
let g = Grid(1.1; resolution = 15)                # nodes on the edges of a mask of width 0.7, up to round-off
    @test box_mask(g, 0.7) == reverse(box_mask(g, 0.7)) == ball_mask(g, 0.35) == reverse(ball_mask(g, 0.35))
end

# never inside the PML: the design region and the source must lie in the physical region
let ω = 2π
    full = trues(size(g2))
    @test_throws ArgumentError CavityProblem(g2, DesignRegion(g2, full), point_source(g2, center(g2)), ω)
    d = DesignRegion(g2, box_mask(g2, (2.0, 1.0)))
    @test_throws ArgumentError CavityProblem(g2, d, point_source(g2, (-0.5, c[2])), ω)
    @test_logs (:warn, r"quarter wavelength") CavityProblem(g2, d, point_source(g2, (0.1, c[2])), ω)
    @test_logs CavityProblem(g2, d, point_source(g2, c), ω)
end

b = point_source(g2, (0.3, -0.2) .+ c)
@test sum(b) ≈ 1 && 1 <= count(!iszero, b) <= 4
@test count(!iszero, point_source(g2, nearest_index(g2, c))) == 1               # a CartesianIndex is a node
xn = (Tuple(nearest_index(g2, c)) .* g2.h) .- g2.dpml                             # a point on a node is that node
@test count(!iszero, point_source(g2, xn)) == 1
ge = Grid((2.0, 2.0); resolution = 10)                                            # even node counts
be = reshape(point_source(ge, center(ge)), size(ge))
@test all(iseven, ge.n) && count(!iszero, be) == 4 && be == reverse(be; dims = 1) && be == reverse(be; dims = 2)
@test_throws ArgumentError Grid(1.0; Rpml = 2)
@test_throws DimensionMismatch nearest_index(g2, 1.0)
@test_throws DimensionMismatch box_mask(g2, (1.0, 1.0, 1.0))
@test_throws DimensionMismatch ball_mask(g2, 0.5; center = 1.0)
@test_throws ArgumentError nearest_index(g2, (9.0, 1.0))
@test_throws ArgumentError point_source(g2, (1.0, -2.0))
