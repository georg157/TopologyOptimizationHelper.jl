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
@test !any(box_mask(g2, (4.0, 3.0)) .& pml_mask(g2))

b = point_source(g2, (0.3, -0.2) .+ c)
@test sum(b) == 1 && count(!iszero, b) == 1
@test_throws ArgumentError Grid(1.0; Rpml = 2)
@test_throws DimensionMismatch nearest_index(g2, 1.0)
