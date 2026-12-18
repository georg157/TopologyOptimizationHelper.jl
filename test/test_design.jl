# The density filter: weights sum to one, and it does not wrap around the design region.
@testset "design: filter" begin
    res, fR = 20, 0.1
    x = zeros(30, 30)
    @test filter_grid(ones(30, 30), fR, 1.5, 1.5, res) ≈ ones(30, 30)
    x[:, 1] .= 1                                   # material along the left edge only
    y = filter_grid(x, fR, 1.5, 1.5, res)
    @test maximum(abs, y[:, end]) <= 1e-12         # nothing appears at the right edge
    δ = zeros(31, 21)
    δ[16, 11] = 1                                  # the response to a point is centred on it
    yδ = filter_grid(δ, 0.2, 31 / 20, 21 / 20, res)
    @test argmax(yδ) == CartesianIndex(16, 11)
    @test yδ[14, 11] ≈ yδ[18, 11] && yδ[16, 9] ≈ yδ[16, 13]
    @test threshold(0.5, 8.0, 0.5) ≈ 0.5
    @test threshold([0.2, 0.8], Inf, 0.5) == [0.0, 1.0]
end
