include("shared/test_setup.jl")

@test @ballocated($ca.c.a.a) == 0
@test @ballocated(@view $ca[:c]) == 0
@test @ballocated(@view $cmat[:c, :c]) == 0

@testset "View inference with runtime integer on a flat axis" begin
    colview(x, i) = view(x, Val(:a), i)
    rowview(x, i) = view(x, i, Val(:a))
    ax = getaxes(ComponentArray(a = [1, 2], b = 3))[1]
    data = reshape(collect(1:15), 3, 5)
    matrix = ComponentMatrix(data, ax, FlatAxis())
    cols = @inferred colview(matrix, 2)
    @test cols == [4, 5]
    @test cols == view(matrix, Val(:a), Val(2))
    cols[1] = -4
    @test data[1, 2] == -4
    @test_throws BoundsError colview(matrix, 6)

    matrix = ComponentMatrix(permutedims(data), FlatAxis(), ax)
    @test (@inferred rowview(matrix, 3)) == [7, 8]
end

f = (out, x) -> (out .= x .+ x)
out = deepcopy(ca)
@test @ballocated($f($out, $ca)) == 0
