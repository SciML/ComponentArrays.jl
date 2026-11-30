using Reactant, ComponentArrays
using Test

x = ComponentArray(; a = rand(4), b = rand(2))
x_ra = Reactant.to_rarray(x)

fn(x) = x.a .+ sum(abs2, x.b) .+ 1

@test @jit(fn(x_ra)) ≈ fn(x)

@testset "Merge rejects winning fields with traced storage" begin
    Reactant.allowscalar(false)
    merge_with_prefix(source) = merge(ComponentVector(prefix = 7.0), source)

    for (source, expected) in (
            (ComponentVector(a = 41.0), [7.0, 41.0]),
            (ComponentVector(a = [41.0, 42.0]), [7.0, 41.0, 42.0]),
        )
        @test getdata(merge_with_prefix(source)) == expected
        traced_source = Reactant.to_rarray(source)
        err = try
            @jit merge_with_prefix(traced_source)
            nothing
        catch exception
            exception
        end
        @test err isa ArgumentError
        @test occursin(r"field a .*require CPU storage", sprint(showerror, err))
    end
end
