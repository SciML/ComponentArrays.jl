using ComponentArrays
using JLArrays, LinearAlgebra
using Test

JLArrays.allowscalar(false)

jla = jl(collect(1:4))
jlca = ComponentArray(jla, Axis(a = 1:2, b = 3:4))

@testset "Broadcasting" begin
    @test identity.(jlca + jla) ./ 2 == jlca

    @test getdata(map(identity, jlca)) isa JLArray
    @test all(==(0), map(-, jlca, jla))
    @test all(map(-, jlca, jlca) .== 0)
    @test all(==(0), map(-, jla, jlca)) broken = (pkgversion(JLArrays.GPUArrays) ≥ v"11")

    @test any(==(1), jlca)
    @test count(>(2), jlca) == 2

    # Make sure mapreducing multiple arrays works
    @test mapreduce(==, +, jlca, jla) == 4
    @test mapreduce(abs2, +, jlca) == 30

    @test all(map(sin, jlca) .== sin.(jlca) .== sin.(jla) .≈ sin.(1:4))

    # Issue #179
    @test similar(jlca, 5) isa typeof(jla)

    # Tuple dimensions forward to the backing array as well
    @test similar(jlca, (5,)) isa typeof(jla)
    @test similar(jlca, Float32, 5) isa JLArray{Float32, 1}
    @test similar(jlca, Float32, (5,)) isa JLArray{Float32, 1}
    @test size(similar(jlca, (5,))) == (5,)
    @test similar(jlca, (2, 3)) isa JLArray{Int, 2}
    @test size(similar(jlca, Float32, (2, 3))) == (2, 3)
    @test similar(jlca, Float32, (2, 3)) isa JLArray{Float32, 2}
    # What Zygote's `_flat_gpu` does; must not scalar-index a host array
    @test Array(similar(jlca, eltype(jlca), size(jlca)) .= jlca) == 1:4
end

@testset "NamedTuple construction" begin
    host = (
        layer_1 = (weight = Float32[1 2; 3 4], bias = Float32[5, 6]),
        layer_2 = NamedTuple(),
        layer_3 = (inner = (scale = Float32[7],),),
    )
    device = (
        layer_1 = map(jl, host.layer_1),
        layer_2 = NamedTuple(),
        layer_3 = (inner = map(jl, host.layer_3.inner),),
    )
    x = ComponentArray(device)
    @test getdata(x) isa JLArray{Float32, 1}
    @test Array(getdata(x)) == [1, 3, 2, 4, 5, 6, 7]
    @test getaxes(x) == getaxes(ComponentArray(host))
    @test Array(x.layer_1.weight) == host.layer_1.weight

    # A `ComponentArray` leaf and mixed element types
    y = ComponentArray((a = (b = jlca,), c = (d = jl([0.5]),)))
    @test getdata(y) isa JLArray{Float64, 1}
    @test Array(getdata(y)) == [1, 2, 3, 4, 0.5]
    @test Array(y.a.b.b) == [3, 4]

    # Nested `NamedTuple`s without GPU arrays stay on the host
    @test getdata(ComponentArray(host)) isa Vector{Float32}
    @test getdata(ComponentArray((a = (b = [1.0],),))) == [1.0]
end

@testset "collect" begin
    @test collect(jlca) isa Vector{Int}
    @test collect(jlca) == 1:4
    jlcm = ComponentArray(jl([1 2; 3 4]), Axis(a = 1:2), Axis(b = 1:2))
    @test collect(jlcm) isa Matrix{Int}
    @test collect(jlcm) == [1 2; 3 4]
end

@testset "adapt" begin
    x = [1 2; 3 4]
    jlx = JLArrays.Adapt.adapt(typeof(jlca), x)
    @test jlx isa JLArray
end

@testset "Linear Algebra" begin
    @testset "sum!" begin
        data = jl([2 3; -1 4; -2 -5])
        source = ComponentMatrix(data, Axis(rows = 1:3), Axis(a = 1, b = 2))

        for A in (data, source), mapped in (false, true), init in (nothing, true, false)
            @testset "source=$(typeof(A)), mapped=$mapped, init=$init" begin
                expected = mapped ? [9 50] : [-1 2]
                if init === false
                    expected += [7 11]
                end
                args = mapped ? (abs2,) : ()
                kwargs = init === nothing ? (;) : (; init)

                r = ComponentMatrix(jl([7 11]), Axis(total = 1), Axis(a = 1, b = 2))
                result = sum!(args..., r, A; kwargs...)
                same_destination = result === r
                @test same_destination
                @test Array(getdata(r)) == expected
                @test Array(getdata(result[:, :a])) == expected[:, 1]
            end
        end

        r = jl([7 11])
        @test sum!(r, source) === r
        @test Array(r) == [-1 2]

        r = jl([7 11])
        @test sum!(abs2, r, source; init = false) === r
        @test Array(r) == [16 61]

        column = ComponentVector(jl([0, 0, 0]), Axis(totals = 1:3))
        result = sum!(column, data)
        same_destination = result === column
        @test same_destination
        @test Array(column.totals) == [5, 3, -7]
    end

    @testset "fill!" begin
        jlca2 = deepcopy(jlca)
        jlca2 = fill!(jlca2, 2)
        @test jlca2 == ComponentArray(jl([2, 2, 2, 2]), Axis(a = 1:2, b = 3:4))
    end

    @testset "norm" begin
        @test norm(jlca, 2) == norm(jla, 2)
        @test norm(jlca, Inf) == norm(jla, Inf)
    end

    @testset "rmul!" begin
        jlca3 = deepcopy(jlca)
        @test rmul!(jlca3, 2) == ComponentArray(jla .* 2, Axis(a = 1:2, b = 3:4))
    end

    @testset "lmul!" begin
        @testset "complex identity on real storage" begin
            scalar = 1 + 0im
            expected = Float32[Inf, 2, -Inf]
            data = jl(expected)
            x = ComponentArray(data, Axis(a = 1:3))
            component_axes = getaxes(x)
            cpu_result = try
                invoke(LinearAlgebra.lmul!, Tuple{Number, AbstractArray}, scalar, expected)
            catch error
                error isa InexactError || rethrow()
                error
            end

            if cpu_result isa InexactError
                @test_throws "Scalar indexing is disallowed" LinearAlgebra.lmul!(scalar, x)
                @test_throws InexactError (JLArrays.@allowscalar LinearAlgebra.lmul!(scalar, x))
            else
                @test LinearAlgebra.lmul!(scalar, x) === x
            end
            @test getdata(x) === data
            @test getaxes(x) == component_axes
            @test isequal(Array(data), expected)
        end

        @testset "complex identity on contiguous complex storage" begin
            scalar = 1 + 0im
            expected = ComplexF32[ComplexF32(Inf, 2), 3 + 4im]
            data = jl(expected)
            x = ComponentArray(data, Axis(a = 1:2))
            invoke(LinearAlgebra.lmul!, Tuple{Number, AbstractArray}, scalar, expected)

            @test LinearAlgebra.lmul!(scalar, x) === x
            @test isequal(Array(data), expected)
        end

        @testset "complex identity on repeated indices" begin
            scalar = 1 + 0im
            expected = ComplexF32[ComplexF32(Inf, 2), 3 + 4im]
            storage = jl(expected)
            indices = [1, 1]
            x = ComponentArray(view(storage, indices), Axis(a = 1:2))
            invoke(LinearAlgebra.lmul!, Tuple{Number, AbstractArray}, scalar, view(expected, indices))

            @test (JLArrays.@allowscalar LinearAlgebra.lmul!(scalar, x)) === x
            @test isequal(Array(storage), expected)
        end

        @testset "contiguous storage" begin
            data = jl(Float32[1, -3, 0.5, 4])
            x = ComponentArray(data, Axis(a = 1:2, b = 3:4))
            component_axes = getaxes(x)

            @test LinearAlgebra.lmul!(-2.0f0, x) === x
            @test getdata(x) === data
            @test getaxes(x) == component_axes
            @test Array(data) == Float32[-2, 6, -1, -8]
        end

        @testset "strided view" begin
            storage = jl(Float32[1, 10, -3, 20, 0.5, 30, 4, 40])
            data = view(storage, 1:2:7)
            x = ComponentArray(data, Axis(a = 1:2, b = 3:4))
            component_axes = getaxes(x)

            @test LinearAlgebra.lmul!(-2.0f0, x) === x
            @test getdata(x) === data
            @test getaxes(x) == component_axes
            @test Array(storage) == Float32[-2, 10, 6, 20, -1, 30, -8, 40]
        end

        @testset "stepped BigInt view" begin
            expected = Float32[1, 2, 3]
            storage = jl(expected)
            indices = big(1):big(2):big(3)
            x = ComponentArray(view(storage, indices), Axis(a = 1:2))
            LinearAlgebra.lmul!(-2.0f0, view(expected, indices))

            @test (JLArrays.@allowscalar LinearAlgebra.lmul!(-2.0f0, x)) === x
            @test Array(storage) == expected
            @test_throws "Scalar indexing is disallowed" LinearAlgebra.lmul!(-2.0f0, x)
        end

        @testset "reshaped strided view" begin
            storage = jl(Float32[1, 10, -3, 20, 0.5, 30, 4, 40])
            data = reshape(view(storage, 1:2:7), 2, 2)
            x = ComponentArray(data, Axis(a = 1:2), Axis(b = 1:2))

            @test LinearAlgebra.lmul!(-2.0f0, x) === x
            @test Array(storage) == Float32[-2, 10, 6, 20, -1, 30, -8, 40]
        end

        @testset "empty storage" begin
            data = jl(Float32[])
            x = ComponentArray(data, Axis(a = 1:0))
            component_axes = getaxes(x)

            @test LinearAlgebra.lmul!(-2.0f0, x) === x
            @test getdata(x) === data
            @test getaxes(x) == component_axes
            @test isempty(data)
        end

        @testset "inexact integer scaling" begin
            input = [1; fill(2, 100_000)]
            expected = copy(input)
            data = jl(input)
            x = ComponentArray(data, Axis(a = eachindex(input)))

            @test_throws InexactError LinearAlgebra.lmul!(0.5f0, expected)
            @test expected == input
            @test_throws InexactError (JLArrays.@allowscalar LinearAlgebra.lmul!(0.5f0, x))
            @test Array(data) == expected
        end

        @testset "checked arithmetic with $(typeof(scalar))" for (scalar, first_value, other_value, exception) in (
                (Complex{Bool}(true, true), Complex{Bool}(true, true), Complex{Bool}(true, false), InexactError),
                (2 // 1, typemax(Int) // 1, 1 // 1, OverflowError),
            )
            input = [first_value; fill(other_value, 100_000)]
            expected = copy(input)
            data = jl(input)
            x = ComponentArray(data, Axis(a = eachindex(input)))

            @test_throws exception LinearAlgebra.lmul!(scalar, expected)
            @test expected == input
            @test_throws exception (JLArrays.@allowscalar LinearAlgebra.lmul!(scalar, x))
            @test Array(data) == expected
        end

        @testset "BigFloat scaling" begin
            scalar = big"2.0"
            expected = Float32[1, 2]
            data = jl(expected)
            x = ComponentArray(data, Axis(a = 1:2))
            LinearAlgebra.lmul!(scalar, expected)

            gpu_ext = Base.get_extension(ComponentArrays, :ComponentArraysGPUArraysExt)
            @test !gpu_ext.can_broadcast_lmul(scalar, data)
            @test (JLArrays.@allowscalar LinearAlgebra.lmul!(scalar, x)) === x
            @test Array(data) == expected
            @test_throws "Scalar indexing is disallowed" LinearAlgebra.lmul!(scalar, x)
        end

        @testset "repeated indices" begin
            indices = fill(1, 1_000_001)
            for _ in 1:12
                storage = jl(Float32[1, 2])
                data = view(storage, indices)
                x = ComponentArray(data, Axis(a = eachindex(indices)))

                @test_throws "Scalar indexing is disallowed" LinearAlgebra.lmul!(-1.0f0, x)
                result = JLArrays.@allowscalar LinearAlgebra.lmul!(-1.0f0, x)
                @test result === x
                @test Array(storage) == Float32[-1, 2]
            end
        end
    end

    @testset "mul!" begin
        left = Float32[1 2 3; 4 5 6]
        right = Float32[2 0; 1 3; 0 4]
        initial = Float32[1 2; 3 4]
        α, β = 2.0f0, 3.0f0
        expected = α * (left * right) + β * initial

        for wrap_C in (false, true), wrap_A in (false, true), wrap_B in (false, true)
            @testset "wrapped operands (C, A, B) = ($wrap_C, $wrap_A, $wrap_B)" begin
                C = jl(initial)
                A = jl(left)
                B = jl(right)
                C = wrap_C ? ComponentArray(C, Axis(c = 1:2), Axis(c = 1:2)) : C
                A = wrap_A ? ComponentArray(A, Axis(a = 1:2), Axis(a = 1:3)) : A
                B = wrap_B ? ComponentArray(B, Axis(b = 1:3), Axis(b = 1:2)) : B
                @test mul!(C, A, B, α, β) === C
                @test Array(getdata(C)) == expected
            end
        end

        A = jlca .* jlca'
        @test_nowarn mul!(deepcopy(A), A, A, 1, 2)
        @test_nowarn mul!(deepcopy(A), A', A', 1, 2)
        @test_nowarn mul!(deepcopy(A), A', A, 1, 2)
        @test_nowarn mul!(deepcopy(A), A, A', 1, 2)
        @test_nowarn mul!(deepcopy(A), A, getdata(A'), 1, 2)
        @test_nowarn mul!(deepcopy(A), getdata(A'), A, 1, 2)
        @test_nowarn mul!(deepcopy(A), getdata(A'), getdata(A'), 1, 2)
        @test_nowarn mul!(deepcopy(A), transpose(A), A, 1, 2)
        @test_nowarn mul!(deepcopy(A), A, transpose(A), 1, 2)
        @test_nowarn mul!(deepcopy(A), transpose(A), transpose(A), 1, 2)
        @test_nowarn mul!(deepcopy(A), transpose(getdata(A)), A, 1, 2)
        @test_nowarn mul!(deepcopy(A), A, transpose(getdata(A)), 1, 2)
        @test_nowarn mul!(deepcopy(A), transpose(getdata(A)), transpose(getdata(A)), 1, 2)
        @test_nowarn mul!(deepcopy(A), transpose(A), A', 1, 2)
        @test_nowarn mul!(deepcopy(A), A', transpose(A), 1, 2)
    end
end
