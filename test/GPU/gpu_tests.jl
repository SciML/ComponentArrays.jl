using ComponentArrays
using JLArrays, LinearAlgebra
using OffsetArrays: OffsetArray, no_offset_view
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
end

@testset "adapt" begin
    x = [1 2; 3 4]
    jlx = JLArrays.Adapt.adapt(typeof(jlca), x)
    @test jlx isa JLArray
end

@testset "Linear Algebra" begin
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

@testset "Structured updates" begin
    scalar_default = ComponentVector{Float32}(block = (a = 1, b = 2), tail = 3)
    scalar_update = ComponentVector(block = (b = 9.0,))
    vector_default = ComponentVector{Float32}(block = (a = [1, 2], b = 3), tail = 4)
    vector_update = ComponentVector(block = (a = [8.0, 9.0],))

    for (device_default, device_update) in ((identity, jl), (jl, identity), (jl, jl))
        @testset "$device_default default, $device_update update" begin
            for (default, update, expected) in (
                    (scalar_default, scalar_update, Float32[1, 9, 3]),
                    (vector_default, vector_update, Float32[8, 9, 3, 4]),
                )
                @testset "Update with $(length(update)) values" begin
                    backed_default = ComponentVector(device_default(getdata(default)), getaxes(default))
                    backed_update = ComponentVector(device_update(getdata(update)), getaxes(update))
                    before_default = copy(getdata(backed_default))
                    before_update = copy(getdata(backed_update))
                    result = update_component_array(backed_default, backed_update)

                    @test Array(getdata(result)) == expected
                    @test typeof(getdata(result)) === typeof(getdata(backed_default))
                    @test getaxes(result) == getaxes(backed_default)
                    @test eltype(result) === eltype(backed_default)
                    @test Array(getdata(backed_default)) == Array(before_default)
                    @test Array(getdata(backed_update)) == Array(before_update)
                end
            end
        end
    end
end


@testset "Stage array updates on GPU storage" begin
    dest = jl(Float32[1, 2, 3])
    dest_view = view(dest, 2:3)

    for device_update in (identity, jl)
        @testset "$device_update source" begin
            src = view(device_update([7.0, 8.0, 9.0]), 2:3)
            staged = ComponentArrays._update_component_source(dest_view, src)
            @test typeof(staged) === typeof(dest)
            @test Array(staged) == Float32[8, 9]
        end
    end
end

@testset "Offset-backed updates" begin
    @testset "Offset GPU backing" begin
        values = jl(Float32[1, 2, 3])
        shifted = ComponentVector(OffsetArray(values, 0:2), Axis(x = 0, b = 1:2))

        @testset "Empty update" begin
            result = update_component_array(shifted, ComponentVector())
            @test typeof(getdata(result)) === typeof(getdata(shifted))
            @test axes(getdata(result)) == axes(getdata(shifted))
            @test getaxes(result) == getaxes(shifted)
            @test Array(parent(getdata(result))) == Float32[1, 2, 3]
            @test parent(getdata(result)) !== values
        end

        @testset "Offset GPU default" begin
            update = ComponentVector(x = 9.0, b = [8.0, 7.0])
            result = update_component_array(shifted, update)
            @test typeof(getdata(result)) === typeof(getdata(shifted))
            @test axes(getdata(result)) == axes(getdata(shifted))
            @test getaxes(result) == getaxes(shifted)
            @test Array(parent(getdata(result))) == Float32[9, 8, 7]
            @test Array(values) == Float32[1, 2, 3]
            @test getdata(update) == [9.0, 8.0, 7.0]
        end

        @testset "Offset GPU source" begin
            default = ComponentVector(x = 9.0, b = [8.0, 7.0], tail = 6.0)
            result = update_component_array(default, shifted)
            @test getdata(result) == [1.0, 2.0, 3.0, 6.0]
            @test typeof(getdata(result)) === typeof(getdata(default))
            @test getaxes(result) == getaxes(default)
            @test getdata(default) == [9.0, 8.0, 7.0, 6.0]
            @test Array(values) == Float32[1, 2, 3]
        end
    end

    @testset "Views of offset GPU backing" begin
        values = jl(Float32[0, 1, 2, 3, 4])
        shifted = OffsetArray(values, -1:3)
        shifted_matrix = OffsetArray(reshape(values, 1, 5), 0:0, -1:3)
        cpu = ComponentVector(x = 9.0, b = [8.0, 7.0])

        for (label, backing, expected) in (
                ("range", view(shifted, 0:2), Float32[1, 2, 3]),
                ("strided", view(shifted, -1:2:3), Float32[0, 2, 4]),
                ("full", view(OffsetArray(view(values, 2:4), 0:2), :), Float32[1, 2, 3]),
                ("offset wrapper", OffsetArray(view(values, 1:2:5), 0:2), Float32[0, 2, 4]),
                ("reshaped", reshape(view(shifted_matrix, 0:0, -1:2:3), 3), Float32[0, 2, 4]),
            )
            start = firstindex(backing)
            wrapped = ComponentVector(backing, Axis(x = start, b = (start + 1):(start + 2)))

            @testset "$label default" begin
                result = update_component_array(wrapped, cpu)
                storage = no_offset_view(getdata(result))
                @test storage isa JLArray
                @test Array(storage) == Float32[9, 8, 7]
                @test axes(getdata(result)) == axes(backing)
                @test getaxes(result) == getaxes(wrapped)
                @test Array(values) == Float32[0, 1, 2, 3, 4]
                @test getdata(cpu) == [9.0, 8.0, 7.0]
            end

            @testset "$label source" begin
                result = update_component_array(cpu, wrapped)
                @test getdata(result) == expected
                @test getaxes(result) == getaxes(cpu)
                @test Array(values) == Float32[0, 1, 2, 3, 4]
                @test getdata(cpu) == [9.0, 8.0, 7.0]
            end
        end
    end
end

include("../shared/offset_update_tests.jl")
@testset "Offset update backings" begin
    test_offset_updates(identity)
    test_offset_updates(jl)
end

@testset "Unsupported composed GPU view" begin
    values = jl(Float32[1 3; 2 4])
    wrapped = view(PermutedDimsArray(values, (2, 1)), :, 2)
    gpu = ComponentVector(wrapped, Axis(x = 1:2))
    cpu = ComponentVector(x = Float32[9, 8])
    unsupported = ArgumentError(
        "Unsupported GPU-backed storage in update_component_array. Use a GPU array or a view with bulk-copy support."
    )

    @test_throws unsupported update_component_array(cpu, gpu)
    @test_throws unsupported update_component_array(gpu, ComponentVector())
    @test Array(values) == Float32[1 3; 2 4]
    @test getdata(cpu) == Float32[9, 8]
end
