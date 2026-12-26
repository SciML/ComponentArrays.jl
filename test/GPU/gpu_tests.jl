using ComponentArrays
using JLArrays, LinearAlgebra
using OffsetArrays: OffsetArray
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

const unsupported_update = ArgumentError(
    "update_component_array requires two CPU inputs or one-based GPU arrays and supported views on the same backend."
)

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
                    if device_default !== device_update
                        @test_throws unsupported_update update_component_array(backed_default, backed_update)
                    else
                        result = update_component_array(backed_default, backed_update)
                        @test Array(getdata(result)) == expected
                        @test typeof(getdata(result)) === typeof(getdata(backed_default))
                        @test getaxes(result) == getaxes(backed_default)
                        @test eltype(result) === eltype(backed_default)
                    end
                    @test Array(getdata(backed_default)) == Array(before_default)
                    @test Array(getdata(backed_update)) == Array(before_update)
                end
            end
        end
    end
end

@testset "Nested Cartesian scalar selector" begin
    default = ComponentVector(jl([1, 2, 3]), Axis(block = ViewAxis(2:3, Axis(a = 1, b = CartesianIndex(2))), tail = 1))
    update = ComponentVector(jl([9]), Axis(block = ViewAxis(1:1, Axis(b = 1))))

    @test Array(getdata(update_component_array(default, update))) == [1, 2, 9]
    @test Array(getdata(update_component_array(update, default))) == [3]
    @test Array(getdata(default)) == [1, 2, 3]
    @test Array(getdata(update)) == [9]
end

@testset "Same-backend GPU views" begin
    values = jl([1, 2, 3, 4])
    plain = ComponentVector(jl([7, 8, 9]), Axis(x = :))
    for (backing, expected) in (
            (view(values, 2:4), [2, 3, 4]),
            (view(values, [4, 2, 1]), [4, 2, 1]),
            (reshape(view(reshape(values, 1, 4), :, 2:4), 3), [2, 3, 4]),
        )
        wrapped = ComponentVector(backing, Axis(x = :))
        result = update_component_array(plain, wrapped)
        @test Array(getdata(result)) == expected
        @test getdata(result) isa JLArray
        @test Array(getdata(update_component_array(wrapped, plain))) == [7, 8, 9]
        @test Array(values) == [1, 2, 3, 4]
        @test Array(getdata(plain)) == [7, 8, 9]
    end
end

@testset "Unsupported GPU update storage" begin
    values = jl([1, 2, 3, 4])
    cpu = ComponentVector(x = [7, 8, 9])
    gpu = ComponentVector(jl([7, 8, 9]), getaxes(cpu))
    offset = OffsetArray(values, -1:2)
    shifted_matrix = OffsetArray(reshape(values, 1, 4), 0:0, -1:2)
    indices = OffsetArray([4, 2, 1], -2:0)
    selected = view(values, indices)
    @test axes(selected) == (-2:0,)

    for (label, backing) in (
            ("offset selector", selected),
            ("offset parent", OffsetArray(view(values, 2:4), 0:2)),
            ("range of offset parent", view(offset, 0:2)),
            ("strided offset parent", view(offset, 2:-1:0)),
            ("full offset view", view(OffsetArray(view(values, 2:4), 0:2), :)),
            ("reshaped offset parent", reshape(view(shifted_matrix, 0:0, 0:2), 3)),
            ("nested permutation view", view(PermutedDimsArray(reshape(values, 1, 4), (2, 1)), 2:4, 1)),
        )
        @testset "$label" begin
            wrapped = ComponentVector(backing, Axis(x = :))
            @test_throws unsupported_update update_component_array(cpu, wrapped)
            @test_throws unsupported_update update_component_array(gpu, wrapped)
            @test_throws unsupported_update update_component_array(wrapped, gpu)
            @test_throws unsupported_update update_component_array(wrapped, ComponentVector())
            @test Array(values) == [1, 2, 3, 4]
            @test getdata(cpu) == [7, 8, 9]
            @test Array(getdata(gpu)) == [7, 8, 9]
        end
    end
end

@testset "Offset selector on a matching GPU field" begin
    # Both backing vectors start at one. Only the second field has offset axes.
    selected = ComponentVector(jl([1, 2, 3, 4]), Axis(first = 1, x = OffsetArray(2:4, -1:1)))
    plain = ComponentVector(jl([5, 6, 7, 8]), Axis(first = 1, x = 2:4))
    nested = ComponentVector(getdata(selected), Axis(block = ViewAxis(OffsetArray(1:4, 0:3), Axis(x = 1))))
    update = ComponentVector(jl([9]), Axis(block = ViewAxis(1:1, Axis(x = 1))))
    for (default, patch) in ((plain, selected), (selected, plain), (nested, update), (update, nested))
        @test_throws unsupported_update update_component_array(default, patch)
    end
    @test Array(getdata(selected)) == [1, 2, 3, 4]
    @test Array(getdata(plain)) == [5, 6, 7, 8]
    @test Array(getdata(update)) == [9]
end

# A second backend with no copy methods exercises rejection before any transfer.
struct OtherGPUBackend <: JLArrays.KernelAbstractions.Backend end
struct OtherGPUVector <: JLArrays.GPUArrays.AbstractGPUArray{Int, 1} end
Base.size(::OtherGPUVector) = (3,)
Base.similar(::OtherGPUVector) = error("Unexpected allocation on the second GPU backend")
JLArrays.KernelAbstractions.get_backend(::OtherGPUVector) = OtherGPUBackend()

@testset "Different GPU backends" begin
    gpu = ComponentVector(jl([1, 2, 3]), Axis(x = :))
    other = ComponentVector(OtherGPUVector(), Axis(x = :))
    @test_throws unsupported_update update_component_array(gpu, other)
    @test_throws unsupported_update update_component_array(other, gpu)
    @test Array(getdata(gpu)) == [1, 2, 3]
end

include("../shared/offset_update_tests.jl")
test_offset_updates(identity)
