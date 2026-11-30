using ComponentArrays
using OffsetArrays: OffsetArray
using Test

@testset "ComponentArray Update" begin
    # Test 1: Basic update
    default = ComponentArray(sig = (mu = 1.0, sigma = 2.0), bg = 3.0)
    update = ComponentArray(sig = (mu = 1.1,), bg = 3.3)

    result = update_component_array(default, update)

    @test result.sig.mu ≈ 1.1
    @test result.sig.sigma ≈ 2.0
    @test result.bg ≈ 3.3

    # Test 2: Structure preservation
    @test typeof(result) == typeof(default)
    @test getaxes(result) == getaxes(default)

    # Test 3: Deep nested update
    deep_default = ComponentArray(
        outer = (
            inner = (x = 1.0, y = 2.0),
            other = 3.0,
        ),
        top = 4.0,
    )

    deep_update = ComponentArray(
        outer = (
            inner = (x = 10.0,),
        ),
    )

    deep_result = update_component_array(deep_default, deep_update)

    @test deep_result.outer.inner.x ≈ 10.0
    @test deep_result.outer.inner.y ≈ 2.0
    @test deep_result.outer.other ≈ 3.0
    @test deep_result.top ≈ 4.0

    # Test 4: Non-existing field update
    nonexist_update = ComponentArray(
        sig = (mu = 1.1,),
        nonexistent = 42.0,  # This field doesn't exist in default
    )
    result_nonexist = update_component_array(default, nonexist_update)

    # Should preserve structure and only update existing fields
    @test result_nonexist.sig.mu ≈ 1.1
    @test result_nonexist.sig.sigma ≈ 2.0
    @test !hasproperty(result_nonexist, :nonexistent)
    @test typeof(result_nonexist) == typeof(default)
    @test getaxes(result_nonexist) == getaxes(default)

    @testset "Incompatible component updates" begin
        named = ComponentVector(block = (a = 1, b = 2))
        vector = ComponentVector(block = [10, 20])
        matrix = ComponentVector(block = [1 3; 2 4])
        flat = ComponentVector(block = [10, 20, 30, 40])
        scalar = ComponentVector(block = 1)
        singleton = ComponentVector(block = [10])
        records = ComponentVector(block = [(a = 1, b = 2), (a = 3, b = 4)])
        short_records = ComponentVector(block = [(b = 9,)])

        for (default, update) in (
                (named, vector), (vector, named), (matrix, flat),
                (scalar, singleton), (singleton, scalar),
                (records, short_records), (records, flat),
            )
            before_default = copy(getdata(default))
            before_update = copy(getdata(update))
            @test_throws ArgumentError update_component_array(default, update)
            @test getdata(default) == before_default
            @test getdata(update) == before_update
        end

        component_matrix = ComponentMatrix(ones(2, 2), Axis(a = 1, b = 2), Axis(a = 1, b = 2))
        @test_throws MethodError update_component_array(component_matrix, component_matrix)
        @test_throws MethodError update_component_array(named, component_matrix)
        @test_throws MethodError update_component_array(component_matrix, named)
    end

    @testset "Integer scalar selectors" begin
        wide = ComponentVector(x = 9)
        narrow = ComponentVector([1, 2], Axis(x = Int32(1), y = 2))
        singleton = ComponentVector(x = [8])

        @test getdata(update_component_array(narrow, wide)) == [9, 2]
        @test getdata(update_component_array(wide, narrow)) == [1]
        @test_throws ArgumentError update_component_array(narrow, singleton)
        @test_throws ArgumentError update_component_array(singleton, narrow)
        @test getdata(narrow) == [1, 2]
        @test getdata(wide) == [9]
        @test getdata(singleton) == [8]
    end

    @testset "Cartesian scalar selectors" begin
        cartesian = ComponentVector([1, 2], Axis(a = CartesianIndex(1), b = 2))
        integer = ComponentVector(a = 9)
        singleton = ComponentVector(a = [8])

        @test cartesian.a === 1
        @test integer.a === 9
        @test getdata(update_component_array(cartesian, integer)) == [9, 2]
        @test getdata(update_component_array(integer, cartesian)) == [1]
        @test_throws ArgumentError update_component_array(cartesian, singleton)
        @test_throws ArgumentError update_component_array(singleton, cartesian)
        @test getdata(cartesian) == [1, 2]
        @test getdata(integer) == [9]
    end

    @testset "Named record updates" begin
        default = ComponentVector{Float32}(block = [(a = 1, b = 2), (a = 3, b = 4)])
        update = ComponentVector(block = [(b = 9,), (b = 8,)])
        result = update_component_array(default, update)

        @test getdata(result) == Float32[1, 9, 3, 8]
        @test getaxes(result) == getaxes(default)
        @test eltype(result) === eltype(default)
        @test getdata(default) == Float32[1, 2, 3, 4]
        @test getdata(update) == [9, 8]
    end

    @testset "Zero-width record updates" begin
        default = ComponentVector(block = [(a = Int[],), (a = Int[],)], tail = 1)
        update = ComponentVector(block = [(a = Int[],), (a = Int[],)], tail = 9)
        result = update_component_array(default, update)

        @test getdata(result) == [9]
        @test getaxes(result) == getaxes(default)
        @test eltype(result) === eltype(default)
        @test getdata(default) == [1]
        @test getdata(update) == [9]

        partial = ComponentVector(block = [(a = Int[], unused = Int[]), (a = Int[], unused = Int[])])
        @test getdata(update_component_array(default, partial)) == [1]

        wrong_shape = ComponentVector(block = [(a = zeros(Int, 0, 2),), (a = zeros(Int, 0, 2),)])
        @test_throws ArgumentError update_component_array(default, wrong_shape)
    end

    @testset "Writable update results" begin
        named = ComponentVector(block = (a = 1, b = 2), other = 3)
        update = ComponentVector(block = (b = 9,))
        storage = [0, 1, 2, 3, 0]

        for data in (@view(storage[2:4]), 1:3)
            default = ComponentVector(data, getaxes(named))
            result = update_component_array(default, update)
            @test getdata(result) == [1, 9, 3]
            @test getaxes(result) == getaxes(default)
            @test eltype(result) === eltype(default)
            @test getdata(default) == [1, 2, 3]
            @test getdata(update) == [9]
        end

        @test storage == [0, 1, 2, 3, 0]
    end

    @testset "Offset range backing" begin
        default = ComponentVector(OffsetArray(1:3, 0:2), Axis(a = 0, b = 1:2))
        update = ComponentVector(a = 9)
        result = update_component_array(default, update)

        @test collect(getdata(result)) == [9, 2, 3]
        @test axes(getdata(result)) == axes(getdata(default))
        @test getaxes(result) == getaxes(default)
        @test eltype(result) === eltype(default)
        @test collect(getdata(default)) == [1, 2, 3]
        @test getdata(update) == [9]
    end

    @testset "Empty backing element type" begin
        default = ComponentVector(view(Any[], :), (FlatAxis(),))
        result = update_component_array(default, ComponentVector(a = 9))

        @test isempty(result)
        @test getaxes(result) == getaxes(default)
        @test eltype(result) === Any
    end
end

include("shared/offset_update_tests.jl")
test_offset_updates(identity)
