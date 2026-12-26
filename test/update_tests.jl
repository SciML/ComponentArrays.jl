using ComponentArrays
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

    # Test 5: Structural mismatch at a known key is rejected, not written positionally
    mismatch_default = ComponentArray(block = (a = 1.0, b = 2.0), top = 3.0)
    mismatch_update = ComponentArray(block = [10.0, 20.0])
    @test_throws ArgumentError update_component_array(mismatch_default, mismatch_update)
    @test mismatch_default.block.a ≈ 1.0
    @test mismatch_default.block.b ≈ 2.0

    vector_default = ComponentArray(block = [1.0, 2.0], top = 3.0)
    @test_throws ArgumentError update_component_array(vector_default, ComponentArray(block = (a = 10.0,)))
    @test vector_default.block == [1.0, 2.0]

    matrix_default = ComponentArray(block = [1.0 2.0; 3.0 4.0], top = 5.0)
    @test_throws ArgumentError update_component_array(matrix_default, ComponentArray(block = [1.0, 2.0, 3.0, 4.0]))
    @test matrix_default.block == [1.0 2.0; 3.0 4.0]
end
