using OffsetArrays: OffsetArray, no_offset_view

function test_offset_updates(backing)
    @testset "Offset updates with $backing storage" begin
        values = backing([1, 2])
        offset = OffsetArray(values, 0:1)
        nested = ComponentVector(offset, Axis(block = ViewAxis(:, Axis(a = 0, b = 1))))

        for (name, update, expected) in (
                (:b, ComponentVector(block = (b = 9,)), [1, 9]),
                (:a, ComponentVector(block = (a = 9,)), [9, 2]),
            )
            @testset "Nested field $name" begin
                before_update = copy(getdata(update))
                result = update_component_array(nested, update)
                @test Array(no_offset_view(getdata(result))) == expected
                @test typeof(getdata(result)) === typeof(offset)
                @test axes(getdata(result)) == axes(offset)
                @test getaxes(result) == getaxes(nested)
                @test Array(values) == [1, 2]
                @test getdata(update) == before_update
            end
        end

        @testset "Nested offset source" begin
            default = ComponentVector(block = (a = 8, b = 9))
            result = update_component_array(default, nested)
            @test getdata(result) == [1, 2]
            @test getaxes(result) == getaxes(default)
            @test getdata(default) == [8, 9]
            @test Array(values) == [1, 2]
        end

        shifted = ComponentVector(offset, Axis(x = :))
        plain = ComponentVector(backing([8, 9]), Axis(x = 1:2))
        for (label, default, update, expected) in (
                ("offset destination", shifted, plain, [8, 9]),
                ("offset source", plain, shifted, [1, 2]),
            )
            @testset "Equal-shaped leaves with $label" begin
                result = update_component_array(default, update)
                @test Array(no_offset_view(getdata(result))) == expected
                @test typeof(getdata(result)) === typeof(getdata(default))
                @test axes(getdata(result)) == axes(getdata(default))
                @test getaxes(result) == getaxes(default)
                @test eltype(result) === eltype(default)
                @test Array(values) == [1, 2]
                @test Array(getdata(plain)) == [8, 9]
            end
        end
    end
    return nothing
end
