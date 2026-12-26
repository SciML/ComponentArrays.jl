using PrecompileTools: @compile_workload

@compile_workload begin
    component = ComponentArray(position = [1.0, 2.0], velocity = [3.0, 4.0])
    component.position
    component[:velocity]
    component[1:2]
    getdata(component)
    getaxes(component)
    axes(component)

    # Mixed scalar, vector and nested NamedTuple components
    nested = ComponentArray(a = 5.0, b = [1.0, 2.0], c = (d = 3.0, e = [4.0, 5.0]))
    nested.a
    nested.b
    nested.c.d
    nested.c.e
    nested[:b]
    nested[:c]
    nested[1:2]
    getdata(nested)
    getaxes(nested)
end
