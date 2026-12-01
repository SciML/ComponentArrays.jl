"""
    x = ComponentArray(nt::NamedTuple)
    x = ComponentArray(; kwargs...)
    x = ComponentArray(data::AbstractVector, ax)
    x = ComponentArray{T}(args...; kwargs...) where {T}

Array type that can be accessed like an arbitrary nested mutable struct.

The component layout is stored in the `axes` field and the flat backing storage is stored
in the `data` field. Component access through properties, symbols, and `Val` values is
translated into indexing operations on `data`.

# Type Parameters

  - `T`: Element type of the backing array.
  - `N`: Number of dimensions of the backing array.
  - `A`: Concrete backing-array type.
  - `Axes`: Tuple of [`AbstractAxis`](@ref) values, one per array dimension.

# Fields

  - `data::A`: The backing array containing the flattened component values.
  - `axes::Axes`: The static component metadata used for named and nested indexing.

# Arguments

  - `nt::NamedTuple` or `AbstractDict`: Nested component values from which both the
    backing array and axes are inferred.
  - `data`: An array containing the values to wrap.
  - `ax`: One axis per dimension of `data`; use [`Axis`](@ref), [`FlatAxis`](@ref), or
    another [`AbstractAxis`](@ref) implementation.
  - `ComponentArray{T}`: Convert inferred or supplied values to element type `T`.

# Keywords

  - `kwargs...`: Named component values, equivalent to passing a `NamedTuple`.

# Returns

A `ComponentArray` that preserves the supplied backing storage and component metadata.
Construction from a `PartitionedAxis` returns a lazy array of component arrays.

# Throws

`DimensionMismatch` when a `ComponentVector` or `ComponentMatrix` alias receives an
array with the wrong number of dimensions.

# Examples

```jldoctest
julia> using ComponentArrays

julia> x = ComponentArray(a = 1, b = [2, 1, 4], c = (a = 2, b = [1, 2]))
ComponentVector{Int64}(a = 1, b = [2, 1, 4], c = (a = 2, b = [1, 2]))

julia> x.c.a = 400;
       x
ComponentVector{Int64}(a = 1, b = [2, 1, 4], c = (a = 400, b = [1, 2]))

julia> x[5]
400

julia> collect(x)
7-element Vector{Int64}:
   1
   2
   1
   4
 400
   1
   2
```
"""
struct ComponentArray{
        T, N, A <: AbstractArray{T, N}, Axes <: Tuple{Vararg{AbstractAxis}},
    } <: DenseArray{T, N}
    data::A
    axes::Axes
end

# Entry from type (used for broadcasting)
ComponentArray{Axes}(data) where {Axes} = ComponentArray(data, getaxes(Axes)...)
function ComponentArray(::UndefInitializer, ax::Axes) where {Axes <: Tuple}
    return ComponentArray(similar(Array{Float64}, last_index.(ax)), ax...)
end
function ComponentArray{A}(::UndefInitializer, ax::Axes) where {
        A <: AbstractArray, Axes <: Tuple,
    }
    return ComponentArray(similar(A, last_index.(ax)), ax...)
end
function ComponentArray{T}(::UndefInitializer, ax::Axes) where {T, Axes <: Tuple}
    return ComponentArray(similar(Array{T}, last_index.(ax)), ax...)
end

# Entry from data array and AbstractAxis types dispatches to correct shapes and partitions
# then packs up axes into a tuple for inner constructor
# ComponentArray(data, ::FlatAxis...) = data
ComponentArray(data, ::Union{FlatAxis, Shaped1DAxis}...) = data
ComponentArray(data, ax::NotShapedOrPartitionedAxis...) = ComponentArray(data, ax)
function ComponentArray(data, ax::NotPartitionedAxis...)
    return ComponentArray(maybe_reshape(data, ax...), unshape.(ax)...)
end
function ComponentArray(data, ax::AbstractAxis...)
    part_axs = filter_by_type(PartitionedAxis, ax...)
    isempty(part_axs) && return ComponentArray(data, ax)
    part_data = partition(data, size.(part_axs)...)
    axs = Axis.(ax)
    # return [ComponentArray(x, axs...) for x in part_data]
    return LazyArray(ComponentArray(x, axs...) for x in part_data)
end

# This code-path is hit for empty NamedTuples. We force a Float32 eltype here if
# length(data) == 0
function ComponentArray(data::Vector{Any}, axes::Tuple{FlatAxis})
    length(data) == 0 && return ComponentArray(Float32[], axes)
    return ComponentArray{Any, 1, typeof(data), typeof(axes)}(data, axes)
end

function Adapt.adapt_structure(to, x::ComponentArray)
    data = Adapt.adapt(to, getdata(x))
    return ComponentArray(data, getaxes(x))
end

function Adapt.adapt_storage(
        ::Type{ComponentArray{T, N, A, Ax}},
        xs::AT
    ) where {T, N, A, Ax, AT <: AbstractArray}
    return Adapt.adapt_storage(A, xs)
end

Adapt.parent_type(::Type{ComponentArray{T, N, A, Ax}}) where {T, N, A, Ax} = A

# Entry from NamedTuple, Dict, or kwargs
ComponentArray{T}(nt::NamedTuple) where {T} = ComponentArray(make_carray_args(T, nt)...)
ComponentArray{T}(::NamedTuple{(), Tuple{}}) where {T} = ComponentArray(T[], (FlatAxis(),))
function ComponentArray(nt::Union{NamedTuple, AbstractDict})
    return ComponentArray(make_carray_args(nt)...)
end
ComponentArray(::NamedTuple{(), Tuple{}}) = ComponentArray(Any[], (FlatAxis(),))
ComponentArray{T}(; kwargs...) where {T} = ComponentArray{T}((; kwargs...))
ComponentArray(; kwargs...) = ComponentArray((; kwargs...))

ComponentArray(x::ComponentArray) = x
ComponentArray{T}(x::ComponentArray) where {T} = T.(x)
function (CA::Type{<:ComponentArray{T, N, A, Ax}})(x::ComponentArray) where {T, N, A, Ax}
    return ComponentArray(T.(getdata(x)), getaxes(x))
end

function fill_componentarray_ka! end # defined in extensions

## Some aliases
"""
    x = ComponentVector(nt::NamedTuple)
    x = ComponentVector(; kwargs...)
    x = ComponentVector(data::AbstractVector, ax)
    x = ComponentVector{T}(args...; kwargs...) where {T}

A `ComponentVector` is an alias for a one-dimensional `ComponentArray`.

# Arguments

  - `nt`, `data`, and `ax`: The same inputs accepted by [`ComponentArray`](@ref), with
    `data` required to be one-dimensional when supplied directly.

# Returns

A one-dimensional `ComponentArray` with component-aware indexing.

# Throws

`DimensionMismatch` if direct array input is not one-dimensional.

# Examples

```jldoctest
julia> using ComponentArrays

julia> x = ComponentVector(a = 1, b = 2)
ComponentVector{Int64}(a = 1, b = 2)

julia> size(x)
(2,)
```
"""
const ComponentVector{T, A, Axes} = ComponentArray{T, 1, A, Axes}
ComponentVector(nt) = ComponentArray(nt)
ComponentVector{T}(nt) where {T} = ComponentArray{T}(nt)
ComponentVector(; kwargs...) = ComponentArray(; kwargs...)
ComponentVector{T}(; kwargs...) where {T} = ComponentArray{T}(; kwargs...)
ComponentVector{T}(::UndefInitializer, ax) where {T} = ComponentArray{T}(undef, ax)
ComponentVector(data::AbstractVector, ax) = ComponentArray(data, ax)
function ComponentVector(data::AbstractArray, ax)
    throw(DimensionMismatch("A `ComponentVector` must be initialized with a 1-dimensional array. This array is $(ndims(data))-dimensional."))
end

function ConstructionBase.setproperties(x::ComponentVector, patch::NamedTuple)
    return ComponentVector(x; patch...)
end

# Add new fields to component Vector
function ComponentArray(x::ComponentVector; kwargs...)
    return foldl((x1, kwarg) -> _maybe_add_field(x1, kwarg), (kwargs...,); init = x)
end
ComponentVector(x::ComponentVector; kwargs...) = ComponentArray(x; kwargs...)

ComponentVector{T}(x::ComponentVector) where {T} = T.(x)

"""
    x = ComponentMatrix(data::AbstractMatrix, ax...)
    x = ComponentMatrix{T}(data::AbstractMatrix, ax...) where {T}

A `ComponentMatrix` is an alias for a two-dimensional `ComponentArray`.

# Arguments

  - `data`: A two-dimensional backing array.
  - `ax...`: One axis per matrix dimension.
  - `T`: Optional element type used by the `undef` constructor.

# Returns

A two-dimensional `ComponentArray` with component-aware indexing.

# Throws

`DimensionMismatch` if direct array input is not two-dimensional.

# Examples

```jldoctest
julia> using ComponentArrays

julia> x = ComponentMatrix(reshape(1:4, 2, 2), FlatAxis(), FlatAxis());

julia> size(x)
(2, 2)
```
"""
const ComponentMatrix{T, A, Axes} = ComponentArray{T, 2, A, Axes}
ComponentMatrix{T}(::UndefInitializer, ax...) where {T} = ComponentArray{T}(undef, ax...)
ComponentMatrix(data::AbstractMatrix, ax...) = ComponentArray(data, ax...)
function ComponentMatrix(data::AbstractArray, ax...)
    throw(DimensionMismatch("A `ComponentMatrix` must be initialized with a 2-dimensional array. This array is $(ndims(data))-dimensional."))
end

ComponentMatrix(x::ComponentMatrix) = x
ComponentMatrix{T}(x::ComponentMatrix) where {T} = T.(x)

ComponentMatrix() = ComponentMatrix(Array{Any}(undef, 0, 0), (FlatAxis(), FlatAxis()))
function ComponentMatrix{T}() where {T}
    return ComponentMatrix(Array{T}(undef, 0, 0), (FlatAxis(), FlatAxis()))
end

const CArray = ComponentArray
const CVector = ComponentVector
const CMatrix = ComponentMatrix

const AdjOrTrans{T, A} = Union{Adjoint{T, A}, Transpose{T, A}}
const AdjOrTransComponentArray{
    T, A,
} = Union{Adjoint{T, A}, Transpose{T, A}} where {A <: ComponentArray}
const AdjOrTransComponentVector{T} = Union{
    Adjoint{T, A}, Transpose{T, A},
} where {A <: ComponentVector}
const AdjOrTransComponentMatrix{T} = Union{
    Adjoint{T, A}, Transpose{T, A},
} where {A <: ComponentMatrix}

const ComponentVecOrMat{T} = Union{ComponentVector{T}, ComponentMatrix{T}} where {T}
const AdjOrTransComponentVecOrMat{T} = AdjOrTrans{T, <:ComponentVecOrMat} where {T}
const AbstractComponentArray{T} = Union{
    ComponentArray{T}, AdjOrTransComponentArray{T},
} where {T}
const AbstractComponentVecOrMat{T} = Union{
    ComponentVecOrMat{T}, AdjOrTransComponentVecOrMat{T},
} where {T}
const AbstractComponentVector{T} = Union{
    ComponentVector{T}, AdjOrTransComponentVector{T},
} where {T}
const AbstractComponentMatrix{T} = Union{
    ComponentMatrix{T}, AdjOrTransComponentMatrix{T},
} where {T}

## Constructor helpers
allocate_numeric_container(x) = allocate_numeric_container(recursive_eltype(x))
allocate_numeric_container(::Type{T}) where {T <: Number} = T[]
allocate_numeric_container(::Type) = []

# For making ComponentArrays from named tuples
make_carray_args(::NamedTuple{(), Tuple{}}) = (Any[], FlatAxis())
function make_carray_args(nt)
    data, ax = make_carray_args(Vector, nt)
    data = length(data) == 1 ? [data[1]] : map(identity, data)
    return (data, ax)
end
make_carray_args(::Type{T}, nt) where {T} = make_carray_args(Vector{T}, nt)
function make_carray_args(A::Type{<:AbstractArray}, nt)
    init = allocate_numeric_container(nt)
    data, idx = make_idx(init, nt, 0)
    return (A(data), Axis(idx))
end

# Builds up data vector and returns appropriate AbstractAxis type for each input type
function make_idx(data, nt::Union{NamedTuple, AbstractDict}, last_val)
    len = recursive_length(nt)
    lv = Ref(0) # workaround for https://github.com/JuliaLang/julia/issues/15276
    kvs = (;
        (
            k => begin
                inds = make_idx(data, v, lv[])[2]
                lv[] = last_index(inds)
                inds
            end
                for (k, v) in pairs(nt)
        )...,
    )
    return (data, ViewAxis(last_index(last_val) .+ (1:len), kvs))
end
function make_idx(data, nt::NamedTuple{(), Tuple{}}, last_val)
    out = last_index(last_val) .+ (1:length(nt))
    return (data, ViewAxis(out, ShapedAxis((length(nt),))))
end
function make_idx(data, pair::Pair, last_val)
    data, ax = make_idx(data, pair.second, last_val)
    len = recursive_length(data)
    return (data, ViewAxis(last_val:(last_val + len - 1), Axis(pair.second)))
end
make_idx(data, x, last_val) = (
    push!(data, x),
    ViewAxis(last_index(last_val) + 1),
)
function make_idx(data, x::ComponentVector, last_val)
    return (
        append!(data, x),
        ViewAxis(
            last_index(last_val) .+ (1:length(x)),
            getaxes(x)[1]
        ),
    )
end
function make_idx(data, x::AbstractArray, last_val)
    append!(data, x)
    out = last_index(last_val) .+ (1:length(x))
    return (data, ViewAxis(out, ShapedAxis(size(x))))
end
function make_idx(data, x::A, last_val) where {
        A <: AbstractArray{
            <:Union{
                NamedTuple, AbstractArray,
            },
        },
    }
    len = recursive_length(x)
    elem_len = len ÷ length(x)
    if eltype(x) |> isconcretetype && all(elem -> recursive_length(elem) == elem_len, x)
        out = ()
        for elem in x
            _, out = make_idx(data, elem, last_val)
        end
        return (
            data,
            ViewAxis(
                last_index(last_val) .+ (1:len),
                PartitionedAxis(
                    elem_len,
                    indexmap(out)
                )
            ),
        )
    else
        error("Only homogeneous arrays are allowed.")
    end
end
# function make_idx(data, x::A, last_val) where {A<:AbstractArray{<:AbstractArray}}
#     error("ComponentArrays cannot currently contain arrays of arrays as elements. This one contains: \n $x\n")
# end

#TODO: Make all internal function names start with underscores
function _maybe_add_field(x, pair)
    return haskey(x, pair.first) ? _update_field(x, pair) : _add_field(x, pair)
end
function _add_field(x, pair)
    data = copy(getdata(x))
    new_data, new_ax = make_idx(data, pair.second, length(data))
    new_ax = Axis(NamedTuple{tuple(pair.first)}(tuple(new_ax)))
    new_ax = merge(getaxes(x)[1], new_ax)
    return ComponentArray(new_data, new_ax)
end
function _update_field(x, pair)
    x_copy = copy(x)
    x_copy[pair.first] = pair.second
    return x_copy
end

# Reshape ComponentArrays with ShapedAxis axes
maybe_reshape(data, ::NotShapedOrPartitionedAxis...) = data
function maybe_reshape(data, axs::AbstractAxis...)
    shapes = filter_by_type(Union{ShapedAxis, Shaped1DAxis}, axs...) .|> size
    shapes = reduce((tup, s) -> (tup..., s...), shapes)
    return reshape(data, shapes)
end

function Base.reshape(A::AbstractArray, axs::Tuple{CombinedAxis, Vararg{CombinedAxis}})
    return reshape(A, _array_axis.(axs))
end

# Recurse through nested ViewAxis types to find the last index
last_index(x) = last(x)
last_index(x::ViewAxis) = last_index(viewindex(x))
last_index(x::AbstractAxis) = last_index(last(indexmap(x)))
function last_index(f::FlatAxis)
    nt = indexmap(f)
    length(nt) == 0 && return 0
    return last_index(last(nt))
end

# Reduce singleton dimensions
remove_nulls() = ()
remove_nulls(x1, args...) = (x1, remove_nulls(args...)...)
remove_nulls(::NullAxis, args...) = (remove_nulls(args...)...,)

## Attributes
"""
    getdata(x::ComponentArray)

Return the backing array of a `ComponentArray`. For ordinary arrays and scalars, `getdata`
returns its argument unchanged; this makes generic code work with both wrapped and
unwrapped values.

# Arguments

  - `x`: A `ComponentArray`, an adjoint/transpose of one, or an ordinary value.

# Returns

The ordinary backing value associated with `x`. For an ordinary value, returns `x`
unchanged.

# Examples

```jldoctest
julia> using ComponentArrays

julia> x = ComponentArray(a = 1, b = [2, 3]);

julia> getdata(x)
3-element Vector{Int64}:
 1
 2
 3
```
"""
@inline getdata(x::ComponentArray) = getfield(x, :data)
@inline getdata(x) = x
@inline getdata(x::Adjoint) = getdata(x.parent)'
@inline getdata(x::Transpose) = transpose(getdata(x.parent))

"""
    getaxes(x::ComponentArray)

Access `.axes` field of a `ComponentArray`. This is different than `axes(x::ComponentArray)`, which
returns the axes of the contained array.

# Arguments

  - `x`: A `ComponentArray`, an adjoint/transpose of one, a tuple of axes, or a type
    carrying component-axis metadata.

# Returns

The component-axis metadata associated with `x`, represented as a tuple of axes.

# Examples

```jldoctest
julia> using ComponentArrays

julia> ax = Axis(a = 1:3, b = (4:6, (a = 1, b = 2:3)))
Axis(a = 1:3, b = (4:6, (a = 1, b = 2:3)))

julia> A = zeros(6, 6);

julia> ca = ComponentArray(A, (ax, ax))
6×6 ComponentMatrix{Float64} with axes Axis(a = 1:3, b = (4:6, (a = 1, b = 2:3))) × Axis(a = 1:3, b = (4:6, (a = 1, b = 2:3)))
 0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0

julia> getaxes(ca)
(Axis(a = 1:3, b = (4:6, (a = 1, b = 2:3))), Axis(a = 1:3, b = (4:6, (a = 1, b = 2:3))))
```
"""
@inline getaxes(x::ComponentArray) = getfield(x, :axes)
@inline getaxes(
    x::AdjOrTrans{
        T, <:ComponentVector,
    }
) where {T} = (FlatAxis(), getaxes(x.parent)[1])
@inline getaxes(x::AdjOrTrans{T, <:ComponentMatrix}) where {T} = reverse(getaxes(x.parent))

@inline getaxes(
    ::Type{
        <:ComponentArray{
            T, N, A, Axes,
        },
    }
) where {T, N, A, Axes} = map(x -> x(), (Axes.types...,))
@inline getaxes(
    ::Type{
        <:AdjOrTrans{
            T, CA,
        },
    }
) where {T, CA <: ComponentVector} = (FlatAxis(), getaxes(CA)[1]) |> typeof
@inline getaxes(
    ::Type{
        <:AdjOrTrans{
            T, CA,
        },
    }
) where {T, CA <: ComponentMatrix} = reverse(getaxes(CA)) |> typeof

## Field access through these functions to reserve dot-getting for keys
@inline getaxes(x::VarAxes) = getaxes(typeof(x))
@inline getaxes(Ax::Type{Axes}) where {Axes <: VarAxes} = map(x -> x(), (Ax.types...,))

getaxes(x) = ()

"""
    valkeys(x::ComponentVector)
    valkeys(x::AbstractAxis)

Returns `Val`-wrapped keys of `ComponentVector` for fast iteration over component keys. Also works
directly on an `AbstractAxis`.

# Arguments

  - `x`: A `ComponentVector` or [`AbstractAxis`](@ref).

# Returns

A tuple of `Val` objects in the same order as `keys(x)`.

# Examples

```jldoctest
julia> using ComponentArrays

julia> ca = ComponentArray(a = 1, b = [1, 2, 3], c = (a = 4,))
ComponentVector{Int64}(a = 1, b = [1, 2, 3], c = (a = 4))

julia> valkeys(ca) == (Val(:a), Val(:b), Val(:c))
true

julia> sum(prod(ca[k]) for k in valkeys(ca))
11
```
"""
@generated function valkeys(ax::AbstractAxis)
    idxmap = indexmap(ax)
    k = Val.(keys(idxmap))
    return :($k)
end
valkeys(ca::ComponentVector) = valkeys(getaxes(ca)[1])

"""
    merge(ca::ComponentVector, others::ComponentVector...)

Merge the named components of vectors in the order their keys first appear.
For duplicate keys, the rightmost input supplies the field. Multiple inputs repack the
winning fields into contiguous storage using the promoted element type of the inputs.
Every nonempty input must have top-level names. A unary call returns its input unchanged
after this check, without validating its fields.

Only CPU arrays are supported and tested, and GPUArrays-backed winning fields throw
a field-specific `ArgumentError`.

In multi-input calls, only winning fields are checked. A field must select a numeric
scalar at an integer index or an array at an integer unit range.
Array layouts may be flat, shaped (`ShapedAxis` or `Shaped1DAxis`), named, or
partitioned. Both `Axis` and a `ViewAxis` exposing a named index map describe named
layouts. Nested names must cover the selection without overlap. A partition has a
positive integer record width and contains complete records. A shaped record must have
exactly that many elements, even when the partition is empty. An unsupported winning
field raises an `ArgumentError` identifying the field and layout.

# Examples

```jldoctest
julia> using ComponentArrays

julia> c1 = ComponentArray(a = 1.2, b = 2.3)
ComponentVector{Float64}(a = 1.2, b = 2.3)

julia> c2 = ComponentArray(a = 1, h = 4)
ComponentVector{Int64}(a = 1, h = 4)

julia> merge(c1, c2)
ComponentVector{Float64}(a = 1.0, b = 2.3, h = 4.0)

julia> merge(c2, c1)
ComponentVector{Float64}(a = 1.2, h = 4.0, b = 2.3)
```
"""
function Base.merge(ca::ComponentVector, others::ComponentVector...)
    inputs = (ca, others...)
    sources = map(inputs) do input
        idxmap = something(indexmap(only(getaxes(input))), (;))
        if isempty(idxmap) && !isempty(input)
            throw(ArgumentError("cannot merge a nonempty ComponentVector without named components"))
        end
        return map(_ -> input, idxmap)
    end
    isempty(others) && return ca

    winners = merge(sources...)
    names = keys(winners)
    T = promote_type(map(eltype, inputs)...)
    data = Vector{T}()
    indices = map(names) do name
        source = winners[name]
        storage = getdata(source)
        if _merge_device_backed(storage)
            _merge_layout_error((name,), typeof(storage), "winning fields require CPU storage")
        end
        return _merge_pack_component!(data, storage, only(getaxes(source))[name], 0, (name,))
    end
    ax = (Axis(NamedTuple{names}(indices)),)
    return ComponentVector{T, typeof(data), typeof(ax)}(data, ax)
end

function _merge_device_backed(data)
    backing = parent(data)
    return backing !== data && _merge_device_backed(backing)
end

function _merge_layout_error(field, layout, reason)
    throw(ArgumentError("cannot merge field $(join(field, '.')) with layout $layout: $reason"))
end

# Resolve the supported source layouts before packing. Record metadata is checked against
# its declared width even when there is no first record to inspect.
function _merge_layout(field, source, idx, ax)
    if idx isa Integer && !(idx isa Bool)
        if !(ax isa Union{NullAxis, FlatAxis} || ax === Shaped1DAxis((1,)))
            _merge_layout_error(field, ax, "a scalar selector cannot carry nested metadata")
        end
        checkbounds(Bool, source, idx) || _merge_layout_error(field, idx, "index outside the selected data")
        if !(eltype(source) <: Number || source[idx] isa Number)
            _merge_layout_error(field, idx, "expected a numeric scalar")
        end
        return NullAxis()
    end
    if !(idx isa AbstractUnitRange{<:Integer}) || eltype(idx) <: Bool
        _merge_layout_error(field, typeof(idx), "expected an integer index or integer unit range")
    end
    checkbounds(Bool, source, idx) || _merge_layout_error(field, idx, "range outside the selected data")
    width = length(idx)
    if ax isa FlatAxis
        return ShapedAxis((width,))
    elseif ax isa Union{Axis, ViewAxis} && indexmap(ax) isa NamedTuple
        return Axis(indexmap(ax))
    elseif ax isa Union{ShapedAxis, Shaped1DAxis}
        shape = size(ax)
        if !(
                shape isa Tuple{Vararg{Integer}} &&
                    all(dim -> 0 <= dim <= typemax(Int), shape) && prod(big, shape; init = 1) == width
            )
            _merge_layout_error(field, ax, "shape $shape does not match width $width")
        end
        return ShapedAxis(map(Int, shape))
    elseif ax isa PartitionedAxis
        record_width = size(ax)
        if !(record_width isa Integer && !(record_width isa Bool) && 0 < record_width <= typemax(Int) && iszero(rem(width, record_width)))
            _merge_layout_error(field, ax, "expected complete records of positive integer width")
        end
        Axis(ax) isa FlatAxis && return ax
        record = Base.OneTo(record_width)
        return PartitionedAxis(record_width, _merge_layout(field, record, record, Axis(ax)))
    end
    return _merge_layout_error(field, ax, "unsupported array axis")
end

function _merge_pack_component!(data, source, component, offset, field, positions = nothing, seen = nothing)
    start = length(data) - offset + 1
    axis = _merge_layout(field, source, component.idx, component.ax)
    if axis isa NullAxis
        if !isnothing(positions)
            slot = component.idx - firstindex(source) + 1
            _merge_check_positions!(seen, (positions[slot],), field)
        end
        push!(data, source[component.idx])
        return start
    end

    # Keep the positions in view order and index them relative to the data's first index.
    # A Slice can give different axes when applied to a range and to an array.
    if isnothing(positions) && axis isa Union{Axis, PartitionedAxis}
        positions = firstindex(source):lastindex(source)
        seen = Set{Int}()
    end
    selected = view(source, component.idx)
    selected_positions = if isnothing(positions)
        nothing
    elseif isempty(selected)
        1:0
    else
        first_slot = first(component.idx) - firstindex(source) + 1
        positions[first_slot:(first_slot + length(selected) - 1)]
    end
    ax = _merge_pack_axis!(data, selected, axis, selected_positions, seen, field)
    return ViewAxis(start:(length(data) - offset), ax)
end

_merge_check_positions!(::Nothing, _, field) = nothing

function _merge_check_positions!(seen, positions, field)
    for position in positions
        position in seen && _merge_layout_error(field, position, "overlapping nested selection")
        push!(seen, position)
    end
    return nothing
end

function _merge_pack_axis!(data, selected, ax::Union{ShapedAxis, Shaped1DAxis}, positions, seen, field)
    _merge_check_positions!(seen, positions, field)
    append!(data, selected)
    return ax
end

function _merge_pack_axis!(data, selected, ax::Axis, positions, seen, field)
    offset = length(data)
    names = keys(ax)
    indices = map(names) do name
        return _merge_pack_component!(data, selected, ax[name], offset, (field..., name), positions, seen)
    end
    length(data) - offset == length(selected) || _merge_layout_error(field, ax, "names must cover the selection")
    return Axis(NamedTuple{names}(indices))
end

function _merge_pack_axis!(data, selected, ax::PartitionedAxis, positions, seen, field)
    width = size(ax)
    record_axis = Axis(ax)
    if record_axis isa Union{FlatAxis, ShapedAxis, Shaped1DAxis}
        _merge_check_positions!(seen, positions, field)
        append!(data, selected)
        return ax
    end

    if isempty(selected)
        return _merge_pack_empty_axis(ax, axes(selected, 1), field)
    end

    records = zip(partition(selected, width), partition(positions, width))
    first_record, first_positions = first(records)
    packed_axis = _merge_pack_axis!(data, first_record, record_axis, first_positions, seen, field)
    for (record, record_positions) in Iterators.drop(records, 1)
        _merge_pack_axis!(data, record, record_axis, record_positions, seen, field)
    end
    return PartitionedAxis(width, packed_axis)
end

# Empty partitions have a record layout but no data. Use the record's index bounds
# to validate each child and track intervals instead of visiting every position.
function _merge_pack_empty_axis(ax::PartitionedAxis, _, field)
    width = size(ax)
    return PartitionedAxis(width, _merge_pack_empty_axis(Axis(ax), Base.OneTo(Int(width)), field))
end

_merge_pack_empty_axis(ax::Union{ShapedAxis, Shaped1DAxis}, _, _) = ax

function _merge_pack_empty_axis(ax::Axis, bounds, field)
    ax isa FlatAxis && return ax
    ranges = UnitRange{Int}[]
    offset = 0
    names = keys(ax)
    indices = map(names) do name
        child = (field..., name)
        component = ax[name]
        idx = component.idx
        layout = _merge_layout(child, bounds, idx, component.ax)
        scalar = layout isa NullAxis
        width = scalar ? 1 : length(idx)
        if width > length(bounds) - offset
            _merge_layout_error(child, idx, "overlapping nested selection")
        end
        if !iszero(width)
            push!(ranges, Int(first(idx)):Int(last(idx)))
        end
        previous = offset
        offset += width
        scalar && return offset
        span = iszero(width) && offset == typemax(Int) ? (1:0) : ((previous + 1):offset)
        # Slice the virtual record to get the same local bounds as a populated record.
        return ViewAxis(span, _merge_pack_empty_axis(layout, view(bounds, idx), child))
    end
    sort!(ranges; by = first)
    for (left, right) in zip(ranges, Iterators.drop(ranges, 1))
        if first(right) <= last(left)
            _merge_layout_error(field, ax, "overlapping nested selection")
        end
    end
    offset == length(bounds) || _merge_layout_error(field, ax, "names must cover the selection")
    return Axis(NamedTuple{names}(indices))
end
