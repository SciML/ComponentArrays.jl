module ComponentArraysGPUArraysExt

using ComponentArrays
using LinearAlgebra: LinearAlgebra, dot, mul!, norm
using GPUArrays: GPUArrays, AbstractGPUArray
using ComponentArrays: recursive_eltype
using Adapt: adapt

const GPUComponentArray = ComponentArray{
    T, N, <:GPUArrays.AbstractGPUArray, Ax,
} where {T, N, Ax}
const GPUComponentVector{T, Ax} = ComponentArray{T, 1, <:GPUArrays.AbstractGPUVector, Ax}
const GPUComponentMatrix{T, Ax} = ComponentArray{T, 2, <:GPUArrays.AbstractGPUMatrix, Ax}
const GPUComponentVecorMat{
    T, Ax,
} = Union{GPUComponentVector{T, Ax}, GPUComponentMatrix{T, Ax}}

function Base.fill!(A::GPUComponentArray{T}, x) where {T}
    length(A) == 0 && return A
    ComponentArrays.fill_componentarray_ka!(A, x)
    return A
end

Base.collect(x::GPUComponentArray) = collect(getdata(x))

LinearAlgebra.dot(x::GPUComponentArray, y::GPUComponentArray) = dot(getdata(x), getdata(y))
LinearAlgebra.dot(x::GPUComponentArray, y::AbstractGPUArray) = dot(getdata(x), y)
LinearAlgebra.dot(x::AbstractGPUArray, y::GPUComponentArray) = dot(x, getdata(y))

LinearAlgebra.norm(ca::GPUComponentArray, p::Real) = norm(getdata(ca), p)
LinearAlgebra.rmul!(ca::GPUComponentArray, b::Number) = GPUArrays.generic_rmul!(ca, b)

const GPUIndexRange = Union{AbstractUnitRange{<:Integer}, StepRange{<:Integer, <:Integer}}
const UniqueGPUIndex = Union{
    Integer, CartesianIndex, Colon, GPUIndexRange, LinearIndices,
    CartesianIndices{<:Any, <:Tuple{Vararg{GPUIndexRange}}},
}

has_unique_gpu_indices(::Type) = false
has_unique_gpu_indices(::Type{<:AbstractGPUArray}) = true
has_unique_gpu_indices(::Type{<:SubArray{T, N, P, I}}) where {T, N, P, I <: Tuple{Vararg{UniqueGPUIndex}}} =
    isbitstype(I) && has_unique_gpu_indices(P)
has_unique_gpu_indices(::Type{<:Base.ReshapedArray{T, N, P}}) where {T, N, P} =
    has_unique_gpu_indices(P)

const LmulFloat = Union{Float16, Float32, Float64}
const LmulInteger = Union{Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64}
const LmulReal = Union{LmulFloat, LmulInteger}

function can_broadcast_lmul(a::Number, data::AbstractArray{T}) where {T}
    isbitstype(T) || return false
    if T <: Union{Bool, LmulInteger}
        typeof(a) === T || return false
    else
        T <: Union{LmulFloat, Complex{<:LmulFloat}} || return false
        a isa Union{Bool, LmulReal, Complex{<:LmulReal}} || return false
    end
    return has_unique_gpu_indices(typeof(data)) && isbits(a) && promote_type(T, typeof(a)) === T
end

"""
    LinearAlgebra.lmul!(a::Number, x::ComponentArray)

Scale GPU-backed `x` in place and return it. The bulk path supports dense GPU
arrays, views with unique destination indices and bits-typed index tuples, and
reshapes of eligible storage covered by `AnyGPUArray`.

Bulk scaling of `Bool` or built-in signed or unsigned integer storage up to 64
bits requires a scalar of the same type. For `Float16`, `Float32`, `Float64`, and
their complex counterparts, the scalar may also be a built-in real or complex
number over these floating-point or integer types, or a `Bool`, when promotion
preserves the storage element type. Other inputs use Julia's generic `lmul!` and
its scalar-indexing rules.
"""
function LinearAlgebra.lmul!(a::Number, x::ComponentArray{T, N, <:GPUArrays.AnyGPUArray}) where {T, N}
    data = getdata(x)
    can_broadcast_lmul(a, data) || return invoke(LinearAlgebra.lmul!, Tuple{Number, AbstractArray}, a, x)
    # LinearAlgebra a32a281742 added the shortcut, first bundled by Julia 2c2114ceed.
    @static if VERSION >= v"1.13.0-DEV.592"
        isone(a) && return x
    end
    data .= a .* data
    return x
end

function Base.map(f, x::GPUComponentArray, args...)
    data = map(f, getdata(x), getdata.(args)...)
    return ComponentArray(data, getaxes(x))
end
function Base.map(
        f, x::GPUComponentArray, args::Vararg{
            Union{
                Base.AbstractBroadcasted, AbstractArray,
            },
        }
    )
    data = map(f, getdata(x), map(getdata, args)...)
    return ComponentArray(data, getaxes(x))
end

# We need all of these to avoid method ambiguities
function Base.mapreduce(f, op, x::GPUComponentArray; kwargs...)
    return mapreduce(f, op, getdata(x); kwargs...)
end
function Base.mapreduce(f, op, x::GPUComponentArray, args...; kwargs...)
    return mapreduce(f, op, getdata(x), map(getdata, args)...; kwargs...)
end
function Base.mapreduce(
        f, op, x::GPUComponentArray,
        args::Vararg{Union{Base.AbstractBroadcasted, AbstractArray}}; kwargs...
    )
    return mapreduce(f, op, getdata(x), map(getdata, args)...; kwargs...)
end

# These are all stolen from GPUArrays.jl
Base.any(A::GPUComponentArray{Bool}) = mapreduce(identity, |, getdata(A))
Base.all(A::GPUComponentArray{Bool}) = mapreduce(identity, &, getdata(A))

Base.any(f::Function, A::GPUComponentArray) = mapreduce(f, |, getdata(A))
Base.all(f::Function, A::GPUComponentArray) = mapreduce(f, &, getdata(A))

function Base.count(pred::Function, A::GPUComponentArray; dims = :, init = 0)
    return mapreduce(pred, Base.add_sum, getdata(A); init, dims)
end

# avoid calling into `initarray!`
for (fname, op) in [
        (:prod, :(Base.mul_prod)),
        (:maximum, :(Base.max)), (:minimum, :(Base.min)),
        (:all, :&), (:any, :|),
    ]
    fname! = Symbol(fname, '!')
    @eval begin
        Base.$(fname!)(
            f::Function,
            r::GPUComponentArray,
            A::GPUComponentArray{T}
        ) where {T} = GPUArrays.mapreducedim!(
            f, $(op), getdata(r), getdata(A); init = neutral_element($(op), T)
        )
    end
end

# Whether every array in `x` is on the GPU, looking through nested `NamedTuple`s
is_gpu(::Union{AbstractGPUArray, GPUComponentArray}) = true
is_gpu(nt::NamedTuple) = all(is_gpu, values(nt))
is_gpu(_) = false

first_gpuarray(x::Union{AbstractGPUArray, GPUComponentArray}) = getdata(x)
function first_gpuarray(nt::NamedTuple)
    for x in nt
        gpuarray = first_gpuarray(x)
        gpuarray === nothing || return gpuarray
    end
    return nothing
end

function ComponentArrays.ComponentArray(
        nt::NamedTuple{
            names,
            <:Tuple{Vararg{Union{AbstractGPUArray, GPUComponentArray, NamedTuple}}},
        }
    ) where {names}
    gpuarray = is_gpu(nt) ? first_gpuarray(nt) : nothing
    gpuarray === nothing && return @invoke ComponentArray(nt::NamedTuple)
    T = recursive_eltype(nt)
    G = Base.typename(typeof(gpuarray)).wrapper  # SciMLBase.parameterless_type(gpuarray)
    return adapt(G, ComponentArray(adapt(Array{T}, nt)))
end

function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::GPUComponentVecorMat, a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end

# Dispatch mixed products on the underlying GPU arrays before LinearAlgebra selects a backend.
function LinearAlgebra.mul!(
        C::GPUArrays.AbstractGPUVecOrMat,
        A::GPUArrays.AbstractGPUVecOrMat,
        B::GPUComponentVecorMat, a::Number, b::Number
    )
    mul!(getdata(C), getdata(A), getdata(B), a, b)
    return C
end
function LinearAlgebra.mul!(
        C::GPUArrays.AbstractGPUVecOrMat,
        A::GPUComponentVecorMat,
        B::GPUArrays.AbstractGPUVecOrMat, a::Number, b::Number
    )
    mul!(getdata(C), getdata(A), getdata(B), a, b)
    return C
end
function LinearAlgebra.mul!(
        C::GPUArrays.AbstractGPUVecOrMat,
        A::GPUComponentVecorMat,
        B::GPUComponentVecorMat, a::Number, b::Number
    )
    mul!(getdata(C), getdata(A), getdata(B), a, b)
    return C
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUArrays.AbstractGPUVecOrMat,
        B::GPUArrays.AbstractGPUVecOrMat, a::Number, b::Number
    )
    mul!(getdata(C), getdata(A), getdata(B), a, b)
    return C
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUArrays.AbstractGPUVecOrMat,
        B::GPUComponentVecorMat, a::Number, b::Number
    )
    mul!(getdata(C), getdata(A), getdata(B), a, b)
    return C
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::GPUArrays.AbstractGPUVecOrMat, a::Number, b::Number
    )
    mul!(getdata(C), getdata(A), getdata(B), a, b)
    return C
end

function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end

function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::GPUComponentVecorMat, a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        B::GPUComponentVecorMat, a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::GPUComponentVecorMat, a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, B::GPUComponentVecorMat,
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        },
        B::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        B::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        B::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        },
        B::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, a::Number, b::Number
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end

function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::GPUComponentVecorMat, a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat}, a::Real,
        b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::GPUComponentVecorMat,
        B::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::GPUComponentVecorMat, a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        B::GPUComponentVecorMat, a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::GPUComponentVecorMat, a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, B::GPUComponentVecorMat,
        a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat}, a::Real,
        b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        },
        B::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        B::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Adjoint{<:Any, <:GPUArrays.AbstractGPUVecOrMat}, a::Real,
        b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        B::LinearAlgebra.Adjoint{<:Any, <:GPUComponentVecorMat},
        a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        B::LinearAlgebra.Transpose{<:Any, <:GPUArrays.AbstractGPUVecOrMat},
        a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end
function LinearAlgebra.mul!(
        C::GPUComponentVecorMat,
        A::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        },
        B::LinearAlgebra.Transpose{
            <:Any, <:GPUComponentVecorMat,
        }, a::Real, b::Real
    )
    return GPUArrays.generic_matmatmul!(C, A, B, a, b)
end

end
