module ComponentArraysGPUArraysOffsetArraysExt

using ComponentArrays: ComponentArrays, _update_component_storage
using OffsetArrays: OffsetArray, no_offset_view

ComponentArrays._update_component_storage(data::OffsetArray) = _update_component_storage(parent(data))

function ComponentArrays._update_component_storage(data::SubArray)
    original = parent(data)
    storage = _update_component_storage(original)
    storage === original && return data
    # Rebase selectors before constructing a view of the native storage.
    offsets = first.(axes(storage)) .- first.(axes(original))
    return view(storage, _shift_view_indices(parentindices(data), offsets)...)
end

function ComponentArrays._update_component_storage(data::Base.ReshapedArray)
    original = parent(data)
    storage = _update_component_storage(original)
    return storage === original ? data : reshape(storage, size(data))
end

_shift_view_indices(::Tuple{}, _) = ()
function _shift_view_indices(indices::Tuple, offsets)
    index = first(indices)
    width = _view_index_width(index)
    current = offsets[1:width]
    remaining = offsets[(width + 1):end]
    return (_shift_view_index(index, current), _shift_view_indices(indices[2:end], remaining)...)
end

_view_index_width(index) = 1
_view_index_width(index::Union{CartesianIndex{N}, AbstractArray{CartesianIndex{N}}}) where {N} = N

function _shift_view_index(index, offsets)
    shift = only(offsets)
    return no_offset_view(iszero(shift) ? index : index .+ shift)
end

function _shift_view_index(index::CartesianIndex, offsets)
    return index + CartesianIndex(offsets)
end

function _shift_view_index(index::AbstractArray{<:CartesianIndex}, offsets)
    return no_offset_view(all(iszero, offsets) ? index : index .+ Ref(CartesianIndex(offsets)))
end

function _shift_view_index(index::Base.Slice, offsets)
    return _shift_view_index(first(index):last(index), offsets)
end

end
