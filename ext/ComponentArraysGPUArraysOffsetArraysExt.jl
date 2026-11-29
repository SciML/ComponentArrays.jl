module ComponentArraysGPUArraysOffsetArraysExt

using ComponentArrays: ComponentArrays, _update_component_storage, _shift_update_index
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
    current, remaining = Base.IteratorsMD.split(offsets, Val(length(Base.index_ndims(index))))
    return (_shift_view_index(index, current), _shift_view_indices(Base.tail(indices), remaining)...)
end

_shift_view_index(index, offsets) = no_offset_view(_shift_update_index(index, offsets))
_shift_view_index(index::CartesianIndex, offsets) = _shift_update_index(index, offsets)
function _shift_view_index(index::Base.Slice, offsets)
    return _shift_update_index(first(index):last(index), offsets)
end

end
