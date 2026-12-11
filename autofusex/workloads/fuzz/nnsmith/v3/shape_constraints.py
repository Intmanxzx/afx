"""Conservative equality constraints for ordinary binary broadcast graphs.

Equality is derived from node semantics, never unrelated equal dimension sizes.
Unknown operators terminate propagation; concrete preflight remains mandatory.
"""

# Only unary operations whose output axes correspond one-to-one to input axes.
# Shape equality alone is insufficient: reshape/transpose may permute axes.
SHAPE_PRESERVING_UNARY = {
    'abs', 'neg', 'relu', 'sigmoid', 'tanh', 'silu', 'gelu', 'sin', 'cos',
    'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'asinh', 'acosh', 'atanh',
    'exp', 'expm1', 'exp2', 'log', 'log1p', 'log2', 'log10', 'sqrt', 'rsqrt',
    'reciprocal', 'square', 'erf', 'erfc', 'erfinv', 'floor', 'ceil', 'round',
    'trunc', 'frac', 'sign', 'sgn', 'signbit', 'isfinite', 'isinf', 'isnan',
    'isposinf', 'isneginf', 'logical_not', 'bitwise_not', 'clone', 'detach',
    'contiguous', 'conj', '_conj', 'real', 'imag', 'resolve_conj', 'resolve_neg',
}


PERMUTATION_OPS = {'transpose', 'transpose_copy', 'permute', 'permute_copy', 't', 't_copy'}

LIST_SPLITS = {'split', 'split_copy', 'split_with_sizes', 'split_with_sizes_copy',
               'unsafe_split', 'unsafe_split_with_sizes', 'chunk', 'unsafe_chunk', 'tensor_split'}

MATRIX_PACKETS = {'_grouped_mm', '_scaled_mm', 'matmul', 'mm', 'bmm', 'addmm', 'addbmm', 'baddbmm',
                  'mv', 'addmv', 'addr', 'linear', 'bilinear'}


def _matrix_axis_pairs(node, values, packet):
    tensors = [name for name in node.inputs if values[name].type.kind == 'tensor']
    output = next((name for name in node.outputs if values[name].type.kind == 'tensor'), None)
    if output is None or len(tensors) < 2:
        return
    out_shape = values[output].type.shape
    if packet in {'_grouped_mm', '_scaled_mm', 'matmul', 'mm', 'bmm'}:
        left, right = tensors[:2]
    elif packet in {'addmm', 'addbmm', 'baddbmm'}:
        left, right = tensors[-2:]
    elif packet in {'mv', 'addmv'}:
        left, right = tensors[-2:]
    elif packet == 'addr':
        left, right = tensors[-2:]
    elif packet == 'linear':
        x, weight = tensors[:2]
        rank = len(values[x].type.shape)
        yield (x, rank - 1), (weight, 1)
        yield (weight, 0), (output, rank - 1)
        for axis in range(rank - 1):
            yield (x, axis), (output, axis)
        if len(tensors) == 3:
            yield (weight, 0), (tensors[2], 0)
        return
    elif packet == 'bilinear':
        left, right, weight = tensors[:3]
        rank = len(out_shape)
        yield (left, rank - 1), (weight, 1)
        yield (right, rank - 1), (weight, 2)
        for axis in range(rank - 1):
            yield (left, axis), (right, axis)
            yield (left, axis), (output, axis)
        yield (weight, 0), (output, rank - 1)
        if len(tensors) == 4:
            yield (weight, 0), (tensors[3], 0)
        return
    else:
        return
    left_shape = values[left].type.shape
    right_shape = values[right].type.shape
    if packet in {'addmm', 'baddbmm', 'addbmm', 'addmv', 'addr'}:
        bias = tensors[0]
        bias_shape = values[bias].type.shape
        for axis, size in enumerate(bias_shape):
            if size != 1:
                yield (bias, axis), (output, len(out_shape) - len(bias_shape) + axis)
    if packet == 'addr':
        yield (left, 0), (output, 0)
        yield (right, 0), (output, 1)
        return
    # A vector matmul contracts its only axis. Its implicit row or column
    # dimension disappears from the result.
    left_rank, right_rank = len(left_shape), len(right_shape)
    yield (left, left_rank - 1), (right, max(0, right_rank - 2))
    if left_rank >= 2:
        yield (left, left_rank - 2), (output, len(out_shape) - 1 - int(right_rank >= 2))
    if right_rank >= 2:
        yield (right, right_rank - 1), (output, len(out_shape) - 1)
    if packet == 'addbmm':
        yield (left, 0), (right, 0)
        return
    batch_rank = max(0, left_rank - 2, right_rank - 2)
    for name, shape in ((left, left_shape), (right, right_shape)):
        for axis in range(len(shape) - 2):
            if shape[axis] != 1:
                yield (name, axis), (output, batch_rank - (len(shape) - 2) + axis)


def _list_axis_pairs(node, values, packet):
    """Relate tensor-list member axes across cat/stack/split boundaries."""
    splitting = packet in LIST_SPLITS
    list_name, tensor_name = ((node.outputs[0], node.inputs[0]) if splitting else
                              (node.inputs[0], node.outputs[0]))
    members, tensor = values[list_name].type, values[tensor_name].type
    if members.kind != 'list' or tensor.kind != 'tensor':
        return
    dim = node.attributes.get('bindings', {}).get('dim', {}).get('literal', 0)
    rank = len(tensor.shape)
    if type(dim) is not int or not -rank <= dim < rank:
        return
    dim %= rank
    stacking = packet in {'stack', '_stack'}
    for i, member in enumerate(members.elements):
        if member.kind != 'tensor' or len(member.shape) != rank - int(stacking):
            continue
        for axis, size in enumerate(member.shape):
            other_axis = axis + int(stacking and axis >= dim)
            if (stacking or axis != dim) and size != 1 and size == tensor.shape[other_axis]:
                yield ((list_name, i), axis), (tensor_name, other_axis)


def _output_axes(packet, rank, bindings):
    """Return the source axis for each output axis, when statically known."""
    axes = list(range(rank))
    if packet in SHAPE_PRESERVING_UNARY:
        return axes
    if packet in {'t', 't_copy'}:
        return axes[::-1] if rank <= 2 else None
    if packet in {'transpose', 'transpose_copy'}:
        dims = [bindings.get(name, {}).get('literal') for name in ('dim0', 'dim1')]
        if any(type(dim) is not int or not -rank <= dim < rank for dim in dims):
            return None
        left, right = dims
        axes[left], axes[right] = axes[right], axes[left]
        return axes
    dims = bindings.get('dims', {}).get('literal')
    if not isinstance(dims, (list, tuple)) or len(dims) != rank:
        return None
    if any(type(dim) is not int or not -rank <= dim < rank for dim in dims):
        return None
    axes = [dim % rank for dim in dims]
    return axes if len(set(axes)) == rank else None


DIM_REDUCTIONS = {'sum', 'prod', 'mean', 'amin', 'amax', 'aminmax', 'min', 'max',
                  'all', 'any', 'argmin', 'argmax', 'std', 'var', 'std_mean', 'var_mean',
                  'logsumexp', 'count_nonzero'}


def _reduction_axis_pairs(node, values):
    bindings = node.attributes.get('bindings', {})
    source_index = bindings.get('self', {}).get('input')
    dim = bindings.get('dim', {}).get('literal')
    if source_index is None or dim is None:
        return  # Includes scalar/list overloads and binary min/max.
    source = node.inputs[source_index]
    spec = values[source].type
    if spec.kind != 'tensor':
        return
    rank = len(spec.shape)
    dims = (dim,) if type(dim) is int else dim
    if not isinstance(dims, (tuple, list)) or not dims or any(
            type(d) is not int or not -rank <= d < rank for d in dims):
        return
    reduced = {d % rank for d in dims}
    keep = bindings.get('keepdim', {}).get('literal', False)
    axes = [i for i in range(rank) if keep or i not in reduced]
    shape = tuple(1 if i in reduced else spec.shape[i] for i in axes)
    for output in node.outputs:
        out = values[output].type
        if out.kind == 'tensor' and out.shape == shape:
            for dst, src in enumerate(axes):
                if src not in reduced and shape[dst] != 1:
                    yield (source, src), (output, dst)


def dynamic_axis_constraints(graph, inputs):
    import torch
    from .elementwise_family import BROADCAST_BINARY
    from .validation import BATCH_NORM_CHANNEL_OPS, OBSERVER_OPS, OBSERVER_STATE
    parent = {}
    sums = []
    fixed = []

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def union(left, right):
        parent[find(right)] = find(left)

    values = getattr(graph, 'values', {})
    for node in graph.nodes:
        packet = node.target.split('.')[1]
        if packet in {'glu_backward', 'glu_backward_jvp', 'glu_jvp'}:
            b = node.attributes['bindings']
            tensors = {k: node.inputs[v['input']] for k, v in b.items() if 'input' in v}
            x = tensors.get('self', tensors.get('x'))
            half = next(tensors[k] for k in ('grad_output', 'grad_glu', 'glu') if k in tensors)
            rank = len(values[x].type.shape)
            axis = b['dim']['literal'] % rank
            for k, name in tensors.items():
                for i in range(rank):
                    ref = half if i == axis and k in {'grad_output', 'grad_glu', 'dgrad_glu', 'glu'} else x
                    union((name, i), (ref, i))
            sums.append(((x, axis), [(half, axis), (half, axis)]))
            continue
        if node.target in OBSERVER_OPS:
            b = node.attributes['bindings']
            x = node.inputs[b['self']['input']]
            for key in OBSERVER_STATE:
                axis = (node.inputs[b[key]['input']], 0)
                if b['per_row_fake_quant']['literal']:
                    union((x, 0), axis)
                else:
                    fixed.append(axis)
            for key in ('observer_on', 'fake_quant_on'):
                fixed.append((node.inputs[b[key]['input']], 0))
            continue
        if packet == 'put':
            b = node.attributes['bindings']
            index, src = (node.inputs[b[k]['input']] for k in ('index', 'source'))
            union((index, 0), (src, 0))
            if not b['accumulate']['literal']:
                # Growing the index vector by repetition creates colliding writes.
                fixed.append((index, 0))
            continue
        if packet in {'view_as_complex', 'view_as_complex_copy', 'view_as_real', 'view_as_real_copy'}:
            source, result = node.inputs[0], node.outputs[0]
            real, complex_value = (source, result) if 'as_complex' in packet else (result, source)
            rank = len(values[complex_value].type.shape)
            fixed.append((real, rank))  # The final real axis is the real/imaginary pair.
            for axis in range(rank):
                union((real, axis), (complex_value, axis))
            continue
        if packet == 'arange':
            b = node.attributes['bindings']
            end = b.get('end', {})
            if ('size_of' in end and end.get('offset') == b.get('start', {}).get('literal', 0)
                    and end.get('scale') == b.get('step', {}).get('literal', 1)):
                union((node.inputs[end['size_of']], end['axis']), (node.outputs[0], 0))
            continue
        if node.target == 'aten.quantized_batch_norm.default':
            bindings = node.attributes['bindings']
            x = node.inputs[bindings['input']['input']]
            for k in ('weight', 'bias', 'mean', 'var'):
                if 'input' in bindings.get(k, {}):
                    union((x, 1), (node.inputs[bindings[k]['input']], 0))
            for d in range(len(values[x].type.shape)):
                union((x, d), (node.outputs[0], d))
            continue
        if packet in {'quantize_per_channel', '_make_per_channel_quantized_tensor'}:
            bindings = node.attributes['bindings']
            x = node.inputs[bindings['self']['input']]
            axis = bindings['axis']['literal'] % len(values[x].type.shape)
            for k in ('scales', 'zero_points', 'scale', 'zero_point'):
                if k in bindings:
                    union((x, axis), (node.inputs[bindings[k]['input']], 0))
            for d in range(len(values[x].type.shape)):
                union((x, d), (node.outputs[0], d))
            continue
        if node.target == 'aten.quantize_per_tensor.tensors':
            bindings = node.attributes['bindings']
            for k in ('scales', 'zero_points'):
                fixed.append((node.inputs[bindings[k]['input']], 0))
            continue
        carrier = node.attributes.get('bindings', {}).get('size', {}).get('shape_of')
        if carrier is not None and packet in {'_reshape_alias', '_reshape_alias_copy'}:
            b = node.attributes['bindings']
            x, other = node.inputs[b['self']['input']], node.inputs[carrier]
            rank = len(values[other].type.shape)
            for axis in range(rank):
                union((x, rank - 1 - axis), (other, axis))
                union((other, axis), (node.outputs[0], axis))
            continue
        if carrier is not None and packet == 'as_strided_scatter':
            source = node.inputs[node.attributes['bindings']['src']['input']]
            base = node.inputs[carrier]
            for axis in range(len(values[base].type.shape)):
                union((source, axis), (base, axis))
                union((base, axis), (node.outputs[0], axis))
            continue
        if carrier is not None and packet in {'rand', 'randn', 'randint', 'ones', 'zeros',
                                              '_empty_affine_quantized', '_empty_per_channel_affine_quantized', 'empty_quantized'}:
            name = node.inputs[carrier]
            if packet == '_empty_per_channel_affine_quantized':
                b = node.attributes['bindings']
                for key in ('scales', 'zero_points'):
                    union((name, b['axis']['literal']), (node.inputs[b[key]['input']], 0))
            for axis in range(len(values[name].type.shape)):
                union((name, axis), (node.outputs[0], axis))
            continue
        if node.target in {'aten._foreach_addcdiv.Tensor', 'aten._foreach_addcmul.Tensor'}:
            b = node.attributes['bindings']
            fixed.append((node.inputs[b['scalars']['input']], 0))
            names = [node.inputs[b[key]['input']] for key in ('self', 'tensor1', 'tensor2')]
            output = node.outputs[0]
            for i, result in enumerate(values[output].type.elements):
                for name in names:
                    shape = values[name].type.elements[i].shape
                    for axis, extent in enumerate(shape):
                        if extent != 1:
                            union(((name, i), axis), ((output, i), len(result.shape) - len(shape) + axis))
            continue
        if packet == 'masked_scatter':
            b = node.attributes['bindings']
            x, mask, source = (node.inputs[b[key]['input']] for key in ('self', 'mask', 'source'))
            shape = values[x].type.shape
            if values[mask].type.shape == shape:
                for axis in range(len(shape)):
                    union((x, axis), (mask, axis))
                    union((x, axis), (node.outputs[0], axis))
                    if values[source].type.shape == shape:
                        union((x, axis), (source, axis))
            continue
        if node.target == 'aten.repeat_interleave.self_Tensor':
            b = node.attributes['bindings']
            x, counts = (node.inputs[b[k]['input']] for k in ('self', 'repeats'))
            rank = len(values[x].type.shape)
            dim = b.get('dim', {}).get('literal')
            if rank and type(dim) is int:
                dim %= rank
                if values[counts].type.shape == (values[x].type.shape[dim],):
                    union((x, dim), (counts, 0))
                for axis in range(rank):
                    if axis != dim:
                        union((x, axis), (node.outputs[0], axis))
            continue
        if packet == 'segment_reduce':
            b = node.attributes['bindings']
            i = b.get('lengths', {}).get('input')
            offsets = i is None
            if offsets:
                i = b.get('offsets', {}).get('input')
            axis = b.get('axis', {}).get('literal')
            if i is not None and type(axis) is int:
                data, lengths, output = node.inputs[b['data']['input']], node.inputs[i], node.outputs[0]
                rank = len(values[data].type.shape)
                axis %= rank
                fixed.extend(((data, axis), (lengths, axis)))
                if offsets:
                    fixed.append((output, axis))  # offsets extent minus one
                else:
                    union((lengths, axis), (output, axis))
                for dim in range(rank):
                    if dim < axis:
                        union((data, dim), (lengths, dim))
                    if dim != axis:
                        union((data, dim), (output, dim))
            continue
        if node.target == 'aten.searchsorted.Tensor':
            bindings = node.attributes['bindings']
            # Resizing by repetition destroys sorted order and slicing an
            # argsort permutation can leave invalid indices. Vary queries,
            # not the boundary vector or its paired sorter, in this recipe.
            for key in ('sorted_sequence', 'sorter'):
                idx = bindings[key].get('input')
                if idx is not None:
                    name = node.inputs[idx]
                    fixed.extend((name, axis) for axis in range(len(values[name].type.shape)))
            query = node.inputs[bindings['self']['input']]
            for axis in range(len(values[query].type.shape)):
                union((query, axis), (node.outputs[0], axis))
            continue
        if packet == 'one_hot':
            bindings = node.attributes['bindings']
            source = node.inputs[bindings['self']['input']]
            rank = len(values[source].type.shape)
            for axis in range(rank):
                union((source, axis), (node.outputs[0], axis))
            if bindings['num_classes'].get('literal', -1) > 0:
                fixed.append((node.outputs[0], rank))
            continue
        if packet in {'embedding_bag', '_embedding_bag'}:
            bindings = node.attributes['bindings']
            weight, indices, offsets = (node.inputs[bindings[k]['input']] for k in ('weight', 'indices', 'offsets'))
            sample_weights = bindings['per_sample_weights'].get('input')
            if sample_weights is not None:
                union((indices, 0), (node.inputs[sample_weights], 0))
            # Repeating offsets can make them nonmonotonic. Keep the original
            # segmentation; the table's width remains independently dynamic.
            fixed.append((offsets, 0))
            if bindings['include_last_offset'].get('literal'):
                fixed.append((indices, 0))  # final offset == index count
            union((weight, 1), (node.outputs[0], 1))
            continue
        if packet == 'embedding':
            bindings = node.attributes['bindings']
            weight, indices = (node.inputs[bindings[key]['input']] for key in ('weight', 'indices'))
            output = node.outputs[0]
            rank = len(values[indices].type.shape)
            for axis in range(rank):
                union((indices, axis), (output, axis))
            union((weight, 1), (output, rank))
            continue
        if packet in {'view_as', 'reshape_as'}:
            bindings = node.attributes['bindings']
            x, other = (node.inputs[bindings[key]['input']] for key in ('self', 'other'))
            shape = values[other].type.shape
            for axis in range(len(shape)):
                union((other, axis), (node.outputs[0], axis))
            # The B recipe uses a reversed shape to satisfy equal numel.
            # This coupling is sufficient, not required by ATen in general.
            if tuple(reversed(values[x].type.shape)) == tuple(shape):
                for axis in range(len(shape)):
                    union((x, axis), (other, len(shape) - 1 - axis))
            continue
        if packet == 'native_group_norm':
            bindings = node.attributes['bindings']
            x = node.inputs[bindings['input']['input']]
            for key in ('weight', 'bias'):
                idx = bindings[key].get('input')
                if idx is not None:
                    union((x, 1), (node.inputs[idx], 0))
            for axis in range(len(values[x].type.shape)):
                union((x, axis), (node.outputs[0], axis))
            for stats in node.outputs[1:]:
                union((x, 0), (stats, 0))
            continue
        if packet in DIM_REDUCTIONS:
            for left, right in _reduction_axis_pairs(node, values):
                union(left, right)
            continue
        if node.target in BATCH_NORM_CHANNEL_OPS:
            bindings = node.attributes['bindings']
            x = node.inputs[bindings['input']['input']]
            if 'grad_out' in bindings:
                grad = node.inputs[bindings['grad_out']['input']]
                for axis in range(len(values[x].type.shape)):
                    union((x, axis), (grad, axis))
            for key in ('weight', 'bias', 'running_mean', 'running_var'):
                idx = bindings.get(key, {}).get('input')
                if idx is not None:
                    union((x, 1), (node.inputs[idx], 0))
            continue
        if packet in LIST_SPLITS or packet in {'cat', 'stack', '_stack'}:
            if packet in LIST_SPLITS:
                bindings = node.attributes.get('bindings', {})
                cuts = bindings.get('tensor_indices_or_sections', {}).get('input')
                if cuts is not None and len(values[node.inputs[cuts]].type.shape) == 1:
                    # Changing the index count would change the typed list arity.
                    fixed.append((node.inputs[cuts], 0))
                sizes = bindings.get('split_sizes', bindings.get('split_size', {})).get('literal')
                dim = bindings.get('dim', {}).get('literal', 0)
                source = node.inputs[0]
                shape = values[source].type.shape
                if (isinstance(sizes, (list, tuple)) and type(dim) is int and
                        -len(shape) <= dim < len(shape) and all(type(n) is int and n >= 0 for n in sizes)
                        and sum(sizes) == shape[dim]):
                    # Literal section lengths must still sum to the input extent.
                    # Scalar split_size specifies a chunk width, not a fixed extent.
                    fixed.append((source, dim % len(shape)))
            for left, right in _list_axis_pairs(node, values, packet):
                union(left, right)
            if packet == 'cat':
                source, output = node.inputs[0], node.outputs[0]
                rank = len(values[output].type.shape)
                dim = node.attributes.get('bindings', {}).get('dim', {}).get('literal', 0)
                members = values[source].type.elements
                if type(dim) is int and -rank <= dim < rank and members and all(
                        m.kind == 'tensor' and len(m.shape) == rank for m in members):
                    axis = dim % rank
                    sums.append(((output, axis), [((source, i), axis) for i in range(len(members))]))
            continue
        if packet in MATRIX_PACKETS:
            for left, right in _matrix_axis_pairs(node, values, packet):
                union(left, right)
            continue
        if packet in SHAPE_PRESERVING_UNARY or packet in PERMUTATION_OPS:
            tensor_inputs = [name for name in node.inputs if values[name].type.kind == 'tensor']
            tensor_outputs = [name for name in node.outputs if values[name].type.kind == 'tensor']
            if len(tensor_inputs) == len(tensor_outputs) == 1:
                source, destination = tensor_inputs[0], tensor_outputs[0]
                shape = values[source].type.shape
                axes = _output_axes(packet, len(shape), node.attributes.get('bindings', {}))
                if axes is not None and tuple(shape[i] for i in axes) == values[destination].type.shape:
                    for output_axis, input_axis in enumerate(axes):
                        if shape[input_axis] != 1:
                            union((source, input_axis), (destination, output_axis))
            continue
        if packet not in BROADCAST_BINARY:
            continue
        names = [name for name in node.inputs + node.outputs
                 if values[name].type.kind == 'tensor']
        if not names:
            continue
        rank = max(len(values[name].type.shape) for name in names)
        for aligned in range(rank):
            members = []
            for name in names:
                shape = values[name].type.shape
                axis = aligned - rank + len(shape)
                if axis >= 0 and shape[axis] != 1:
                    members.append(((name, axis), shape[axis]))
            # A malformed base graph must not create false equality claims.
            if members and all(size == members[0][1] for _, size in members):
                for key, _ in members[1:]:
                    union(members[0][0], key)

    grouped = {}
    for name, value in zip(graph.inputs, inputs):
        members = (((name, i), part) for i, part in enumerate(value)) if isinstance(value, list) else [(name, value)]
        for key, part in members:
            if isinstance(part, torch.Tensor):
                for axis in range(part.ndim):
                    grouped.setdefault(find((key, axis)), set()).add((id(part), axis))
    equations = []
    for result, terms in sums:
        destinations = grouped.get(find(result))
        sources = [grouped.get(find(term)) for term in terms]
        if destinations and all(sources):
            equations.append((destinations, sources))
    pinned = {axis for key in fixed for axis in grouped.get(find(key), ())}
    return tuple(group for group in grouped.values() if len(group) > 1), equations, pinned


def axis_constraints(graph, inputs):
    return dynamic_axis_constraints(graph, inputs)[:2]


def broadcast_groups(graph, inputs):
    return axis_constraints(graph, inputs)[0]


def close_axes(selected, fixed, groups):
    """Change a whole equality component, or none if any member is fixed."""
    selected = set(selected)
    blocked = set(fixed)
    while True:
        previous = set(blocked)
        for group in groups:
            if group & blocked:
                blocked.update(group)
        if blocked == previous:
            break
    selected -= blocked
    while True:
        previous = set(selected)
        for group in groups:
            if group & selected and not group & blocked:
                selected.update(group)
        if selected == previous:
            return selected
