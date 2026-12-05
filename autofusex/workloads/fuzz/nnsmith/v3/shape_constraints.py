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

MATRIX_PACKETS = {'matmul', 'mm', 'bmm', 'addmm', 'addbmm', 'baddbmm',
                  'mv', 'addmv', 'addr', 'linear', 'bilinear', 'einsum'}


def _matrix_axis_pairs(node, values, packet):
    tensors = [name for name in node.inputs if values[name].type.kind == 'tensor']
    output = next((name for name in node.outputs if values[name].type.kind == 'tensor'), None)
    if output is None or len(tensors) < 2:
        return
    out_shape = values[output].type.shape
    if packet in {'matmul', 'mm', 'bmm'}:
        left, right = tensors[:2]
    elif packet in {'addmm', 'addbmm', 'baddbmm'}:
        left, right = tensors[-2:]
    elif packet in {'mv', 'addmv'}:
        left, right = tensors[-2:]
    elif packet == 'addr':
        left, right = tensors[-2:]
    elif packet == 'linear':
        left, right = tensors[:2]
    elif packet == 'bilinear':
        left, right = tensors[:2]
    else:
        return
    left_shape = values[left].type.shape
    right_shape = values[right].type.shape
    if packet in {'mv', 'addmv'} and len(left_shape) == 2 and len(right_shape) == 1:
        if len(out_shape) == 1:
            yield (left, 0), (output, 0)
        yield (left, 1), (right, 0)
        return
    if packet == 'addr' and len(left_shape) == 1 and len(right_shape) == 1:
        yield (left, 0), (output, 0)
        yield (right, 0), (output, 1)
        return
    if len(left_shape) < 2 or len(right_shape) < 2:
        return
    left_k, right_k = len(left_shape) - 1, len(right_shape) - 2
    if left_shape[left_k] == right_shape[right_k]:
        yield (left, left_k), (right, right_k)
    if len(out_shape) >= 1 and left_shape[-2] == out_shape[-2 if len(out_shape) >= 2 else -1]:
        yield (left, len(left_shape) - 2), (output, len(out_shape) - 2 if len(out_shape) >= 2 else 0)
    if len(out_shape) >= 1 and right_shape[-1] == out_shape[-1]:
        yield (right, len(right_shape) - 1), (output, len(out_shape) - 1)
    batch_rank = min(len(left_shape), len(right_shape), len(out_shape)) - 2
    for offset in range(1, batch_rank + 1):
        left_axis = len(left_shape) - 2 - offset
        right_axis = len(right_shape) - 2 - offset
        out_axis = len(out_shape) - 2 - offset
        if left_shape[left_axis] != 1 and right_shape[right_axis] != 1:
            yield (left, left_axis), (right, right_axis)
        if left_shape[left_axis] != 1 and left_shape[left_axis] == out_shape[out_axis]:
            yield (left, left_axis), (output, out_axis)
        if right_shape[right_axis] != 1 and right_shape[right_axis] == out_shape[out_axis]:
            yield (right, right_axis), (output, out_axis)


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


def axis_constraints(graph, inputs):
    import torch
    from .elementwise_family import BROADCAST_BINARY
    parent = {}
    sums = []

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
        if packet in LIST_SPLITS or packet in {'cat', 'stack', '_stack'}:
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
    return tuple(group for group in grouped.values() if len(group) > 1), equations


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
