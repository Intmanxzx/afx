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


def broadcast_groups(graph, inputs):
    import torch
    from .elementwise_family import BROADCAST_BINARY
    parent = {}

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
        if packet in SHAPE_PRESERVING_UNARY:
            tensor_inputs = [name for name in node.inputs if values[name].type.kind == 'tensor']
            tensor_outputs = [name for name in node.outputs if values[name].type.kind == 'tensor']
            if len(tensor_inputs) == len(tensor_outputs) == 1:
                source, destination = tensor_inputs[0], tensor_outputs[0]
                shape = values[source].type.shape
                if shape == values[destination].type.shape:
                    for axis, size in enumerate(shape):
                        if size != 1:
                            union((source, axis), (destination, axis))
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
        if not isinstance(value, torch.Tensor):
            continue
        for axis in range(value.ndim):
            grouped.setdefault(find((name, axis)), set()).add((id(value), axis))
    return tuple(group for group in grouped.values() if len(group) > 1)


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
