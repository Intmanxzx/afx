"""Deterministic same-graph shape variants, validated with bounded attempts.

Candidate schedules include global, leading-batch and individual-axis changes. Unsupported alias
layouts fail explicitly; no hidden fallback to separately generated graphs.
"""
import json
import math
from .execution import run
from .validation import budgeted_interpreter, preflight_budget


def variants(generated):
    import torch
    seed = generated.seed
    data = json.loads(seed.payload); config = data['sampling']
    wanted = config['dynamic_variants']
    module = generated.materialize()
    function = budgeted_interpreter(module, config['max_elem_per_tensor'])
    samples = [generated.inputs]
    seen = set()

    def signature(value):
        if isinstance(value, torch.Tensor): return tuple(value.shape)
        if isinstance(value, (list, tuple)): return tuple(signature(v) for v in value)
        return None

    # Normalization literals fix trailing input axes and all affine axes.
    # Use bindings, not equal dimension sizes, to identify these constraints.
    fixed_axes = {}
    concrete = dict(zip(generated.graph.inputs, generated.inputs))
    for node in generated.graph.nodes:
        bindings = node.attributes.get('bindings', {})
        normalized = bindings.get('normalized_shape', {}).get('literal')
        if not isinstance(normalized, list):
            continue
        for argument in ('input', 'weight', 'bias'):
            binding = bindings.get(argument, {})
            if 'input' not in binding:
                continue
            name = node.inputs[binding['input']]
            value = concrete.get(name)
            if not isinstance(value, torch.Tensor):
                continue
            axes = (range(value.ndim - len(normalized), value.ndim)
                    if argument == 'input' else range(value.ndim))
            fixed_axes.setdefault(id(value), set()).update(axes)

    seen.add(signature(generated.inputs))
    storage_groups = {}
    def collect(value):
        if isinstance(value, torch.Tensor) and value.layout == torch.strided and not value.is_quantized:
            storage_groups.setdefault(value.untyped_storage()._cdata, {})[id(value)] = value
        elif isinstance(value, (list, tuple)):
            for child in value:
                collect(child)
    collect(generated.inputs)
    from .shape_constraints import broadcast_groups, close_axes
    equality_groups = broadcast_groups(generated.graph, generated.inputs)
    rng = seed.rng('dynamic/shape_candidates')
    reasons = []
    for attempt in range(data['max_attempts']):
        if len(samples) == wanted: break
        # Deterministic, bounded schedule includes shrinking and expanding.
        factor = (attempt % 3) + 2
        strategy = (attempt // 3) % 5
        shrink = bool(rng.randrange(2))
        # Multiplicative steps alone miss legal neighbouring extents near
        # bounds. Alternate bounded additive shrinking after the first sweep.
        decrement = 1 + attempt % 3 if (attempt // 15) % 2 else None
        if decrement is not None:
            shrink = True
        memo, storage_copies = {}, {}
        selected, fixed = set(), set()
        for group in storage_groups.values():
            for value in group.values():
                if strategy == 0:
                    axes = range(value.ndim)
                elif strategy == 1:
                    axes = (0,) if value.ndim >= 2 else ()
                else:
                    axis = strategy - 2
                    axes = (axis,) if value.ndim >= 2 and axis < value.ndim else ()
                selected.update((id(value), axis) for axis in axes if value.shape[axis] != 1)
                fixed.update((id(value), axis) for axis in fixed_axes.get(id(value), ()))
        selected = close_axes(selected, fixed, equality_groups)

        def transform(value):
            if isinstance(value, torch.Tensor):
                if id(value) in memo: return memo[id(value)]
                if value.layout != torch.strided or value.is_quantized:
                    raise ValueError('dynamic sparse/quantized inputs need dedicated constraints')
                storage = value.untyped_storage()._cdata
                shared_view = len(storage_groups[storage]) > 1
                if shared_view and not shrink:
                    raise ValueError('dynamic aliased view expansion needs storage-layout constraints')
                if value.ndim == 0:
                    result = value if shared_view else value.clone()
                else:
                    axes = {axis for axis in range(value.ndim) if (id(value), axis) in selected}
                    # Singleton broadcasting axes encode structure, not batch
                    # extent. Expanding them would destroy broadcast relations.
                    axes = {axis for axis in axes if value.shape[axis] != 1}
                    axes -= fixed_axes.get(id(value), set())
                    shape = tuple((max(1, d - decrement) if decrement is not None
                                   else max(1, d // factor) if shrink else d * factor) if i in axes else d
                                  for i, d in enumerate(value.shape))
                    # Structural singleton axes (broadcasting) are legitimate
                    # even when sampled non-singleton extents start above one.
                    if any((d < config['dim_min'] and not (d == 1 and value.shape[i] == 1))
                           or d > config['dim_max'] for i, d in enumerate(shape)) or math.prod(shape) > config['max_elem_per_tensor']:
                        raise ValueError('dynamic candidate exceeds seed bounds')
                    if shrink:
                        result = value[tuple(slice(0, d) for d in shape)]
                        if not shared_view:
                            result = result.clone()
                    else:
                        result = value.repeat(tuple(factor if i in axes else 1 for i in range(value.ndim)))
                if shared_view:
                    # Preserve byte storage identity, offset and strides. A
                    # shrink is a subview, not a new contiguous allocation.
                    group = storage_groups[storage].values()
                    if any(v.dtype != value.dtype for v in group):
                        raise ValueError('dynamic mixed-dtype aliases need byte-layout constraints')
                    if storage not in storage_copies:
                        elements = value.untyped_storage().nbytes() // value.element_size()
                        if elements > config['max_elem_per_tensor']:
                            raise ValueError('dynamic shared storage exceeds seed bounds')
                        storage_copies[storage] = value.as_strided((elements,), (1,), 0).clone()
                    result = storage_copies[storage].as_strided(
                        result.shape, value.stride(), value.storage_offset())
                memo[id(value)] = result
                return result
            if isinstance(value, list):
                if id(value) in memo:
                    return memo[id(value)]
                result = []
                memo[id(value)] = result
                result.extend(transform(v) for v in value)
                return result
            if isinstance(value, tuple):
                if id(value) not in memo:
                    memo[id(value)] = tuple(transform(v) for v in value)
                return memo[id(value)]
            return value

        try:
            candidate = transform(generated.inputs)
            key = signature(candidate)
            if key in seen: continue
            preflight = preflight_budget(module, candidate, config['max_elem_per_tensor'])
            if preflight['status'] != 'checked':
                raise ValueError('dynamic budget preflight unavailable: ' + preflight['reason'])
            run(seed, function, candidate)
            seen.add(key); samples.append(candidate)
        except (ValueError, RuntimeError, IndexError) as exc:
            reasons.append(type(exc).__name__ + ': ' + str(exc)[:180])
    if len(samples) != wanted:
        raise ValueError(f'only {len(samples)}/{wanted} valid same-graph dynamic samples; ' + '; '.join(reasons[-3:]))
    return tuple(samples)
