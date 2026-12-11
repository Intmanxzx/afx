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
    grouped_layouts = {}
    concrete = dict(zip(generated.graph.inputs, generated.inputs))
    for node in generated.graph.nodes:
        bindings = node.attributes.get('bindings', {})
        if node.target == 'aten._grouped_mm.default':
            for key in ('self', 'mat2'):
                name = node.inputs[bindings[key]['input']]
                if name in concrete:
                    grouped_layouts[id(concrete[name])] = key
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
    sparse_inputs = {}
    def collect(value):
        if isinstance(value, torch.Tensor) and value.layout == torch.strided:
            storage_groups.setdefault(value.untyped_storage()._cdata, {})[id(value)] = value
        elif isinstance(value, torch.Tensor) and value.layout == torch.sparse_coo:
            sparse_inputs[id(value)] = value
        elif isinstance(value, (list, tuple)):
            for child in value:
                collect(child)
    collect(generated.inputs)
    qparam_storages = set()
    for group in storage_groups.values():
        if any(v.is_quantized for v in group.values()) and len(group) > 1:
            raise ValueError('shared quantized storage requires joint view reconstruction')
        for v in group.values():
            if v.is_quantized and v.qscheme() == torch.per_channel_affine:
                for param in (v.q_per_channel_scales(), v.q_per_channel_zero_points()):
                    key = param.untyped_storage()._cdata
                    if key in storage_groups or key in qparam_storages:
                        raise ValueError('shared quantization parameters require joint reconstruction')
                    qparam_storages.add(key)
    sparse_storages = set()
    for value in sparse_inputs.values():
        if not value.is_coalesced() or value.dense_dim() != 0:
            raise ValueError('dynamic COO requires coalesced scalar entries')
        for component in (value.indices(), value.values()):
            if component.numel() > config['max_elem_per_tensor']:
                raise ValueError('dynamic COO component exceeds seed element budget')
            key = component.untyped_storage()._cdata
            if key in storage_groups or key in sparse_storages or key in qparam_storages:
                raise ValueError('dynamic shared COO component storage needs joint reconstruction')
            sparse_storages.add(key)
    axis_groups = [*storage_groups.values(), sparse_inputs]
    from .shape_constraints import dynamic_axis_constraints, close_axes
    equality_groups, sums, pinned = dynamic_axis_constraints(generated.graph, generated.inputs)
    base_sizes = {(id(value), axis): size for group in axis_groups
                  for value in group.values() for axis, size in enumerate(value.shape)}
    # A sampled (1,) input is not necessarily a structural broadcast axis.
    # If no non-singleton extent exists, permit expansion from one. Pinned
    # axes, equality constraints, preflight and actual execution still apply.
    movable_sizes = [size for key, size in base_sizes.items() if key not in pinned]
    singleton_only = bool(movable_sizes) and max(movable_sizes) == 1
    # A half-width gradient of one is not a broadcast singleton. Its full
    # gate can grow only if the source of the doubled-extent equation grows.
    doubled_sources = {key for _, terms in sums if len(terms) == 2 and terms[0] == terms[1]
                       for key in terms[0]}
    rng = seed.rng('dynamic/shape_candidates')
    # Unconfigured seeds retain the bounded search schedule. Each optional
    # override gets its own stream; legality filtering below is unchanged.
    policies = data['distributions']
    def override(key, domain, default, attempt):
        if key not in policies and 'default' not in policies:
            return default
        return seed.policy(key).choose(seed.rng(f'dynamic/{key}/{attempt}'), domain,
                                       boundaries=(domain[0], domain[-1]))
    reasons = []
    for attempt in range(data['max_attempts']):
        if len(samples) == wanted: break
        # Deterministic, bounded schedule includes shrinking and expanding.
        strategy = (attempt // 3) % 5
        shrink = bool(rng.randrange(2))
        # Multiplicative steps alone miss legal neighbouring extents near
        # bounds. Alternate bounded additive shrinking after the first sweep.
        decrement = 1 + attempt % 3 if (attempt // 15) % 2 else None
        if decrement is not None:
            shrink = True
        # Between the minimum extent and an output-budget ceiling (e.g.
        # one_hot), +1 may be legal when even doubling is not.
        increment = 1 + attempt % 3 if (attempt // 15) % 4 == 2 else None
        if increment is not None:
            shrink = False
        strategy = override('dynamic_axis_strategy', range(5), strategy, attempt)
        shrink = override('dynamic_shrink', (False, True), shrink, attempt)
        additive = override('dynamic_additive', (False, True),
                            decrement is not None or increment is not None, attempt)
        step = override('dynamic_step', (1, 2, 3), 1 + attempt % 3, attempt)
        decrement = step if additive and shrink else None
        increment = step if additive and not shrink else None
        factor = step + 1
        memo, storage_copies = {}, {}
        selected, fixed = set(), set(pinned)
        for group in axis_groups:
            for value in group.values():
                if strategy == 0:
                    axes = range(value.ndim)
                elif strategy == 1:
                    axes = (0,) if value.ndim >= 2 else ()
                else:
                    axis = strategy - 2
                    axes = (axis,) if axis < value.ndim else ()
                selected.update((id(value), axis) for axis in axes if value.shape[axis] > 1 or
                                ((singleton_only or (id(value), axis) in doubled_sources)
                                 and not shrink and value.shape[axis] == 1))
                # No seed values exist to repeat along an empty input axis.
                fixed.update((id(value), i) for i, size in enumerate(value.shape) if size == 0)
                fixed.update((id(value), axis) for axis in fixed_axes.get(id(value), ()))
        selected = close_axes(selected, fixed, equality_groups)
        sizes = base_sizes.copy()
        for key in selected:
            d = sizes[key]
            if decrement is not None:
                sizes[key] = max(1, d - decrement)
            elif increment is not None:
                sizes[key] = d + increment
            elif shrink:
                sizes[key] = max(1, d // factor)
            else:
                sizes[key] = d * factor
            # After trying the original schedules, keep boundary axes in
            # range while other axes in the same graph can still change.
            if attempt >= 30 and config['dim_min'] <= d <= config['dim_max']:
                sizes[key] = min(config['dim_max'], max(config['dim_min'], sizes[key]))

        def transform(value):
            if isinstance(value, torch.Tensor):
                if id(value) in memo: return memo[id(value)]
                if value.layout == torch.sparse_coo:
                    shape = tuple(sizes[id(value), i] for i in range(value.ndim))
                    if (any(not config['dim_min'] <= d <= config['dim_max'] for d in shape)
                            or math.prod(shape) > config['max_elem_per_tensor']):
                        raise ValueError('dynamic COO extent exceeds seed bounds')
                    indices, vals = value.indices(), value.values()
                    keep = (indices < indices.new_tensor(shape)[:, None]).all(dim=0)
                    # Filtering preserves lexical coordinate order and uniqueness.
                    result = torch.sparse_coo_tensor(indices[:, keep], vals[keep], shape, is_coalesced=True)
                    memo[id(value)] = result
                    return result
                if value.is_quantized:
                    shape = tuple(sizes[id(value), i] for i in range(value.ndim))
                    if (any(not config['dim_min'] <= d <= config['dim_max'] and
                            not (d == old and d in (0, 1)) for d, old in zip(shape, value.shape))
                            or math.prod(shape) > config['max_elem_per_tensor']):
                        raise ValueError('quantized candidate exceeds seed bounds')
                    if not value.is_contiguous() or value.storage_offset() != 0:
                        raise ValueError('unsupported quantized view layout')
                    # Select by modular coordinates in one indexing operation;
                    # no dequantize/requantize drift or oversized intermediate.
                    raw = value.int_repr()
                    coords = [torch.arange(d) % old if old else torch.empty(0, dtype=torch.long)
                              for d, old in zip(shape, value.shape)]
                    if coords:
                        raw = raw[torch.meshgrid(*coords, indexing='ij')]
                    if value.qscheme() == torch.per_tensor_affine:
                        result = torch._make_per_tensor_quantized_tensor(raw, value.q_scale(), value.q_zero_point())
                    elif value.qscheme() == torch.per_channel_affine:
                        axis = value.q_per_channel_axis()
                        result = torch._make_per_channel_quantized_tensor(raw,
                            value.q_per_channel_scales()[coords[axis]], value.q_per_channel_zero_points()[coords[axis]], axis)
                    else:
                        raise ValueError('unsupported dynamic quantization scheme')
                    memo[id(value)] = result
                    return result
                if value.layout != torch.strided:
                    raise ValueError('dynamic sparse/quantized inputs need dedicated constraints')
                storage = value.untyped_storage()._cdata
                shared_view = len(storage_groups[storage]) > 1
                if shared_view and not shrink:
                    raise ValueError('dynamic aliased view expansion needs storage-layout constraints')
                if value.ndim == 0:
                    result = value if shared_view else value.clone()
                else:
                    shape = tuple(sizes[id(value), i] for i in range(value.ndim))
                    # Structural singleton axes (broadcasting) are legitimate
                    # even when sampled non-singleton extents start above one.
                    if any((d < config['dim_min'] and not (d in (0, 1) and value.shape[i] == d))
                           or d > config['dim_max'] for i, d in enumerate(shape)) or math.prod(shape) > config['max_elem_per_tensor']:
                        raise ValueError('dynamic candidate exceeds seed bounds: ' + repr(tuple(shape)))
                    if shrink:
                        result = value[tuple(slice(0, d) for d in shape)]
                        if not shared_view:
                            result = result.clone()
                    else:
                        if all(old > 0 and new % old == 0 for old, new in zip(value.shape, shape)):
                            result = value.repeat(tuple(new // old for old, new in zip(value.shape, shape)))
                        else:
                            result = value
                            for i, (old, new) in enumerate(zip(value.shape, shape)):
                                if old != new:
                                    result = result.index_select(i, torch.arange(new, device=value.device) % old)
                if id(value) in grouped_layouts and not shared_view:
                    right = grouped_layouts[id(value)] == 'mat2'
                    logical = result.transpose(-1, -2) if right else result
                    b, rows, k = logical.shape
                    unit = 16 // value.element_size()
                    pitch = (k + unit - 1) // unit * unit
                    if b * rows * pitch > config['max_elem_per_tensor']:
                        raise ValueError('dynamic grouped matrix pitch exceeds budget')
                    backing = logical.new_zeros((b, rows, pitch))
                    aligned = backing[..., :k].copy_(logical)
                    result = aligned.transpose(-1, -2) if right else aligned
                if shared_view:
                    # Preserve byte storage identity, offset and strides. A
                    # shrink is a subview, not a new contiguous allocation.
                    group = storage_groups[storage].values()
                    if storage not in storage_copies:
                        raw = value.untyped_storage()
                        # Budget in units of the narrowest member before copying.
                        if raw.nbytes() > config['max_elem_per_tensor'] * min(v.element_size() for v in group):
                            raise ValueError('dynamic shared storage exceeds seed bounds')
                        storage_copies[storage] = raw.clone()
                    # Offsets and strides are in units of this member's dtype,
                    # not those of the first tensor encountered in the group.
                    result = torch.empty(0, dtype=value.dtype, device=value.device).set_(
                        storage_copies[storage], value.storage_offset(), result.shape, value.stride())
                    if value.is_conj():
                        result = result.conj()
                    if value.is_neg():
                        result = torch._neg_view(result)
                    result.requires_grad_(value.requires_grad)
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
            for destinations, sources in sums:
                if any(key not in sizes for group in [destinations, *sources] for key in group):
                    raise ValueError('dynamic cat requires dense input axes')
                term_sizes = [{sizes[key] for key in group} for group in sources]
                if any(len(term) != 1 for term in term_sizes):
                    raise ValueError('inconsistent dynamic cat input axes')
                total = sum(next(iter(term)) for term in term_sizes)
                if any(key in fixed and base_sizes[key] != total for key in destinations):
                    raise ValueError('dynamic cat conflicts with fixed extent')
                for key in destinations:
                    sizes[key] = total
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
