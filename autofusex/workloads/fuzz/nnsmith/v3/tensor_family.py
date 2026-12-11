"""Structural tensor family fixtures with seeded arguments and typed effects.

Concrete eager shape inference is explicit, never used to silently retry an
invalid recipe. Multi-node symbolic generation is a separate integration layer.
"""
import copy
import json
import math

from .parameters import generate, ParameterContext
from .shape_sampling import shape as sample_shape, dimension, joint_dimensions
from .dtype_sampling import choose as choose_dtype, REAL, COMPLEX, INTEGER
from .value_sampling import tensor as sample_values

CONCAT = {'cat', 'stack', '_stack', 'hstack', 'vstack', 'dstack', 'column_stack', 'block_diag'}
SPLIT = {'split', 'split_copy', 'split_with_sizes', 'split_with_sizes_copy',
         'unsafe_split', 'unsafe_split_with_sizes', 'chunk', 'unsafe_chunk',
         'tensor_split', 'unbind', 'unbind_copy', 'hsplit', 'vsplit', 'dsplit'}
MATRIX = {'mm', 'matmul', 'bmm', 'addmm', '_addmm_activation', 'baddbmm',
          'addbmm', 'mv', 'addmv', 'dot', 'vdot', 'inner', 'outer', 'addr',
          'linear', 'bilinear', 'prelu', '_prelu_kernel', 'einsum'}


def supports(target):
    _, packet, overload = target.split('.')
    return packet in CONCAT | SPLIT | MATRIX and overload not in {'dtype', 'sublist'}


def value_type(value, schema_type=None):
    import torch
    from nnsmith.stateful import ValueType
    if isinstance(value, torch.Tensor):
        return ValueType('tensor', str(value.dtype).removeprefix('torch.'), tuple(value.shape),
                         layout=str(value.layout).removeprefix('torch.'))
    if isinstance(value, (list, tuple)):
        if not value and str(schema_type) == 'List[Tensor]':
            return ValueType('list', element_type=ValueType('tensor', 'float32'))
        return ValueType('list' if isinstance(value, list) else 'tuple', elements=tuple(value_type(v) for v in value))
    if value is None:
        return ValueType('none')
    return ValueType('scalar', type(value).__name__)


def graph_from_arguments(target, arguments, *, allow_mutation=False, scalar_operands=(), shape_sources=None, extent_sources=None):
    """Bind actual inputs, preserve storage aliases, infer concrete outputs."""
    import torch
    from nnsmith.stateful import StatefulGraph, Value
    _, packet, overload = target.split('.')
    op = getattr(getattr(torch.ops.aten, packet), overload)
    graph = StatefulGraph()
    inputs, names, bindings, writes = [], [], {}, []
    storages = {}

    def aliases(value):
        if isinstance(value, torch.Tensor):
            if value.layout == torch.sparse_coo:
                return tuple(dict.fromkeys(aliases(value._indices()) + aliases(value._values())))
            key = value.untyped_storage()._cdata
            return (storages.setdefault(key, 'storage_' + str(len(storages))),)
        if isinstance(value, (tuple, list)):
            return tuple(dict.fromkeys(a for v in value for a in aliases(v)))
        return ()

    # Tensor operands and designated numeric data operands can be connected;
    # ordinary schema parameters remain literals.
    args, kwargs = [], {}
    for arg in op._schema.arguments:
        if arg.name in arguments:
            value = arguments[arg.name]
        elif arg.has_default_value():
            value = arg.default_value
        else:
            raise ValueError('missing recipe argument: ' + arg.name)
        if extent_sources and arg.name in extent_sources:
            carrier, axis, scale, offset = extent_sources[arg.name]
            predicate = scale is None
            expected = carrier.size(axis) > offset if predicate else carrier.size(axis) * scale + offset
            if str(arg.type) not in (('bool',) if predicate else ('int', 'number')) or value != expected:
                raise ValueError('scalar argument does not match its runtime extent')
            name = 'input_' + str(len(inputs))
            graph.add_input(name, value_type(carrier), aliases(carrier))
            binding = dict(size_of=len(inputs), axis=axis)
            binding.update(dict(greater_than=offset) if predicate else dict(scale=scale, offset=offset))
            bindings[arg.name] = binding
            inputs.append(carrier)
            names.append(name)
        elif shape_sources and arg.name in shape_sources:
            carrier = shape_sources[arg.name]
            if str(arg.type) != 'List[int]' or tuple(value) != tuple(carrier.shape):
                raise ValueError('shape argument does not match its tensor source')
            name = 'input_' + str(len(inputs))
            graph.add_input(name, value_type(carrier), aliases(carrier))
            bindings[arg.name] = {'shape_of': len(inputs)}
            inputs.append(carrier)
            names.append(name)
        elif arg.name in scalar_operands or isinstance(value, torch.Tensor) or isinstance(value, list) and (str(arg.type) == 'List[Tensor]' or any(isinstance(v, torch.Tensor) for v in value)):
            name = 'input_' + str(len(inputs))
            alias = aliases(value)
            container = name + '_list' if isinstance(value, list) else None
            if container:
                alias += (container,)
            graph._add_value(Value(name, value_type(value, arg.type), alias, container))
            graph.inputs.append(name)
            bindings[arg.name] = {'input': len(inputs)}
            inputs.append(value)
            names.append(name)
            implicit_stats_write = (target == 'aten.batch_norm_update_stats.default'
                                    and arg.name in {'running_mean', 'running_var'})
            if arg.alias_info and arg.alias_info.is_write or implicit_stats_write:
                writes.extend((container,) if container else alias)
        else:
            # ATen ScalarType's wire representation is an integer. Avoid
            # Python torch.dtype objects in the portable graph attributes.
            literal = value
            if isinstance(value, torch.dtype):
                scalar_types = {torch.uint8: 0, torch.int8: 1, torch.int16: 2,
                                torch.int32: 3, torch.int64: 4, torch.float16: 5,
                                torch.float32: 6, torch.float64: 7,
                                torch.complex64: 9, torch.complex128: 10,
                                torch.bool: 11, torch.qint8: 12, torch.quint8: 13,
                                torch.qint32: 14, torch.bfloat16: 15}
                literal = scalar_types[value]
            bindings[arg.name] = {'literal': literal}
        if arg.kwarg_only:
            kwargs[arg.name] = value
        else:
            args.append(value)
    # This family is functional. Mutation requires a dedicated state recipe;
    # never infer it by executing on user-visible inputs during generation.
    if writes and not allow_mutation:
        raise ValueError('mutation requires a stateful family rule')
    inference_containers = {id(value): graph.values[name].container_alias
                            for name, value in zip(names, inputs) if isinstance(value, list)}
    if writes:
        # Infer on an isolated copy, preserving inter-input aliases. Seed
        # reconstruction must always return the original pre-mutation state.
        from .execution import isolated_copy
        copied_args, copied_kwargs = isolated_copy((args, kwargs))
        def map_copied_storage(original, copied):
            if isinstance(original, list) and id(original) in inference_containers:
                inference_containers[id(copied)] = inference_containers[id(original)]
            if isinstance(original, torch.Tensor):
                if original.layout == torch.sparse_coo:
                    map_copied_storage(original._indices(), copied._indices())
                    map_copied_storage(original._values(), copied._values())
                else:
                    storages[copied.untyped_storage()._cdata] = aliases(original)[0]
            elif isinstance(original, (list, tuple)):
                for old, new in zip(original, copied):
                    map_copied_storage(old, new)
            elif isinstance(original, dict):
                for key in original:
                    map_copied_storage(original[key], copied[key])
        map_copied_storage(args, copied_args)
        map_copied_storage(kwargs, copied_kwargs)
        args, kwargs = copied_args, copied_kwargs
    from .validation import preflight_operator, check_generation_value
    budget_preflight = preflight_operator(op, args, kwargs)
    result = op(*args, **kwargs)
    check_generation_value(result)
    results = (result,) if len(op._schema.returns) == 1 else result if op._schema.returns else ()
    outputs = []
    for i, result in enumerate(results):
        alias = aliases(result)
        ret = op._schema.returns[i]
        if ret.alias_info:
            # Schema may-alias is conservative (reshape and sum_to_size may
            # allocate for this concrete shape but alias for another one).
            declared = ret.alias_info.before_set
            for arg in op._schema.arguments:
                binding = bindings[arg.name]
                if arg.alias_info and declared & arg.alias_info.before_set and 'input' in binding:
                    source = graph.values[names[binding['input']]]
                    alias = tuple(dict.fromkeys(alias + source.aliases))
        # Schema alias sets can conservatively refer to an entire tensor list.
        # For concrete views, storage identities above provide exact aliases.
        container = None
        if isinstance(result, list):
            # A returned Tensor list has its own mutable container identity,
            # independent of the storage identities of its elements.
            container = inference_containers.setdefault(id(result), 'output_' + str(i) + '_list')
            alias = tuple(dict.fromkeys(alias + (container,)))
        outputs.append(Value('output_' + str(i), value_type(result, ret.type), alias, container))
    graph.append(target, names, outputs, attributes={'bindings': bindings, 'budget_preflight': budget_preflight}, writes=tuple(dict.fromkeys(writes)))
    observed = tuple(v.name for v in outputs)
    if writes:
        observed += tuple(name for name in names if set(graph.values[name].aliases) & set(writes))
    return graph, tuple(inputs), observed


def make_case(seed, target, *, reserve_dynamic_axis=False):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets'] or not supports(target):
        raise ValueError('target not selected or missing structural family')
    config = data['sampling']
    rng = seed.rng(target + '/shape')
    packet = target.split('.')[1]
    domain = REAL if packet in {'prelu', '_prelu_kernel', '_addmm_activation'} else REAL + COMPLEX
    if packet in CONCAT | SPLIT:
        domain += INTEGER + ('bool',)
    elif packet not in {'prelu', '_prelu_kernel', '_addmm_activation'}:
        domain += INTEGER
    dtype = choose_dtype(seed, target, domain)
    counter = 0
    def tensor(shape, *, weight=False):
        nonlocal counter
        if math.prod(shape) > config['max_elem_per_tensor']:
            raise ValueError('recipe exceeds seed element budget')
        stream = seed.rng(target + '/tensor/' + str(counter)); counter += 1
        generator = torch.Generator().manual_seed(stream.getrandbits(63))
        return sample_values(shape, generator=generator, dtype=dtype, mode=config['value_dist_mode'], weight=weight)
    def pick(kind, values):
        return generate(kind, seed, target + '/' + kind, ParameterContext(0), candidates=values)
    _, packet, overload = target.split('.')
    args = {}
    if packet in CONCAT:
        minimum_rank = 2 if packet == 'block_diag' else 1
        counts = tuple(c for c in range(2, 5) if config['dim_min'] ** minimum_rank * (c * c if packet == 'block_diag' else c) <= config['max_elem_per_tensor'])
        count = pick('tensor_count', counts)
        factor = count * count if packet == 'block_diag' else count
        shape = list(sample_shape(dict(config, max_elem_per_tensor=config['max_elem_per_tensor'] // factor), rng, rank=2 if packet == 'block_diag' else None))
        insertion = packet in {'stack', '_stack'}
        dim = generate('axis', seed, target + '/dim', ParameterContext(len(shape), insertion_axis=insertion))
        tensors = []
        remaining = config['max_elem_per_tensor'] // (math.prod(shape) // shape[dim]) if packet == 'cat' else 0
        for index in range(count):
            current = list(shape)
            if packet == 'cat':
                upper = min(config['dim_max'], remaining - (count - index - 1) * config['dim_min'])
                current[dim] = dimension(rng, config['dim_min'], upper, config['dim_dist_mode'])
                remaining -= current[dim]
            tensors.append(tensor(current))
        args['tensors'] = tensors
        if packet in {'cat', 'stack', '_stack'}:
            args['dim'] = dim
    elif packet in SPLIT:
        required_rank = 3 if packet == 'dsplit' else 2 if packet in {'hsplit', 'vsplit'} else None
        shape = list(sample_shape(config, rng, rank=required_rank))
        # A fixed list of section lengths consumes the only free axis of a
        # rank-one input. Reserve an axis on the first fixed-section split
        # of a B graph even when more than one overload is eligible. Later splits
        # may still use rank one, since the first input can already vary.
        if reserve_dynamic_axis and len(shape) == 1 and target in {
                'aten.split.default', 'aten.split.sizes', 'aten.split_with_sizes.default',
                'aten.split_with_sizes_copy.default', 'aten.unsafe_split_with_sizes.default'}:
            shape = list(sample_shape(config, rng, ranks=(2, 3)))
        rank = len(shape)
        dim = generate('axis', seed, target + '/dim', ParameterContext(rank))
        if packet in {'hsplit', 'vsplit', 'dsplit'}:
            dim = {'hsplit': 1, 'vsplit': 0, 'dsplit': 2}[packet]
        n = shape[dim]
        args['self'] = tensor(shape)
        if packet not in {'hsplit', 'vsplit', 'dsplit'}:
            args['dim'] = dim
        if packet in {'chunk', 'unsafe_chunk'}:
            args['chunks'] = pick('chunks', range(1, n + 2))
        elif packet in {'unbind', 'unbind_copy'}:
            pass
        elif overload in {'indices', 'array', 'tensor_indices_or_sections'}:
            if overload == 'tensor_indices_or_sections':
                # Length controls returned list arity, not the input extent.
                # Repeated boundaries yield empty views; negative boundaries
                # use normal Python slice conventions.
                limit = min(n + 1, config['dim_max'], config['max_elem_per_tensor'])
                count = pick('split_index_count', range(config['dim_min'], limit + 1))
                indices = sorted(rng.choices(range(n + 1), k=count))
                if pick('negative_indices', (False, True)):
                    indices = [i - n if i < n else i for i in indices]
                args['tensor_indices_or_sections'] = torch.tensor(indices, dtype=torch.int64)
            else:
                args['indices'] = sorted(seed.rng(target + '/indices').sample(range(n + 1), min(2, n + 1)))
        elif packet in {'hsplit', 'vsplit', 'dsplit'} or overload == 'sections':
            choices = tuple(i for i in range(1, n + 1) if packet == 'tensor_split' or n % i == 0)
            args['sections'] = pick('sections', choices)
        elif overload == 'Tensor':
            args['split_size'] = generate('split_size', seed, target + '/split_size', ParameterContext(rank, n))
        else:
            # A list of lengths must sum to the selected axis. Repeated cuts
            # are legal (empty sections); cap list arity, not tensor extents.
            count = pick('split_section_count', range(1, min(8, n + 1) + 1))
            cuts = sorted(generate('split_cut', seed, f'{target}/cut/{i}', ParameterContext(rank, n),
                                   candidates=range(n + 1)) for i in range(count - 1))
            bounds = [0, *cuts, n]
            args['split_size' if overload == 'sizes' else 'split_sizes'] = [b - a for a, b in zip(bounds, bounds[1:])]
    elif packet == 'matmul':
        layouts = (('k', 'k', ''), ('k', 'kn', 'n'), ('mk', 'k', 'm'),
                   ('mk', 'kn', 'mn'), ('bmk', 'bkn', 'bmn'),
                   ('mk', 'bkn', 'bmn'), ('bmk', 'kn', 'bmn'),
                   ('b1mk', 'ckn', 'bcmn'))
        feasible = tuple(i for i, layout in enumerate(layouts)
                         if (config['dim_min'] == 1 or not any('1' in axes for axes in layout))
                         and all(config['dim_min'] ** len(axes.replace('1', '')) <= config['max_elem_per_tensor'] for axes in layout))
        layout = layouts[pick('matmul_layout', feasible)]
        dims = joint_dimensions(config, rng, tuple(axes.replace('1', '') for axes in layout))
        def extent(axes):
            return tuple(1 if axis == '1' else dims[axis] for axis in axes)
        args = {'self': tensor(extent(layout[0])), 'other': tensor(extent(layout[1]))}
    else:
        if packet in {'bmm', 'baddbmm', 'addbmm'}:
            constraints = ('bmk', 'bkn', 'bmn')
        elif packet in {'mv', 'addmv'}:
            constraints = ('mk', 'k', 'm')
        elif packet in {'dot', 'vdot', 'inner'}:
            constraints = ('k',)
        elif packet == 'outer':
            constraints = ('k', 'n', 'kn')
        elif packet == 'addr':
            constraints = ('mn', 'm', 'n')
        elif packet == 'linear':
            constraints = ('bk', 'nk', 'bn')
        elif packet == 'bilinear':
            constraints = ('bm', 'bk', 'nmk', 'bn')
        elif packet in {'prelu', '_prelu_kernel'}:
            constraints = ('bmn', 'm')
        else:
            constraints = ('mk', 'kn', 'mn')
        dims = joint_dimensions(config, rng, constraints)
        m, k, n, batch = (dims.get(name) for name in 'mknb')
        integral = not dtype.is_floating_point and not dtype.is_complex
        alpha = pick('alpha', (-1, 0, 1, 2) if integral else (-1., 0., .5, 1., 2.))
        beta = pick('beta', (0, 1, 2) if integral else (0., .5, 1., 2.))
        if packet in {'mm', 'matmul'}:
            args = {'self': tensor((m, k)), 'mat2' if packet == 'mm' else 'other': tensor((k, n))}
        elif packet in {'bmm', 'baddbmm', 'addbmm'}:
            args = {'self': tensor((batch, m, k)), 'mat2': tensor((batch, k, n))} if packet == 'bmm' else {
                'self': tensor((m, n) if packet == 'addbmm' else (batch, m, n)),
                'batch1': tensor((batch, m, k)), 'batch2': tensor((batch, k, n)), 'alpha': alpha, 'beta': beta}
        elif packet in {'addmm', '_addmm_activation'}:
            args = {'self': tensor((m, n)), 'mat1': tensor((m, k)), 'mat2': tensor((k, n)), 'alpha': alpha, 'beta': beta}
            if packet == '_addmm_activation': args['use_gelu'] = pick('use_gelu', (False, True))
        elif packet in {'mv', 'addmv'}:
            args = {'self': tensor((m, k)), 'vec': tensor((k,))} if packet == 'mv' else {'self': tensor((m,)), 'mat': tensor((m, k)), 'vec': tensor((k,)), 'alpha': alpha, 'beta': beta}
        elif packet in {'dot', 'vdot', 'inner', 'outer'}:
            args = {'self': tensor((k,)), {'dot': 'tensor', 'vdot': 'other', 'inner': 'other', 'outer': 'vec2'}[packet]: tensor((n if packet == 'outer' else k,))}
        elif packet == 'addr':
            args = {'self': tensor((m, n)), 'vec1': tensor((m,)), 'vec2': tensor((n,)), 'alpha': alpha, 'beta': beta}
        elif packet == 'linear':
            args = {'input': tensor((batch, k)), 'weight': tensor((n, k), weight=True), 'bias': tensor((n,), weight=True)}
        elif packet == 'bilinear':
            args = {'input1': tensor((batch, m)), 'input2': tensor((batch, k)), 'weight': tensor((n, m, k), weight=True), 'bias': tensor((n,), weight=True)}
        elif packet in {'prelu', '_prelu_kernel'}:
            args = {'self': tensor((batch, m, n)), 'weight': tensor((m,)) if packet == 'prelu' else tensor((1, m, 1))}
        elif packet == 'einsum':
            args = {'equation': 'mk,kn->mn', 'tensors': [tensor((m, k)), tensor((k, n))]}
    return graph_from_arguments(target, args)
