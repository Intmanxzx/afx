"""Rank-dependent reductions and scans with explicit schema bindings."""
import json
import math
from .schema import inspect
from .value_sampling import tensor as sample_values
from .parameters import generate, ParameterContext
from .tensor_family import graph_from_arguments
from .shape_sampling import shape as sample_shape
from .dtype_sampling import choose as choose_dtype, REAL, COMPLEX, INTEGER


def dtype_domain(target):
    packet = target.split('.')[1]
    if packet in {'sum', 'prod', 'cumsum', 'cumprod', 'any', 'all', 'count_nonzero'}:
        return REAL + COMPLEX + INTEGER + ('bool',)
    if packet in {'mean', 'var', 'std', 'var_mean', 'std_mean'}:
        return REAL + COMPLEX
    if packet in {'min', 'max', 'amin', 'amax', 'aminmax', 'cummin', 'cummax'}:
        return REAL + INTEGER + ('bool',)
    return ('float32', 'float64', 'float16')


def supports(target):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    row = CURRENT_BY_TARGET[target]
    return row.category == 'Reduce' and any('Tensor' in a.type_name for a in inspect(target))


def make_case(seed, target, *, dynamic_sizes=False):
    import torch
    config = json.loads(seed.payload)
    if target not in config['targets'] or not supports(target):
        raise ValueError('reduce target not selected')
    cfg = config['sampling']
    rng = seed.rng(target + '/shape')
    segment = target == 'aten.segment_reduce.default'
    shape = sample_shape(cfg, rng, ranks=(2, 3) if segment and dynamic_sizes else (1, 2, 3))
    rank = len(shape)
    if math.prod(shape) > cfg['max_elem_per_tensor']:
        raise ValueError('reduce shape exceeds element budget')
    dtype = choose_dtype(seed, target, dtype_domain(target))
    generator = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    x = sample_values(shape, dtype=dtype, generator=generator, mode=cfg['value_dist_mode'])
    dim = generate('axis', seed, target + '/dim', ParameterContext(rank))
    dims = generate('axes', seed, target + '/dims', ParameterContext(rank))
    def pick(kind, values):
        return generate(kind, seed, target + '/' + kind, ParameterContext(rank), candidates=values)
    packet = target.split('.')[1]
    if segment:
        # lengths has the data prefix followed by the segment count. Each
        # row partitions the corresponding reduction axis independently.
        segment_axis = pick('segment_axis', range(rank))
        prefix = shape[:segment_axis]
        budget = cfg['max_elem_per_tensor']
        def counts(offset):
            limit = min(budget // (math.prod(shape) // shape[segment_axis]),
                        budget // math.prod(prefix) - offset)
            if not dynamic_sizes:
                return range(1, limit + 1)
            # B replays the partition as a tensor input. Non-singleton
            # extents must be inside the seed bounds, including its sentinel.
            upper = min(limit, cfg['dim_max'] - offset)
            lower = max(1, cfg['dim_min'] - offset)
            if lower > upper and not offset:
                return range(1, 2)  # structural singleton
            return range(lower, upper + 1)
        formats = ('lengths', 'offsets') if counts(1) else ('lengths',)
        segment_format = pick('segment_format', formats)
        extent = shape[segment_axis]
        segments = pick('segment_count', counts(int(segment_format == 'offsets')))
        # Sorted interior cuts may coincide, including at the endpoints.
        # Construct lengths without an extra S+1 intermediate when the
        # lengths representation already occupies the full prefix budget.
        cuts = torch.randint(0, extent + 1, (*prefix, segments - 1), generator=generator).sort(-1).values
        if segment_format == 'offsets':
            partition = torch.cat((cuts.new_zeros((*prefix, 1)), cuts, cuts.new_full((*prefix, 1), extent)), -1)
        elif segments == 1:
            partition = cuts.new_full((*prefix, 1), extent)
        else:
            partition = torch.cat((cuts[..., :1], cuts.diff(dim=-1), extent - cuts[..., -1:]), -1)
    args = {}
    for a in inspect(target):
        name, typ = a.name, a.type_name
        if name == 'dim':
            args[name] = dims if 'List' in typ else dim
        elif name == 'keepdim':
            args[name] = generate('keepdim', seed, target + '/keepdim', ParameterContext(rank))
        elif name in {'self', 'y', 'data'}:
            args[name] = [x, x.clone()] if 'List' in typ else x
        elif name == 'other':
            args[name] = sample_values(shape, dtype=dtype, generator=generator, mode=cfg['value_dist_mode'])
        elif name == 'x':
            args[name] = torch.arange(shape[dim], dtype=dtype)
        elif name in {'ord', 'p'}:
            args[name] = pick(name, (1, 2, 3))
        elif name == 'dx':
            args[name] = pick(name, (.5, 1., 2.))
        elif name == 'k':
            args[name] = pick(name, tuple(range(1, shape[dim] + 1)))
        elif name in {'largest', 'sorted', 'unbiased'}:
            args[name] = pick(name, (False, True))
        elif name == 'correction':
            args[name] = pick(name, (0, 1))
        elif name == 'half_to_float':
            args[name] = False  # CPU kernel does not implement this promotion.
        elif name == 'size':
            args[name] = [1 if i in {axis % rank for axis in dims} else d for i, d in enumerate(shape)]
        elif name == 'dtype':
            args[name] = None
            if packet in {'sum', 'prod', 'cumsum', 'cumprod', 'mean', 'nanmean', 'nansum',
                          'log_softmax', 'softmax', '_safe_softmax'} and pick('explicit_dtype', (False, True)):
                # Cast before reduction. Keep complex inputs complex and use
                # floating outputs for softmax/mean. The implicit branch
                # independently exercises ATen's ordinary dtype promotion.
                if dtype.is_complex:
                    domain = COMPLEX
                elif dtype.is_floating_point:
                    domain = REAL
                else:
                    domain = ('int32', 'int64', 'float32', 'float64')
                args[name] = getattr(torch, pick('reduce_dtype', domain))
        elif packet == 'segment_reduce':
            if name == 'axis': args[name] = segment_axis
            elif name == 'reduce': args[name] = pick('reduce', ('sum', 'mean', 'max', 'min', 'prod'))
            elif name == segment_format:
                args[name] = partition
            elif name == 'initial': args[name] = pick('segment_initial', (None, -1., 0., 1.))
        elif not a.has_default:
            raise ValueError('unbound reduce parameter: ' + name)
    return graph_from_arguments(target, args)
