"""Shape-preserving, reshape, view and broadcasting recipes."""
import json
import math
from .parameters import generate, ParameterContext
from .tensor_family import graph_from_arguments
from .shape_sampling import shape as sample_shape, diagonal_shape
from .value_sampling import tensor as sample_values
from .dtype_sampling import choose as choose_dtype, REAL, COMPLEX, INTEGER

# These recipes never increase the number of elements of an individual output.
# Expanding recipes require joint input/output allocation constraints first.
BOUNDED_PACKETS = {
    'view', 'view_copy', 'reshape', '_unsafe_view', '_reshape_alias', '_reshape_alias_copy',
    'view_as', 'reshape_as', 'flatten', 'unflatten', 'transpose', 'transpose_copy',
    'movedim', 'permute', 'permute_copy', 't', 't_copy', 'matrix_H',
    'diag', 'tril', 'triu', 'diagonal', 'diagonal_copy', 'diff', 'flip',
    'narrow', 'narrow_copy', 'roll', 'rot90', 'select', 'slice',
    'squeeze', 'squeeze_copy', 'unsqueeze', 'unsqueeze_copy', '_grad_sum_to_size',
}
EXPANSION_PACKETS = {'repeat', 'tile', 'repeat_interleave', 'expand', 'expand_copy',
                     'broadcast_to', 'expand_as', 'unfold', 'unfold_copy'}


def supports(target):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    return CURRENT_BY_TARGET[target].category in {'View', 'Reshape', 'Transpose', 'Broadcast', 'Squeeze'}


DYNAMIC_SIZE_TARGETS = {f'aten.{packet}.default' for packet in (
    'view', 'reshape', '_unsafe_view', 'view_copy', 'expand', 'expand_copy', 'broadcast_to',
    'view_as', 'reshape_as', '_reshape_alias', '_reshape_alias_copy',
    'view_as_complex', 'view_as_complex_copy')}


def make_case(seed, target, *, dynamic_sizes=False):
    import torch
    cfg = json.loads(seed.payload)
    if target not in cfg['targets'] or not supports(target): raise ValueError('view not selected')
    sampling = cfg['sampling']; rng = seed.rng(target + '/shape')
    packet, overload = target.split('.')[1:]
    if packet.startswith('view_as_complex'):
        if not sampling['dim_min'] <= 2 <= sampling['dim_max']:
            raise ValueError('view_as_complex requires input last dimension 2 within seed bounds')
        bounds = dict(sampling, max_elem_per_tensor=sampling['max_elem_per_tensor'] // 2)
        shape = list(sample_shape(bounds, rng, ranks=(1, 2) if dynamic_sizes else (0, 1, 2))) + [2]
        rank = len(shape)
    elif packet.startswith('view_as_real'):
        bounds = dict(sampling, max_elem_per_tensor=sampling['max_elem_per_tensor'] // 2)
        shape = list(sample_shape(bounds, rng))
        rank = len(shape)
    elif packet in {'diagflat', 'diag_embed'}:
        offsets = tuple(o for o in (-1, 0, 1) if (sampling['dim_min'] + abs(o)) ** 2 <= sampling['max_elem_per_tensor'])
        offset = generate('offset', seed, target + '/offset', ParameterContext(0), candidates=offsets)
        shape = list(diagonal_shape(sampling, rng, offset=offset, flatten=packet == 'diagflat'))
        rank = len(shape)
    elif packet in {'meshgrid', 'cartesian_prod'}:
        # Cartesian product stacks two coordinates in each output row.
        bounds = dict(sampling, max_elem_per_tensor=sampling['max_elem_per_tensor'] // (2 if packet == 'cartesian_prod' else 1))
        shape = list(sample_shape(bounds, rng, rank=2))
        rank = 2
    elif packet in BOUNDED_PACKETS | EXPANSION_PACKETS or packet == 'broadcast_tensors' or packet.startswith('atleast_'):
        shape = list(sample_shape(sampling, rng, rank=2 if packet in {'t', 't_copy', 'diag', 'matrix_H'} else None, ranks=(2, 3)))
        rank = len(shape)
    else:
        shape = list(sample_shape(sampling, rng, ranks=(2, 3)))
        rank = len(shape)
    dim = generate('axis', seed, target + '/dim', ParameterContext(rank))
    # A squeeze without singleton axes is a valid no-op. Never force an axis
    # to one when the seed explicitly excludes that input dimension.
    if packet.startswith('squeeze') and sampling['dim_min'] == 1: shape[dim] = 1
    if packet.startswith('view_as_real'):
        dtype = choose_dtype(seed, target, COMPLEX)
    elif packet.startswith('view_as_complex'):
        dtype = choose_dtype(seed, target, ('float16', 'float32', 'float64'))
    elif overload == 'dtype':
        # Reinterpretation needs element-size/stride constraints beyond value
        # conversion. Keep the existing equal-width float recipe for now.
        dtype = choose_dtype(seed, target, ('float16', 'float32'))
    else:
        dtype = choose_dtype(seed, target, REAL + COMPLEX + INTEGER + ('bool',))
    generator = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    def tensor(dims):
        if math.prod(dims) > sampling['max_elem_per_tensor']: raise ValueError('view exceeds element budget')
        return sample_values(dims, generator=generator, dtype=dtype, mode=sampling['value_dist_mode'])
    def pick(name, values):
        return generate(name, seed, target + '/' + name, ParameterContext(rank), candidates=values)
    x = tensor(shape); n = shape[dim]; args = {'self': x}
    budget = sampling['max_elem_per_tensor']
    elements = math.prod(shape)
    if dynamic_sizes and packet in {'_reshape_alias', '_reshape_alias_copy'}:
        # Unlike reshape, the low-level alias operator cannot infer -1.
        # Use a real shape/stride source, not a baked initial extent.
        carrier = torch.zeros(tuple(reversed(shape)), dtype=torch.uint8)
        args.update(size=list(carrier.shape), stride=list(carrier.stride()))
        result = graph_from_arguments(target, args, shape_sources={'size': carrier})
        bindings = result[0].nodes[0].attributes['bindings']
        bindings['stride'] = {'stride_of': bindings['size']['shape_of']}
        return result
    if packet in {'view', 'view_copy', 'reshape', '_unsafe_view', '_reshape_alias', '_reshape_alias_copy'}:
        if overload == 'dtype': args['dtype'] = torch.int16 if dtype == torch.float16 else torch.int32
        else:
            # Infer the flattened extent at execution, not from B's first sample.
            flat = -1 if dynamic_sizes else elements
            newshape = [flat, 1] if rng.choice((False, True)) else [1, flat]
            args['shape' if packet == 'reshape' else 'size'] = newshape
            if packet.startswith('_reshape_alias'): args['stride'] = [newshape[1], 1]
    elif packet in {'view_as', 'reshape_as'}:
        # B uses a second, independently allocated shape carrier. Reversing
        # the axes keeps both input shapes within the seed's dimension bounds
        # and gives equal element counts as the paired axes change together.
        args['other'] = tensor(tuple(reversed(shape)) if dynamic_sizes else (elements,))
    elif packet in {'expand', 'expand_copy', 'broadcast_to', 'expand_as'}:
        factor = pick('expand_factor', range(1, budget // elements + 1))
        dims = [factor] + shape
        if packet == 'expand_as': args['other'] = tensor(dims)
        else: args['size'] = [factor] + [-1] * rank if dynamic_sizes else dims
    elif packet in {'meshgrid', 'cartesian_prod'}:
        args = {'tensors': [tensor((shape[0],)), tensor((shape[1],))]}
        if overload == 'indexing': args['indexing'] = pick('indexing', ('ij', 'xy'))
    elif packet == 'broadcast_tensors': args = {'tensors': [x, tensor((1, shape[-1]))]}
    elif packet.startswith('atleast_') and overload == 'Sequence': args = {'tensors': [x, tensor((shape[-1],))]}
    elif packet == 'flatten':
        start = rng.randrange(rank); args.update(start_dim=start, end_dim=rng.randint(start, rank - 1))
    elif packet == 'unflatten': args.update(dim=dim, sizes=[1, n] if rng.choice((False, True)) else [n, 1])
    elif packet in {'transpose', 'transpose_copy'}:
        args.update(dim0=dim, dim1=pick('dim1', tuple(range(rank))))
    elif packet == 'movedim':
        dest = rng.randrange(rank)
        args.update(source=[dim] if overload == 'intlist' else dim, destination=[dest] if overload == 'intlist' else dest)
    elif packet in {'permute', 'permute_copy'}:
        dims = list(range(rank)); rng.shuffle(dims); args['dims'] = dims
    elif packet in {'diag', 'tril', 'triu'}: args['diagonal'] = pick('diagonal', (-1, 0, 1))
    elif packet in {'diag_embed', 'diagflat'}: args['offset'] = offset
    elif packet in {'diagonal', 'diagonal_copy'}: args.update(offset=pick('offset', (-1, 0, 1)), dim1=0, dim2=1)
    elif packet == 'diff': args.update(n=pick('order', (1, 2)), dim=dim)
    elif packet == 'flip': args['dims'] = generate('axes', seed, target + '/axes', ParameterContext(rank))
    elif packet in {'narrow', 'narrow_copy'}:
        start = pick('slice_start', range(n))
        length = pick('slice_length', range(0, n - start + 1))
        if pick('negative_start', (False, True)):
            start -= n
        args.update(dim=dim, start=torch.tensor(start) if overload == 'Tensor' else start, length=length)
    elif packet in {'repeat', 'tile'}:
        factors = [1] * rank
        order = list(range(rank)); rng.shuffle(order)
        used = elements
        for axis in order:
            factors[axis] = generate('repeat_factor', seed, target + '/repeat/' + str(axis),
                                     ParameterContext(rank), candidates=range(1, budget // used + 1))
            used *= factors[axis]
        args['repeats' if packet == 'repeat' else 'dims'] = factors
    elif packet == 'repeat_interleave':
        repeats = pick('repeat_factor', range(1, budget // (n if overload == 'Tensor' else elements) + 1))
        if overload == 'Tensor': args = {'repeats': torch.full((n,), repeats, dtype=torch.int64)}
        else: args.update(dim=dim, repeats=torch.full((n,), repeats, dtype=torch.int64) if overload == 'self_Tensor' else repeats)
    elif packet == 'roll': args.update(shifts=[pick('shift', (-2, -1, 0, 1, 2))], dims=[dim])
    elif packet == 'rot90': args.update(k=pick('k', (0, 1, 2, 3)), dims=[0, 1])
    elif packet == 'select': args.update(dim=dim, index=rng.randrange(n))
    elif packet == 'slice':
        start = rng.randrange(n); args.update(dim=dim, start=start, end=rng.randint(start + 1, n), step=pick('slice_step', (1, 2, 3)))
    elif packet in {'squeeze', 'squeeze_copy'} and overload != 'default': args['dim'] = [dim] if overload == 'dims' else dim
    elif packet in {'unfold', 'unfold_copy'}:
        size = pick('window_size', range(1, n + 1))
        # output elements = other_axes * size * (floor((n-size)/step)+1).
        windows = budget // ((elements // n) * size)
        minimum_step = (n - size) // windows + 1
        step = pick('window_step', range(minimum_step, n + 1))
        args.update(dimension=dim, size=size, step=step)
    elif packet in {'unsqueeze', 'unsqueeze_copy'}:
        args['dim'] = generate('axis', seed, target + '/insertion', ParameterContext(rank, insertion_axis=True))
    elif packet == '_grad_sum_to_size': args['size'] = [1] * rank
    return graph_from_arguments(target, args)
