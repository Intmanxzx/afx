"""Indexing recipes enforce index bounds and source/target shape relations."""
import json
import math
from .value_sampling import tensor as sample_values
from .parameters import generate, ParameterContext, embedding_gradient_flags
from .tensor_family import graph_from_arguments
from .shape_sampling import shape as sample_shape
from .dtype_sampling import choose as choose_dtype, REAL, COMPLEX, INTEGER


def dtype_domain(target):
    packet = target.split('.')[1]
    if packet in {'gather', 'index_select', 'index_copy', 'masked_select',
                  'masked_scatter', 'take', 'take_along_dim', 'embedding',
                  'select_scatter', 'slice_scatter'}:
        return REAL + COMPLEX + INTEGER + ('bool',)
    return ('float16', 'float32', 'float64')

PACKETS = {'gather', 'gather_backward', 'index_select', 'masked_select', 'take',
           'take_along_dim', 'embedding', 'index_add', 'index_copy', 'index_fill',
           'index_reduce', 'masked_scatter', 'one_hot', 'put', 'scatter',
           'scatter_add', 'scatter_reduce', 'select_scatter', 'slice_scatter'}


def supports(target):
    return target.split('.')[1] in PACKETS


def make_case(seed, target, *, dynamic_sizes=False):
    import torch
    config = json.loads(seed.payload)
    if target not in config['targets'] or not supports(target):
        raise ValueError('index target not selected')
    cfg = config['sampling']
    rng = seed.rng(target + '/shape')
    packet, overload = target.split('.')[1:]
    if packet == 'one_hot':
        # num_classes is a literal shared by every B shape. When a single
        # input axis has room for the requested variants, reserve that room
        # before choosing classes and rank (not after constructing output).
        low = cfg['dim_min']
        room = max(2, low) + cfg['dynamic_variants'] - 1
        reserve = dynamic_sizes and room <= min(cfg['dim_max'], cfg['max_elem_per_tensor'])
        classes = generate('num_classes', seed, target + '/classes', ParameterContext(0),
                           candidates=range(1, cfg['max_elem_per_tensor'] // (room if reserve else low) + 1))
        budget = cfg['max_elem_per_tensor'] // classes
        if reserve:
            from .shape_sampling import dimension
            rank = rng.choice([r for r in (1, 2, 3) if low ** (r - 1) * room <= budget])
            rest = sample_shape(dict(cfg, max_elem_per_tensor=budget // room), rng, rank=rank - 1)
            extent = dimension(rng, max(2, low), min(cfg['dim_max'], budget // math.prod(rest)), cfg['dim_dist_mode'])
            axis = rng.randrange(rank)
            shape = rest[:axis] + (extent,) + rest[axis:]
        else:
            shape = sample_shape(dict(cfg, max_elem_per_tensor=budget), rng)
    else:
        shape = sample_shape(cfg, rng, rank=2 if packet == 'embedding' else None)
    rank = len(shape)
    if math.prod(shape) > cfg['max_elem_per_tensor']:
        raise ValueError('index shape exceeds element budget')
    dtype = choose_dtype(seed, target, dtype_domain(target))
    gen = torch.Generator().manual_seed(seed.rng(target + '/values').getrandbits(63))
    def values(dims, *, weight=False):
        return sample_values(dims, generator=gen, dtype=dtype, mode=cfg['value_dist_mode'], weight=weight)
    x = values(shape, weight=packet == 'embedding')
    def pick(kind, candidates):
        return generate(kind, seed, target + '/' + kind, ParameterContext(rank), candidates=candidates)
    if packet in {'take', 'put'} or (packet == 'take_along_dim' and pick('flatten_indices', (False, True))):
        # These forms index the entire flattened tensor, not one axis.
        size = x.numel()
        lengths = range(cfg['dim_min'], min(cfg['dim_max'], size) + 1) if dynamic_sizes else range(1, size + 1)
        count = pick('index_count', lengths)
        accumulate = packet == 'put' and pick('accumulate', (False, True))
        mode = pick('index_pattern', ('unique', 'repeated', 'constant') if packet != 'put' or accumulate else ('unique',))
        if mode == 'unique': positions = rng.sample(range(size), count)
        elif mode == 'constant': positions = [rng.randrange(size)] * count
        else: positions = [rng.randrange(size) for _ in range(count)]
        if packet != 'take_along_dim':
            sign = pick('index_sign', ('positive', 'negative', 'mixed'))
            positions = [p - size if sign == 'negative' or (sign == 'mixed' and rng.randrange(2)) else p for p in positions]
        flat = torch.tensor(positions, dtype=torch.int64)
        args = {'self': x, 'indices': flat, 'dim': None} if packet == 'take_along_dim' else {'self': x, 'index': flat}
        if packet == 'put': args.update(source=values(flat.shape), accumulate=accumulate)
        return graph_from_arguments(target, args)
    if packet == 'embedding':
        # Number of indices controls output rows independently of vocabulary
        # size. Bound output rows * embedding width before allocation.
        upper = cfg['max_elem_per_tensor'] // shape[1]
        # In B the index vector length is itself a sampled input extent.
        # An out-of-range initial length cannot be used for shape replay.
        domain = (range(cfg['dim_min'], min(cfg['dim_max'], upper) + 1)
                  if dynamic_sizes else range(1, upper + 1))
        count = pick('index_count', domain)
        args = {'weight': x, 'indices': torch.randint(shape[0], (count,), generator=gen),
                'padding_idx': pick('padding_idx', range(-1, shape[0])), **embedding_gradient_flags(pick)}
        return graph_from_arguments(target, args)
    dim = generate('axis', seed, target + '/dim', ParameterContext(rank))
    n = shape[dim]
    max_count = n
    sparse_grad = False
    if packet in {'gather', 'gather_backward'}:
        # Sparse backward materializes rank * nnz coordinate entries.
        limit = cfg['max_elem_per_tensor'] // (rank * (math.prod(shape) // n))
        sparse_grad = limit > 0 and pick('sparse_grad', (False, True))
        if sparse_grad:
            max_count = min(n, limit)
    count = generate('index_count', seed, target + '/index_count', ParameterContext(rank), candidates=range(1, max_count + 1))
    # Repeated reads and additive reductions are defined; repeated overwrite
    # writes are deliberately excluded. Parallel floating reductions may differ
    # numerically on another backend and must be checked, not assumed bitwise.
    repeated_allowed = packet in {'gather', 'gather_backward', 'index_select',
                                  'take_along_dim', 'index_add', 'scatter_add',
                                  'index_reduce', 'scatter_reduce'}
    index_mode = generate('index_pattern', seed, target + '/index_pattern',
                          ParameterContext(rank), candidates=('unique', 'repeated', 'constant') if repeated_allowed else ('unique',))
    if index_mode == 'unique':
        positions = rng.sample(range(n), count)
    elif index_mode == 'repeated':
        positions = [rng.randrange(n) for _ in range(count)]
    else:
        positions = [rng.randrange(n)] * count
    index = torch.tensor(positions, dtype=torch.int64)
    src_shape = list(shape); src_shape[dim] = count
    src = values(src_shape)
    view = [1] * rank; view[dim] = count
    index_nd = index.reshape(view).expand(src_shape).clone()
    args = {'self': x}
    if packet in {'gather', 'gather_backward'}:
        args.update(dim=dim, index=index_nd, sparse_grad=sparse_grad)
        if packet == 'gather_backward': args.update(grad=src)
    elif packet in {'index_select', 'index_add', 'index_copy', 'index_fill', 'index_reduce'}:
        args.update(dim=dim, index=index)
        if packet in {'index_add', 'index_copy', 'index_reduce'}: args['source'] = src
        if packet == 'index_add': args['alpha'] = pick('alpha', (-1., .5, 1., 2.))
        if packet == 'index_fill':
            value = pick('value', (-1., 0., .5, 2.))
            args['value'] = torch.tensor(value, dtype=dtype) if overload.endswith('Tensor') else value
        if packet == 'index_reduce': args.update(reduce=pick('reduce', ('prod', 'mean', 'amax', 'amin')), include_self=pick('include_self', (False, True)))
    elif packet in {'scatter', 'scatter_add', 'scatter_reduce'}:
        args.update(dim=dim, index=index_nd)
        if overload.startswith('value'): args['value'] = pick('value', (-1., 0., .5, 2.))
        else: args['src'] = src
        if packet == 'scatter_reduce':
            args.update(reduce=pick('reduce', ('sum', 'prod', 'mean', 'amax', 'amin')), include_self=pick('include_self', (False, True)))
        elif 'reduce' in overload: args['reduce'] = pick('reduce', ('add', 'multiply'))
    elif packet in {'masked_select', 'masked_scatter'}:
        mask_mode = pick('mask_pattern', ('random', 'all_false', 'all_true'))
        mask = (torch.rand(shape, generator=gen) > .5 if mask_mode == 'random'
                else torch.full(shape, mask_mode == 'all_true', dtype=torch.bool))
        args['mask'] = mask
        if packet == 'masked_scatter':
            # The source is consumed in flat order. For B use a capacity
            # that follows the mask shape, except when no values are needed.
            selected = int(mask.sum())
            args['source'] = values(shape if dynamic_sizes and selected else (selected,))
    elif packet == 'take_along_dim': args.update(indices=index_nd, dim=dim)
    elif packet == 'one_hot':
        args = {'self': torch.randint(classes, shape, generator=gen), 'num_classes': classes}
    elif packet == 'select_scatter':
        outshape = list(shape); outshape.pop(dim % rank)
        args.update(src=values(outshape), dim=dim, index=rng.randrange(n))
    elif packet == 'slice_scatter':
        step = generate('step', seed, target + '/step', ParameterContext(rank, n))
        start = rng.randrange(n)
        end = rng.randint(start + 1, n)
        outshape = list(shape); outshape[dim] = len(range(start, end, step))
        args.update(src=values(outshape), dim=dim, start=start, end=end, step=step)
    return graph_from_arguments(target, args)
