"""Advanced indices, embedding bags, slice variants and mutable Tensor lists."""
import json
from .value_sampling import tensor as sample_values
from .shape_sampling import shape as sample_shape
from .parameters import generate, ParameterContext
from .tensor_family import graph_from_arguments
from .dtype_sampling import choose as choose_dtype, REAL, INTEGER, COMPLEX

PACKETS = {'_embedding_bag', 'embedding_bag', 'index', 'index_put',
           'as_strided_scatter', 'select_copy', 'slice_copy', 'slice_inverse'}


def supports(target):
    return target.split('.')[1] in PACKETS or target == 'aten.sort.Tensor'


def make_case(seed, target, *, dynamic_sizes=False):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets']: raise ValueError('index extra not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    shape = sample_shape(cfg, rng, rank=2)
    packet, overload = target.split('.')[1:]
    # List sorting uses ordered scalar comparisons; bag kernels aggregate
    # floating weights. Indexing, slicing and copying do not order values.
    domain = (REAL if packet in {'embedding_bag', '_embedding_bag'} else
              REAL + INTEGER + ('bool',) if packet == 'sort' else
              REAL + INTEGER + COMPLEX + ('bool',))
    dtype = choose_dtype(seed, target, domain)
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    def tensor(dims, *, weight=False):
        return sample_values(dims, generator=gen, dtype=dtype, mode=cfg['value_dist_mode'], weight=weight)
    def pick(name, choices):
        return generate(name, seed, target + '/' + name, ParameterContext(2), candidates=choices)
    x = tensor(shape, weight=packet in {'embedding_bag', '_embedding_bag'})
    if packet == 'sort':
        args = {'self': [tensor(()) for _ in range(pick('list_length', range(2, 6)))], 'reverse': pick('reverse', (False, True))}
        return graph_from_arguments(target, args, allow_mutation=True, extent_sources={
            'reverse': (x, 0, None, x.size(0) - int(args['reverse']))} if dynamic_sizes else None)
    if packet in {'_embedding_bag', 'embedding_bag'}:
        count = rng.randint(1, shape[0])
        indices = torch.randint(shape[0], (count,), generator=gen)
        include = pick('include_last_offset', (False, True))
        offsets = [0, count // 2] + ([count] if include else [])
        args = {'weight': x, 'indices': indices, 'offsets': torch.tensor(offsets),
                'scale_grad_by_freq': pick('scale_grad_by_freq', (False, True)),
                'mode': pick('mode', (0, 1, 2)), 'sparse': False,
                'per_sample_weights': None, 'include_last_offset': include}
        if packet == '_embedding_bag' or overload == 'padding_idx': args['padding_idx'] = -1
    elif packet in {'index', 'index_put'}:
        if overload == 'list_Tensor':
            items = [tensor(()) for _ in range(3)]
            args = {'self': items, 'el': items[rng.randrange(3)]}
        else:
            count = rng.randint(1, shape[0])
            index = torch.tensor(rng.sample(range(shape[0]), count), dtype=torch.int64)
            args = {'self': x, 'indices': [index]}
            if packet == 'index_put':
                args.update(values=tensor((count, shape[1])), accumulate=pick('accumulate', (False, True)))
    elif packet == 'as_strided_scatter':
        if dynamic_sizes and pick('transposed_layout', (False, True)):
            x = x.t()
        args = {'self': x, 'src': tensor(x.shape), 'size': tuple(x.shape), 'stride': list(x.stride()),
                'storage_offset': None if dynamic_sizes else 0}
    else:
        dim = generate('axis', seed, target + '/dim', ParameterContext(2)); n = shape[dim]
        args = {'self': x, 'dim': dim}
        if packet == 'select_copy': args['index'] = rng.randrange(n)
        else:
            start = rng.randrange(n); end = rng.randint(start + 1, n)
            step = pick('slice_step', (1, 2, 3))
            args.update(start=start, end=end, step=step)
            if packet == 'slice_inverse':
                src_shape = list(shape); src_shape[dim] = len(range(start, end, step))
                args['src'] = tensor(src_shape)
    result = graph_from_arguments(target, args)
    if dynamic_sizes and packet == 'as_strided_scatter':
        bindings = result[0].nodes[0].attributes['bindings']
        pos = bindings['self']['input']
        bindings.update(size={'shape_of': pos}, stride={'stride_of': pos})
    return result
