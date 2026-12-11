"""Coalesced COO index views and copying index extraction."""
import json
import math
from .value_sampling import tensor as sample_values
from .tensor_family import graph_from_arguments
from .shape_sampling import shape as sample_shape
from .parameters import generate, ParameterContext
from .dtype_sampling import choose, REAL, INTEGER, COMPLEX


def supports(target):
    return target in {'aten.indices.default', 'aten.indices_copy.default'}


def make_case(seed, target):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets']: raise ValueError('sparse target not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    ranks = tuple(r for r in (1, 2, 3) if cfg['dim_min'] ** r <= cfg['max_elem_per_tensor'])
    rank = generate('sparse_rank', seed, target + '/rank', ParameterContext(0), candidates=ranks)
    shape = sample_shape(cfg, rng, rank=rank)
    # A COO entry carries one coordinate per sparse axis. Bound physical index
    # storage and the logical dense extent, including the empty COO case.
    extent = math.prod(shape)
    maximum = min(extent, cfg['max_elem_per_tensor'] // rank)
    count = generate('nnz', seed, target + '/nnz', ParameterContext(rank),
                     candidates=range(maximum + 1))
    offsets = sorted(rng.sample(range(extent), count))
    divisors = [math.prod(shape[axis + 1:]) for axis in range(rank)]
    indices = torch.tensor([[(i // divisor) % size for i in offsets]
                            for divisor, size in zip(divisors, shape)], dtype=torch.int64)
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    dtype = choose(seed, target, REAL + INTEGER + COMPLEX + ('bool',))
    values = sample_values((count,), generator=gen, dtype=dtype, mode=cfg['value_dist_mode'])
    x = torch.sparse_coo_tensor(indices, values, shape).coalesce()
    return graph_from_arguments(target, {'self': x})
