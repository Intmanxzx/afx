"""Coalesced COO index views and copying index extraction."""
import json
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
    m, n = sample_shape(cfg, rng, rank=2)
    # A COO entry carries two int64 coordinates. Bound both physical index
    # storage and the logical dense extent, including the empty COO case.
    maximum = min(m * n, cfg['max_elem_per_tensor'] // 2)
    count = generate('nnz', seed, target + '/nnz', ParameterContext(2),
                     candidates=range(maximum + 1))
    offsets = sorted(rng.sample(range(m * n), count))
    indices = torch.tensor([[i // n for i in offsets], [i % n for i in offsets]], dtype=torch.int64)
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    dtype = choose(seed, target, REAL + INTEGER + COMPLEX + ('bool',))
    values = sample_values((count,), generator=gen, dtype=dtype, mode=cfg['value_dist_mode'])
    x = torch.sparse_coo_tensor(indices, values, (m, n)).coalesce()
    return graph_from_arguments(target, {'self': x})
