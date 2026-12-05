"""Uninitialized allocation is followed by a full overwrite before observation."""
import json
from .shape_sampling import shape as sample_shape
from .tensor_family import graph_from_arguments, value_type

TARGETS = {'aten._empty_affine_quantized.default',
           'aten._empty_per_channel_affine_quantized.default', 'aten.empty_quantized.default'}


def supports(target):
    return target in TARGETS


def make_case(seed, target):
    import torch
    from nnsmith.stateful import Value
    data = json.loads(seed.payload)
    if target not in data['targets']: raise ValueError('empty target not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    shape = sample_shape(cfg, rng, rank=2)
    scale = seed.rng(target + '/scale').choice((.1, .5))
    args = {'size': shape, 'dtype': torch.qint8}
    if 'per_channel' in target:
        args.update(scales=torch.full((shape[0],), scale), zero_points=torch.zeros(shape[0], dtype=torch.int64), axis=0)
    elif target == 'aten.empty_quantized.default':
        args['qtensor'] = torch.quantize_per_tensor(torch.zeros((1,)), scale, 0, torch.qint8)
    else: args.update(scale=scale, zero_point=0)
    graph, inputs, outputs = graph_from_arguments(target, args)
    raw = outputs[0]
    # The allocator's bytes are deliberately unobservable. fill.Scalar does
    # not read them and returns a fully defined tensor with the same metadata.
    typ = graph.values[raw].type
    graph.append('aten.fill.Scalar', (raw,), (Value('initialized', typ, ('initialized_storage',)),),
                 attributes={'bindings': {'self': {'input': 0}, 'value': {'literal': 1}}})
    return graph, inputs, ('initialized',)
