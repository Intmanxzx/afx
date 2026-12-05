"""Fake-quant observer state updates and quantized batch normalization."""
import json
from .value_sampling import tensor as sample_values
from .shape_sampling import shape as sample_shape
from .schema import inspect
from .tensor_family import graph_from_arguments
from .parameters import generate, ParameterContext

PACKETS = {'fused_moving_avg_obs_fake_quant', '_fused_moving_avg_obs_fq_helper_functional', 'quantized_batch_norm'}


def supports(target):
    return target.split('.')[1] in PACKETS


def make_case(seed, target):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets']: raise ValueError('observer not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    shape = sample_shape(cfg, rng, rank=3)
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    x = sample_values(shape, generator=gen, dtype=torch.float32, mode=cfg['value_dist_mode'])
    def pick(name, choices): return generate(name, seed, target + '/' + name, ParameterContext(3), candidates=choices)
    if target == 'aten.quantized_batch_norm.default':
        channels = shape[1]
        args = {'input': torch.quantize_per_tensor(x, .1, 0, torch.qint8),
                'weight': torch.ones(channels), 'bias': torch.zeros(channels),
                'mean': torch.zeros(channels), 'var': torch.ones(channels),
                'eps': pick('eps', (1e-5, .001)), 'output_scale': .1, 'output_zero_point': 0}
    else:
        per_row = pick('per_row_fake_quant', (False, True))
        axis = 0 if per_row else rng.randrange(3)
        count = shape[axis] if per_row else 1
        args = {'self': x, 'observer_on': torch.tensor([int(pick('observer_on', (False, True)))], dtype=torch.int64),
                'fake_quant_on': torch.tensor([int(pick('fake_quant_on', (False, True)))], dtype=torch.int64),
                'running_min': torch.full((count,), -1.), 'running_max': torch.full((count,), 1.),
                'scale': torch.full((count,), .1), 'zero_point': torch.zeros(count, dtype=torch.int32),
                'averaging_const': pick('averaging_const', (.01, .1, .5)),
                'quant_min': 0, 'quant_max': 255, 'ch_axis': axis,
                'per_row_fake_quant': per_row, 'symmetric_quant': pick('symmetric_quant', (False, True))}
    return graph_from_arguments(target, args, allow_mutation=True)
