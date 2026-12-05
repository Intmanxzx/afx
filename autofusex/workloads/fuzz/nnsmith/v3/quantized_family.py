"""Per-tensor and per-channel quantization with explicit scale/zero point."""
import json
from .value_sampling import tensor as sample_values
from .shape_sampling import shape as sample_shape
from .schema import inspect
from .tensor_family import graph_from_arguments
from .parameters import generate, ParameterContext


def supports(target):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    return CURRENT_BY_TARGET[target].category == 'Quantized' and not any(k in target for k in ('empty', 'fused_moving'))


def make_case(seed, target):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets']: raise ValueError('quantized target not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    shape = sample_shape(cfg, rng, rank=2)
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    x = sample_values(shape, generator=gen, dtype=torch.float32, mode=cfg['value_dist_mode'])
    axis = generate('quant_axis', seed, target + '/axis', ParameterContext(2), candidates=(0, 1))
    channels = shape[axis]
    packet = target.split('.')[1]
    per_channel = 'per_channel' in packet
    schema_args = inspect(target)
    count = (generate('quant_list_length', seed, target + '/list_length', ParameterContext(2),
                      candidates=range(1, 5)) if any(a.type_name == 'List[Tensor]' for a in schema_args) else 1)
    scale = generate('scale', seed, target + '/scale', ParameterContext(2), candidates=(.01, .1, .5))
    zero = generate('zero_point', seed, target + '/zero_point', ParameterContext(2), candidates=range(0, 5))
    scales = zeros = None
    if per_channel:
        scales = torch.tensor([generate('scale', seed, target + '/scale/channel/' + str(i),
            ParameterContext(2), candidates=(.01, .1, .5)) for i in range(channels)])
        zeros = torch.tensor([generate('zero_point', seed, target + '/zero_point/channel/' + str(i),
            ParameterContext(2), candidates=range(0, 5)) for i in range(channels)], dtype=torch.int64)
    list_values, list_scales, list_zeros = [], [], []
    if any(a.type_name == 'List[Tensor]' for a in schema_args):
        for i in range(count):
            stream = target + '/element/' + str(i)
            element_shape = sample_shape(cfg, seed.rng(stream + '/shape'))
            element_gen = torch.Generator().manual_seed(seed.rng(stream + '/values').getrandbits(63))
            element = sample_values(element_shape, generator=element_gen, dtype=torch.float32, mode=cfg['value_dist_mode'])
            element_scale = generate('scale', seed, stream + '/scale', ParameterContext(len(element_shape)), candidates=(.01, .1, .5))
            element_zero = generate('zero_point', seed, stream + '/zero_point', ParameterContext(len(element_shape)), candidates=range(0, 5))
            if packet.startswith('dequantize'):
                element = torch.quantize_per_tensor(element, element_scale, element_zero, torch.qint8)
            list_values.append(element)
            list_scales.append(element_scale)
            list_zeros.append(element_zero)
    args = {}
    for arg in schema_args:
        name, typ = arg.name, arg.type_name
        if name in {'self', 'qtensor', 'qtensors', 'tensors'}:
            value = x
            if packet.startswith(('dequantize', 'q_per_channel')) or packet == 'int_repr':
                value = torch.quantize_per_channel(x, scales, zeros, axis, torch.qint8) if per_channel else torch.quantize_per_tensor(x, scale, zero, torch.qint8)
            elif packet.startswith('_make_'): value = torch.randint(-32, 32, shape, generator=gen, dtype=torch.int8)
            args[name] = list_values if typ == 'List[Tensor]' else value
        elif name in {'scale', 'scales'}:
            value = scales if per_channel else torch.tensor([scale])
            if target.endswith('.tensors'): value = torch.tensor(list_scales)
            args[name] = value if 'Tensor' in typ else scale
        elif name in {'zero_point', 'zero_points'}:
            value = zeros if per_channel else torch.tensor([zero], dtype=torch.int64)
            if 'learnable' in packet: value = value.float()
            elif 'fake_quantize_per_channel' in packet: value = value.int()
            if target.endswith('.tensors'): value = torch.tensor(list_zeros, dtype=torch.int64)
            args[name] = value if 'Tensor' in typ else zero
        elif name == 'axis': args[name] = axis
        elif name == 'dtype': args[name] = torch.qint8
        elif name == 'quant_min': args[name] = -128
        elif name == 'quant_max': args[name] = 127
        elif name == 'reduce_range':
            args[name] = generate('reduce_range', seed, target + '/reduce_range', ParameterContext(2), candidates=(False, True))
        elif name == 'fake_quant_enabled':
            enabled = generate('fake_quant_enabled', seed, target + '/enabled', ParameterContext(2), candidates=(False, True))
            args[name] = torch.tensor([int(enabled)], dtype=torch.int64)
        elif arg.has_default: args[name] = arg.default
        else: raise ValueError('missing quantized parameter: ' + name)
    return graph_from_arguments(target, args)
