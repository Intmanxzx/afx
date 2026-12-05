"""Explicit low-precision matrix recipes; backend absence stays a failure."""
import json
import math
from .tensor_family import graph_from_arguments
from .shape_sampling import joint_dimensions
from .value_sampling import tensor as sample_values


def supports(target):
    return target in {'aten.mm.dtype', 'aten.bmm.dtype', 'aten.addmm.dtype',
                      'aten.baddbmm.dtype', 'aten._scaled_mm.default', 'aten._grouped_mm.default'}


def make_case(seed, target):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets']: raise ValueError('matrix target not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    packet = target.split('.')[1]
    batched = packet in {'bmm', 'baddbmm', '_grouped_mm'}
    axes = ('bmk', 'bkn', 'bmn') if batched else ('mk', 'kn', 'mn')
    storage_alignment = None
    if packet == '_grouped_mm':
        from .dtype_sampling import choose
        dtype = choose(seed, target, ('float16', 'bfloat16', 'float32'))
        # Align physical row pitches, not logical K. Include the native
        # output's padded N pitch when budgeting all three backing tensors.
        unit = 16 // torch.empty((), dtype=dtype).element_size()
        storage_alignment = {(tuple(a), d): unit for a, d in zip(axes, 'kkn')}
    dims = joint_dimensions(cfg, rng, axes, storage_alignment=storage_alignment)
    m, k, n = (dims[name] for name in 'mkn')
    batch = (dims['b'],) if batched else ()
    left, right, output = batch + (m, k), batch + (k, n), batch + (m, n)
    def tensor(shape, dtype=torch.float16):
        if math.prod(shape) > cfg['max_elem_per_tensor']: raise ValueError('matrix exceeds budget')
        return sample_values(shape, dtype=dtype, generator=gen, mode=cfg['value_dist_mode'])
    if packet == '_scaled_mm':
        def quantize_operand(shape):
            source = tensor(shape, torch.float32)
            limit = torch.finfo(torch.float8_e4m3fn).max
            peak = source.abs().amax()
            scale = torch.where(peak > 0, peak / limit, torch.ones_like(peak))
            encoded = (source / scale).clamp(-limit, limit).to(torch.float8_e4m3fn)
            return encoded, scale

        lhs, scale_a = quantize_operand(left)
        rhs, scale_b = quantize_operand((n, k))
        args = {'self': lhs, 'mat2': rhs.t(), 'scale_a': scale_a,
                'scale_b': scale_b, 'out_dtype': torch.float32}
    elif packet == '_grouped_mm':
        def operand(shape):
            x = tensor(shape, dtype)
            if k % unit == 0: return x
            backing = x.new_zeros((*shape[:-1], (k + unit - 1) // unit * unit))
            return backing[..., :k].copy_(x)
        args = {'self': operand(left), 'mat2': operand(batch + (n, k)).transpose(-1, -2),
                'out_dtype': dtype}
    elif packet in {'mm', 'bmm'}:
        args = {'self': tensor(left), 'mat2': tensor(right), 'out_dtype': torch.float32}
    else:
        args = {'self': tensor(output, torch.float32),
                'batch1' if packet == 'baddbmm' else 'mat1': tensor(left),
                'batch2' if packet == 'baddbmm' else 'mat2': tensor(right),
                'out_dtype': torch.float32}
    return graph_from_arguments(target, args)
