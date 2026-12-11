"""Normalization, running-state and explicit backward formula recipes."""
import json
from .dtype_sampling import choose as choose_dtype, REAL
from .value_sampling import tensor as sample_values
from .shape_sampling import shape as sample_shape
from .parameters import generate, ParameterContext
from .schema import inspect
from .tensor_family import graph_from_arguments


def supports(target):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    return (CURRENT_BY_TARGET[target].category in {'Norm', 'Backward'}
            and target != 'aten.quantized_batch_norm.default') or target == 'aten._fused_rms_norm.default'


def make_case(seed, target, *, dynamic_sizes=False):
    import torch
    config = json.loads(seed.payload)
    if target not in config['targets'] or not supports(target): raise ValueError('norm not selected')
    cfg = config['sampling']; rng = seed.rng(target + '/shape')
    packet = target.split('.')[1]
    def pick(name, values):
        return generate(name, seed, target + '/' + name, ParameterContext(3), candidates=values)
    normalized_rank = (pick('normalized_rank', (1, 2, 3))
                       if 'layer_norm' in packet or 'rms_norm' in packet else None)
    # A literal normalized_shape fixes the suffix. Keep a free batch axis
    # for B even when the selected suffix spans three dimensions.
    shape = sample_shape(cfg, rng, rank=4 if dynamic_sizes and normalized_rank == 3 else 3)
    training_packets = {'_native_batch_norm_legit', '_native_batch_norm_legit_functional',
                        '_batch_norm_with_update', '_batch_norm_with_update_functional'}
    if packet in training_packets | {'batch_norm_update_stats'} and shape[0] * shape[2] == 1:
        # Reserve two values per channel before sampling the channel count.
        axis = rng.choice((0, 2))
        shape = sample_shape(cfg, rng, rank=3, multiples={axis: 2})
    dtype = choose_dtype(seed, target, REAL)
    gen = torch.Generator().manual_seed(seed.rng(target + '/values').getrandbits(63))
    x = sample_values(shape, dtype=dtype, generator=gen, mode=cfg['value_dist_mode'])
    eps = pick('eps', (1e-5, 1e-3, .01))
    channel = shape[1]
    weight = torch.ones(channel, dtype=dtype); bias = torch.zeros(channel, dtype=dtype)
    mean = torch.zeros(channel, dtype=dtype); variance = torch.ones(channel, dtype=dtype)
    args = {}
    if packet in {'norm', 'renorm', 'norm_except_dim', '_weight_norm', '_weight_norm_interface'}:
        dim = generate('axis', seed, target + '/dim', ParameterContext(3))
        args = {'self': x, 'v': x, 'p': pick('p', (1, 2, 3)), 'pow': 2,
                'dim': dim, 'maxnorm': pick('maxnorm', (.5, 1., 2.)), 'keepdim': pick('keepdim', (False, True)), 'dtype': dtype}
        if packet == 'norm':
            args['dim'] = generate('axes', seed, target + '/dims', ParameterContext(3))
        if packet.startswith('_weight_norm'):
            dim %= 3; args['dim'] = dim
            if packet == '_weight_norm_interface':
                dim = pick('weight_norm_dim', (0, 2)); args['dim'] = dim
            gshape = [1, 1, 1]; gshape[dim] = shape[dim]
            args['g'] = torch.ones(gshape, dtype=dtype)
    elif 'layer_norm' in packet or 'rms_norm' in packet:
        normalized = list(shape[-normalized_rank:])
        weight = torch.ones(normalized, dtype=dtype); bias = torch.zeros(normalized, dtype=dtype)
        args = {'input': x, 'normalized_shape': normalized, 'weight': weight, 'bias': bias, 'eps': eps}
        if 'backward' in packet:
            grad = sample_values(shape, dtype=dtype, generator=gen, mode=cfg['value_dist_mode'])
            if 'layer_norm' in packet:
                _, mu, rstd = torch.ops.aten.native_layer_norm.default(x, normalized, weight, bias, eps)
                args.update(grad_out=grad, mean=mu, rstd=rstd, output_mask=[True, True, True])
            else:
                rstd = torch.rsqrt(x.square().mean(tuple(range(-normalized_rank, 0)), keepdim=True) + eps)
                args.update(grad_out=grad, rstd=rstd, output_mask=[True, True])
    elif 'group_norm' in packet:
        groups = pick('groups', tuple(i for i in range(1, channel + 1) if channel % i == 0))
        args = {'input': x, 'num_groups': groups, 'group': groups, 'weight': weight, 'bias': bias,
                'eps': eps, 'N': shape[0], 'C': channel, 'HxW': shape[2], 'cudnn_enabled': False}
    elif packet == '_softmax_backward_data':
        dim = generate('axis', seed, target + '/dim', ParameterContext(3))
        args = {'grad_output': sample_values(shape, dtype=dtype, generator=gen, mode=cfg['value_dist_mode']),
                'output': x.softmax(dim), 'dim': dim, 'input_dtype': dtype}
    else:
        # The mutable schema variants explicitly test training statistics.
        # Unannotated training mutations are conservatively kept in inference
        # until their effect rules are separately declared.
        training = packet in training_packets
        args = {'input': x, 'weight': weight, 'bias': bias, 'running_mean': mean,
                'running_var': variance, 'training': training, 'momentum': pick('momentum', (.01, .1, .5)),
                'eps': eps, 'cudnn_enabled': False, 'use_input_stats': False,
                'mean': mean, 'invstd': variance, 'count': shape[0] * shape[2],
                'counts': torch.tensor([shape[0] * shape[2]], dtype=dtype)}
        if packet == 'native_batch_norm_backward':
            args.update(grad_out=sample_values(shape, dtype=dtype, generator=gen, mode=cfg['value_dist_mode']), train=False,
                        save_mean=mean, save_invstd=variance, output_mask=[True, True, True])
    if 'output_mask' in args:
        args['output_mask'] = [generate('gradient_output', seed, target + '/gradient_output/' + str(i),
                                       ParameterContext(3), candidates=(False, True))
                               for i in range(len(args['output_mask']))]
    schema_args = inspect(target)
    args = {a.name: args[a.name] for a in schema_args if a.name in args}
    result = graph_from_arguments(target, args, allow_mutation=True)
    if dynamic_sizes and packet == 'native_group_norm':
        # Rank-three recipe: HxW is exactly the sole spatial extent.
        bindings = result[0].nodes[0].attributes['bindings']
        for axis, key in enumerate(('N', 'C', 'HxW')):
            bindings[key] = {'size_of': bindings['input']['input'], 'axis': axis}
    return result
