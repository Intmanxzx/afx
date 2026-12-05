"""Factories, graph RNG nodes, conversions and scalar extraction."""
import json
from .value_sampling import tensor as sample_values
from .shape_sampling import shape as sample_shape
from .parameters import generate, ParameterContext
from .tensor_family import graph_from_arguments
from .dtype_sampling import choose as choose_dtype, REAL, COMPLEX, INTEGER

PACKETS = {'rand', 'randn', 'rand_like', 'randint', 'native_dropout', '_fused_dropout',
           'arange', 'ones', 'zeros', 'copy', 'to', '_to_copy', 'Bool', 'Float',
           'Int', 'FloatImplicit', 'IntImplicit', '_add_relu'}

SCALAR_EXTRACTIONS = {'aten.Bool.Tensor', 'aten.Float.Tensor', 'aten.Int.Tensor',
                      'aten.FloatImplicit.default', 'aten.IntImplicit.default'}


def supports(target):
    packet = target.split('.')[1]
    return packet in PACKETS or packet.startswith('_cast_')


def make_case(seed, target, *, dynamic_sizes=False):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets'] or not supports(target): raise ValueError('factory not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    packet, overload = target.split('.')[1:]
    vector_input = dynamic_sizes and target in SCALAR_EXTRACTIONS
    shape = sample_shape(cfg, rng, rank=1 if packet == 'arange' or vector_input else None)
    generator = torch.Generator().manual_seed(seed.rng(target + '/input').getrandbits(63))
    domain = REAL
    if packet in {'rand', 'randn', 'rand_like'}:
        domain = REAL + COMPLEX
    elif packet in {'ones', 'zeros', 'copy', 'to', '_to_copy'} or packet.startswith('_cast_'):
        domain = REAL + COMPLEX + INTEGER + ('bool',)
    elif packet == 'arange':
        domain = REAL + INTEGER
    elif packet == 'randint':
        domain = REAL + INTEGER
    dtype = choose_dtype(seed, target, domain)
    def values(dims):
        return sample_values(dims, generator=generator, dtype=dtype, mode=cfg['value_dist_mode'])
    x = values(shape)
    if vector_input:
        if packet.startswith('Int'):
            x = sample_values(shape, generator=generator, dtype=torch.int64, mode=cfg['value_dist_mode'])
        # Scalar conversions require one element. Index a real dynamic input
        # rather than varying the rank-zero tensor or adding an unused input.
        index = generate('scalar_index', seed, target + '/index', ParameterContext(1), candidates=(0,-1))
        graph, inputs, (scalar,) = graph_from_arguments('aten.select.int', {'self': x, 'dim': 0, 'index': index})
        conversion, _, outputs = graph_from_arguments(target, {'a': x[index]})
        names = graph.extend(conversion, 'convert_', {conversion.inputs[0]: scalar})
        return graph, inputs, tuple(names[name] for name in outputs)
    def pick(name, choices):
        return generate(name, seed, target + '/' + name, ParameterContext(len(shape)), candidates=choices)
    args = {}
    if packet in {'rand', 'randn', 'randint', 'ones', 'zeros'}:
        args.update(size=shape, dtype=dtype)
        if packet == 'randint': args['high'] = pick('high', (2, 8, 16))
    elif packet == 'arange':
        start = pick('start', (-2, 0, 2)) if overload != 'default' else 0
        steps = (-2., -1., -.5, .5, 1., 2.) if dtype.is_floating_point else (-2, -1, 1, 2)
        step = pick('step_size', steps) if overload == 'start_step' else 1
        args.update(end=start + shape[0] * step, dtype=dtype)
        if overload != 'default': args['start'] = start
        if overload == 'start_step': args['step'] = step
    elif packet in {'native_dropout', '_fused_dropout'}:
        args = {'input' if packet == 'native_dropout' else 'self': x, 'p': pick('dropout_p', (0., .25, .5, 1.))}
        if packet == 'native_dropout': args['train'] = pick('training', (False, True))
    elif packet in {'Bool', 'Float', 'Int', 'FloatImplicit', 'IntImplicit'}:
        args['a'] = torch.tensor(pick('scalar', (1, 2, 3)), dtype=torch.int64 if packet.startswith('Int') else dtype)
    elif packet == '_add_relu':
        args = {'self': x, 'other': values(shape) if overload == 'Tensor' else pick('scalar', (-1., .5, 2.)), 'alpha': pick('alpha', (.5, 1., 2.))}
    else:
        args['self'] = x
        if packet == 'copy': args['src'] = values(shape)
        if packet in {'to', '_to_copy'}: args['dtype'] = pick('dtype', (torch.float16, torch.float32, torch.int32, torch.int64, torch.bool))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed.rng('execution/cpu').getrandbits(63))
        return graph_from_arguments(target, args, shape_sources={'size': x} if dynamic_sizes and 'size' in args else None,
                                    extent_sources={'end': (x, 0, step, start)} if dynamic_sizes and packet == 'arange' else None)
