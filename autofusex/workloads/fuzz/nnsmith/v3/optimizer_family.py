"""Functional optimizer overloads with matched parameter/state lists."""
import json
from .dtype_sampling import choose as choose_dtype, REAL
from .shape_sampling import shape as sample_shape
from .schema import inspect
from .parameters import generate, ParameterContext
from .tensor_family import graph_from_arguments
from .value_sampling import tensor as sample_values


def supports(target):
    return target.split('.')[1] in {'_fused_adagrad', '_fused_adam', '_fused_adamw', '_fused_sgd'}


def make_case(seed, target):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets']: raise ValueError('optimizer not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    shape = sample_shape(cfg, rng, rank=2)
    count = generate('optimizer_length', seed, target + '/length', ParameterContext(2), candidates=(1, 2, 3))
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    # A seed defines the semantic domain, not a local CPU kernel allowlist.
    # Low-precision nonfinite results and replay mismatches belong in audit.
    dtype = choose_dtype(seed, target, REAL)
    def pick(name, choices): return generate(name, seed, target + '/' + name, ParameterContext(2), candidates=choices)
    args = {}
    for a in inspect(target):
        name, typ = a.name, a.type_name
        if name == 'state_steps':
            args[name] = [torch.tensor(float(generate('optimizer_step', seed, f'{target}/step/{i}',
                          ParameterContext(0), candidates=(1, 2, 8, 64))), dtype=torch.float32)
                          for i in range(count)]
        elif typ == 'List[Tensor]':
            args[name] = [sample_values(shape, generator=gen, dtype=dtype,
                                        mode=cfg['value_dist_mode'], weight=name == 'self')
                          for _ in range(count)]
            if name in {'state_sums', 'exp_avg_sqs', 'max_exp_avg_sqs'}:
                args[name] = [value.abs() for value in args[name]]
        elif name == 'lr':
            value = pick('lr', (.001, .01, .1))
            args[name] = torch.tensor(value) if typ == 'Tensor' else value
        elif name == 'eps': args[name] = pick('eps', (1e-6, 1e-4))
        elif name in {'beta1', 'beta2'}: args[name] = pick(name, (.9, .99))
        elif name in {'weight_decay', 'lr_decay', 'dampening'}: args[name] = pick(name, (0., .01))
        elif name == 'momentum': args[name] = pick(name, (0., .1, .9))
        elif name == 'amsgrad': args[name] = pick(name, (False, True))
        elif name in {'nesterov', 'is_first_step'}: args[name] = pick(name, (False, True))
        elif typ == 'bool': args[name] = pick(name, (False, True))
        elif a.has_default: args[name] = a.default
        else: raise ValueError('unbound optimizer parameter: ' + name)
    # The fused AMP contract uses scalar float tensors, not Python literals.
    if pick('optimizer_amp', (False, True)):
        args['grad_scale'] = torch.tensor(pick('grad_scale', (1., 2., 16., 256.)), dtype=torch.float32)
        args['found_inf'] = torch.tensor(float(pick('found_inf', (False, True))), dtype=torch.float32)
    if args.get('amsgrad') is False: args['max_exp_avg_sqs'] = []
    elif args.get('amsgrad') is True:
        args['max_exp_avg_sqs'] = [torch.maximum(current, maximum) for current, maximum
                                   in zip(args['exp_avg_sqs'], args['max_exp_avg_sqs'])]
    if args.get('momentum') == 0:
        args['momentum_buffer_list'] = []
        # No momentum state is created or consumed in plain SGD.
        args['is_first_step'] = False
        args['nesterov'] = False
    elif args.get('nesterov'):
        # Match torch.optim.SGD's legal Nesterov domain: positive momentum,
        # zero dampening. Retain seeded nesterov rather than discarding it.
        args['dampening'] = 0.

    return graph_from_arguments(target, args)
