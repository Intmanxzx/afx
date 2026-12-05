"""Schema-bound pointwise and foreach recipes with dtype/domain refinements."""
import json
import math
from .schema import inspect
from .parameters import generate, ParameterContext
from .tensor_family import graph_from_arguments
from .shape_sampling import shape as sample_shape
from .value_sampling import tensor as sample_values

# These operations accept arbitrary finite real values without probability,
# index or special-function input-domain restrictions. Other rules retain
# explicit domain construction until their constraints are modeled.
UNRESTRICTED_VALUES = {
    'add', 'sub', 'mul', 'neg', 'abs', 'relu', 'sigmoid', 'tanh', 'silu', 'gelu',
    'sin', 'cos', 'atan', 'asinh', 'erf', 'erfc', 'sign', 'sgn', 'signbit',
    'floor', 'ceil', 'round', 'trunc', 'frac', 'square', 'clamp', 'clamp_min',
    'clamp_max', 'maximum', 'minimum', 'fmax', 'fmin', 'eq', 'ne', 'lt', 'le',
    'gt', 'ge', 'logical_and', 'logical_or', 'logical_xor', 'logical_not',
    'where', 'isfinite', 'isinf', 'isnan', 'isposinf', 'isneginf', 'isclose',
    'allclose', 'lerp', 'addcmul', 'threshold', 'leaky_relu', 'hardtanh',
    'hardsigmoid', 'hardswish', 'softplus', 'softshrink', 'hardshrink',
    'tanhshrink', 'mish', 'elu', 'selu', 'celu',
}

# Only ordinary broadcastable binary Tensor operands. Foreach has separate
# list/shape constraints, and gradients must follow their forward shape rules.
BROADCAST_BINARY = {
    'add', 'sub', 'mul', 'div', 'pow', 'atan2', 'hypot', 'remainder',
    'fmod', 'maximum', 'minimum', 'fmax', 'fmin', 'eq', 'ne', 'lt', 'le',
    'gt', 'ge', 'logical_and', 'logical_or', 'logical_xor',
    'bitwise_and', 'bitwise_or', 'bitwise_xor', 'gcd', 'lcm',
}

# The local CPU build exposes these kernels for float32/float64 only. The
# semantic dtype catalog remains broader, while direct CPU execution chooses
# a dtype with an available kernel for this family.
CPU_FLOAT64_ONLY = {
    'polar', 'glu_jvp', 'special_airy_ai', 'special_bessel_j0',
    'special_bessel_j1', 'special_bessel_y0', 'special_chebyshev_polynomial_t',
    'special_bessel_y1', 'special_erfcx',
    'special_chebyshev_polynomial_u', 'special_chebyshev_polynomial_v',
    'special_chebyshev_polynomial_w', 'special_hermite_polynomial_h',
    'special_hermite_polynomial_he', 'special_laguerre_polynomial_l',
    'special_legendre_polynomial_p', 'special_log_ndtr',
    'special_modified_bessel_i1', 'special_modified_bessel_k0',
    'special_modified_bessel_i0',
    'special_modified_bessel_k1', 'special_ndtri',
    'special_scaled_modified_bessel_k0', 'special_scaled_modified_bessel_k1',
    'special_shifted_chebyshev_polynomial_t',
    'special_shifted_chebyshev_polynomial_u', 'special_shifted_chebyshev_polynomial_v',
    'special_shifted_chebyshev_polynomial_w', 'special_spherical_bessel_j0',
    'special_zeta',
}


def supports(target):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    return CURRENT_BY_TARGET[target].category == 'Elementwise' and any('Tensor' in a.type_name for a in inspect(target))


def make_case(seed, target, *, scalar_types=(), dynamic_sizes=False):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets'] or not supports(target):
        raise ValueError('elementwise target not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    if target == 'aten.where.default':
        # Unary where returns a coordinate list, unlike ternary selection.
        # Its internal coordinate matrix can reach rank * input.numel().
        ranks = tuple(r for r in (1, 2, 3) if r * cfg['dim_min'] ** r <= cfg['max_elem_per_tensor'])
        rank = generate('rank', seed, target + '/rank', ParameterContext(0), candidates=ranks)
        shape = list(sample_shape(dict(cfg, max_elem_per_tensor=cfg['max_elem_per_tensor'] // rank), rng, rank=rank))
    else:
        shape = list(sample_shape(cfg, rng))
    rank = len(shape)
    packet = target.split('.')[1]
    base = packet.removeprefix('_foreach_')
    integer = base.startswith('bitwise') or base in {'gcd', 'lcm', '__and__', '__or__', '__xor__', '__lshift__', '__rshift__'}
    from .dtype_sampling import choose, REAL, INTEGER, COMPLEX
    if integer:
        dtype = choose(seed, target, INTEGER)
    elif base in {'imag', 'real', 'conj', '_conj'}:
        # Unlike public conj, the internal view primitive requires complex
        # storage: setting a conjugate bit on a real Tensor is invalid.
        dtype = choose(seed, target, COMPLEX if base in {'imag', '_conj'} else REAL + COMPLEX)
    elif base in CPU_FLOAT64_ONLY:
        dtype = choose(seed, target, ('float32', 'float64'))
    elif base in {'complex', 'polar'}:
        # There is no complex counterpart to bfloat16. Half remains in the
        # semantic domain even where the local CPU kernel is unavailable.
        dtype = choose(seed, target, tuple(name for name in REAL if name != 'bfloat16'))
    else:
        dtype = choose(seed, target, REAL)
    gen = torch.Generator().manual_seed(seed.rng(target + '/values').getrandbits(63))
    count = (generate('foreach_length', seed, target + '/length', ParameterContext(rank), candidates=range(1, 5))
             if packet.startswith('_foreach_') else 1)
    dim = generate('axis', seed, target + '/dim', ParameterContext(rank))
    if 'glu' in packet:
        shape = list(sample_shape(cfg, rng, rank=rank, multiples={dim % rank: 2}))
    if math.prod(shape) > cfg['max_elem_per_tensor']:
        raise ValueError('pointwise shape exceeds budget')
    def pick(name, values):
        return generate(name, seed, target + '/' + name, ParameterContext(rank), candidates=values)
    schema = inspect(target)
    # In scalar-left B graphs the sole Tensor carries the output shape. A
    # binary Tensor/Tensor broadcast policy must not collapse its only axes.
    tensor_peer = not dynamic_sizes or sum(a.type_name == 'Tensor' for a in schema) >= 2
    def tensor(name, scalar=False):
        dims = [] if scalar else list(shape)
        if (not scalar and not packet.startswith('_foreach_')
                and tensor_peer and base in BROADCAST_BINARY and name in {'other', 'exponent'}):
            pattern = generate('broadcast_pattern', seed, target + '/' + name + '/broadcast',
                               ParameterContext(rank), candidates=('same', 'scalar', 'suffix', 'singleton'))
            if pattern == 'scalar':
                dims = []
            elif pattern == 'suffix':
                suffix_rank = generate('broadcast_rank', seed, target + '/' + name + '/rank',
                                       ParameterContext(rank), candidates=range(1, rank + 1))
                dims = dims[-suffix_rank:]
            elif pattern == 'singleton':
                axis = generate('broadcast_axis', seed, target + '/' + name + '/axis',
                                ParameterContext(rank), candidates=range(rank))
                dims[axis] = 1
        if 'glu' in packet and name in {'grad_output', 'grad_glu', 'dgrad_glu', 'glu'}:
            dims[dim] //= 2
        # Conservative finite mathematical domains. Broader edge/nonfinite
        # distributions remain independently testable, not execution retries.
        if name in {'mask', 'condition'}:
            if target == 'aten.where.default':
                mode = pick('mask_pattern', ('random', 'all_false', 'all_true'))
                if mode != 'random':
                    return torch.full(dims, mode == 'all_true', dtype=torch.bool)
            return torch.rand(dims, generator=gen) > .5
        if integer:
            return torch.randint(1, 4, dims, generator=gen, dtype=dtype)
        if name == 'n' or base == 'ldexp' and name == 'other':
            return torch.randint(1, 4, dims, generator=gen, dtype=torch.int64)
        if base in UNRESTRICTED_VALUES and name not in {'min', 'max', 'min_val', 'max_val'}:
            return sample_values(dims, generator=gen, dtype=dtype, mode=cfg['value_dist_mode'])
        value = torch.rand(dims, generator=gen, dtype=dtype) * .5 + .25
        if base in {'acosh', 'mvlgamma', 'special_zeta'}: value = value + 2
        if name in {'min', 'min_val'}: value = -value
        return value
    arguments = {}
    for a in schema:
        name, typ = a.name, a.type_name
        if 'Tensor' in typ:
            if typ.startswith('List['):
                arguments[name] = [tensor(name) for _ in range(count)]
            elif packet.startswith('_foreach_') and name == 'scalars':
                arguments[name] = torch.tensor([generate('scalar', seed, target + '/scalar/' + str(i), ParameterContext(rank), candidates=(.5, 1., 2.)) for i in range(count)], dtype=dtype)
            else:
                scalar = name == 'value' or packet.startswith('_foreach_') and target.endswith('.Tensor') and name == 'other'
                arguments[name] = tensor(name, scalar)
        elif name == 'dim': arguments[name] = dim
        elif name == 'approximate': arguments[name] = pick(name, ('none', 'tanh'))
        elif name == 'rounding_mode': arguments[name] = pick(name, (None, 'trunc', 'floor'))
        elif name in {'min', 'min_val'}: arguments[name] = pick(name, (-2, -1, 0))
        elif name in {'max', 'max_val'}: arguments[name] = pick(name, (1, 2, 3))
        elif name == 'lower': arguments[name] = pick(name, (.01, .1))
        elif name == 'upper': arguments[name] = pick(name, (.2, .3))
        elif name in {'training', 'is_result'}: arguments[name] = pick(name, (False, True))
        elif name in {'p', 'n'}: arguments[name] = pick(name, (1, 2, 3))
        elif name == 'decimals': arguments[name] = pick(name, (-2, -1, 0, 1, 2))
        elif name in {'eps', 'rtol', 'atol'}: arguments[name] = pick(name, (1e-5, 1e-3, .01))
        elif base == 'special_zeta' and typ in {'number', 'float'}:
            # Hurwitz zeta requires s > 1 and q > 0 for the real finite
            # domain. Generic scalars (.5, 1, 2) include a pole at s=1.
            arguments[name] = pick(name, (1.5, 2., 3.) if name == 'self' else (.5, 1., 2.))
        elif typ == 'bool': arguments[name] = pick(name, (False, True))
        elif typ in {'number', 'float', 'Optional[number]', 'Optional[float]'}:
            arguments[name] = pick(name, (1, 2, 3) if integer else (.5, 1., 2.))
        elif typ == 'List[number]':
            arguments[name] = [generate(name, seed, target + '/' + name + '/' + str(i), ParameterContext(rank), candidates=(.5, 1., 2.)) for i in range(count)]
        elif a.has_default: arguments[name] = a.default
        else: raise ValueError('missing pointwise parameter: ' + name + ': ' + typ)
    # Promote only numeric data operands with a compatible upstream value.
    # Axes, alpha, flags and other attributes retain their literal domains.
    if target == 'aten.mul.Scalar' and scalar_types:
        # Scalar is a union in the schema. Infer the fragment's result dtype
        # with an operand of the selected producer type before composing it.
        # In particular, multiplying a real tensor by complex promotes it.
        kinds = tuple(k for k in ('bool', 'int', 'float', 'complex') if k in scalar_types)
        if kinds:
            kind = pick('scalar_operand_type', kinds)
            arguments['other'] = {'bool': bool, 'int': int, 'float': float,
                                  'complex': complex}[kind](arguments['other'])
    operands = {name for name in ('self', 'other', 'exponent')
                if name in arguments and type(arguments[name]).__name__ in scalar_types
                and type(arguments[name]) in (bool, int, float, complex)}
    if packet == 'elu_backward':
        # The final operand is either the preactivation or the actual ELU
        # output for these parameters, not an arbitrary negative number.
        x = sample_values(shape, generator=gen, dtype=dtype, mode=cfg['value_dist_mode'])
        arguments['self_or_result'] = (torch.ops.aten.elu.default(x, arguments['alpha'], arguments['scale'],
                                       arguments['input_scale']) if arguments['is_result'] else x)
    if packet == 'rrelu':
        arguments['self'] = sample_values(shape, generator=gen, dtype=dtype, mode=cfg['value_dist_mode'])
    if packet == 'rrelu' and arguments['training']:
        # Shape/type inference calls the real op. Do not advance the caller's
        # CPU RNG or let unrelated random draws affect inference.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed.rng('execution/cpu').getrandbits(63))
            return graph_from_arguments(target, arguments, scalar_operands=operands)
    return graph_from_arguments(target, arguments, scalar_operands=operands)
