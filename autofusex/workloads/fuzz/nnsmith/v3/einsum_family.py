"""Seeded variadic sublist einsum; exact JIT execution plus FX frontend bridge."""
import json
from .shape_sampling import joint_dimensions
from .dtype_sampling import choose, REAL, COMPLEX
from .value_sampling import tensor
from .parameters import generate, ParameterContext


def supports(target):
    return target == 'aten.einsum.sublist'


def make_case(seed, target):
    import torch
    from nnsmith.stateful import StatefulGraph, Value
    from nnsmith.einsum_sublist import execute_exact
    from .tensor_family import value_type
    from .validation import check_generation_value
    data = json.loads(seed.payload)
    if target not in data['targets'] or not supports(target):
        raise ValueError('einsum sublist not selected')
    cfg = data['sampling']
    layouts = ('matrix', 'batch', 'outer', 'trace', 'transpose', 'reduce')
    layout = generate('einsum_layout', seed, target + '/layout', ParameterContext(2), candidates=layouts)
    operands, output = {
        'matrix': (('mk', 'kn'), 'mn'),
        'batch': (('bmk', 'bkn'), 'bmn'),
        'outer': (('m', 'n'), 'mn'),
        'trace': (('mm',), ''),
        'transpose': (('mn',), 'nm'),
        'reduce': (('mn',), 'm'),
    }[layout]
    dims = joint_dimensions(cfg, seed.rng(target + '/shape'), operands + ((output,) if output else ()))
    labels = seed.rng(target + '/labels').sample(range(52), len(dims))
    indices = dict(zip(sorted(dims), labels))
    sublists = [[indices[a] for a in axes] for axes in operands]
    out = [indices[a] for a in output]
    dtype = choose(seed, target, REAL + COMPLEX)
    generator = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    inputs = tuple(tensor(tuple(dims[a] for a in axes), dtype=dtype, generator=generator,
                          mode=cfg['value_dist_mode']) for axes in operands)
    check_generation_value(inputs)
    result = execute_exact(inputs, sublists, out)
    check_generation_value(result)
    graph = StatefulGraph()
    for i, value in enumerate(inputs):
        graph.add_input('input_' + str(i), value_type(value), ('storage_' + str(i),))
    # Unary permutations/diagonals may share storage; contractions allocate.
    # Preserve actual storage identities to permit downstream tensor reuse.
    aliases = tuple('storage_' + str(i) for i, value in enumerate(inputs)
                    if result.untyped_storage()._cdata == value.untyped_storage()._cdata)
    if not aliases:
        aliases = ('result_storage',)
    graph.append(target, graph.inputs, [Value('result', value_type(result), aliases)],
                 attributes={'sublists': sublists, 'output_sublist': out})
    return graph, inputs, ('result',)
