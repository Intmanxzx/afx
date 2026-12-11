"""Order statistics, search and data-dependent shape recipes."""
import json
from .shape_sampling import shape as sample_shape
from .schema import inspect
from .parameters import generate, ParameterContext
from .tensor_family import graph_from_arguments
from .value_sampling import tensor as sample_values
from .dtype_sampling import choose as choose_dtype, REAL, COMPLEX, INTEGER


def dtype_domain(target):
    packet = target.split('.')[1]
    if packet in {'quantile', 'nanquantile'}:
        return ('float32', 'float64')
    if packet in {'nonzero', 'nonzero_static', 'argwhere'}:
        return REAL + COMPLEX + INTEGER + ('bool',)
    if packet == 'searchsorted':
        return REAL + INTEGER
    if packet == 'isin':
        return ('float32', 'float64') + INTEGER
    return REAL + INTEGER + ('bool',)


def supports(target):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    return CURRENT_BY_TARGET[target].category == 'Sort' and target not in {'aten.sort.Tensor', 'aten.sort.int', 'aten.sort.float', 'aten.sort.bool'}


def make_case(seed, target, *, dynamic_sizes=False):
    import torch
    data = json.loads(seed.payload)
    if target not in data['targets'] or not supports(target): raise ValueError('sort not selected')
    cfg = data['sampling']; rng = seed.rng(target + '/shape')
    packet = target.split('.')[1]
    if packet in {'nonzero', 'nonzero_static', 'argwhere'}:
        # Worst case: one coordinate row per input element, rank columns.
        ranks = tuple(r for r in (1, 2, 3) if r * cfg['dim_min'] ** r <= cfg['max_elem_per_tensor'])
        rank = generate('rank', seed, target + '/rank', ParameterContext(0), candidates=ranks)
        shape = sample_shape(dict(cfg, max_elem_per_tensor=cfg['max_elem_per_tensor'] // rank), rng, rank=rank)
    else:
        shape = sample_shape(cfg, rng)
    generator = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    dtype = choose_dtype(seed, target, dtype_domain(target))
    value_shape = shape
    if dynamic_sizes and target == 'aten.searchsorted.Tensor':
        # Search boundaries are a 1-D vector, not a flattened query tensor.
        # Sample its length within the same bounds as other B input axes.
        value_shape = sample_shape(cfg, seed.rng(target + '/boundary_shape'), rank=1)
    x = sample_values(value_shape, generator=generator, dtype=dtype, mode=cfg['value_dist_mode'])
    dim = generate('axis', seed, target + '/dim', ParameterContext(len(shape)))
    def pick(name, values):
        return generate(name, seed, target + '/' + name, ParameterContext(len(shape)), candidates=values)
    # Keep ties as an explicit factor, not a hidden integer-only data profile.
    tie_mode = pick('ties', ('none', 'pairs', 'constant'))
    flat = x.flatten()
    if tie_mode == 'pairs':
        flat[1::2] = flat[0:2 * (flat.numel() // 2):2].clone()
    elif tie_mode == 'constant':
        flat[:] = flat[0].clone()
    args = {}
    packet = target.split('.')[1]
    for a in inspect(target):
        name, typ = a.name, a.type_name
        if name == 'sorted_sequence': args[name] = torch.sort(x.flatten()).values
        elif name in {'self', 'elements', 'test_elements'}: args[name] = x if 'Tensor' in typ else pick(name, (0., 1., 2.))
        elif name in {'element', 'test_element'}: args[name] = pick(name, (0., 1., 2.))
        elif name == 'q':
            q = pick('quantile', (0., .25, .5, .75, 1.))
            if 'Tensor' in typ:
                # A 1-D q prepends a quantile axis to the reduction output.
                slices = x.numel() // shape[dim]
                upper = min(cfg['dim_max'], cfg['max_elem_per_tensor'] // slices)
                if upper >= cfg['dim_min'] and pick('quantile_vector', (False, True)):
                    count = generate('quantile_count', seed, target + '/q_length', ParameterContext(len(shape)),
                                     candidates=range(cfg['dim_min'], upper + 1))
                    q = [q] + [generate('quantile', seed, target + '/q/' + str(i), ParameterContext(len(shape)),
                                        candidates=(0., .25, .5, .75, 1.)) for i in range(1, count)]
            args[name] = torch.tensor(q, dtype=dtype) if 'Tensor' in typ else q
        elif name == 'dim': args[name] = dim
        elif name == 'keepdim': args[name] = pick(name, (False, True))
        elif name == 'interpolation': args[name] = pick(name, ('linear', 'lower', 'higher', 'midpoint', 'nearest'))
        elif name == 'assume_unique': args[name] = False
        elif typ in {'bool', 'Optional[bool]'}: args[name] = pick(name, (False, True))
        elif name == 'size': args[name] = pick('output_size', (0, x.numel() // 2, x.numel()))
        elif name == 'fill_value': args[name] = -1
        elif a.has_default: args[name] = a.default
        else: raise ValueError('unbound sort argument: ' + name)
    if packet == 'searchsorted':
        side = pick('search_side', ('default', 'left', 'right'))
        args['side'] = None if side == 'default' else side
        if side != 'default':
            args['right'] = side == 'right'
        use_sorter = pick('sorter', (False, True))
        if use_sorter:
            # The permutation maps sorted positions back to original entries.
            sequence = x.flatten().clone()
            args['sorted_sequence'] = sequence
            args['sorter'] = torch.argsort(sequence, stable=True)
        if target.endswith('.Tensor'):
            args['self'] = sample_values(shape, generator=generator, dtype=dtype, mode=cfg['value_dist_mode'])
        query_mode = pick('search_queries', ('sampled', 'existing'))
        if query_mode == 'existing':
            if dynamic_sizes and target.endswith('.Tensor'):
                args['self'] = x[torch.randint(x.numel(), shape, generator=generator)]
            else:
                args['self'] = x.clone() if target.endswith('.Tensor') else x.flatten()[0].item()
    if packet == 'isin':
        # Membership is a relational input constraint, not independent draws.
        # Small exact codes avoid overflow/rounding collisions across dtypes.
        pattern = pick('membership', ('all', 'none', 'mixed', 'sampled'))
        overload = target.split('.')[2]
        if pattern == 'sampled':
            if overload == 'Tensor_Tensor':
                args['test_elements'] = sample_values(shape, generator=generator, dtype=dtype, mode=cfg['value_dist_mode'])
        elif overload == 'Tensor_Tensor':
            elements = torch.zeros_like(x)
            if pattern == 'none':
                elements.fill_(1)
            elif pattern == 'mixed':
                elements.flatten()[1::2] = 1
            args['elements'] = elements
            args['test_elements'] = torch.zeros((1,), dtype=dtype)
        elif overload == 'Tensor_Scalar':
            elements = torch.zeros_like(x)
            if pattern == 'none':
                elements.fill_(1)
            elif pattern == 'mixed':
                elements.flatten()[1::2] = 1
            args['elements'], args['test_element'] = elements, 0
        elif overload == 'Scalar_Tensor':
            # A scalar result cannot be partially true: mixed describes the
            # collection, with one matching element among nonmatches.
            tests = torch.ones_like(x)
            if pattern == 'all':
                tests.zero_()
            elif pattern == 'mixed':
                tests.flatten()[0] = 0
            args['element'], args['test_elements'] = 0, tests
    return graph_from_arguments(target, args)
