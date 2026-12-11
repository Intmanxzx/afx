"""Typed scalar/list family using nnsmith's effect-aware graph.

Values are graph inputs, not Python constants folded into operator definitions.
These fixtures exercise the actual overload; they are not tensor replacements.
"""
from .schema import inspect
from .parameters import ParameterContext, generate

SCALARS = {'int': 'int', 'float': 'float', 'bool': 'bool',
           'complex': 'complex', 'number': 'float'}

# The boxed Scalar signature is wider than many underlying math operators
# (e.g. ordered comparisons and atan2 are real). Do not infer complex
# support merely from the presence of Scalar in an overload's name.
COMPLEX_NUMBER_OPS = {'acos','acosh','add','angle','asin','asinh','atan','atanh',
                      'cos','cosh','exp','log10','mul','neg','sin','sinh','sqrt',
                      'sub','tan','tanh'}


def supports(target):
    args = inspect(target)
    return all(a.type_name in SCALARS or a.type_name.startswith('List[') and a.type_name[5:-1] in SCALARS for a in args)


def make_case(seed, target, *, dynamic_sizes=False):
    from nnsmith.stateful import StatefulGraph, Value, ValueType
    import torch
    import json
    if target not in json.loads(seed.payload)['targets']:
        raise ValueError('target must be encoded in seed')
    if not supports(target):
        raise ValueError('not a scalar family operator')
    _, packet, overload = target.split('.')
    op = getattr(getattr(torch.ops.aten, packet), overload)
    schema = op._schema
    graph = StatefulGraph()
    data, bindings, writes = [], {}, []

    def value_for(scalar_type, stream, argument):
        if scalar_type == 'bool':
            return generate('scalar', seed, stream, ParameterContext(0), candidates=(False, True))
        # Domain restrictions are mathematical family rules, not runtime
        # retries. Integers cannot sample fractions near inverse-trig poles.
        if scalar_type == 'int':
            choices = (0,) if packet == 'atanh' else (0, 1) if packet in {'asin', 'acos'} else (1, 2, 3)
            if packet == 'log' and argument == 'b':
                choices = (2, 3, 4)  # A logarithm base cannot be one.
        elif scalar_type == 'complex':
            choices = (.25+.25j, .5+.5j, 1+.5j)
        else:
            choices = (1., 1.5, 2.) if packet == 'acosh' else (.25, .5, .75)
        return generate('scalar', seed, stream, ParameterContext(0), candidates=choices)

    for index, arg in enumerate(schema.arguments):
        typ = str(arg.type)
        name = 'input_' + str(index)
        if typ.startswith('List['):
            inner = typ[5:-1]
            count = generate('list_length', seed, target + '/' + arg.name + '/length',
                             ParameterContext(0), candidates=range(0, 6))
            element_type = ValueType('scalar', SCALARS[inner])
            vt = ValueType('list', elements=(element_type,) * count, element_type=element_type)
            value = [value_for(SCALARS[inner], target + '/' + arg.name + '/' + str(i), arg.name) for i in range(count)]
            alias = name + '_container'
            graph._add_value(Value(name, vt, (alias,), alias))
            graph.inputs.append(name)
            if arg.alias_info and arg.alias_info.is_write:
                writes.append(alias)
        elif dynamic_sizes and packet == 'sort' and arg.name == 'reverse':
            # The list remains an external mutable input. A runtime predicate
            # controls its order, so the dynamic tensor genuinely affects it.
            from .shape_sampling import shape
            cfg = json.loads(seed.payload)['sampling']
            dims = shape(cfg, seed.rng(target + '/predicate_shape'), rank=1)
            value = torch.zeros(dims, dtype=torch.uint8)
            threshold = dims[0] - int(value_for('bool', target + '/reverse', 'reverse'))
            graph.add_input(name, ValueType('tensor', 'uint8', dims), (name + '_storage',))
            bindings[arg.name] = {'size_of': index, 'axis': 0, 'greater_than': threshold}
            data.append(value)
            continue
        else:
            kind = SCALARS[typ]
            if typ == 'number':
                domain = ('int','float','complex') if packet in COMPLEX_NUMBER_OPS or target == 'aten.log.Scalar' else ('int','float')
                kind = generate('scalar_kind', seed, target + '/' + arg.name + '/kind', ParameterContext(0), candidates=domain)
            vt = ValueType('scalar', kind)
            value = value_for(kind, target + '/' + arg.name, arg.name)
            graph.add_input(name, vt)
        data.append(value)
        bindings[arg.name] = {'input': index}
    outputs = []
    for index, ret in enumerate(schema.returns):
        # Type graph edges as the actual overload returns them. Apart from
        # union Scalar returns, Torch 2.9's exact pow.int_to_int overload
        # returns a Python float despite declaring int. Never cast that value
        # or wire it as an integer into the next ATen overload.
        dtype = type(op(*data)).__name__ if str(ret.type) == 'number' or target == 'aten.pow.int_to_int' else SCALARS[str(ret.type)]
        outputs.append(Value('output_' + str(index), ValueType('scalar', dtype)))
    graph.append(target, graph.inputs, outputs, attributes={'bindings': bindings}, writes=writes)
    # Mutation-only operators expose the changed input as an observable output.
    observed = tuple(v.name for v in outputs) or tuple(n for n in graph.inputs if
        not (dynamic_sizes and packet == 'sort' and graph.values[n].type.kind == 'tensor'))
    return graph, tuple(data), observed
