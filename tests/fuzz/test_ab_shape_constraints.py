from types import SimpleNamespace


def test_broadcast_equality_propagates_through_intermediate_not_equal_sizes():
    import torch
    from nnsmith.stateful import StatefulGraph, Value, ValueType
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    graph = StatefulGraph()
    for name, shape in [('a', (4, 8, 8)), ('b', (8,)), ('c', (8, 8)), ('unrelated', (8,))]:
        graph.add_input(name, ValueType('tensor', 'float32', shape))
    graph.append('aten.add.Tensor', ('a', 'b'), (Value('middle', ValueType('tensor', 'float32', (4, 8, 8))),))
    graph.append('aten.mul.Tensor', ('middle', 'c'), (Value('out', ValueType('tensor', 'float32', (4, 8, 8))),))
    inputs = tuple(torch.ones(graph.values[name].type.shape) for name in graph.inputs)
    a, b, c, unrelated = map(id, inputs)
    groups = broadcast_groups(graph, inputs)
    assert close_axes({(b, 0)}, set(), groups) == {(a, 2), (b, 0), (c, 1)}
    assert close_axes({(b, 0)}, {(c, 1)}, groups) == set()
    assert close_axes({(unrelated, 0)}, set(), groups) == {(unrelated, 0)}


def test_fixed_axis_blocks_transitive_shared_object_components():
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import close_axes
    assert close_axes({1}, {3}, ({1, 2}, {2, 3})) == set()


def test_broadcast_constraints_cross_unary_activation():
    import torch
    from nnsmith.stateful import StatefulGraph, Value, ValueType
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    graph = StatefulGraph()
    graph.add_input('a', ValueType('tensor', 'float32', (4, 8)))
    graph.add_input('b', ValueType('tensor', 'float32', (8,)))
    graph.append('aten.relu.default', ('a',), (Value('relu', ValueType('tensor', 'float32', (4, 8))),))
    graph.append('aten.add.Tensor', ('relu', 'b'), (Value('out', ValueType('tensor', 'float32', (4, 8))),))
    a, b = torch.ones(4, 8), torch.ones(8)
    assert close_axes({(id(b), 0)}, set(), broadcast_groups(graph, (a, b))) == {(id(a), 1), (id(b), 0)}


def test_equal_shaped_transpose_does_not_imply_axis_identity():
    import torch
    from nnsmith.stateful import StatefulGraph, Value, ValueType
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    graph = StatefulGraph()
    graph.add_input('a', ValueType('tensor', 'float32', (8, 8)))
    graph.add_input('b', ValueType('tensor', 'float32', (8,)))
    graph.append('aten.transpose.int', ('a',), (Value('transposed', ValueType('tensor', 'float32', (8, 8))),))
    graph.append('aten.add.Tensor', ('transposed', 'b'), (Value('out', ValueType('tensor', 'float32', (8, 8))),))
    a, b = torch.ones(8, 8), torch.ones(8)
    assert close_axes({(id(b), 0)}, set(), broadcast_groups(graph, (a, b))) == {(id(b), 0)}


def test_broadcast_tracks_permuted_axis_even_when_extents_match():
    import torch
    from nnsmith.stateful import StatefulGraph, Value, ValueType
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    for target, literals in [('aten.transpose.int', {'dim0': -1, 'dim1': 0}),
                             ('aten.permute.default', {'dims': [-1, 0]}), ('aten.t.default', {})]:
        graph = StatefulGraph()
        matrix = ValueType('tensor', 'float32', (8, 8))
        graph.add_input('a', matrix)
        graph.add_input('b', ValueType('tensor', 'float32', (8,)))
        graph.append(target, ('a',), (Value('view', matrix),), attributes={
            'bindings': {name: {'literal': value} for name, value in literals.items()}})
        graph.append('aten.add.Tensor', ('view', 'b'), (Value('out', matrix),))
        a, b = torch.ones(8, 8), torch.ones(8)
        assert close_axes({(id(b), 0)}, set(), broadcast_groups(graph, (a, b))) == {(id(b), 0), (id(a), 0)}
