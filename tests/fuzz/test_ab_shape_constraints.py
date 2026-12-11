from types import SimpleNamespace
import pytest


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


def test_split_cat_propagates_unchanged_axes_through_tensor_list():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    a, b = torch.ones(4, 8), torch.ones(8)
    graph, inputs, split = graph_from_arguments('aten.split.Tensor', {'self': a, 'split_size': 2, 'dim': -2})
    cat, _, joined = graph_from_arguments('aten.cat.default', {'tensors': list(a.split(2)), 'dim': 0})
    names = graph.extend(cat, 'cat_', {cat.inputs[0]: split[0]})
    add, _, _ = graph_from_arguments('aten.add.Tensor', {'self': a, 'other': b})
    graph.extend(add, 'add_', {add.inputs[0]: names[joined[0]]})
    groups = broadcast_groups(graph, (*inputs, b))
    assert close_axes({(id(b), 0)}, set(), groups) == {(id(b), 0), (id(a), 1)}


def test_stack_broadcast_tracks_input_list_axes_after_insertion():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    a, b, bias = torch.ones(4, 8), torch.ones(4, 8), torch.ones(8, 2)
    graph, inputs, outputs = graph_from_arguments('aten.stack.default', {'tensors': [a, b], 'dim': -1})
    add, _, _ = graph_from_arguments('aten.add.Tensor', {'self': torch.stack([a, b], -1), 'other': bias})
    graph.extend(add, 'add_', {add.inputs[0]: outputs[0]})
    groups = broadcast_groups(graph, (*inputs, bias))
    assert close_axes({(id(bias), 0)}, set(), groups) == {(id(a), 1), (id(b), 1), (id(bias), 0)}
    assert close_axes({(id(bias), 1)}, set(), groups) == {(id(bias), 1)}


def test_dynamic_cat_bias_tracks_sum_of_odd_lengths():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import GeneratedGraph
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    parts = [torch.arange(5.), torch.arange(7.)]
    bias = torch.arange(12.)
    graph, inputs, outputs = graph_from_arguments('aten.cat.default', {'tensors': parts, 'dim': -1})
    add, _, _ = graph_from_arguments('aten.add.Tensor', {'self': torch.cat(parts), 'other': bias})
    names = graph.extend(add, 'add_', {add.inputs[0]: outputs[0]})
    seed = ABSeed.create(1, dynamic=True, sampling=SamplingConfig(dim_min=1, dim_max=12,
                         max_elem_per_tensor=128), targets=['aten.cat.default', 'aten.add.Tensor'])
    case = GeneratedGraph(seed, graph, (*inputs, bias), (names[add.nodes[0].outputs[0]],), 1)
    samples = variants(case)
    assert len(samples) == 3
    for parts, bias in samples:
        assert sum(part.numel() for part in parts) == bias.numel()
        actual, = case.materialize()(parts, bias)
        torch.testing.assert_close(actual, torch.cat(parts) + bias)


def test_matrix_axes_propagate_contraction_and_output_extents():
    import torch
    from nnsmith.stateful import StatefulGraph, Value, ValueType
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import axis_constraints, close_axes
    graph = StatefulGraph()
    graph.add_input('left', ValueType('tensor', 'float32', (4, 6)))
    graph.add_input('right', ValueType('tensor', 'float32', (6, 8)))
    graph.append('aten.mm.default', ('left', 'right'),
                 (Value('out', ValueType('tensor', 'float32', (4, 8))),))
    left, right = torch.ones(4, 6), torch.ones(6, 8)
    groups, _ = axis_constraints(graph, (left, right))
    assert close_axes({(id(left), 1)}, set(), groups) == {(id(left), 1), (id(right), 0)}


def test_batched_matrix_axes_propagate_batch_and_contraction():
    import torch
    from nnsmith.stateful import StatefulGraph, Value, ValueType
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import axis_constraints, close_axes
    graph = StatefulGraph()
    for name, shape in [('left', (3, 4, 6)), ('right', (3, 6, 8))]:
        graph.add_input(name, ValueType('tensor', 'float32', shape))
    graph.append('aten.bmm.default', ('left', 'right'),
                 (Value('out', ValueType('tensor', 'float32', (3, 4, 8))),))
    left, right = torch.ones(3, 4, 6), torch.ones(3, 6, 8)
    groups, _ = axis_constraints(graph, (left, right))
    assert close_axes({(id(left), 0)}, set(), groups) == {(id(left), 0), (id(right), 0)}
    assert close_axes({(id(left), 2)}, set(), groups) == {(id(left), 2), (id(right), 1)}


def test_linear_square_weight_distinguishes_input_and_output_features():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    x, w, bias = torch.ones(8, 8), torch.ones(8, 8), torch.ones(8)
    graph, inputs, _ = graph_from_arguments('aten.linear.default', {'input': x, 'weight': w, 'bias': bias})
    groups = broadcast_groups(graph, inputs)
    assert close_axes({(id(x), 1)}, set(), groups) == {(id(x), 1), (id(w), 1)}
    assert close_axes({(id(bias), 0)}, set(), groups) == {(id(bias), 0), (id(w), 0)}


def test_literal_split_sections_pin_only_partition_axis_through_relu():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import dynamic_axis_constraints
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import GeneratedGraph
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    x = torch.ones(4, 4)
    for target, key, size in [('aten.split.sizes', 'split_size', [1, 0, 3]),
                              ('aten.split_with_sizes.default', 'split_sizes', [1, 3]),
                              ('aten.split.Tensor', 'split_size', 2)]:
        graph, inputs, relu = graph_from_arguments('aten.relu.default', {'self': x})
        split, _, outputs = graph_from_arguments(target, {'self': x, key: size, 'dim': -1})
        names = graph.extend(split, 'split_', {split.inputs[0]: relu[0]})
        pinned = dynamic_axis_constraints(graph, inputs)[2]
        if isinstance(size, int):
            assert not pinned
            continue
        assert pinned == {(id(x), 1)}
        seed = ABSeed.create(7, dynamic=True, sampling=SamplingConfig(dim_max=16, dynamic_variants=2))
        case = GeneratedGraph(seed, graph, inputs, (names[outputs[0]],), 1)
        base, changed = variants(case)
        assert changed[0].shape[0] != base[0].shape[0] and changed[0].shape[1] == 4
        assert [v.shape[-1] for v in case.materialize()(*changed)[0]] == size


def test_single_node_b_split_has_free_axis_for_literal_sections():
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    sampling = SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=512,
                              max_nodes=1, dynamic_variants=2, value_dist_mode='uniform')
    seed = ABSeed.create(0, dynamic=True, sampling=sampling, targets=['aten.split.default'])
    case = generate(str(seed))
    bindings = case.graph.nodes[0].attributes['bindings']
    axis = bindings['dim']['literal']
    shapes = [tuple(x.shape) for x, in case.shape_samples]
    assert len(set(shapes)) == 2
    assert all(s[axis] == sum(bindings['split_sizes']['literal']) for s in shapes)


def test_dynamic_view_and_expand_use_runtime_sizes_only_for_b():
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=512, max_nodes=1,
                         dynamic_variants=2, value_dist_mode='uniform')
    for target, arg in [('aten.reshape.default', 'shape'), ('aten.expand.default', 'size')]:
        for dynamic in (False, True):
            case = generate(ABSeed.create(0, dynamic=dynamic, sampling=cfg, targets=[target]))
            size = case.graph.nodes[0].attributes['bindings'][arg]['literal']
            assert (-1 in size) == dynamic
            for x, in case.shape_samples:
                y, = case.materialize()(x)
                if arg == 'shape':
                    assert y.numel() == x.numel() and 1 in y.shape
                else:
                    assert tuple(y.shape) == (size[0], *x.shape)


def test_dim_reductions_propagate_only_surviving_axes_to_broadcast_consumers():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import GeneratedGraph
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    seed = ABSeed.create(1, dynamic=True, sampling=SamplingConfig(dim_min=1, dim_max=16, max_elem_per_tensor=4096))
    x = torch.ones(4, 4, 4)
    for keep in (False, True):
        for target, dim in [('aten.sum.dim_IntList', [0, -2]), ('aten.max.dim', -2)]:
            op = torch.ops.aten.sum.dim_IntList if isinstance(dim, list) else torch.ops.aten.max.dim
            def reduce(v):
                result = op(v, dim, keep)
                return result if isinstance(dim, list) else result[1]
            graph, inputs, outputs = graph_from_arguments(target, {'self': x, 'dim': dim, 'keepdim': keep})
            part = reduce(x)
            bias = torch.ones_like(part)
            add, _, observed = graph_from_arguments('aten.add.Tensor', {'self': part, 'other': bias})
            names = graph.extend(add, 'sum_', {add.inputs[0]: outputs[-1]})
            actual_inputs = (*inputs, bias)
            groups = broadcast_groups(graph, actual_inputs)
            assert close_axes({(id(bias), bias.ndim-1)}, set(), groups) == {(id(x), 2), (id(bias), bias.ndim-1)}
            assert close_axes({(id(x), 1)}, set(), groups) == {(id(x), 1)}
            case = GeneratedGraph(seed, graph, actual_inputs, (names[observed[0]],), 1)
            samples = variants(case)
            assert len({tuple(v.shape) for v, _ in samples}) == 3
            for v, b in samples:
                torch.testing.assert_close(case.materialize()(v, b)[0], reduce(v) + b)


def test_view_as_dynamic_carrier_and_storage_alias():
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_nodes=1, max_elem_per_tensor=512, dynamic_variants=2)
    for target in ('aten.view_as.default', 'aten.reshape_as.default'):
        case = generate(ABSeed.create(0, dynamic=True, sampling=cfg, targets=[target]))
        assert len({tuple(x.shape) for x, _ in case.shape_samples}) == 2
        for x, other in case.shape_samples:
            result, = case.materialize()(x, other)
            assert tuple(other.shape) == tuple(reversed(x.shape)) == tuple(result.shape)
            assert result.untyped_storage()._cdata == x.untyped_storage()._cdata
            assert other.untyped_storage()._cdata != x.untyped_storage()._cdata


def test_embedding_dynamic_indices_and_width_map_to_result_axes():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.shape_constraints import broadcast_groups, close_axes
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=512, max_nodes=1, dynamic_variants=2)
    case = generate(ABSeed.create(0, dynamic=True, sampling=cfg, targets=['aten.embedding.default']))
    for w, idx in case.shape_samples:
        assert cfg.dim_min <= idx.numel() <= cfg.dim_max
        torch.testing.assert_close(case.materialize()(w, idx)[0], w[idx])
    # A rank-two lookup has (query_batch, query_length, embedding_width),
    # not a leading vocabulary axis, even if the extents happen to match.
    w, idx = torch.randn(4, 4), torch.zeros((4, 4), dtype=torch.long)
    g, _, out = graph_from_arguments('aten.embedding.default', {'weight': w, 'indices': idx})
    bias = torch.zeros(4, 4, 4)
    add, _, _ = graph_from_arguments('aten.add.Tensor', {'self': w[idx], 'other': bias})
    g.extend(add, 'add_', {add.inputs[0]: out[0]})
    groups = broadcast_groups(g, (w, idx, bias))
    for axis, source in enumerate(((idx, 0), (idx, 1), (w, 1))):
        assert close_axes({(id(bias), axis)}, set(), groups) == {(id(bias), axis), (id(source[0]), source[1])}


def test_one_hot_dynamic_variants_fit_class_expansion_at_boundary():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    # Budget permits at most 3 input elements with 4 classes: to vary
    # from extent 2 the generator must add one, not double the extent.
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=12,
                         max_nodes=1, dynamic_variants=2, dtype_mode='all')
    seed = ABSeed.create(0, dynamic=True, targets=['aten.one_hot.default'], sampling=cfg,
                         distributions={'num_classes': Distribution('categorical', weights=(0,0,0,1))})
    case = generate(seed)
    assert {tuple(x.shape) for x, in case.shape_samples} == {(2,), (3,)}
    for x, in case.shape_samples:
        y, = case.materialize()(x)
        assert y.shape == (*x.shape, 4) and y.numel() <= 12
        torch.testing.assert_close(y.argmax(-1), x)
        torch.testing.assert_close(y.sum(-1), torch.ones_like(x))


def test_repeated_unsafe_split_keeps_free_axis_without_varying_literal_sections():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_nodes=3, max_elem_per_tensor=512,
                         dtype_mode='all', dynamic_variants=2, value_dist_mode='uniform')
    case = generate(ABSeed.create(0, dynamic=True, targets=['aten.unsafe_split_with_sizes.default'], sampling=cfg))
    assert len(case.graph.nodes) == 2
    assert len({tuple(sample[0].shape) for sample in case.shape_samples}) == 2
    for sample in case.shape_samples:
        for x, parts, node in zip(sample, case.materialize()(*sample), case.graph.nodes):
            b = node.attributes['bindings']
            axis = b['dim']['literal']
            assert [p.shape[axis] for p in parts] == b['split_sizes']['literal']
            torch.testing.assert_close(torch.cat(parts, axis), x)


@pytest.mark.parametrize('use_offsets', [False, True])
def test_dynamic_segment_partition_each_prefix_row(use_offsets):
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2, dim_max=6, max_nodes=1, max_elem_per_tensor=128,
                         dynamic_variants=2, dtype_mode='float32', value_dist_mode='uniform')
    axes = set()
    for i in range(10):
        c = generate(ABSeed.create(i, dynamic=True, sampling=cfg, targets=['aten.segment_reduce.default'],
            distributions={'reduce': Distribution('categorical', weights=(1,0,0,0,0)),
                           'segment_format': Distribution('categorical', weights=(int(not use_offsets), int(use_offsets))),
                           'segment_initial': Distribution('categorical', weights=(0,0,0,1))}))
        axis = c.graph.nodes[0].attributes['bindings']['axis']['literal']; axes.add(axis)
        for data, partition in c.shape_samples:
            y, = c.materialize()(data, partition)
            lengths = partition.diff(dim=-1) if use_offsets else partition
            assert torch.all(lengths.sum(-1) == data.shape[axis])
            import itertools
            for prefix in itertools.product(*(range(n) for n in data.shape[:axis])):
                row = data[prefix]
                expected = torch.stack([part.sum(0) for part in row.split(lengths[prefix].tolist())])
                torch.testing.assert_close(y[prefix], expected + 1)
    assert {0, 1} <= axes


def test_dynamic_narrow_negative_tensor_start_preserves_offset_even_for_empty_slice():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=4, dim_max=4, max_nodes=1, max_elem_per_tensor=256)
    # Fix extents only for parameter forcing; dynamic variation is tested
    # separately using a real B seed with unfixed bounds below.
    for dynamic in (False, True):
        sampling = SamplingConfig(dim_min=4, dim_max=8, max_nodes=1, max_elem_per_tensor=256) if dynamic else cfg
        policies = {'negative_start': Distribution('categorical', weights=(0, 1)),
                    'slice_length': Distribution('boundary_weighted', boundary_probability=1)}
        if not dynamic:
            policies.update(slice_start=Distribution('categorical', weights=(0, 1, 0, 0)),
                            slice_length=Distribution('categorical', weights=(1, 0, 0, 0)))
        seed = ABSeed.create(7, targets=['aten.narrow.Tensor'], dynamic=dynamic, sampling=sampling,
                             distributions=policies)
        case = generate(seed)
        b = case.graph.nodes[0].attributes['bindings']
        axis, length = b['dim']['literal'], b['length']['literal']
        if not dynamic:
            assert length == 0
        for x, start in case.shape_samples:
            assert start.ndim == 0 and start.item() < 0
            offset = x.size(axis) + int(start)
            y, = case.materialize()(x, start)
            key = [slice(None)] * x.ndim
            key[axis] = slice(offset, offset + length)
            torch.testing.assert_close(y, x[tuple(key)])
            assert y.storage_offset() == x.storage_offset() + offset * x.stride(axis)
            assert y.untyped_storage()._cdata == x.untyped_storage()._cdata


def test_as_strided_scatter_uses_runtime_strides_in_fx_and_jit():
    import torch
    from nnsmith.stateful_torch import materialize
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    target = 'aten.as_strided_scatter.default'
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_nodes=1, max_elem_per_tensor=512, dtype_mode='float32')
    c = generate(ABSeed.create(4, dynamic=True, sampling=cfg, targets=[target]))
    for fn in (c.materialize(), materialize(c.graph, c.outputs)):
        for shape in ((3, 4), (4, 5)):
            base = torch.zeros(shape).t()
            src = torch.arange(base.numel(), dtype=base.dtype).reshape_as(base)
            out, = fn(base, src)
            torch.testing.assert_close(out, src)
            assert out.stride() == base.stride() and not base.any()


def test_configurable_dynamic_candidate_schedule_replays_and_respects_axes():
    import pytest
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import GeneratedGraph
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    graph, inputs, outputs = graph_from_arguments('aten.relu.default', {'self':torch.ones(4,6)})
    def forced(weights): return Distribution('categorical', weights=weights)
    def samples(shrink, additive, attempts=1, max_dim=32):
        seed = ABSeed.create(11, dynamic=True, targets=['aten.relu.default'], max_attempts=attempts,
            sampling=SamplingConfig(dim_min=2,dim_max=max_dim,max_elem_per_tensor=512,dynamic_variants=2),
            distributions={'dynamic_shrink':forced((0,1) if shrink else (1,0)),
                           'dynamic_additive':forced((0,1) if additive else (1,0)),
                           'dynamic_axis_strategy':forced((0,0,0,1,0)), 'dynamic_step':forced((0,1,0))})
        def execute(token):
            return variants(GeneratedGraph(token,graph,inputs,outputs,0))
        a,b=execute(seed),execute(ABSeed.parse(str(seed)))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        return a[1][0].shape
    assert samples(True,True) == (4,4)
    assert samples(False,True) == (4,8)
    assert samples(True,False) == (4,2)
    assert samples(False,False) == (4,18)
    with pytest.raises(ValueError,match='only 1/2'):
        samples(False,False,max_dim=8)


def test_sampled_singleton_extent_is_not_permanently_fixed():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    cfg = SamplingConfig(dim_min=1, dim_max=32, max_elem_per_tensor=4096, max_nodes=1,
                         dynamic_variants=2, dtype_mode='all', value_dist_mode='log_scale')
    seed = ABSeed.create(0, dynamic=True, sampling=cfg, targets=['aten.expm1.default'])
    generated = generate(seed)
    (base,), (larger,) = generated.shape_samples
    assert base.numel() == 1 and larger.ndim == base.ndim and larger.numel() > 1
    assert larger.numel() <= cfg.max_elem_per_tensor and max(larger.shape) <= cfg.dim_max
    torch.testing.assert_close(generate(str(seed)).shape_samples, generated.shape_samples, rtol=0, atol=0)
    for (x,) in generated.shape_samples:
        torch.testing.assert_close(generated.materialize()(x)[0], torch.expm1(x), equal_nan=True)


def test_static_segment_count_extremes_fit_both_tensor_budgets():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target = 'aten.segment_reduce.default'
    cfg = SamplingConfig(dim_min=4, dim_max=4, max_elem_per_tensor=64, dtype_mode='float32')
    for i in range(6):
        seed = ABSeed.create(i, sampling=cfg, targets=[target], distributions={
            'segment_count': Distribution('boundary_weighted', boundary_probability=1)})
        g, (x, partition), outs = make_case(seed,target)
        b = g.nodes[0].attributes['bindings']; axis = b['axis']['literal']
        offset = int('input' in b['offsets'])
        from math import prod
        limit = min(64 // (x.numel() // x.size(axis)), 64 // prod(x.shape[:axis]) - offset)
        y, = materialize_fx(g,outs)(x,partition)
        assert y.shape[axis] == partition.shape[-1] - offset
        assert y.shape[axis] in (1,limit) and max(y.numel(),partition.numel()) <= 64
