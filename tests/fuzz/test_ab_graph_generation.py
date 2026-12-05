import copy
import pytest
torch = pytest.importorskip('torch')
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate


def test_multinode_seed_reconstruction_and_real_connections():
    config = SamplingConfig(dim_min=2, dim_max=2, max_nodes=6, dtype_mode='float32')
    connected = 0
    for i in range(20):
        seed = ABSeed.create(i, sampling=config, targets=['aten.add.Tensor', 'aten.relu.default'])
        a, b = generate(seed), generate(str(seed))
        assert a.graph.to_dict() == b.graph.to_dict()
        assert a.outputs == b.outputs
        torch.testing.assert_close(a.inputs, b.inputs, rtol=0, atol=0)
        torch.testing.assert_close(a.materialize()(*copy.deepcopy(a.inputs)), b.materialize()(*copy.deepcopy(b.inputs)))
        connected += a.reused_inputs
    assert connected > 0


def test_dynamic_same_graph_distinct_shapes_and_reconstruction():
    config = SamplingConfig(dim_min=1, dim_max=32, max_nodes=3,
                            max_elem_per_tensor=65536, dynamic_variants=3)
    seed = ABSeed.create(1, dynamic=True, sampling=config, targets=['aten.add.Tensor', 'aten.relu.default'])
    a, b = generate(seed), generate(str(seed))
    assert a.graph.to_dict() == b.graph.to_dict()
    assert len(a.shape_samples) == 3
    torch.testing.assert_close(a.shape_samples, b.shape_samples, rtol=0, atol=0)
    shapes = {tuple(tuple(x.shape) for x in sample) for sample in a.shape_samples}
    assert len(shapes) == 3
    fn = torch.compile(a.materialize(), backend='eager', dynamic=True, fullgraph=True)
    for sample in a.shape_samples:
        torch.testing.assert_close(fn(*sample), a.materialize()(*sample))


def test_dynamic_cannot_silently_use_identical_shapes():
    config = SamplingConfig(dim_min=2, dim_max=2, max_nodes=1)
    seed = ABSeed.create(3, dynamic=True, sampling=config, targets=['aten.relu.default'], max_attempts=5)
    with pytest.raises(ValueError, match='valid same-graph'):
        generate(seed)


def test_dynamic_layer_norm_keeps_normalized_axes_and_weights():
    cfg=SamplingConfig(dim_min=2,dim_max=32,max_elem_per_tensor=8192,max_nodes=1,dtype_mode='float32',value_dist_mode='uniform')
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    seed=ABSeed.create(4,dynamic=True,sampling=cfg,targets=['aten.native_layer_norm.default'],
                       distributions={'normalized_rank': Distribution('categorical', weights=(1,0,0))})
    a,b=generate(seed),generate(str(seed))
    assert len(a.shape_samples)==3
    torch.testing.assert_close(a.shape_samples,b.shape_samples,rtol=0,atol=0)
    bindings=a.graph.nodes[0].attributes['bindings']
    input_pos=bindings['input']['input']
    weight_pos=bindings['weight']['input']
    first=a.shape_samples[0]
    shapes=set()
    fn=torch.compile(a.materialize(),backend='eager',dynamic=True,fullgraph=True)
    for sample in a.shape_samples:
        assert sample[input_pos].shape[-1]==first[input_pos].shape[-1]
        assert sample[weight_pos].shape==first[weight_pos].shape
        shapes.add(tuple(sample[input_pos].shape))
        torch.testing.assert_close(fn(*sample),a.materialize()(*sample))
    assert len(shapes)==3


def test_topology_distribution_policies_are_seeded():
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    config = SamplingConfig(dim_min=2, dim_max=2, max_nodes=4, dtype_mode='float32')
    targets = ['aten.add.Tensor', 'aten.relu.default']
    for selected, target in enumerate(sorted(targets)):
        for connected in (False, True):
            policies = {
                'node_count': Distribution('categorical', weights=(0, 0, 0, 1)),
                'operator': Distribution('categorical', weights=tuple(int(i == selected) for i in range(2))),
                'connect': Distribution('categorical', weights=(int(not connected), int(connected))),
            }
            counts = []
            for number in range(8):
                seed = ABSeed.create(number, sampling=config, targets=targets, distributions=policies)
                original, replay = generate(seed), generate(str(seed))
                assert len(original.graph.nodes) == 4
                assert all(node.target == target for node in original.graph.nodes)
                assert original.graph.to_dict() == replay.graph.to_dict()
                torch.testing.assert_close(original.inputs, replay.inputs, rtol=0, atol=0)
                counts.append(original.reused_inputs)
            assert (sum(counts) > 0) is connected


def test_node_count_categorical_domain_mismatch_is_not_ignored():
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    seed = ABSeed.create(1, sampling=SamplingConfig(max_nodes=3),
        targets=['aten.relu.default'],
        distributions={'node_count': Distribution('categorical', weights=(1, 1))})
    with pytest.raises(ValueError, match='weight count mismatch'):
        generate(seed)


def test_invalid_index_connection_is_rejected_and_replayable(monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    def fragment(seed, target):
        # Both data and indices have the same type; the result is not a legal
        # index. Exact type matching alone used to connect these unsafely.
        return graph_from_arguments('aten.gather.default', {
            'self': torch.tensor([99, 99]), 'dim': 0,
            'index': torch.tensor([0, 1]), 'sparse_grad': False})
    monkeypatch.setattr(graph_gen, 'make_case', fragment)
    seed = ABSeed.create(2, targets=['aten.gather.default'],
        sampling=SamplingConfig(max_nodes=2), distributions={
            'node_count': Distribution('categorical', weights=(0, 1)),
            'connect': Distribution('categorical', weights=(0, 1))})
    a, b = generate(seed), generate(str(seed))
    assert a.rejected_connections == b.rejected_connections
    assert len(a.rejected_connections) == 1
    assert a.rejected_connections[0]['target'] == 'aten.gather.default'
    assert a.reused_inputs == 0
    assert a.graph.to_dict() == b.graph.to_dict()
    torch.testing.assert_close(a.materialize()(*a.inputs), b.materialize()(*b.inputs))


def test_composition_does_not_hide_invalid_base_graph(monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    monkeypatch.setattr(graph_gen, 'make_case', lambda *args:
        graph_from_arguments('aten.relu.default', {'self': torch.ones(2)}))
    def fail(*args):
        raise ValueError('invalid base recipe')
    monkeypatch.setattr(graph_gen, '_validate_composition', fail)
    seed = ABSeed.create(2, targets=['aten.relu.default'],
        sampling=SamplingConfig(max_nodes=2), distributions={
            'node_count': Distribution('categorical', weights=(0, 1)),
            'connect': Distribution('categorical', weights=(0, 1))})
    with pytest.raises(ValueError, match='invalid base recipe'):
        generate(seed)


def test_value_dependent_output_extent_cannot_stale_graph_types():
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import _validate_composition
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    graph, inputs, outputs = graph_from_arguments('aten.nonzero.default',
                                                  {'self': torch.ones(3)})
    seed = ABSeed.create(3)
    _validate_composition(seed, graph, dict(zip(graph.inputs, inputs)), outputs)
    with pytest.raises(ValueError, match='declared output type'):
        _validate_composition(seed, graph, {graph.inputs[0]: torch.zeros(3)}, outputs)


def test_dynamic_scalar_result_feeds_tensor_operand():
    import math
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    seed = ABSeed.create(2, dynamic=True, targets=['aten.acos.float', 'aten.mul.Scalar'],
        sampling=SamplingConfig(max_nodes=2, dim_min=2, dim_max=8, max_elem_per_tensor=512,
                                dynamic_variants=2, dtype_mode='float32'), distributions={
            'node_count': Distribution('categorical', weights=(0, 1)),
            'connect': Distribution('categorical', weights=(0, 1))})
    generated = generate(seed)
    producer, consumer = generated.graph.nodes
    assert (producer.target, consumer.target) == ('aten.acos.float', 'aten.mul.Scalar')
    assert consumer.inputs[consumer.attributes['bindings']['other']['input']] == producer.outputs[0]
    replay = generate(str(seed))
    assert generated.graph.to_dict() == replay.graph.to_dict()
    assert len({tuple(x.shape) for _, x in generated.shape_samples}) == 2
    for (scalar, x), sample in zip(generated.shape_samples, replay.shape_samples):
        torch.testing.assert_close(generated.materialize()(scalar, x)[0], x * math.acos(scalar))
        torch.testing.assert_close(replay.materialize()(*sample), generated.materialize()(scalar, x), rtol=0, atol=0)


@pytest.mark.parametrize('target,number,dtype', [('aten.eq.bool', 3, 'bool'),
    ('aten.add.int', 3, 'int'), ('aten.polar.Scalar_Scalar', 6, 'complex')])
def test_scalar_union_preserves_producer_type(target, number, dtype):
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    seed = ABSeed.create(number, dynamic=True, targets=[target, 'aten.mul.Scalar'],
        sampling=SamplingConfig(max_nodes=2, dim_min=2, dim_max=8, max_elem_per_tensor=512,
                                dynamic_variants=2, dtype_mode='float32', value_dist_mode='uniform'),
        distributions={'node_count': Distribution('categorical', weights=(0, 1)),
                       'connect': Distribution('categorical', weights=(0, 1))})
    case = generate(seed)
    producer, mul = case.graph.nodes
    edge = mul.inputs[mul.attributes['bindings']['other']['input']]
    assert producer.target == target and edge == producer.outputs[0]
    assert case.graph.values[edge].type.dtype == dtype
    packet, overload = target.split('.')[1:]
    for *args, tensor in case.shape_samples:
        scalar = getattr(getattr(torch.ops.aten, packet), overload)(*args)
        torch.testing.assert_close(case.materialize()(*args, tensor)[0], tensor * scalar)


@pytest.mark.parametrize('target', ['aten.eq.bool','aten.acos.float','aten.add.int','aten.polar.Scalar_Scalar','aten.sum.int'])
def test_scalar_only_b_has_real_tensor_consumer_but_a_does_not(target):
    cfg = SamplingConfig(max_nodes=1, dim_min=2, dim_max=8, dynamic_variants=2, dtype_mode='float32')
    static = generate(ABSeed.create(6, targets=[target], sampling=cfg))
    assert [n.target for n in static.graph.nodes] == [target]
    seed = ABSeed.create(6,dynamic=True,targets=[target],sampling=cfg)
    g = generate(seed); op, support = g.graph.nodes
    assert op.target == target and support.target == 'aten.mul.Scalar'
    assert op.outputs[0] == support.inputs[support.attributes['bindings']['other']['input']]
    assert g.outputs == (op.outputs[0],support.outputs[0])
    rebuilt = generate(str(seed))
    assert g.graph.to_dict() == rebuilt.graph.to_dict()
    assert len({sample[-1].shape for sample in g.shape_samples}) == 2
    for sample, replay in zip(g.shape_samples,rebuilt.shape_samples):
        scalar, tensor = g.materialize()(*sample)
        assert scalar == getattr(getattr(torch.ops.aten,target.split('.')[1]),target.split('.')[2])(*sample[:-1])
        torch.testing.assert_close(tensor, sample[-1]*scalar)
        torch.testing.assert_close((scalar,tensor),rebuilt.materialize()(*replay),rtol=0,atol=0)
