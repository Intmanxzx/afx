import pytest


@pytest.mark.parametrize('overload', ['complex_int', 'int_int', 'float_int'])
def test_log_integer_base_is_random_and_excludes_one(overload):
    from autofusex.workloads.fuzz.nnsmith.v3.scalar_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import finite
    from nnsmith.stateful_torch import materialize_fx
    target = 'aten.log.' + overload
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    if target not in CURRENT_BY_TARGET:
        pytest.skip('overload not in approved catalog')
    bases = set()
    for number in range(20):
        seed = ABSeed.create(number, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        bases.add(inputs[1])
        assert inputs[1] > 1
        assert finite(materialize_fx(graph, outputs)(*inputs))
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert inputs == replay_inputs and graph.to_dict() == rebuilt.to_dict()
        assert outputs == replay_outputs
    assert len(bases) > 1


def test_pow_int_to_int_uses_observed_type_for_downstream_scalar_edge():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    t = 'aten.pow.int_to_int'
    cfg = SamplingConfig(max_nodes=2, dim_min=2, dim_max=8, max_elem_per_tensor=512, dynamic_variants=2)
    forced = Distribution('categorical',weights=(0,1))
    seed = ABSeed.create(2, dynamic=True, targets=[t,'aten.mul.Scalar'],sampling=cfg,
                         distributions={'node_count':forced,'connect':forced})
    case = generate(str(seed)); producer, consumer = case.graph.nodes
    edge, = producer.outputs
    assert consumer.inputs[consumer.attributes['bindings']['other']['input']] == edge
    for a,b,x in case.shape_samples:
        operand = torch.ops.aten.pow.int_to_int(a,b)
        assert case.graph.values[edge].type.dtype == type(operand).__name__
        torch.testing.assert_close(case.materialize()(a,b,x)[0], x * operand)
