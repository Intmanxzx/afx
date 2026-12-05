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
