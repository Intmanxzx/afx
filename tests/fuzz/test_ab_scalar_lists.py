import json
import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution

TARGETS = [
    'aten.all.bool', 'aten.all.float', 'aten.all.int',
    'aten.any.bool', 'aten.any.float', 'aten.any.int',
    'aten.sum.bool', 'aten.sum.complex', 'aten.sum.float', 'aten.sum.int',
    'aten.sort.bool', 'aten.sort.float', 'aten.sort.int',
]


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('length', [0, 1, 5])
def test_scalar_list_length_and_empty_identity(target, length):
    pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful import StatefulGraph
    from nnsmith.stateful_torch import materialize, materialize_fx
    policy = Distribution('categorical', weights=tuple(int(i == length) for i in range(6)))
    seed = ABSeed.create(4, targets=[target], distributions={'list_length': policy})
    graph, inputs, outputs = make_case(seed, target)
    assert len(inputs[0]) == length
    assert graph.values[graph.inputs[0]].type.element_type.kind == 'scalar'
    restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    actual = run(seed, materialize_fx(restored, outputs), inputs)
    packet = target.split('.')[1]
    if packet == 'sort':
        expected = sorted(inputs[0], reverse=inputs[1])
    else:
        expected = {'sum': sum, 'all': all, 'any': any}[packet](inputs[0])
    assert actual[0] == expected
    assert run(seed, materialize(restored, outputs), inputs) == actual
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert rebuilt.to_dict() == graph.to_dict() and replay_inputs == inputs
    assert run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs) == actual
