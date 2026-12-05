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


def test_tensor_list_sort_observes_runtime_direction_and_element_aliases():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    from nnsmith.stateful_torch import materialize_fx, materialize
    target = 'aten.sort.Tensor'
    seed = ABSeed.create(0, targets=[target])
    graph, inputs, outputs = make_case(seed, target, dynamic_sizes=True)
    threshold = graph.nodes[0].attributes['bindings']['reverse']['greater_than']
    fx = materialize_fx(graph, outputs)
    for n in (threshold, threshold + 1):
        carrier = inputs[1].new_empty((n, 1))
        for fn in (fx, materialize(graph, outputs)):
            xs = [torch.tensor(3), torch.tensor(1), torch.tensor(2)]
            expected = sorted(xs, key=lambda t: t.item(), reverse=n > threshold)
            assert preflight_budget(fx, (xs, carrier), max(16, n))['status'] == 'checked'
            result, = fn(xs, carrier)
            assert [v.data_ptr() for v in result] == [v.data_ptr() for v in expected]
            if fn is fx:  # JIT mutates the boxed list, FX the Python container.
                assert result is xs


@pytest.mark.parametrize('needle', [0, 1])
def test_dynamic_tensor_list_index_returns_first_equal_value(needle):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx, materialize
    target = 'aten.index.list_Tensor'
    policy = Distribution('categorical', weights=(1 - needle, needle))
    seed = ABSeed.create(0, targets=[target], distributions={'lookup_index': policy})
    graph, _, outputs = make_case(seed, target, dynamic_sizes=True)
    for fn in (materialize_fx(graph, outputs), materialize(graph, outputs)):
        for seq in ([1, 2], [4, 0, 4], [6, 0, 0, 2]):
            expected = seq[0] != seq[-1] and needle == 1
            assert fn(torch.tensor(seq)) == (int(expected),)
