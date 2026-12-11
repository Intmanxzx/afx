import json
import pytest

torch = pytest.importorskip('torch')
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.execution import run
from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import make_case, supports
from autofusex.workloads.fuzz.nnsmith.v3 import reduce_family, index_family, elementwise_family, view_family
from autofusex.workloads.fuzz.nnsmith.operator_metadata import OPERATORS
from nnsmith.stateful import StatefulGraph
from nnsmith.stateful_torch import materialize_fx


@pytest.mark.parametrize('target', [op.target for op in OPERATORS if supports(op.target) or reduce_family.supports(op.target) or index_family.supports(op.target) or elementwise_family.supports(op.target) or view_family.supports(op.target)])
def test_tensor_family_replay_and_native(target):
    build = make_case if supports(target) else next(f.make_case for f in (reduce_family, index_family, elementwise_family, view_family) if f.supports(target))
    for number in (0, 1, 42):
        seed = ABSeed.create(number, targets=[target])
        graph, inputs, outputs = build(seed, target)
        rebuilt, replay_inputs, replay_outputs = build(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
        restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
        actual = run(seed, materialize_fx(restored, outputs), replay_inputs)
        _, packet, overload = target.split('.')
        op = getattr(getattr(torch.ops.aten, packet), overload)
        args, kwargs = [], {}
        bindings = graph.nodes[0].attributes['bindings']
        for arg in op._schema.arguments:
            bound = bindings[arg.name]
            value = inputs[bound['input']] if 'input' in bound else bound['literal']
            if arg.kwarg_only: kwargs[arg.name] = value
            else: args.append(value)
        # Training RReLU samples slopes during execution. Start the native
        # and reconstructed FX calls on the same seed-defined CPU RNG stream.
        expected = run(seed, lambda a, kw: op(*a, **kw), (args, kwargs))
        expected = (expected,) if len(op._schema.returns) == 1 else expected
        torch.testing.assert_close(actual, expected, equal_nan=True)


def test_cat_axis_varies_and_split_keeps_aliases():
    dimensions = set()
    for number in range(20):
        target = 'aten.cat.default'
        graph, _, _ = make_case(ABSeed.create(number, targets=[target]), target)
        dimensions.add(graph.nodes[0].attributes['bindings']['dim']['literal'])
    assert len(dimensions) > 2
    target = 'aten.split.Tensor'
    graph, inputs, outputs = make_case(ABSeed.create(4, targets=[target]), target)
    result = materialize_fx(graph, outputs)(*inputs)[0]
    assert all(part.untyped_storage()._cdata == inputs[0].untyped_storage()._cdata for part in result)
    output = graph.values[outputs[0]]
    assert output.container_alias is not None
    assert output.container_alias not in graph.values[graph.inputs[0]].aliases
    assert tuple(a for a in output.aliases if a != output.container_alias) == graph.values[graph.inputs[0]].aliases
