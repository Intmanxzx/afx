import json
import pytest
torch = pytest.importorskip('torch')
from nnsmith.stateful import StatefulGraph
from nnsmith.stateful_torch import materialize_fx
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3 import optimizer_family, quantized_family
from autofusex.workloads.fuzz.nnsmith.v3.execution import run
from autofusex.workloads.fuzz.nnsmith.operator_metadata import OPERATORS


@pytest.mark.parametrize('target', [r.target for r in OPERATORS if optimizer_family.supports(r.target) or quantized_family.supports(r.target)])
def test_serialized_quantized_or_optimizer_case(target):
    family = optimizer_family if optimizer_family.supports(target) else quantized_family
    for number in range(5):
        seed = ABSeed.create(number, targets=[target])
        graph, inputs, outputs = family.make_case(seed, target)
        restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
        g2, x2, o2 = family.make_case(ABSeed.parse(str(seed)), target)
        assert restored.to_dict() == g2.to_dict()
        torch.testing.assert_close(inputs, x2, rtol=0, atol=0)
        torch.testing.assert_close(run(seed, materialize_fx(restored, outputs), inputs),
                                   run(seed, materialize_fx(g2, o2), x2), rtol=0, atol=0)


def test_empty_optimizer_state_is_generated_not_fixed_away():
    target = 'aten._fused_adam.default'
    seen = set()
    for number in range(20):
        graph, inputs, outputs = optimizer_family.make_case(ABSeed.create(number, targets=[target]), target)
        binding = graph.nodes[0].attributes['bindings']['max_exp_avg_sqs']
        values = inputs[binding['input']]
        seen.add(bool(values))
        if not values:
            typ = graph.values[graph.inputs[binding['input']]].type
            assert not typ.elements and typ.element_type.kind == 'tensor'
    assert seen == {False, True}
