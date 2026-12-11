import json
import pytest
torch = pytest.importorskip('torch')
from nnsmith.stateful import StatefulGraph
from nnsmith.stateful_torch import materialize_fx
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.empty_family import TARGETS, make_case
from autofusex.workloads.fuzz.nnsmith.v3.execution import run


@pytest.mark.parametrize('target', sorted(TARGETS))
def test_uninitialized_allocation_is_not_observable(target):
    seed = ABSeed.create(7, targets=[target])
    graph, inputs, outputs = make_case(seed, target)
    assert graph.nodes[0].target == target
    assert graph.nodes[1].target == 'aten.fill.Scalar'
    assert graph.nodes[0].outputs[0] not in outputs
    restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    result = run(seed, materialize_fx(restored, outputs), inputs)[0]
    assert result.is_quantized
    assert torch.equal(result.dequantize(), torch.ones_like(result.dequantize()))
    for _ in range(3):
        torch.empty((4096,))
        replay = run(seed, materialize_fx(restored, outputs), inputs)[0]
        torch.testing.assert_close(result, replay, rtol=0, atol=0)
