import json
import pytest
torch = pytest.importorskip('torch')
from nnsmith.stateful import StatefulGraph
from nnsmith.stateful_torch import materialize_fx
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.observer_family import make_case
from autofusex.workloads.fuzz.nnsmith.v3.execution import run


def test_fake_quant_state_and_serialized_replay():
    target = 'aten.fused_moving_avg_obs_fake_quant.default'
    modes = set()
    for number in range(12):
        seed = ABSeed.create(number, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        node = graph.nodes[0]; bound = node.attributes['bindings']
        modes.add(bound['per_row_fake_quant']['literal'])
        assert len(node.effects) == 4
        restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
        a = run(seed, materialize_fx(restored, outputs), inputs)
        b = run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert len(a) == 5  # result plus four observable updated states
    assert modes == {False, True}


@pytest.mark.parametrize('observer_on', [False, True])
@pytest.mark.parametrize('fake_quant_on', [False, True])
def test_observer_enable_flags_and_state(observer_on, fake_quant_on):
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    target = 'aten.fused_moving_avg_obs_fake_quant.default'
    policies = {name: Distribution('categorical', weights=(int(not flag), int(flag)))
                for name, flag in [('observer_on', observer_on), ('fake_quant_on', fake_quant_on)]}
    seed = ABSeed.create(8, targets=[target], distributions=policies,
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_elem_per_tensor=64))
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    def arg(name): return inputs[bindings[name]['input']]
    assert arg('observer_on').item() == int(observer_on)
    assert arg('fake_quant_on').item() == int(fake_quant_on)
    actual = run(seed, materialize_fx(graph, outputs), inputs)
    if not fake_quant_on:
        torch.testing.assert_close(actual[0], arg('self'), rtol=0, atol=0)
    if not observer_on:
        # Fake quant may recompute scale/zero_point even with observation off.
        for name in ('running_min', 'running_max'):
            source = graph.inputs[bindings[name]['input']]
            if source in outputs:
                torch.testing.assert_close(actual[outputs.index(source)], arg(name), rtol=0, atol=0)
