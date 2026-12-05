import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('step', [-2., -1., -.5, .5, 1., 2.])
@pytest.mark.parametrize('start', [-2, 0, 2])
def test_arange_signed_steps_and_length(step, start):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target = 'aten.arange.start_step'
    policies = {
        'step_size': Distribution('categorical', weights=tuple(int(x == step) for x in (-2., -1., -.5, .5, 1., 2.))),
        'start': Distribution('categorical', weights=tuple(int(x == start) for x in (-2, 0, 2)))}
    seed = ABSeed.create(5, targets=[target], distributions=policies,
        sampling=SamplingConfig(dim_min=7, dim_max=11, max_elem_per_tensor=16, dtype_mode='float32'))
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    assert bindings['step']['literal'] == step
    assert bindings['start']['literal'] == start
    result = materialize_fx(graph, outputs)(*inputs)[0]
    assert 7 <= result.numel() <= 11
    expected = torch.tensor([start + i * step for i in range(result.numel())], dtype=result.dtype)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert bindings['end']['literal'] == start + result.numel() * step
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(result, materialize_fx(rebuilt, replay_outputs)(*replay_inputs)[0], rtol=0, atol=0)
