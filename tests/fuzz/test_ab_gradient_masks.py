import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('target', ['aten.native_layer_norm_backward.default', 'aten.native_batch_norm_backward.default'])
@pytest.mark.parametrize('enabled', [False, True, None])
def test_backward_requested_outputs_and_replay(target, enabled):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    policies = {} if enabled is None else {'gradient_output': Distribution('categorical', weights=(int(not enabled), int(enabled)))}
    observed = set()
    for number in range(8):
        seed = ABSeed.create(number, targets=[target], distributions=policies,
            sampling=SamplingConfig(dim_min=2, dim_max=5, max_elem_per_tensor=256, dtype_mode='float32', value_dist_mode='uniform'))
        graph, inputs, outputs = make_case(seed, target)
        mask = graph.nodes[0].attributes['bindings']['output_mask']['literal']
        observed.add(tuple(mask))
        if enabled is not None: assert mask == [enabled] * 3
        actual = materialize_fx(graph, outputs)(*inputs)
        assert [x is not None for x in actual] == mask
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        torch.testing.assert_close(actual, materialize_fx(rebuilt, replay_outputs)(*replay_inputs), rtol=0, atol=0)
    if enabled is None:
        assert len(observed) > 1
