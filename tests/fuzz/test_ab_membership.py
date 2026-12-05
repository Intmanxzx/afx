import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('overload', ['Tensor_Tensor', 'Tensor_Scalar', 'Scalar_Tensor'])
@pytest.mark.parametrize('pattern', ['all', 'none', 'mixed'])
@pytest.mark.parametrize('invert', [False, True])
def test_membership_relational_patterns(overload, pattern, invert):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target = 'aten.isin.' + overload
    seed = ABSeed.create(12, targets=[target],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_elem_per_tensor=64, dtype_mode='float32'),
        distributions={
            'membership': Distribution('categorical', weights=tuple(int(x == pattern) for x in ('all', 'none', 'mixed', 'sampled'))),
            'invert': Distribution('categorical', weights=(int(not invert), int(invert)))})
    graph, inputs, outputs = make_case(seed, target)
    actual = materialize_fx(graph, outputs)(*inputs)[0]
    expected = torch.full_like(actual, pattern != 'none')
    if pattern == 'mixed' and overload != 'Scalar_Tensor':
        expected.flatten()[1::2] = False
    if invert:
        expected = ~expected
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
    torch.testing.assert_close(actual, materialize_fx(rebuilt, replay_outputs)(*replay_inputs)[0], rtol=0, atol=0)


def test_sampled_membership_keeps_independent_value_profiles():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.value_sampling import tensor
    target = 'aten.isin.Tensor_Tensor'
    seed = ABSeed.create(2, targets=[target],
        sampling=SamplingConfig(dim_min=4, dim_max=4, max_elem_per_tensor=256, dtype_mode='float32', value_dist_mode='recommendation'),
        distributions={'membership': Distribution('categorical', weights=(0, 0, 0, 1)),
                       'ties': Distribution('categorical', weights=(1, 0, 0))})
    graph, inputs, _ = make_case(seed, target)
    b = graph.nodes[0].attributes['bindings']
    elements, tests = (inputs[b[name]['input']] for name in ('elements', 'test_elements'))
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    for actual in (elements, tests):
        expected = tensor(actual.shape, dtype=actual.dtype, generator=gen, mode='recommendation')
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(elements, tests)
