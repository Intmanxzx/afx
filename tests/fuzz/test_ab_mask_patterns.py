import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('target', ['aten.masked_select.default', 'aten.masked_scatter.default'])
@pytest.mark.parametrize('mode', ['random', 'all_false', 'all_true'])
def test_mask_patterns_and_empty_source(target, mode):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed = ABSeed.create(3, targets=[target],
        sampling=SamplingConfig(dim_min=3, dim_max=5, max_elem_per_tensor=256, dtype_mode='float32'),
        distributions={'mask_pattern': Distribution('categorical', weights=tuple(int(x == mode) for x in ('random', 'all_false', 'all_true')))})
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    def arg(name): return inputs[bindings[name]['input']]
    x, mask = arg('self'), arg('mask')
    if mode != 'random': assert bool(mask.all()) == (mode == 'all_true')
    if mode == 'all_false': assert not mask.any()
    if 'select' in target:
        expected = x.flatten()[mask.flatten()]
    else:
        source = arg('source')
        assert source.numel() == int(mask.sum())
        expected = x.clone()
        expected[mask] = source
    actual = materialize_fx(graph, outputs)(*inputs)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
    torch.testing.assert_close(actual, materialize_fx(rebuilt, replay_outputs)(*replay_inputs)[0], rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['random', 'all_false', 'all_true'])
def test_dynamic_masked_scatter_keeps_source_capacity(mode):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=3, dim_max=8, max_elem_per_tensor=512, dtype_mode='float32',
                         dynamic_variants=3, max_nodes=1, value_dist_mode='uniform')
    seed = ABSeed.create(5, dynamic=True, sampling=cfg, targets=['aten.masked_scatter.default'],
        distributions={'mask_pattern': Distribution('categorical', weights=tuple(int(x == mode) for x in ('random', 'all_false', 'all_true')))})
    case = generate(seed)
    assert len({tuple(x.shape) for x, _, _ in case.shape_samples}) == 3
    for x, mask, source in case.shape_samples:
        count = int(mask.sum())
        expected = x.clone()
        expected[mask] = source.flatten()[:count]
        if mode == 'all_false':
            assert source.shape == (0,) and count == 0
        else:
            assert source.numel() >= count
        torch.testing.assert_close(case.materialize()(x, mask, source)[0], expected)
