import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('target', ['aten.scatter_reduce.two', 'aten.index_reduce.default'])
@pytest.mark.parametrize('reduction', ['prod', 'mean', 'amax', 'amin'])
@pytest.mark.parametrize('include', [False, True])
def test_constant_indices_reduce_all_sources(target, reduction, include):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    domain = ('sum', 'prod', 'mean', 'amax', 'amin') if 'scatter' in target else ('prod', 'mean', 'amax', 'amin')
    seed = ABSeed.create(8, targets=[target],
        sampling=SamplingConfig(dim_min=3, dim_max=3, max_elem_per_tensor=64, dtype_mode='float32', value_dist_mode='uniform'),
        distributions={'reduce': Distribution('categorical', weights=tuple(int(x == reduction) for x in domain)),
                       'include_self': Distribution('categorical', weights=(int(not include), int(include))),
                       'index_pattern': Distribution('categorical', weights=(0, 0, 1)),
                       'index_count': Distribution('categorical', weights=(0, 0, 1))})
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    def arg(name):
        b = bindings[name]
        return inputs[b['input']] if 'input' in b else b['literal']
    x = arg('self'); dim = arg('dim') % x.ndim
    source = arg('src' if 'scatter' in target else 'source')
    index = arg('index')
    assert index.unique().numel() == 1
    position = int(index.flatten()[0])
    values = torch.cat((source, x.narrow(dim, position, 1)), dim) if include else source
    reduced = {'prod': torch.prod, 'mean': torch.mean, 'amax': torch.amax, 'amin': torch.amin}[reduction](values, dim=dim)
    expected = x.clone()
    expected.select(dim, position).copy_(reduced)
    actual = materialize_fx(graph, outputs)(*inputs)[0]
    torch.testing.assert_close(actual, expected)
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(actual, materialize_fx(rebuilt, replay_outputs)(*replay_inputs)[0], rtol=0, atol=0)
