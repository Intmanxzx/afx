import pytest

from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed


@pytest.mark.parametrize('target', ['aten.split.default', 'aten.split.sizes',
    'aten.split_with_sizes.default', 'aten.split_with_sizes_copy.default',
    'aten.unsafe_split_with_sizes.default'])
@pytest.mark.parametrize('count', [1, 3, 5])
def test_exact_split_partition_replays(target, count):
    torch = pytest.importorskip('torch')
    from nnsmith.stateful_torch import materialize_fx
    def point(i): return Distribution('categorical', weights=tuple(int(j == i) for j in range(5)))
    seed = ABSeed.create(3, targets=[target], sampling=SamplingConfig(dim_min=4, dim_max=4),
                         distributions={'split_section_count': point(count-1), 'split_cut': point(1)})
    graph, (x,), outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']; dim = bindings['dim']['literal']
    sizes = bindings.get('split_size', bindings.get('split_sizes'))['literal']
    assert sizes == ([4] if count == 1 else [1] + [0]*(count-2) + [3])
    parts, = materialize_fx(graph, outputs)(x)
    assert [part.shape[dim] for part in parts] == sizes
    torch.testing.assert_close(torch.cat(parts, dim), x, rtol=0, atol=0)
    assert all(torch._C._is_alias_of(part, x) == ('_copy.' not in target) for part in parts)
    rebuilt, (y,), replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert rebuilt.to_dict() == graph.to_dict()
    torch.testing.assert_close(materialize_fx(rebuilt, replay_outputs)(y)[0], parts, rtol=0, atol=0)


def test_first_split_has_free_axis_in_multi_overload_dynamic_campaign():
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    targets = ['aten.split.default', 'aten.split.sizes', 'aten.split_with_sizes.default',
               'aten.split_with_sizes_copy.default', 'aten.unsafe_split_with_sizes.default']
    cfg = SamplingConfig(dim_min=1, dim_max=32, max_nodes=4, max_elem_per_tensor=4096)
    graph = generate(ABSeed.create(22, dynamic=True, targets=targets, sampling=cfg))
    assert graph.inputs[0].ndim >= 2
    assert len({tuple(tuple(x.shape) for x in sample) for sample in graph.shape_samples}) == cfg.dynamic_variants
