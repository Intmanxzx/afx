import json
import pytest
torch = pytest.importorskip('torch')
from nnsmith.stateful import StatefulGraph
from nnsmith.stateful_torch import materialize_fx
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.sparse_family import make_case


def test_sparse_index_alias_and_serialization():
    target = 'aten.indices.default'
    graph, inputs, outputs = make_case(ABSeed.create(5, targets=[target]), target)
    assert graph.values[graph.inputs[0]].type.layout == 'sparse_coo'
    restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    actual = materialize_fx(restored, outputs)(*inputs)[0]
    assert torch.equal(actual, inputs[0].indices())
    assert actual.data_ptr() == inputs[0].indices().data_ptr()
    assert set(graph.values[outputs[0]].aliases) >= set(graph.values[graph.inputs[0]].aliases)


def test_sparse_nnz_distribution_bounds_and_seed_replay():
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    target = 'aten.indices.default'
    cfg = SamplingConfig(dim_min=17, dim_max=17, max_elem_per_tensor=400)
    counts = set()
    for number in range(20):
        seed = ABSeed.create(number, sampling=cfg, targets=[target],
                             distributions={'nnz': Distribution('boundary_weighted', boundary_probability=1),
                                            'sparse_rank': Distribution('categorical', weights=(0,1))})
        graph, inputs, outputs = make_case(seed, target)
        g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == g2.to_dict()
        x = inputs[0]
        counts.add(x._nnz())
        assert tuple(x.shape) == (17, 17)
        assert x.indices().numel() <= 400
        torch.testing.assert_close(x, x2[0], rtol=0, atol=0)
        torch.testing.assert_close(materialize_fx(graph, outputs)(*inputs),
                                   materialize_fx(g2, o2)(*x2), rtol=0, atol=0)
    assert counts == {0, 200}


def test_dynamic_coo_preserves_in_bounds_coordinates_and_index_alias():
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2, dim_max=8, dynamic_variants=3, max_nodes=1,
                         max_elem_per_tensor=512, value_dist_mode='uniform')
    g = generate(ABSeed.create(0, dynamic=True, targets=['aten.indices.default'], sampling=cfg))
    base, = g.inputs
    coords = base.indices()
    assert len({tuple(x.shape) for x, in g.shape_samples}) == 3
    for x, in g.shape_samples:
        keep = (coords < coords.new_tensor(x.shape)[:, None]).all(0)
        torch.testing.assert_close(x.indices(), coords[:, keep])
        torch.testing.assert_close(x.values(), base.values()[keep])
        y, = g.materialize()(x)
        assert y.untyped_storage()._cdata == x.indices().untyped_storage()._cdata
        assert x.is_coalesced()


@pytest.mark.parametrize('rank', [1,2,3])
def test_sparse_rank_policy_coordinates_and_exact_replay(rank):
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    target = 'aten.indices.default'
    cfg = SamplingConfig(dim_min=3,dim_max=3,max_elem_per_tensor=27)
    counts = set()
    for number in range(18):
        seed = ABSeed.create(number, targets=[target], sampling=cfg, distributions={
            'sparse_rank': Distribution('categorical', weights=tuple(int(i==rank) for i in (1,2,3))),
            'nnz': Distribution('boundary_weighted', boundary_probability=1)})
        graph,(x,),out = make_case(seed,target)
        coords, = materialize_fx(graph,out)(x)
        assert x.shape == (3,)*rank and coords.shape == (rank,x._nnz())
        assert coords.numel() <= 27
        linear = sum(coords[i] * 3**(rank-i-1) for i in range(rank))
        assert torch.all(linear[1:] > linear[:-1]) and torch.all((coords >= 0) & (coords < 3))
        _,(y,),_ = make_case(ABSeed.parse(str(seed)),target)
        torch.testing.assert_close(y,x,rtol=0,atol=0)
        counts.add(x._nnz())
    assert counts == {0,min(3**rank,27//rank)}
