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
                             distributions={'nnz': Distribution('boundary_weighted', boundary_probability=1)})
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
