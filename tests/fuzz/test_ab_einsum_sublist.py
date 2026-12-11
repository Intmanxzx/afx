import json
import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('layout', range(6))
def test_exact_sublist_jit_fx_seed_and_compile(layout):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful import StatefulGraph
    from nnsmith.stateful_torch import materialize, materialize_fx
    target = 'aten.einsum.sublist'
    seed = ABSeed.create(7, targets=[target], sampling=SamplingConfig(
        dim_min=2, dim_max=5, max_elem_per_tensor=256, dtype_mode='float32'),
        distributions={'einsum_layout': Distribution('categorical', weights=tuple(int(i == layout) for i in range(6)))})
    graph, inputs, outputs = make_case(seed, target)
    restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    jit = materialize(restored, outputs)
    nodes = [n for n in jit.graph.nodes() if n.kind() == 'aten::einsum']
    assert len(nodes) == 1
    assert str(nodes[0].schema()) == str(torch.ops.aten.einsum.sublist._schema)
    fx = materialize_fx(restored, outputs)
    torch.testing.assert_close(jit(*inputs), fx(*inputs), rtol=0, atol=0)
    torch.testing.assert_close(torch.compile(fx, backend='eager', fullgraph=True)(*inputs), fx(*inputs), rtol=0, atol=0)
    g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
    assert g2.to_dict() == graph.to_dict()
    torch.testing.assert_close(inputs, x2, rtol=0, atol=0)
    torch.testing.assert_close(jit(*inputs), materialize(g2, o2)(*x2), rtol=0, atol=0)


@pytest.mark.parametrize('invalid', ['labels', 'rank', 'output'])
def test_sublist_rejects_malformed_serialized_rules(invalid):
    pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed = ABSeed.create(1, targets=['aten.einsum.sublist'],
        sampling=SamplingConfig(dim_min=2, dim_max=3, max_elem_per_tensor=64),
        distributions={'einsum_layout': Distribution('categorical', weights=(1, 0, 0, 0, 0, 0))})
    graph, _, outputs = make_case(seed, 'aten.einsum.sublist')
    attrs = graph.nodes[0].attributes
    if invalid == 'labels':
        attrs['sublists'][0][0] = 52
    elif invalid == 'rank':
        attrs['sublists'][0].append(0)
    else:
        attrs['output_sublist'] = attrs['output_sublist'] * 2
    with pytest.raises(ValueError, match='subscript|rank'):
        materialize_fx(graph, outputs)
