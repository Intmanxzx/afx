import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('queries', ['sampled', 'existing'])
@pytest.mark.parametrize('overload', ['Tensor', 'Scalar'])
@pytest.mark.parametrize('side', ['default', 'left', 'right'])
@pytest.mark.parametrize('sorter', [False, True])
@pytest.mark.parametrize('int32', [False, True])
def test_searchsorted_boundaries_sorter_and_replay(overload, side, sorter, int32, queries):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target = 'aten.searchsorted.' + overload
    def flag(x):
        return Distribution('categorical', weights=(int(not x), int(x)))
    seed = ABSeed.create(4, targets=[target],
        sampling=SamplingConfig(dim_min=3, dim_max=5, max_elem_per_tensor=256, dtype_mode='float32', value_dist_mode='uniform'),
        distributions={'search_side': Distribution('categorical', weights=tuple(int(x == side) for x in ('default', 'left', 'right'))),
                       'search_queries': Distribution('categorical', weights=(int(queries == 'sampled'), int(queries == 'existing'))),
                       'sorter': flag(sorter), 'out_int32': flag(int32)})
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    def arg(name):
        b = bindings[name]
        return inputs[b['input']] if 'input' in b else b['literal']
    sequence = arg('sorted_sequence')
    if sorter:
        permutation = arg('sorter')
        torch.testing.assert_close(sequence[permutation], sequence.sort().values, rtol=0, atol=0)
    else:
        assert arg('sorter') is None
    assert arg('side') == (None if side == 'default' else side)
    values = torch.as_tensor(arg('self'))
    comparisons = sequence <= values.unsqueeze(-1) if arg('right') else sequence < values.unsqueeze(-1)
    expected = comparisons.sum(-1).to(torch.int32 if int32 else torch.int64)
    actual = materialize_fx(graph, outputs)(*inputs)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
    torch.testing.assert_close(actual, materialize_fx(rebuilt, replay_outputs)(*replay_inputs)[0], rtol=0, atol=0)


@pytest.mark.parametrize('sorter', [False, True])
def test_dynamic_searchsorted_valid_order_and_permutation(sorter):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=512, max_nodes=1,
                         dynamic_variants=3, value_dist_mode='uniform', dtype_mode='all')
    case = generate(ABSeed.create(0, dynamic=True, targets=['aten.searchsorted.Tensor'], sampling=cfg,
        distributions={'sorter': Distribution('categorical', weights=(int(not sorter), int(sorter)))}))
    b = case.graph.nodes[0].attributes['bindings']
    shapes = set()
    for sample in case.shape_samples:
        seq, query = (sample[b[name]['input']] for name in ('sorted_sequence', 'self'))
        shapes.add(tuple(query.shape))
        assert cfg.dim_min <= seq.numel() <= cfg.dim_max
        ordered = seq[sample[b['sorter']['input']]] if sorter else seq
        torch.testing.assert_close(ordered, torch.sort(seq).values)
        expected = (seq <= query.unsqueeze(-1) if b['right']['literal'] else seq < query.unsqueeze(-1)).sum(-1)
        actual, = case.materialize()(*sample)
        torch.testing.assert_close(actual, expected.to(torch.int32 if b['out_int32']['literal'] else torch.int64))
    assert len(shapes) == 3
