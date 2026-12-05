import pytest
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution


@pytest.mark.parametrize('target',['aten.gather.default','aten.index_add.default','aten.scatter_add.default'])
@pytest.mark.parametrize('pattern',['unique','repeated','constant'])
def test_index_patterns_and_replay(target,pattern):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed=ABSeed.create(5,sampling=SamplingConfig(dim_min=4,dim_max=4,max_elem_per_tensor=512,value_dist_mode='uniform'),targets=[target],distributions={
        'index_pattern':Distribution('categorical',weights=tuple(int(p==pattern) for p in ('unique','repeated','constant'))),
        'index_count':Distribution('categorical',weights=(0,0,0,1))})
    graph,inputs,outputs=make_case(seed,target)
    bindings=graph.nodes[0].attributes['bindings']
    index=inputs[bindings['index']['input']]
    assert index.min()>=0 and index.max()<4
    if pattern=='constant':assert index.unique().numel()==1
    if pattern=='unique':assert index.unique().numel()==4
    actual=materialize_fx(graph,outputs)(*inputs)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    assert graph.to_dict()==g2.to_dict()
    torch.testing.assert_close(actual,materialize_fx(g2,o2)(*x2),rtol=0,atol=0)
    if pattern=='constant' and target=='aten.scatter_add.default':
        dim=bindings['dim']['literal']
        src=inputs[bindings['src']['input']]
        expected=inputs[0].clone()
        selector=[slice(None)]*expected.ndim
        selector[dim]=int(index.flatten()[0])
        expected[tuple(selector)]+=src.sum(dim)
        torch.testing.assert_close(actual[0],expected)


@pytest.mark.parametrize('target,policies', [
    ('aten.select_copy.int', {'select_index': (0, 0, 1, 0)}),
    ('aten.slice_copy.Tensor', {'slice_start': (0, 1, 0, 0), 'slice_end': (0, 1, 0)}),
    ('aten.slice_inverse.default', {'slice_start': (0, 1, 0, 0), 'slice_end': (0, 1, 0)}),
    ('aten.index.Tensor', {'index_count': (0, 0, 1, 0)}),
    ('aten.index_put.default', {'index_count': (0, 0, 1, 0)}),
    ('aten.embedding_bag.default', {'index_count': (0, 0, 1, 0)}),
    ('aten.index.list_Tensor', {'lookup_index': (0, 0, 1)}),
])
def test_advanced_index_parameter_policies(target, policies):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed = ABSeed.create(1, targets=[target], sampling=SamplingConfig(dim_min=4, dim_max=4,
        dtype_mode='float32'), distributions={k: Distribution('categorical', weights=v) for k,v in policies.items()})
    g, xs, outs = make_case(seed, target)
    b = g.nodes[0].attributes['bindings']
    if 'select_index' in policies: assert b['index']['literal'] == 2
    if 'slice_start' in policies: assert (b['start']['literal'], b['end']['literal']) == (1, 3)
    if 'index_count' in policies:
        indices = xs[b['indices']['input']]
        assert (indices[0] if isinstance(indices, list) else indices).numel() == 3
    if 'lookup_index' in policies: assert xs[0][2] is xs[1]
    g2, xs2, outs2 = make_case(ABSeed.parse(str(seed)), target)
    assert g.to_dict() == g2.to_dict()
    torch.testing.assert_close(materialize_fx(g, outs)(*xs), materialize_fx(g2, outs2)(*xs2), rtol=0, atol=0)


@pytest.mark.parametrize('target', ['aten.embedding_bag.default', 'aten.embedding_bag.padding_idx', 'aten._embedding_bag.default'])
@pytest.mark.parametrize('cut', [0, 2, 4])
@pytest.mark.parametrize('padding_idx', [-1, 2])
def test_weighted_bags_match_segmented_sum(target, cut, padding_idx):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    def only(size, k):
        return Distribution('categorical', weights=tuple(int(i == k) for i in range(size)))
    seed = ABSeed.create(1, targets=[target], sampling=SamplingConfig(dim_min=4, dim_max=4,
        dtype_mode='float32'), distributions={'index_count': only(4, 3), 'mode': only(3, 0),
        'weighted_bag': only(2, 1), 'bag_split': only(5, cut), 'include_last_offset': only(2, 1),
        'padding_idx': only(5, padding_idx + 1)})
    g, xs, outputs = make_case(ABSeed.parse(str(seed)), target)
    weight, ids, offsets, per_sample = xs
    assert offsets.tolist() == [0, cut, 4]
    actual = materialize_fx(g, outputs)(*xs)[0]
    terms = weight[ids] * per_sample[:, None]
    if target != 'aten.embedding_bag.default':
        padding = g.nodes[0].attributes['bindings']['padding_idx']['literal']
        assert padding == padding_idx
        # The public overload normalizes negative indices; the internal
        # overload takes -1 as its no-padding sentinel.
        if target == 'aten.embedding_bag.padding_idx':
            padding %= weight.size(0)
        terms[ids == padding] = 0
    torch.testing.assert_close(actual, torch.stack((terms[:cut].sum(0), terms[cut:].sum(0))))


@pytest.mark.parametrize('target', ['aten.embedding.default', 'aten.embedding_bag.default',
    'aten._embedding_bag.default', 'aten.embedding_bag.padding_idx'])
@pytest.mark.parametrize('sparse', [False, True])
def test_embedding_gradient_layout_and_padding(target, sparse):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    force = lambda k: Distribution('categorical', weights=(int(not k), int(k)))
    seed = ABSeed.create(3, targets=[target], sampling=SamplingConfig(dim_min=4, dim_max=4,
        max_elem_per_tensor=16, dtype_mode='float32'), distributions={'mode': Distribution('categorical', weights=(1,0,0)),
        'weighted_bag': force(False), 'sparse': force(sparse), 'scale_grad_by_freq': force(False),
        'index_count': Distribution('categorical', weights=(0,0,0,1)),
        'padding_idx': Distribution('categorical', weights=(0,0,1,0,0))})
    g, xs, outputs = make_case(seed, target)
    weight, ids = xs[:2]
    weight.requires_grad_()
    ids.copy_(torch.tensor([0,1,1,3]))
    materialize_fx(g, outputs)(*xs)[0].sum().backward()
    grad = weight.grad
    assert grad.is_sparse == sparse
    expected = torch.zeros_like(weight)
    for idx in ids.tolist():
        if idx != 1 or target == 'aten.embedding_bag.default': expected[idx] += 1
    torch.testing.assert_close(grad.to_dense(), expected)


def test_embedding_count_policy_uses_query_domain_not_table_axis():
    pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    seed = ABSeed.create(0, targets=['aten.embedding.default'], sampling=SamplingConfig(dim_min=4,
        dim_max=4, max_elem_per_tensor=32, dtype_mode='float32'), distributions={
        'index_count': Distribution('categorical', weights=(0,0,0,0,0,0,0,1))})
    _, (_, ids), _ = make_case(seed, 'aten.embedding.default')
    assert ids.shape == (8,)


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('target', ['aten.gather.default', 'aten.gather_backward.default'])
def test_gather_grad_uses_sampled_layout_and_accumulates(sparse, target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed = ABSeed.create(3, targets=[target], sampling=SamplingConfig(dim_min=4, dim_max=4,
        max_elem_per_tensor=512, dtype_mode='float32', value_dist_mode='uniform'), distributions={
        'sparse_grad': Distribution('categorical', weights=(int(not sparse), int(sparse))),
        'index_count': Distribution('categorical', weights=(0,0,0,1)),
        'index_pattern': Distribution('categorical', weights=(0,0,1))})
    graph, xs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    assert bindings['sparse_grad']['literal'] == sparse
    x = xs[bindings['self']['input']]; index = xs[bindings['index']['input']]
    fn = materialize_fx(graph, outputs)
    if target == 'aten.gather.default':
        x.requires_grad_(); fn(*xs)[0].sum().backward(); grad = x.grad
        source = torch.ones_like(index, dtype=x.dtype)
    else:
        grad = fn(*xs)[0]; source = xs[bindings['grad']['input']]
    expected = torch.zeros_like(x).scatter_add_(bindings['dim']['literal'], index, source)
    assert grad.is_sparse == sparse
    torch.testing.assert_close(grad.to_dense(), expected)


def test_sparse_gather_rejects_oversized_coordinate_matrix():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_operator, generation_budget, preflight_budget
    op = torch.ops.aten.gather_backward.default
    class Module(torch.nn.Module):
        def forward(self, x, idx): return op(x, x, 0, idx, True)
    x = torch.ones(3,3); idx = torch.zeros_like(x, dtype=torch.long)
    with generation_budget(9), pytest.raises(ValueError, match='sparse gather coordinates'):
        preflight_operator(op, (x, x, 0, idx, True), {})
    with pytest.raises(ValueError, match='sparse gather coordinates'):
        preflight_budget(torch.fx.symbolic_trace(Module()), (x, idx), 9)


@pytest.mark.parametrize('packet', ['take', 'put', 'take_along_dim'])
def test_flat_index_patterns_match_native_flat_semantics(packet):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target = f'aten.{packet}.default'
    def force(*weights): return Distribution('categorical', weights=weights)
    config = SamplingConfig(dim_min=4, dim_max=4, max_elem_per_tensor=512, dtype_mode='float32')
    policies = {'flatten_indices': force(0,1), 'accumulate': force(0,1),
                'index_pattern': force(0,0,1), 'index_sign': force(0,1,0)}
    multi_axis = False
    for number in range(8):
        seed = ABSeed.create(number, targets=[target], sampling=config, distributions=policies)
        graph, inputs, outputs = make_case(seed, target)
        x, idx = inputs[:2]; actual, = materialize_fx(graph, outputs)(*inputs)
        multi_axis |= idx.numel() > max(x.shape)
        assert idx.unique().numel() == 1
        if packet == 'take_along_dim':
            assert graph.nodes[0].attributes['bindings']['dim']['literal'] is None
            assert (idx >= 0).all()
        else: assert (idx < 0).all()
        if packet == 'put':
            expected = x.clone(); expected.flatten()[idx[0]] += inputs[2].sum()
        else: expected = x.flatten()[idx]
        torch.testing.assert_close(actual, expected)
    assert multi_axis


def test_put_overwrite_checks_normalized_offsets_after_shape_change():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import budgeted_interpreter
    class Put(torch.nn.Module):
        def forward(self, x, idx, src): return torch.ops.aten.put.default(x, idx, src, False)
    run = budgeted_interpreter(torch.fx.symbolic_trace(Put()), 8)
    idx, src = torch.tensor([1, -2]), torch.tensor([7., 8.])
    torch.testing.assert_close(run(torch.zeros(4), idx, src), torch.tensor([0.,7.,8.,0.]))
    with pytest.raises(ValueError, match='indices collide'): run(torch.zeros(3), idx, src)
