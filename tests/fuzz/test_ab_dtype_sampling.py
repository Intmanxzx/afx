import pytest
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.nnsmith.v3.dtype_sampling import choose, REAL, COMPLEX, INTEGER


@pytest.mark.parametrize('mode,names', [('float16',{'float16'}),('float32',{'float32'}),('mixed',{'float16','float32'})])
def test_dtype_mode_intersection(mode,names):
    seen = {str(choose(ABSeed.create(i, sampling=SamplingConfig(dtype_mode=mode)), 'aten.mm.default', REAL+COMPLEX)).split('.')[-1] for i in range(40)}
    assert seen == names


def test_incompatible_dtype_is_explicit():
    seed = ABSeed.create(1, sampling=SamplingConfig(dtype_mode='mixed'))
    with pytest.raises(ValueError, match='no compatible'):
        choose(seed, 'aten.view_as_real.default', COMPLEX)


@pytest.mark.parametrize('name', REAL+COMPLEX+INTEGER+('bool',))
def test_cat_all_dtype_choices_execute_and_replay(name):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    domain = REAL+COMPLEX+INTEGER+('bool',)
    policy = Distribution('categorical',weights=tuple(int(n==name) for n in domain))
    target='aten.cat.default'
    seed=ABSeed.create(3,sampling=SamplingConfig(dim_max=8,max_elem_per_tensor=512),targets=[target],distributions={'dtype':policy})
    graph,inputs,outputs=make_case(seed,target)
    assert all(t.dtype==getattr(torch,name) for t in inputs[0])
    actual=materialize_fx(graph,outputs)(*inputs)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    assert graph.to_dict()==g2.to_dict()
    torch.testing.assert_close(actual,materialize_fx(g2,o2)(*x2),rtol=0,atol=0)


@pytest.mark.parametrize('target', ['aten.mm.default','aten.bmm.default','aten.addmm.default','aten.baddbmm.default','aten.addbmm.default','aten.mv.default','aten.addmv.default','aten.dot.default','aten.vdot.default','aten.inner.default','aten.outer.default','aten.addr.default','aten.linear.default','aten.bilinear.default','aten.einsum.default','aten.matmul.default'])
@pytest.mark.parametrize('name', REAL+COMPLEX+INTEGER)
def test_matrix_dtype_domain_execution(target,name):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    domain=REAL+COMPLEX+INTEGER
    policy=Distribution('categorical',weights=tuple(int(n==name) for n in domain))
    seed=ABSeed.create(5,sampling=SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512,value_dist_mode="uniform"),targets=[target],distributions={'dtype':policy})
    graph,inputs,outputs=make_case(seed,target)
    actual=materialize_fx(graph,outputs)(*inputs)
    assert actual[0].dtype==getattr(torch,name)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    assert graph.to_dict()==g2.to_dict()
    torch.testing.assert_close(actual,materialize_fx(g2,o2)(*x2),rtol=0,atol=0)


@pytest.mark.parametrize('target',['aten.reshape.default','aten.transpose.int','aten.expand.default','aten.diag_embed.default','aten.unfold.default','aten.diff.default'])
@pytest.mark.parametrize('name',REAL+COMPLEX+INTEGER+('bool',))
def test_view_dtype_domains(target,name):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    domain=REAL+COMPLEX+INTEGER+('bool',)
    policy=Distribution('categorical',weights=tuple(int(n==name) for n in domain))
    seed=ABSeed.create(2,sampling=SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512,value_dist_mode='uniform'),targets=[target],distributions={'dtype':policy})
    graph,inputs,outputs=make_case(seed,target)
    assert inputs[0].dtype==getattr(torch,name)
    actual=materialize_fx(graph,outputs)(*inputs)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    torch.testing.assert_close(actual,materialize_fx(g2,o2)(*x2),rtol=0,atol=0)


def test_complex_view_rejects_real_only_modes():
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    target='aten.view_as_real.default'
    seed=ABSeed.create(1,sampling=SamplingConfig(dtype_mode='mixed',dim_max=8),targets=[target])
    with pytest.raises(ValueError,match='no compatible'):
        make_case(seed,target)


@pytest.mark.parametrize('name',COMPLEX)
def test_complex_view_preserves_component_precision(name):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target='aten.view_as_real.default'
    policy=Distribution('categorical',weights=tuple(int(n==name) for n in COMPLEX))
    seed=ABSeed.create(1,sampling=SamplingConfig(dim_max=8),targets=[target],distributions={'dtype':policy})
    graph,inputs,outputs=make_case(seed,target)
    result=materialize_fx(graph,outputs)(*inputs)[0]
    assert inputs[0].dtype==getattr(torch,name)
    assert result.dtype==(torch.float64 if name=='complex128' else torch.float32)


from autofusex.workloads.fuzz.nnsmith.v3.sort_family import dtype_domain
@pytest.mark.parametrize('target,name',[(target,name) for target in (
    'aten.sort.default','aten._unique2.default','aten.searchsorted.Tensor',
    'aten.isin.Tensor_Tensor','aten.quantile.default','aten.nonzero.default')
    for name in dtype_domain(target)])
def test_sort_search_dtype_execution(target,name):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    domain=dtype_domain(target)
    policy=Distribution('categorical',weights=tuple(int(n==name) for n in domain))
    seed=ABSeed.create(3,sampling=SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512),targets=[target],distributions={'dtype':policy})
    graph,inputs,outputs=make_case(seed,target)
    assert inputs[0].dtype==getattr(torch,name)
    actual=materialize_fx(graph,outputs)(*inputs)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    torch.testing.assert_close(actual,materialize_fx(g2,o2)(*x2),rtol=0,atol=0)


from autofusex.workloads.fuzz.nnsmith.v3.reduce_family import dtype_domain as reduce_dtype_domain
@pytest.mark.parametrize('target,name',[(target,name) for target in (
    'aten.sum.dim_IntList','aten.prod.dim_int','aten.cumsum.default',
    'aten.mean.dim','aten.var.dim','aten.any.dim','aten.all.dim',
    'aten.amin.default','aten.amax.default','aten.cummin.default')
    for name in reduce_dtype_domain(target)])
def test_reduce_dtype_and_promotion(target,name):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    domain=reduce_dtype_domain(target)
    policy=Distribution('categorical',weights=tuple(int(n==name) for n in domain))
    seed=ABSeed.create(3,sampling=SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512,value_dist_mode='uniform'),targets=[target],distributions={'dtype':policy, 'explicit_dtype': Distribution('categorical', weights=(1, 0))})
    graph,inputs,outputs=make_case(seed,target)
    assert inputs[0].dtype==getattr(torch,name)
    actual=materialize_fx(graph,outputs)(*inputs)
    if target.startswith(('aten.sum.','aten.prod.','aten.cumsum.')) and name in INTEGER+('bool',):
        assert actual[0].dtype==torch.int64
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    torch.testing.assert_close(actual,materialize_fx(g2,o2)(*x2),rtol=0,atol=0)


from autofusex.workloads.fuzz.nnsmith.v3.index_family import dtype_domain as index_dtype_domain
@pytest.mark.parametrize('target,name',[(target,name) for target in (
    'aten.gather.default','aten.index_select.default','aten.index_copy.default',
    'aten.masked_select.default','aten.masked_scatter.default','aten.take.default',
    'aten.take_along_dim.default','aten.embedding.default',
    'aten.select_scatter.default','aten.slice_scatter.default')
    for name in index_dtype_domain(target)])
def test_index_data_dtype_domains(target,name):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    domain=index_dtype_domain(target)
    policy=Distribution('categorical',weights=tuple(int(n==name) for n in domain))
    seed=ABSeed.create(4,sampling=SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512,value_dist_mode='uniform'),targets=[target],distributions={'dtype':policy})
    graph,inputs,outputs=make_case(seed,target)
    assert inputs[0].dtype==getattr(torch,name)
    actual=materialize_fx(graph,outputs)(*inputs)
    assert actual[0].dtype==getattr(torch,name)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    torch.testing.assert_close(actual,materialize_fx(g2,o2)(*x2),rtol=0,atol=0)


@pytest.mark.parametrize('target',['aten.native_layer_norm.default','aten.native_layer_norm_backward.default','aten._native_batch_norm_legit.default','aten._fused_adam.default','aten._fused_sgd.default'])
@pytest.mark.parametrize('name',REAL)
def test_norm_optimizer_real_dtypes(target,name):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    policy=Distribution('categorical',weights=tuple(int(n==name) for n in REAL))
    seed=ABSeed.create(7,sampling=SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512,value_dist_mode='uniform'),targets=[target],distributions={'dtype':policy})
    graph,inputs,outputs=make_case(seed,target)
    first=inputs[0][0] if isinstance(inputs[0],list) else inputs[0]
    assert first.dtype==getattr(torch,name)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    assert graph.to_dict()==g2.to_dict()
    torch.testing.assert_close(run(seed,materialize_fx(graph,outputs),inputs),run(seed,materialize_fx(g2,o2),x2),rtol=0,atol=0)


@pytest.mark.parametrize('target,domain', [
    ('aten.index.Tensor', REAL + INTEGER + COMPLEX + ('bool',)),
    ('aten.embedding_bag.default', REAL),
    ('aten.sort.Tensor', REAL + INTEGER + ('bool',)),
])
def test_index_extra_seed_selects_requested_dtype(target, domain):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    for name in domain:
        cfg = SamplingConfig(dim_min=2, dim_max=6, dtype_mode='all', value_dist_mode='uniform')
        seed = ABSeed.create(0, sampling=cfg, targets=[target], distributions={
            'dtype': Distribution('categorical', weights=tuple(int(x == name) for x in domain))})
        graph, inputs, outputs = make_case(seed, target)
        data = inputs[0][0] if isinstance(inputs[0], list) else inputs[0]
        assert data.dtype == getattr(torch, name)
        if target != 'aten.sort.Tensor':
            idx = inputs[1][0] if isinstance(inputs[1], list) else inputs[1]
            assert idx.dtype == torch.int64
        materialize_fx(graph, outputs)(*inputs)


@pytest.mark.parametrize('mode,expected', [('all', set(REAL)), ('mixed', {'float16', 'float32'}),
                                           ('float16', {'float16'}), ('float32', {'float32'})])
def test_optimizer_default_dtype_domain_without_policy_override(mode, expected):
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    target = 'aten._fused_adam.default'
    seen = set()
    for i in range(24):
        seed = ABSeed.create(i, targets=[target], sampling=SamplingConfig(dim_min=2, dim_max=4,
                             dtype_mode=mode, value_dist_mode='uniform'), distributions={
                             'optimizer_length': Distribution('categorical', weights=(0, 1, 0))})
        graph, inputs, _ = make_case(seed, target)
        b = graph.nodes[0].attributes['bindings']
        params = inputs[b['self']['input']]
        assert len(params) == 2 and params[0].dtype == params[1].dtype
        seen.add(str(params[0].dtype).split('.')[-1])
    assert seen == expected


@pytest.mark.parametrize('target', ['aten.sum.dim_IntList','aten.prod.dim_int','aten.cumsum.default',
    'aten.cumprod.default','aten.mean.dim','aten.nanmean.default','aten.nansum.default',
    'aten.softmax.int','aten.log_softmax.int','aten._safe_softmax.default'])
def test_explicit_reduce_dtype_is_cast_before_operation(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed = ABSeed.create(8, targets=[target], sampling=SamplingConfig(dim_min=2,dim_max=4,
        dtype_mode='float32', value_dist_mode='uniform'), distributions={'explicit_dtype':
        Distribution('categorical', weights=(0,1)), 'reduce_dtype':Distribution('categorical', weights=(0,0,0,1))})
    g,xs,outs = make_case(ABSeed.parse(str(seed)),target)
    bindings = g.nodes[0].attributes['bindings']; x, = xs
    assert x.dtype == torch.float32 and bindings['dtype']['literal'] == 7
    result, = materialize_fx(g,outs)(*xs)
    _,packet,overload = target.split('.')
    params = {k:b['literal'] for k,b in bindings.items() if k not in ('self','dtype')}
    expected = getattr(getattr(torch.ops.aten,packet),overload)(x.double(),**params)
    torch.testing.assert_close(result,expected,rtol=0,atol=0)
