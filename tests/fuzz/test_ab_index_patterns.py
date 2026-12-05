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
