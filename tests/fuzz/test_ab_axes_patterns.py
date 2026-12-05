import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.nnsmith.v3.parameters import generate, ParameterContext
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('sign',['positive','negative','mixed'])
@pytest.mark.parametrize('order',['sorted','shuffled'])
def test_axes_unique_after_normalization(sign,order):
    policies={'axes_sign':Distribution('categorical',weights=tuple(int(x==sign) for x in ('positive','negative','mixed'))),
              'axes_order':Distribution('categorical',weights=tuple(int(x==order) for x in ('sorted','shuffled')))}
    for number in range(30):
        seed=ABSeed.create(number,distributions=policies)
        axes=generate('axes',seed,'test',ParameterContext(4))
        assert axes==generate('axes',ABSeed.parse(str(seed)),'test',ParameterContext(4))
        assert len({a%4 for a in axes})==len(axes)
        assert all(-4<=a<4 for a in axes)
        if sign=='negative':assert all(a<0 for a in axes)
        if sign=='positive':assert all(a>=0 for a in axes)
        if order=='sorted':assert [a%4 for a in axes]==sorted(a%4 for a in axes)


@pytest.mark.parametrize('target',['aten.sum.dim_IntList','aten.mean.dim','aten.flip.default','aten.sum_to_size.default'])
def test_negative_axes_actual_execution(target):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    for number in range(5):
        seed=ABSeed.create(number,sampling=SamplingConfig(dim_min=2,dim_max=4,max_elem_per_tensor=128,dtype_mode='float32'),targets=[target],distributions={'axes_sign':Distribution('categorical',weights=(0,1,0))})
        graph,inputs,outputs=make_case(seed,target)
        g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
        assert graph.to_dict()==g2.to_dict()
        torch.testing.assert_close(materialize_fx(graph,outputs)(*inputs),materialize_fx(g2,o2)(*x2),rtol=0,atol=0)
