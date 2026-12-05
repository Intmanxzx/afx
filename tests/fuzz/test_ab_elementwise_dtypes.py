import pytest


@pytest.mark.parametrize('target',['aten._foreach_abs.default','aten.erf.default','aten.sigmoid.default'])
@pytest.mark.parametrize('mode',['mixed','all'])
def test_elementwise_dtype_modes_sample_real_domain(target,mode):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.elementwise_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    seen=set()
    for number in range(30):
        seed=ABSeed.create(number,targets=[target],sampling=SamplingConfig(dim_min=2,dim_max=4,dtype_mode=mode,value_dist_mode='uniform'))
        graph,inputs,outputs=make_case(seed,target)
        x=inputs[0][0] if isinstance(inputs[0],list) else inputs[0]
        seen.add(x.dtype)
        fn=materialize_fx(graph,outputs)
        torch.testing.assert_close(run(seed,fn,inputs),run(ABSeed.parse(str(seed)),fn,inputs),rtol=0,atol=0)
    expected={torch.float16,torch.float32}
    if mode=='all': expected|={torch.bfloat16,torch.float64}
    assert seen==expected
