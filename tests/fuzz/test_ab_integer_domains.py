import pytest


@pytest.mark.parametrize('target',['aten.bitwise_and.Tensor','aten.gcd.default','aten.lcm.default'])
def test_integer_elementwise_all_mode_and_float_rejection(target):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.elementwise_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    seen=set()
    for number in range(40):
        seed=ABSeed.create(number,targets=[target],sampling=SamplingConfig(dim_min=2,dim_max=4,dtype_mode='all'))
        graph,inputs,outputs=make_case(seed,target)
        seen.add(inputs[0].dtype)
        fn=materialize_fx(graph,outputs)
        torch.testing.assert_close(run(seed,fn,inputs),run(seed,fn,inputs),rtol=0,atol=0)
    assert seen=={torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64}
    for mode in ['mixed','float16','float32']:
        seed=ABSeed.create(0,targets=[target],sampling=SamplingConfig(dtype_mode=mode))
        with pytest.raises(ValueError,match='no compatible'):
            make_case(seed,target)


@pytest.mark.parametrize('dtype',['uint8','int8','int16','int32','int64'])
def test_integer_dtype_policy_forces_actual_tensor(dtype):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.elementwise_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.dtype_sampling import INTEGER
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    target='aten.bitwise_and.Tensor'
    seed=ABSeed.create(1,targets=[target],sampling=SamplingConfig(dtype_mode='all',dim_max=4),
        distributions={'dtype':Distribution('categorical',weights=tuple(int(name==dtype) for name in INTEGER))})
    graph,inputs,outputs=make_case(seed,target)
    assert all(x.dtype==getattr(torch,dtype) for x in inputs)
