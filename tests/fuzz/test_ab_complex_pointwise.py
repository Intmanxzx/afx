import pytest


@pytest.mark.parametrize('target',['aten.imag.default','aten.real.default','aten.conj.default','aten._conj.default'])
@pytest.mark.parametrize('dtype',['complex64','complex128'])
def test_complex_pointwise_policy_and_replay(target,dtype):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.elementwise_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.dtype_sampling import REAL, COMPLEX
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    domain=COMPLEX if target in {'aten.imag.default', 'aten._conj.default'} else REAL+COMPLEX
    seed=ABSeed.create(2,targets=[target],sampling=SamplingConfig(dim_min=2,dim_max=4,dtype_mode='all'),
        distributions={'dtype':Distribution('categorical',weights=tuple(int(n==dtype) for n in domain))})
    graph,inputs,outputs=make_case(seed,target)
    assert inputs[0].dtype==getattr(torch,dtype)
    fn=materialize_fx(graph,outputs)
    torch.testing.assert_close(run(seed,fn,inputs),run(seed,fn,inputs),rtol=0,atol=0)


def test_imag_rejects_float_only_but_real_and_conj_accept_real():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.elementwise_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    for target in ['aten.imag.default','aten.real.default','aten.conj.default','aten._conj.default']:
        seed=ABSeed.create(1,targets=[target],sampling=SamplingConfig(dim_max=4,dtype_mode='float32'))
        if target in {'aten.imag.default', 'aten._conj.default'}:
            with pytest.raises(ValueError,match='no compatible'):make_case(seed,target)
        else:
            _,inputs,_=make_case(seed,target)
            assert inputs[0].dtype==torch.float32


@pytest.mark.parametrize('target', ['aten.complex.default', 'aten.polar.default'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_complex_constructors_use_corresponding_real_storage(target, dtype):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.elementwise_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    domain = ('float32', 'float64') if target == 'aten.polar.default' else ('float16', 'float32', 'float64')
    seed = ABSeed.create(2, targets=[target], sampling=SamplingConfig(
        dim_min=2, dim_max=4, dtype_mode='all'), distributions={
            'dtype': Distribution('categorical', weights=tuple(int(n == dtype) for n in domain))})
    graph, inputs, outputs = make_case(seed, target)
    assert all(value.dtype == getattr(torch, dtype) for value in inputs)
    fn = materialize_fx(graph, outputs)
    result = run(seed, fn, inputs)
    assert result[0].dtype == (torch.complex64 if dtype == 'float32' else torch.complex128)
    torch.testing.assert_close(result, run(ABSeed.parse(str(seed)), fn, inputs), rtol=0, atol=0)
