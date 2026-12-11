import pytest
from autofusex.workloads.fuzz.nnsmith.v3.value_sampling import tensor
from autofusex.workloads.fuzz.nnsmith.v3.execution import run


@pytest.mark.parametrize('mode',['uniform','log_scale','llm','recommendation'])
@pytest.mark.parametrize('dtype',['float16','float32','float64','complex64','int8','uint8','int64','bool'])
def test_value_profiles_dtype_and_reconstruction(mode,dtype):
    torch=pytest.importorskip('torch')
    state=torch.random.get_rng_state().clone()
    a=tensor((1000,),dtype=getattr(torch,dtype),generator=torch.Generator().manual_seed(42),mode=mode)
    b=tensor((1000,),dtype=getattr(torch,dtype),generator=torch.Generator().manual_seed(42),mode=mode)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert torch.equal(state,torch.random.get_rng_state())
    assert torch.isfinite(a).all()


def test_profile_statistics_and_weight_roles():
    torch=pytest.importorskip('torch')
    def draw(mode,weight=False):
        return tensor((10000,),dtype=torch.float64,generator=torch.Generator().manual_seed(7),mode=mode,weight=weight)
    uniform=draw('uniform');log=draw('log_scale');llm=draw('llm');rec=draw('recommendation')
    assert uniform.min()>=3 and uniform.max()<7
    assert log.min()<0 and log.max()>1000 and log.abs().min()<.001
    assert (llm.abs()>10).sum()>100
    assert rec.min()>=0 and rec.max()<1
    assert .018<draw('llm',True).std()<.022
    assert .009<draw('recommendation',True).std()<.011


@pytest.mark.parametrize('mode',['uniform','log_scale','llm','recommendation'])
def test_view_uses_actual_seed_value_profile(mode):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target='aten.transpose.int'
    seed=ABSeed.create(9,sampling=SamplingConfig(dim_min=17,dim_max=17,max_elem_per_tensor=8192,value_dist_mode=mode),targets=[target])
    graph,inputs,outputs=make_case(seed,target)
    gen=torch.Generator().manual_seed(seed.rng(target+'/data').getrandbits(63))
    expected=tensor(inputs[0].shape,dtype=inputs[0].dtype,generator=gen,mode=mode)
    torch.testing.assert_close(inputs[0],expected,rtol=0,atol=0)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    torch.testing.assert_close(run(seed,materialize_fx(graph,outputs),inputs),run(seed,materialize_fx(g2,o2),x2),rtol=0,atol=0)


@pytest.mark.parametrize('target,stream,weight', [('aten.sum.dim_IntList','/data',False),('aten.gather.default','/values',False),('aten.add.Tensor','/values',False),('aten.relu.default','/values',False),('aten.sigmoid.default','/values',False),('aten.embedding.default','/values',True),('aten.index.Tensor','/data',False),('aten.embedding_bag.default','/data',True),('aten._to_copy.default','/input',False),('aten.native_dropout.default','/input',False)])
@pytest.mark.parametrize('mode',['uniform','log_scale','llm','recommendation'])
def test_reduce_index_seed_profiles(target,stream,weight,mode):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed=ABSeed.create(2,sampling=SamplingConfig(dim_min=4,dim_max=17,max_elem_per_tensor=4096,value_dist_mode=mode),targets=[target])
    graph,inputs,outputs=make_case(seed,target)
    generator=torch.Generator().manual_seed(seed.rng(target+stream).getrandbits(63))
    expected=tensor(inputs[0].shape,dtype=inputs[0].dtype,generator=generator,mode=mode,weight=weight)
    torch.testing.assert_close(expected,inputs[0],rtol=0,atol=0)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    torch.testing.assert_close(run(seed,materialize_fx(graph,outputs),inputs),run(seed,materialize_fx(g2,o2),x2),rtol=0,atol=0)


@pytest.mark.parametrize('mode',['uniform','log_scale','llm','recommendation'])
def test_optimizer_profile_and_state_constraints(mode):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    target='aten._fused_adam.default'
    saw_amsgrad=False
    for number in range(12):
        seed=ABSeed.create(number,sampling=SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512,value_dist_mode=mode),targets=[target])
        graph,inputs,outputs=make_case(seed,target)
        bindings=graph.nodes[0].attributes['bindings']
        params=inputs[bindings['self']['input']]
        gen=torch.Generator().manual_seed(seed.rng(target+'/data').getrandbits(63))
        for value in params:
            expected=tensor(value.shape,dtype=value.dtype,generator=gen,mode=mode,weight=True)
            torch.testing.assert_close(value,expected,rtol=0,atol=0)
        squares=inputs[bindings['exp_avg_sqs']['input']]
        maxima=inputs[bindings['max_exp_avg_sqs']['input']]
        assert all((v>=0).all() for v in squares)
        if maxima:
            saw_amsgrad=True
            assert all((m>=v).all() for v,m in zip(squares,maxima))
        g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
        torch.testing.assert_close(run(seed,materialize_fx(graph,outputs),inputs),run(seed,materialize_fx(g2,o2),x2),rtol=0,atol=0)
    assert saw_amsgrad


@pytest.mark.parametrize('mode',['uniform','log_scale','llm','recommendation'])
@pytest.mark.parametrize('ties',['none','pairs','constant'])
def test_sort_profile_and_tie_factor(mode,ties):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from nnsmith.stateful_torch import materialize_fx
    target='aten.sort.default'
    policy=Distribution('categorical',weights=tuple(int(x==ties) for x in ('none','pairs','constant')))
    seed=ABSeed.create(2,sampling=SamplingConfig(dim_min=4,dim_max=17,max_elem_per_tensor=4096,value_dist_mode=mode),targets=[target],distributions={'ties':policy})
    graph,inputs,outputs=make_case(seed,target)
    gen=torch.Generator().manual_seed(seed.rng(target+'/data').getrandbits(63))
    expected=tensor(inputs[0].shape,dtype=inputs[0].dtype,generator=gen,mode=mode)
    flat=expected.flatten()
    if ties=='pairs':flat[1::2]=flat[0:2*(flat.numel()//2):2].clone()
    if ties=='constant':flat[:]=flat[0].clone()
    torch.testing.assert_close(inputs[0],expected,rtol=0,atol=0)
    g2,x2,o2=make_case(ABSeed.parse(str(seed)),target)
    torch.testing.assert_close(run(seed,materialize_fx(graph,outputs),inputs),run(seed,materialize_fx(g2,o2),x2),rtol=0,atol=0)


@pytest.mark.parametrize('target', ['aten._scaled_mm.default', 'aten._grouped_mm.default'])
@pytest.mark.parametrize('mode', ['uniform', 'log_scale', 'llm', 'recommendation'])
def test_low_precision_matrix_seed_profiles(target, mode):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed = ABSeed.create(4, targets=[target], sampling=SamplingConfig(
        dim_min=16, dim_max=32, max_elem_per_tensor=32768, value_dist_mode=mode))
    graph, inputs, outputs = make_case(seed, target)
    gen = torch.Generator().manual_seed(seed.rng(target + '/data').getrandbits(63))
    if target == 'aten._scaled_mm.default':
        source = tensor(inputs[0].shape, dtype=torch.float32, generator=gen, mode=mode)
        decoded = inputs[0].float() * inputs[2]
        # E4M3 rounds normals within 1/16 relative error and subnormals
        # within half the minimum step (2**-10 in encoded units).
        torch.testing.assert_close(decoded, source, rtol=1/16, atol=float(inputs[2]) * 2**-10)
    else:
        expected = tensor(inputs[0].shape, dtype=inputs[0].dtype, generator=gen, mode=mode)
        torch.testing.assert_close(inputs[0], expected, rtol=0, atol=0)
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    for a, b in zip(inputs, replay_inputs):
        torch.testing.assert_close(a.float(), b.float(), rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(
        run(seed, materialize_fx(graph, outputs), inputs),
        run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs),
        rtol=0, atol=0, equal_nan=True)
