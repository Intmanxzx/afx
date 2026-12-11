import pytest


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('zero', [0, 4])
def test_quantized_axis_and_zero_point_obey_seed_policies(axis, zero):
    import torch
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.quantized_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    target = 'aten.quantize_per_channel.default'
    seed = ABSeed.create(4, targets=[target], sampling=SamplingConfig(dim_min=2,dim_max=4),
        distributions={'quant_axis': Distribution('categorical',weights=tuple(int(i==axis) for i in range(2))),
                       'zero_point': Distribution('categorical',weights=tuple(int(i==zero) for i in range(5)))})
    graph, inputs, outputs = make_case(seed, target)
    fn = materialize_fx(graph, outputs)
    result = run(seed, fn, inputs)[0]
    assert result.q_per_channel_axis() == axis
    assert torch.all(result.q_per_channel_zero_points() == zero)
    rebuilt, ri, ro = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(result, run(seed, materialize_fx(rebuilt, ro), ri)[0], rtol=0,atol=0)


def test_per_channel_parameters_vary_and_reconstruct():
    import torch
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.quantized_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    target = 'aten.quantize_per_channel.default'
    scales_vary = zeros_vary = False
    for number in range(10):
        seed = ABSeed.create(number, targets=[target], sampling=SamplingConfig(dim_min=8,dim_max=8))
        graph, inputs, outputs = make_case(seed,target)
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)),target)
        torch.testing.assert_close(inputs,replay_inputs,rtol=0,atol=0)
        result = run(seed,materialize_fx(graph,outputs),inputs)[0]
        scales_vary |= result.q_per_channel_scales().unique().numel()>1
        zeros_vary |= result.q_per_channel_zero_points().unique().numel()>1
        torch.testing.assert_close(result,run(seed,materialize_fx(rebuilt,replay_outputs),replay_inputs)[0],rtol=0,atol=0)
    assert scales_vary and zeros_vary


@pytest.mark.parametrize('enabled',[False,True])
def test_fake_quant_enabled_policy_controls_actual_operation(enabled):
    import torch
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.quantized_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    target='aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams.default'
    seed=ABSeed.create(4,targets=[target],sampling=SamplingConfig(dim_min=2,dim_max=4),
        distributions={'fake_quant_enabled':Distribution('categorical',weights=(int(not enabled),int(enabled)))})
    graph,inputs,outputs=make_case(seed,target)
    bindings=graph.nodes[0].attributes['bindings']
    flag=inputs[bindings['fake_quant_enabled']['input']]
    assert bool(flag.item()) is enabled
    result=run(seed,materialize_fx(graph,outputs),inputs)
    if not enabled:
        torch.testing.assert_close(result[0],inputs[bindings['self']['input']],rtol=0,atol=0)
        assert result[1].all()


@pytest.mark.parametrize('target',['aten.quantize_per_tensor.tensors','aten.dequantize.list','aten.dequantize.tensors'])
@pytest.mark.parametrize('count',[1,4])
def test_quantized_tensor_list_length_policy_matches_parameters(target,count):
    import torch
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.quantized_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    seed=ABSeed.create(5,targets=[target],sampling=SamplingConfig(dim_min=2,dim_max=4),
        distributions={'quant_list_length':Distribution('categorical',weights=tuple(int(i==count) for i in range(1,5)))})
    graph,inputs,outputs=make_case(seed,target)
    assert len(inputs[0])==count
    if target.startswith('aten.quantize'):
        assert inputs[1].numel()==inputs[2].numel()==count
    result=run(seed,materialize_fx(graph,outputs),inputs)
    assert len(result[0])==count
    rebuilt,ri,ro=make_case(ABSeed.parse(str(seed)),target)
    assert graph.to_dict()==rebuilt.to_dict()
    torch.testing.assert_close(result,run(seed,materialize_fx(rebuilt,ro),ri),rtol=0,atol=0)


def test_quantized_list_has_independent_shapes_values_and_parameters():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.quantized_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    target='aten.quantize_per_tensor.tensors'
    varied_shape = varied_scale = varied_zero = False
    for number in range(8):
        seed=ABSeed.create(number,targets=[target],sampling=SamplingConfig(dim_min=2,dim_max=5),
            distributions={'quant_list_length':Distribution('categorical',weights=(0,0,0,1))})
        graph,inputs,outputs=make_case(seed,target)
        _,again,_=make_case(ABSeed.parse(str(seed)),target)
        torch.testing.assert_close(inputs,again,rtol=0,atol=0)
        values,scales,zeros=inputs
        assert len({v.untyped_storage()._cdata for v in values})==4
        varied_shape |= len({tuple(v.shape) for v in values})>1
        varied_scale |= scales.unique().numel()>1
        varied_zero |= zeros.unique().numel()>1
    assert varied_shape and varied_scale and varied_zero
