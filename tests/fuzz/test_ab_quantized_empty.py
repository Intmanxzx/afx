import json
import pytest
torch = pytest.importorskip('torch')
from nnsmith.stateful import StatefulGraph
from nnsmith.stateful_torch import materialize_fx
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3 import optimizer_family, quantized_family
from autofusex.workloads.fuzz.nnsmith.v3.execution import run
from autofusex.workloads.fuzz.nnsmith.operator_metadata import OPERATORS


@pytest.mark.parametrize('target', [r.target for r in OPERATORS if optimizer_family.supports(r.target) or quantized_family.supports(r.target)])
def test_serialized_quantized_or_optimizer_case(target):
    family = optimizer_family if optimizer_family.supports(target) else quantized_family
    for number in range(5):
        seed = ABSeed.create(number, targets=[target])
        graph, inputs, outputs = family.make_case(seed, target)
        restored = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
        g2, x2, o2 = family.make_case(ABSeed.parse(str(seed)), target)
        assert restored.to_dict() == g2.to_dict()
        torch.testing.assert_close(inputs, x2, rtol=0, atol=0)
        torch.testing.assert_close(run(seed, materialize_fx(restored, outputs), inputs),
                                   run(seed, materialize_fx(g2, o2), x2), rtol=0, atol=0)


def test_empty_optimizer_state_is_generated_not_fixed_away():
    target = 'aten._fused_adam.default'
    seen = set()
    for number in range(20):
        graph, inputs, outputs = optimizer_family.make_case(ABSeed.create(number, targets=[target]), target)
        binding = graph.nodes[0].attributes['bindings']['max_exp_avg_sqs']
        values = inputs[binding['input']]
        seen.add(bool(values))
        if not values:
            typ = graph.values[graph.inputs[binding['input']]].type
            assert not typ.elements and typ.element_type.kind == 'tensor'
    assert seen == {False, True}


@pytest.mark.parametrize('target', ['aten.dequantize.self','aten.q_per_channel_zero_points.default'])
def test_dynamic_quantized_inputs_retain_integer_codes_and_qparams(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    cfg = SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=512,max_nodes=1,dynamic_variants=3)
    g = generate(ABSeed.create(0,dynamic=True,targets=[target],sampling=cfg))
    base, = g.inputs
    assert len({tuple(x.shape) for x, in g.shape_samples}) == 3
    for x, in g.shape_samples:
        raw = base.int_repr()
        for axis, size in enumerate(x.shape):
            raw = raw.index_select(axis,torch.arange(size) % base.shape[axis])
        assert torch.equal(x.int_repr(),raw)
        assert x.qscheme() == base.qscheme()
        if x.qscheme() == torch.per_channel_affine:
            axis = base.q_per_channel_axis()
            assert x.q_per_channel_axis() == axis
            idx = torch.arange(x.size(axis)) % base.size(axis)
            assert torch.equal(x.q_per_channel_scales(), base.q_per_channel_scales()[idx])
            assert torch.equal(x.q_per_channel_zero_points(), base.q_per_channel_zero_points()[idx])
        else:
            assert (x.q_scale(),x.q_zero_point()) == (base.q_scale(),base.q_zero_point())


@pytest.mark.parametrize('target', ['aten.empty_quantized.default', 'aten._empty_affine_quantized.default',
                                    'aten._empty_per_channel_affine_quantized.default'])
def test_dynamic_quantized_allocation_is_initialized_at_each_runtime_extent(target):
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    cfg = SamplingConfig(dim_min=2,dim_max=8,max_elem_per_tensor=128,max_nodes=1,dynamic_variants=3)
    case = generate(ABSeed.create(5, dynamic=True, targets=[target],sampling=cfg))
    alloc, fill = case.graph.nodes
    assert fill.target == 'aten.fill.Scalar' and fill.inputs == alloc.outputs
    assert alloc.outputs[0] not in case.outputs
    b = alloc.attributes['bindings']; fn = case.materialize()
    for sample in case.shape_samples:
        source = sample[b['size']['shape_of']]
        assert preflight_budget(fn,sample,128)['status'] == 'checked'
        y, = fn(*sample)
        assert y.is_quantized and y.shape == source.shape
        torch.testing.assert_close(y.dequantize(), torch.ones(y.shape))
        if 'scales' in b:
            scales = sample[b['scales']['input']]
            assert scales.numel() == source.size(y.q_per_channel_axis())
            wrong = list(sample); wrong[b['scales']['input']] = scales[:1]
            with pytest.raises(ValueError, match='channel extent mismatch'):
                preflight_budget(fn,tuple(wrong),128)
