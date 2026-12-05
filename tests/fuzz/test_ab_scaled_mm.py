import torch

from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.matrix_extra_family import make_case
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from nnsmith.stateful_torch import materialize_fx


def test_scaled_mm_finite_encoded_inputs_and_dequantized_reference():
    target = 'aten._scaled_mm.default'
    for entropy in range(3):
        seed = ABSeed.create(entropy, targets=[target], sampling=SamplingConfig(
            dim_min=2, dim_max=16, max_elem_per_tensor=4096))
        graph, inputs, outputs = make_case(seed, target)
        lhs, rhs, scale_a, scale_b = inputs
        assert torch.isfinite(lhs.float()).all() and torch.isfinite(rhs.float()).all()
        assert scale_a > 0 and scale_b > 0
        assert rhs.stride(0) == 1
        actual, = materialize_fx(graph, outputs)(*inputs)
        expected = (lhs.float() * scale_a) @ (rhs.float() * scale_b)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-3)
        rebuilt, other_inputs, other_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert rebuilt.to_dict() == graph.to_dict() and other_outputs == outputs
        for left, right in zip(inputs, other_inputs):
            torch.testing.assert_close(left.float(), right.float(), rtol=0, atol=0)


def test_unaligned_b_scaled_mm_agrees_with_float_reference_across_samples():
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    target = 'aten._scaled_mm.default'
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_nodes=1, max_elem_per_tensor=512,
                         dynamic_variants=3, value_dist_mode='uniform')
    for n in range(4):
        case = generate(ABSeed.create(n, dynamic=True, targets=[target], sampling=cfg))
        fn = case.materialize()
        for a,b,sa,sb in case.shape_samples:
            assert a.shape[1] == b.shape[0]
            y, = fn(a,b,sa,sb)
            assert y.shape == (a.shape[0],b.shape[1])
            torch.testing.assert_close(y, (a.float()*sa) @ (b.float()*sb), rtol=2e-5, atol=1e-3)


def test_grouped_short_k_uses_bounded_row_pitch_in_each_dynamic_sample():
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    target = 'aten._grouped_mm.default'
    cfg = SamplingConfig(dim_min=2, dim_max=3, max_nodes=1, max_elem_per_tensor=96,
                         dynamic_variants=3, value_dist_mode='uniform')
    for n in range(5):
        g = generate(ABSeed.create(n, dynamic=True, targets=[target], sampling=cfg))
        fn = g.materialize()
        for x, y in g.shape_samples:
            assert x.shape[-1] <= 3 and x.stride(-2)*x.element_size() % 16 == 0
            assert y.stride(-1)*y.element_size() % 16 == 0
            z, = fn(x,y)
            torch.testing.assert_close(z, torch.bmm(x,y))
            for t in (x,y,z): assert t.untyped_storage().nbytes() <= 96*t.element_size()
