import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('rank', [1, 2, 3])
@pytest.mark.parametrize('target', ['aten.native_layer_norm.default', 'aten.native_layer_norm_backward.default', 'aten.rms_norm.default'])
def test_normalized_axes_against_independent_formula(target, rank):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seed = ABSeed.create(9, targets=[target],
        sampling=SamplingConfig(dim_min=2, dim_max=5, max_elem_per_tensor=256, dtype_mode='float32', value_dist_mode='uniform'),
        distributions={'normalized_rank': Distribution('categorical', weights=tuple(int(i == rank) for i in (1, 2, 3)))})
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    def arg(name):
        b = bindings[name]
        return inputs[b['input']] if 'input' in b else b['literal']
    x = arg('input')
    assert arg('normalized_shape') == list(x.shape[-rank:])
    axes = tuple(range(-rank, 0))
    actual = materialize_fx(graph, outputs)(*inputs)
    if 'backward' in target:
        x = x.detach().clone().requires_grad_()
        w = arg('weight').detach().clone().requires_grad_()
        b = arg('bias').detach().clone().requires_grad_()
        # Recover the epsilon used for the saved rstd from the forward seed.
        from autofusex.workloads.fuzz.nnsmith.v3.parameters import generate, ParameterContext
        eps = generate('eps', seed, target + '/eps', ParameterContext(3), candidates=(1e-5, 1e-3, .01))
        centered = x - x.mean(axes, keepdim=True)
        y = centered * torch.rsqrt(centered.square().mean(axes, keepdim=True) + eps) * w + b
        gradients = torch.autograd.grad(y, (x, w, b), arg('grad_out'))
        expected = tuple(g if flag else None for g, flag in zip(gradients, arg('output_mask')))
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    else:
        centered = x if 'rms_norm' in target else x - x.mean(axes, keepdim=True)
        expected = centered * torch.rsqrt(centered.square().mean(axes, keepdim=True) + arg('eps')) * arg('weight')
        torch.testing.assert_close(actual[0], expected, rtol=1e-5, atol=1e-6)
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(actual, materialize_fx(rebuilt, replay_outputs)(*replay_inputs), rtol=0, atol=0)


def test_dynamic_two_axis_norm_preserves_affine_shapes():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    seed = ABSeed.create(4, dynamic=True, targets=['aten.native_layer_norm.default'],
        sampling=SamplingConfig(dim_min=1, dim_max=32, max_nodes=1, max_elem_per_tensor=8192, dtype_mode='float32'),
        distributions={'normalized_rank': Distribution('categorical', weights=(0, 1, 0))})
    generated = generate(seed)
    b = generated.graph.nodes[0].attributes['bindings']
    x = b['input']['input']; w = b['weight']['input']
    assert len({sample[x].shape[0] for sample in generated.shape_samples}) == 3
    for sample in generated.shape_samples:
        assert list(sample[x].shape[-2:]) == b['normalized_shape']['literal']
        assert sample[w].shape == generated.inputs[w].shape
        generated.materialize()(*sample)


def test_dynamic_full_normalized_suffix_has_independent_batch():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    target = 'aten.native_layer_norm.default'
    seed = ABSeed.create(0, dynamic=True, targets=[target],
        sampling=SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=512,
                                dtype_mode='float32', value_dist_mode='uniform', dynamic_variants=2, max_nodes=1),
        distributions={'normalized_rank': Distribution('categorical', weights=(0, 0, 1))})
    generated = generate(seed)
    bindings = generated.graph.nodes[0].attributes['bindings']
    normalized = bindings['normalized_shape']['literal']
    batches = set()
    for sample in generated.shape_samples:
        x, w, b = (sample[bindings[key]['input']] for key in ('input', 'weight', 'bias'))
        batches.add(x.shape[0])
        assert list(x.shape[1:]) == normalized and len(normalized) == 3
        torch.testing.assert_close(generated.materialize()(*sample)[0],
                                   torch.nn.functional.layer_norm(x, normalized, w, b, bindings['eps']['literal']))
    assert len(batches) == 2


def test_native_group_norm_jit_fx_runtime_extents():
    torch = pytest.importorskip('torch')
    from nnsmith.stateful_torch import materialize, materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    target = 'aten.native_group_norm.default'
    seed = ABSeed.create(3, targets=[target], sampling=SamplingConfig(
        dim_min=2, dim_max=5, dtype_mode='float32', max_elem_per_tensor=256))
    graph, (x, w, b), outputs = make_case(seed, target, dynamic_sizes=True)
    bindings = graph.nodes[0].attributes['bindings']
    group, eps = (bindings[key]['literal'] for key in ('group', 'eps'))
    modules = [fn(graph, outputs) for fn in (materialize, materialize_fx)]
    for inputs in [(x, w, b), (x.repeat(2, 2, 2), w.repeat(2), b.repeat(2))]:
        n, c, spatial = inputs[0].shape
        ref = torch.ops.aten.native_group_norm.default(*inputs, n, c, spatial, group, eps)
        for module in modules:
            torch.testing.assert_close(module(*inputs), ref)
