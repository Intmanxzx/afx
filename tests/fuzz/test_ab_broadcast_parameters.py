import pytest

from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('target', ['aten.add.Tensor', 'aten.mul.Tensor', 'aten.div.Tensor',
                                   'aten.pow.Tensor_Tensor', 'aten.maximum.default', 'aten.eq.Tensor'])
@pytest.mark.parametrize('pattern', ['same', 'scalar', 'suffix', 'singleton'])
def test_broadcast_policy_shapes_values_and_seed_replay(target, pattern):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.elementwise_family import make_case
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    patterns = ('same', 'scalar', 'suffix', 'singleton')
    for number in range(4):
        seed = ABSeed.create(number, targets=[target], sampling=SamplingConfig(
            dim_min=2, dim_max=4, max_elem_per_tensor=256, dtype_mode='float32', value_dist_mode='uniform'),
            distributions={'broadcast_pattern': Distribution('categorical', weights=tuple(int(x == pattern) for x in patterns))})
        graph, inputs, outputs = make_case(seed, target)
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
        left, right = inputs[:2]
        assert torch.broadcast_shapes(left.shape, right.shape) == left.shape
        if pattern == 'same': assert left.shape == right.shape
        if pattern == 'scalar': assert right.ndim == 0
        if pattern == 'suffix': assert right.shape == left.shape[-right.ndim:]
        if pattern == 'singleton':
            assert right.ndim == left.ndim
            assert sum(x == 1 for x in right.shape) == 1
        actual = run(seed, materialize_fx(graph, outputs), inputs)
        replay = run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs)
        torch.testing.assert_close(actual, replay, rtol=0, atol=0)
        assert actual[0].shape == left.shape


def test_dynamic_structural_singleton_below_sampling_minimum():
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    ir = torch.fx.Graph()
    left, right = ir.placeholder('left'), ir.placeholder('right')
    result = ir.call_function(torch.ops.aten.add.Tensor, (left, right))
    ir.output((result,))
    module = torch.fx.GraphModule({}, ir)
    generated = SimpleNamespace(
        seed=ABSeed.create(2, dynamic=True, targets=['aten.add.Tensor'], sampling=SamplingConfig(
            dim_min=2, dim_max=32, max_elem_per_tensor=4096)),
        inputs=(torch.ones(8, 8), torch.ones(1, 8)),
        graph=SimpleNamespace(inputs=['left', 'right'], nodes=[]), materialize=lambda: module)
    samples = variants(generated)
    assert len(samples) == 3
    for left, right in samples:
        assert right.shape[0] == 1
        assert left.shape[1] == right.shape[1]
        assert module(left, right)[0].shape == left.shape


def test_dynamic_neighbour_candidates_when_multiples_exceed_bounds():
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    ir = torch.fx.Graph()
    value = ir.placeholder('value')
    ir.output((value,))
    module = torch.fx.GraphModule({}, ir)
    generated = SimpleNamespace(
        seed=ABSeed.create(2, dynamic=True, targets=['aten.add.Tensor'], sampling=SamplingConfig(
            dim_min=5, dim_max=7, max_elem_per_tensor=100)),
        inputs=(torch.arange(7.),),
        graph=SimpleNamespace(inputs=['value'], nodes=[]), materialize=lambda: module)
    samples = variants(generated)
    replay = variants(generated)
    assert {tuple(sample[0].shape) for sample in samples} == {(5,), (6,), (7,)}
    for sample, rebuilt in zip(samples, replay):
        torch.testing.assert_close(sample, rebuilt, rtol=0, atol=0)
        torch.testing.assert_close(sample[0], generated.inputs[0][:sample[0].numel()])


@pytest.mark.parametrize('target', ['aten.bitwise_xor.Scalar_Tensor', 'aten.remainder.Scalar_Tensor'])
def test_scalar_left_b_tensor_owns_dynamic_shape(target):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_nodes=1, max_elem_per_tensor=512,
                         dynamic_variants=2, dtype_mode='all', value_dist_mode='uniform')
    for dynamic in (False, True):
        seed = ABSeed.create(0, targets=[target], sampling=cfg, dynamic=dynamic,
            distributions={'broadcast_pattern': Distribution('categorical', weights=(0, 1, 0, 0))})
        case = generate(seed)
        scalar = case.graph.nodes[0].attributes['bindings']['self']['literal']
        reference = torch.bitwise_xor if 'xor' in target else torch.remainder
        for x, in case.shape_samples:
            assert (x.ndim > 0) == dynamic
            y, = case.materialize()(x)
            torch.testing.assert_close(y, reference(scalar, x))
        if dynamic:
            assert len({tuple(x.shape) for x, in case.shape_samples}) == 2
