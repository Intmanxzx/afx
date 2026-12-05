from dataclasses import asdict
import math
import random
import pytest
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.shape_sampling import shape, dimension


@pytest.mark.parametrize('mode', ['uniform', 'half_normal', 'log_normal'])
def test_full_range_budget_and_replay(mode):
    cfg = asdict(SamplingConfig(dim_min=17, dim_max=257, max_elem_per_tensor=8192, dim_dist_mode=mode))
    a, b = random.Random(9), random.Random(9)
    samples = [shape(cfg, a) for _ in range(100)]
    assert samples == [shape(cfg, b) for _ in range(100)]
    assert all(all(17 <= d <= 257 for d in s) and math.prod(s) <= 8192 for s in samples)
    assert any(max(s) > 64 for s in samples)


def test_modes_are_effective_and_fixed_range_is_exact():
    samples = {}
    for mode in ('uniform', 'half_normal', 'log_normal'):
        rng = random.Random(1)
        samples[mode] = [dimension(rng, 1, 1000, mode) for _ in range(1000)]
        assert dimension(rng, 17, 17, mode) == 17
    means = {k: sum(v) / len(v) for k, v in samples.items()}
    assert means['uniform'] > means['half_normal'] > means['log_normal']


def test_alignment_and_unsatisfiable_domains():
    cfg = asdict(SamplingConfig(dim_min=3, dim_max=9, max_elem_per_tensor=64))
    for i in range(50):
        s = shape(cfg, random.Random(i), rank=2, multiples={1: 2})
        assert 3 <= s[1] <= 9 and s[1] % 2 == 0 and math.prod(s) <= 64
    cfg.update(dim_min=3, dim_max=3)
    with pytest.raises(ValueError, match='incompatible'):
        shape(cfg, random.Random(1), rank=2, multiples={1: 2})


@pytest.mark.parametrize('target', ['aten.relu.default', 'aten.sum.dim_IntList', 'aten.gather.default'])
def test_family_input_dimensions_not_capped_at_eight(target):
    pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=17, max_elem_per_tensor=8192)
    seed = ABSeed.create(1, sampling=cfg, targets=[target])
    graph, inputs, outputs = make_case(seed, target)
    assert all(d == 17 for d in inputs[0].shape)
    materialize_fx(graph, outputs)(*inputs)


@pytest.mark.parametrize('target', [
    'aten.sort.default',
    'aten.fused_moving_avg_obs_fake_quant.default',
    'aten._empty_affine_quantized.default',
    'aten._empty_per_channel_affine_quantized.default',
    'aten.empty_quantized.default',
    'aten.rand.default',
    'aten.randn.default',
    'aten.randint.default',
    'aten.rand_like.default',
    'aten.native_dropout.default',
    'aten._to_copy.default',
    'aten.arange.default',
    'aten.arange.start',
    'aten.arange.start_step',
])
@pytest.mark.parametrize('mode', ['uniform', 'half_normal', 'log_normal'])
def test_additional_family_shape_range_and_seed_replay(target, mode):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=33, max_elem_per_tensor=40000,
                         dim_dist_mode=mode)
    observed = []
    for number in range(4):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
        result = run(seed, materialize_fx(graph, outputs), inputs)
        replay = run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs)
        torch.testing.assert_close(result, replay, rtol=0, atol=0)
        dims = tuple(result[0].shape)
        assert all(17 <= d <= 33 for d in dims)
        assert math.prod(dims) <= 40000
        observed.extend(dims)
    assert max(observed) > 17, 'configured range must not collapse to its minimum'


@pytest.mark.parametrize('target', [
    'aten.native_layer_norm.default', 'aten.native_layer_norm_backward.default',
    'aten._batch_norm_with_update.default', 'aten._native_batch_norm_legit.default',
    'aten._softmax_backward_data.default', 'aten.quantize_per_channel.default',
    'aten._fused_adam.default', 'aten._fused_sgd.default',
    'aten.embedding_bag.default', 'aten.index.Tensor',
    'aten.index_put.default', 'aten.as_strided_scatter.default',
    'aten.select_copy.int', 'aten.slice_copy.Tensor',
])
@pytest.mark.parametrize('mode', ['uniform', 'half_normal', 'log_normal'])
def test_stateful_family_shapes_and_replay(target, mode):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=33, max_elem_per_tensor=40000,
                         dim_dist_mode=mode)
    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (tuple, list)):
            for child in value:
                yield from tensors(child)
    observed = []
    for number in range(3):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
        main = next(x for x in tensors(inputs) if x.ndim >= 2)
        assert all(17 <= d <= 33 for d in main.shape)
        assert main.numel() <= cfg.max_elem_per_tensor
        expected = shape(asdict(cfg), seed.rng(target + '/shape'), rank=main.ndim)
        assert tuple(main.shape) == expected
        observed.extend(main.shape)
        torch.testing.assert_close(run(seed, materialize_fx(graph, outputs), inputs),
                                   run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs),
                                   rtol=0, atol=0)
    assert observed


def test_rank_selection_accounts_for_alignment_constraints():
    cfg = asdict(SamplingConfig(dim_min=3, dim_max=4, max_elem_per_tensor=12))
    for number in range(20):
        assert shape(cfg, random.Random(number), ranks=(1, 2), multiples={1: 4}) == (3, 4)
    with pytest.raises(ValueError, match='no rank fits'):
        shape(cfg, random.Random(0), ranks=(1, 2), multiples={2: 4})


@pytest.mark.parametrize('target', [
    'aten.view.default', 'aten.reshape.default', 'aten.transpose.int',
    'aten.permute.default', 'aten.squeeze.dim', 'aten.unsqueeze.default',
    'aten.diagonal.default', 'aten.flatten.using_ints',
])
def test_nonexpanding_views_respect_seed_dimensions(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=33, max_elem_per_tensor=8192)
    for number in range(5):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        assert all(17 <= d <= 33 for d in inputs[0].shape)
        assert inputs[0].numel() <= 8192
        a = run(seed, materialize_fx(graph, outputs), inputs)
        b = run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert all(t.numel() <= 8192 for t in a)


@pytest.mark.parametrize('target', [
    'aten.repeat.default', 'aten.tile.default', 'aten.repeat_interleave.self_int',
    'aten.repeat_interleave.self_Tensor', 'aten.repeat_interleave.Tensor',
    'aten.expand.default', 'aten.expand_copy.default', 'aten.expand_as.default',
    'aten.broadcast_to.default', 'aten.unfold.default', 'aten.unfold_copy.default',
])
def test_expanding_views_joint_allocation_budget(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=23, max_elem_per_tensor=4096)
    observed = set()
    for number in range(12):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        assert all(t.numel() <= 4096 for t in inputs)
        if target != 'aten.repeat_interleave.Tensor':
            assert all(17 <= d <= 23 for d in inputs[0].shape)
        result = run(seed, materialize_fx(graph, outputs), inputs)
        torch.testing.assert_close(result, run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs), rtol=0, atol=0)
        assert all(t.numel() <= 4096 for t in result)
        observed.add(tuple(result[0].shape))
    assert len(observed) > 1


@pytest.mark.parametrize('target', ['aten.repeat.default', 'aten.expand_copy.default', 'aten.unfold_copy.default'])
def test_expansion_at_exact_input_budget(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=17, max_elem_per_tensor=289)
    policies = {k: Distribution('boundary_weighted', boundary_probability=1)
                for k in ('repeat_factor', 'expand_factor', 'window_size', 'window_step')}
    for number in range(10):
        seed = ABSeed.create(number, sampling=cfg, targets=[target], distributions=policies)
        graph, inputs, outputs = make_case(seed, target)
        assert inputs[0].numel() == 289
        result = materialize_fx(graph, outputs)(*inputs)
        assert all(t.numel() <= 289 for t in result)


@pytest.mark.parametrize('target', ['aten.diag_embed.default', 'aten.diagflat.default'])
@pytest.mark.parametrize('budget', [289, 8192])
def test_diagonal_joint_output_constraints(target, budget):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=65, max_elem_per_tensor=budget)
    for number in range(20):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        rebuilt, xs, ys = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        assert all(17 <= d <= 65 for d in inputs[0].shape)
        result = materialize_fx(graph, outputs)(*inputs)
        assert result[0].numel() <= budget
        torch.testing.assert_close(result, materialize_fx(rebuilt, ys)(*xs), rtol=0, atol=0)
        if budget == 289:
            assert tuple(inputs[0].shape) == (17,)
            assert tuple(result[0].shape) == (17, 17)


@pytest.mark.parametrize('target', ['aten.meshgrid.indexing', 'aten.cartesian_prod.default', 'aten.broadcast_tensors.default', 'aten.atleast_3d.Sequence'])
def test_list_view_output_budget_and_input_range(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=33, max_elem_per_tensor=2048)
    def leaves(x):
        if isinstance(x, torch.Tensor):
            yield x
        else:
            for child in x:
                yield from leaves(child)
    for number in range(8):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        assert any(max(x.shape) > 8 for x in leaves(inputs))
        result = materialize_fx(graph, outputs)(*inputs)
        assert all(t.numel() <= 2048 for t in leaves(result))
        g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
        torch.testing.assert_close(result, materialize_fx(g2, o2)(*x2), rtol=0, atol=0)


@pytest.mark.parametrize('target', ['aten.view_as_complex.default', 'aten.view_as_complex_copy.default', 'aten.view_as_real.default', 'aten.view_as_real_copy.default'])
def test_complex_view_structure_and_budget(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=2, dim_max=65, max_elem_per_tensor=1024)
    for number in range(12):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        assert all(2 <= d <= 65 for d in inputs[0].shape)
        result = materialize_fx(graph, outputs)(*inputs)
        assert inputs[0].numel() <= 1024 and result[0].numel() <= 1024
        if 'view_as_complex' in target:
            assert inputs[0].shape[-1] == 2
            assert result[0].is_complex()
        else:
            assert result[0].shape[-1] == 2
            assert inputs[0].is_complex()
        g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == g2.to_dict()
        torch.testing.assert_close(result, materialize_fx(g2, o2)(*x2), rtol=0, atol=0)


def test_complex_view_rejects_incompatible_bounds_instead_of_overwriting():
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    target = 'aten.view_as_complex.default'
    seed = ABSeed.create(3, sampling=SamplingConfig(dim_min=17, dim_max=33), targets=[target])
    with pytest.raises(ValueError, match='last dimension 2'):
        make_case(seed, target)


@pytest.mark.parametrize('target', [
    'aten.cat.default', 'aten.stack.default', 'aten.hstack.default',
    'aten.vstack.default', 'aten.dstack.default', 'aten.block_diag.default',
    'aten.split.Tensor', 'aten.chunk.default', 'aten.tensor_split.sections',
    'aten.hsplit.int', 'aten.vsplit.int', 'aten.dsplit.int',
])
def test_structural_inputs_and_outputs_obey_shape_budget(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=33, max_elem_per_tensor=8192)
    def tensors(x):
        if isinstance(x, torch.Tensor):
            yield x
        else:
            for child in x:
                yield from tensors(child)
    for number in range(8):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        assert all(all(17 <= d <= 33 for d in x.shape) and x.numel() <= 8192 for x in tensors(inputs))
        actual = materialize_fx(graph, outputs)(*inputs)
        assert all(x.numel() <= 8192 for x in tensors(actual))
        g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == g2.to_dict()
        torch.testing.assert_close(actual, materialize_fx(g2, o2)(*x2), rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['uniform', 'half_normal', 'log_normal'])
def test_shared_matrix_dimension_constraints(mode):
    from autofusex.workloads.fuzz.nnsmith.v3.shape_sampling import joint_dimensions
    cfg = asdict(SamplingConfig(dim_min=3, dim_max=1000, max_elem_per_tensor=8192, dim_dist_mode=mode))
    constraints = ('bm', 'bk', 'nmk', 'bn', 'nn')
    for i in range(100):
        dims = joint_dimensions(cfg, random.Random(i), constraints)
        assert dims == joint_dimensions(cfg, random.Random(i), constraints)
        assert all(3 <= v <= 1000 for v in dims.values())
        assert all(math.prod(dims[n] for n in axes) <= 8192 for axes in constraints)


@pytest.mark.parametrize('target', [
    'aten.mm.default', 'aten.matmul.default', 'aten.bmm.default',
    'aten.addmm.default', 'aten.baddbmm.default', 'aten.addbmm.default',
    'aten.mv.default', 'aten.dot.default', 'aten.outer.default', 'aten.addr.default',
    'aten.linear.default', 'aten.bilinear.default', 'aten.prelu.default',
    'aten.einsum.default',
])
def test_matrix_joint_shapes_execute_and_replay(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=17, dim_max=65, max_elem_per_tensor=8192)
    def leaves(x):
        if isinstance(x, torch.Tensor):
            yield x
        else:
            for child in x:
                yield from leaves(child)
    for number in range(5):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        assert all(t.numel() <= 8192 and all(17 <= d <= 65 for d in t.shape) for t in leaves(inputs))
        actual = materialize_fx(graph, outputs)(*inputs)
        assert all(t.numel() <= 8192 for t in leaves(actual))
        g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == g2.to_dict()
        torch.testing.assert_close(actual, materialize_fx(g2, o2)(*x2), rtol=0, atol=0)


@pytest.mark.parametrize('layout', range(8))
def test_matmul_rank_and_batch_broadcast_forms(layout):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from nnsmith.stateful_torch import materialize_fx
    target = 'aten.matmul.default'
    cfg = SamplingConfig(dim_min=1, dim_max=17, max_elem_per_tensor=4096)
    policy = Distribution('categorical', weights=tuple(int(i == layout) for i in range(8)))
    expected_ranks = [(1,1,0), (1,2,1), (2,1,1), (2,2,2), (3,3,3), (2,3,3), (3,2,3), (4,3,4)]
    for number in range(5):
        seed = ABSeed.create(number, sampling=cfg, targets=[target], distributions={'matmul_layout': policy})
        graph, inputs, outputs = make_case(seed, target)
        actual = materialize_fx(graph, outputs)(*inputs)[0]
        assert (inputs[0].ndim, inputs[1].ndim, actual.ndim) == expected_ranks[layout]
        assert all(t.numel() <= 4096 for t in (*inputs, actual))
        if layout == 7:
            assert inputs[0].shape[1] == 1
            assert actual.shape[:2] == (inputs[0].shape[0], inputs[1].shape[0])
        g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == g2.to_dict()
        torch.testing.assert_close(actual, materialize_fx(g2, o2)(*x2)[0], rtol=0, atol=0)


@pytest.mark.parametrize('target', ['aten._scaled_mm.default', 'aten._grouped_mm.default'])
def test_special_matrix_aligned_random_shapes(target):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    cfg = SamplingConfig(dim_min=16, dim_max=64, max_elem_per_tensor=65536)
    shapes = set()
    for number in range(8):
        seed = ABSeed.create(number, sampling=cfg, targets=[target])
        graph, inputs, outputs = make_case(seed, target)
        a, b = inputs[:2]
        if target == 'aten._grouped_mm.default':
            assert a.stride(-2) * a.element_size() % 16 == 0
            assert b.stride(-1) * b.element_size() % 16 == 0
            assert a.shape[-1] == b.shape[-2]
        else:
            assert a.shape[1] == b.shape[0] and b.stride(0) == 1
        assert all(16 <= d <= 64 for d in a.shape + b.shape)
        shapes.add(tuple(a.shape) + tuple(b.shape))
        actual = materialize_fx(graph, outputs)(*inputs)
        assert all(t.numel() <= 65536 for t in (*inputs, *actual))
        g2, x2, o2 = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == g2.to_dict()
        torch.testing.assert_close(actual, materialize_fx(g2, o2)(*x2), rtol=0, atol=0, equal_nan=True)
    assert len(shapes) > 1


def test_joint_alignment_budget():
    from autofusex.workloads.fuzz.nnsmith.v3.shape_sampling import joint_dimensions
    cfg = asdict(SamplingConfig(dim_min=17, dim_max=100, max_elem_per_tensor=32768))
    for number in range(30):
        dims = joint_dimensions(cfg, random.Random(number), ('bmk', 'bkn', 'bmn'), multiples={'m':16,'k':16,'n':16})
        assert all(dims[n] % 16 == 0 for n in 'mkn')
        assert all(math.prod(dims[n] for n in axes) <= 32768 for axes in ('bmk','bkn','bmn'))


def test_one_hot_class_count_obeys_output_budget():
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    target='aten.one_hot.default'
    counts=set()
    for i in range(20):
        seed=ABSeed.create(i,sampling=SamplingConfig(dim_min=17,dim_max=33,max_elem_per_tensor=289),targets=[target],distributions={'num_classes':Distribution('boundary_weighted',boundary_probability=1)})
        graph,inputs,outputs=make_case(seed,target)
        result=materialize_fx(graph,outputs)(*inputs)[0]
        counts.add(result.shape[-1])
        assert result.numel()<=289
        assert all(17<=d<=33 for d in inputs[0].shape)
    assert counts=={1,17}


@pytest.mark.parametrize('target',['aten.nonzero.default','aten.nonzero_static.default','aten.argwhere.default'])
def test_coordinate_outputs_fit_budget(target):
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    for number in range(12):
        seed=ABSeed.create(number,sampling=SamplingConfig(dim_min=4,dim_max=32,max_elem_per_tensor=128,value_dist_mode='uniform'),targets=[target])
        graph,inputs,outputs=make_case(seed,target)
        assert inputs[0].numel()*inputs[0].ndim<=128
        assert materialize_fx(graph,outputs)(*inputs)[0].numel()<=128


def test_embedding_output_budget_with_independent_index_count():
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from nnsmith.stateful_torch import materialize_fx
    target='aten.embedding.default'
    rows=set()
    for i in range(16):
        seed=ABSeed.create(i,sampling=SamplingConfig(dim_min=4,dim_max=4,max_elem_per_tensor=128),targets=[target],distributions={'index_count':Distribution('boundary_weighted',boundary_probability=1)})
        graph,inputs,outputs=make_case(seed,target)
        result=materialize_fx(graph,outputs)(*inputs)[0]
        assert result.numel()<=128
        assert inputs[1].min()>=0 and inputs[1].max()<4
        rows.add(result.shape[0])
    assert rows=={1,32}


@pytest.mark.parametrize('target', ['aten.view_as_complex.default', 'aten.view_as_complex_copy.default'])
def test_dynamic_complex_view_preserves_pair_axis(target):
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    cfg = SamplingConfig(dim_min=1, dim_max=32, max_nodes=1, max_elem_per_tensor=4096)
    for number in range(8):
        graph = generate(ABSeed.create(number, dynamic=True, sampling=cfg, targets=[target]))
        shapes = set()
        for x, in graph.shape_samples:
            assert x.shape[-1] == 2
            result, = graph.materialize()(x)
            assert result.is_complex() and result.shape == x.shape[:-1]
            shapes.add(tuple(x.shape))
        assert len(shapes) == cfg.dynamic_variants
