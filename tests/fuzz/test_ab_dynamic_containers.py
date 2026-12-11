"""Dynamic transforms must preserve shared mutable container identities."""
from types import SimpleNamespace
import pytest


def test_dynamic_shared_lists_preserve_container_and_tensor_aliases():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    ir = torch.fx.Graph()
    a, b = ir.placeholder('a'), ir.placeholder('b')
    ir.output((a, b))
    module = torch.fx.GraphModule({}, ir)
    tensor = torch.arange(16.).reshape(4, 4)
    shared = [tensor, tensor]
    generated = SimpleNamespace(
        seed=ABSeed.create(5, dynamic=True, targets=['aten.relu.default'],
            sampling=SamplingConfig(dim_min=1, dim_max=32, max_elem_per_tensor=1024)),
        inputs=(shared, shared),
        graph=SimpleNamespace(inputs=['a', 'b'], nodes=[]),
        materialize=lambda: module)
    samples = variants(generated)
    assert len(samples) == 3
    assert len({tuple(sample[0][0].shape) for sample in samples}) == 3
    for sample in samples:
        assert sample[0] is sample[1]
        assert sample[0][0] is sample[0][1]
        assert sample[0][0] is sample[1][1]
    samples[1][0].append(torch.tensor(99.))
    assert len(samples[1][1]) == 3
    assert len(samples[0][0]) == len(samples[2][0]) == 2
    assert samples[1][0] is samples[1][1]
    assert shared[0] is tensor and tensor.shape == (4, 4)


def test_dynamic_distinct_lists_remain_distinct_with_shared_tensor():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    ir = torch.fx.Graph()
    a, b = ir.placeholder('a'), ir.placeholder('b')
    ir.output((a, b))
    module = torch.fx.GraphModule({}, ir)
    tensor = torch.ones(4, 4)
    generated = SimpleNamespace(
        seed=ABSeed.create(5, dynamic=True, targets=['aten.relu.default'],
            sampling=SamplingConfig(dim_min=1, dim_max=32, max_elem_per_tensor=1024)),
        inputs=([tensor], [tensor]), graph=SimpleNamespace(inputs=['a', 'b'], nodes=[]),
        materialize=lambda: module)
    for sample in variants(generated):
        assert sample[0] is not sample[1]
        assert sample[0][0] is sample[1][0]


def test_execution_copy_preserves_list_alias_without_mutating_seed_inputs():
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    pytest.importorskip('torch')
    shared = [3, 1, 2]
    def mutate(a, b):
        a.sort()
        assert a is b
        return list(b)
    seed = ABSeed.create(9)
    assert run(seed, mutate, (shared, shared)) == [1, 2, 3]
    assert shared == [3, 1, 2]
    assert run(seed, mutate, (shared, shared)) == [1, 2, 3]


@pytest.mark.parametrize('kind', ['transpose', 'offset', 'overlap'])
def test_dynamic_views_preserve_storage_stride_offset_and_mutation(kind):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    base = torch.arange(64.).reshape(8, 8)
    other = {'transpose': base.t(), 'offset': base[1:, 1:],
             'overlap': base.as_strided((8, 8), (0, 1))}[kind]
    graph = torch.fx.Graph()
    a, b = graph.placeholder('a'), graph.placeholder('b')
    graph.output((a, b))
    module = torch.fx.GraphModule({}, graph)
    generated = SimpleNamespace(
        seed=ABSeed.create(5, dynamic=True, targets=['aten.relu.default'],
            sampling=SamplingConfig(dim_min=1, dim_max=32, max_elem_per_tensor=1024)),
        inputs=(base, other), graph=SimpleNamespace(inputs=['a', 'b'], nodes=[]),
        materialize=lambda: module)
    samples, rebuilt = variants(generated), variants(generated)
    assert len(samples) == 3
    torch.testing.assert_close(samples, rebuilt, rtol=0, atol=0)
    for sample in samples[1:]:
        x, y = sample
        assert x.untyped_storage()._cdata == y.untyped_storage()._cdata
        assert x.untyped_storage()._cdata != base.untyped_storage()._cdata
        assert x.stride() == base.stride() and y.stride() == other.stride()
        assert y.storage_offset() == other.storage_offset()
        torch.testing.assert_close(y, other[:y.shape[0], :y.shape[1]])
        from autofusex.workloads.fuzz.nnsmith.v3.execution import run
        def mutate(left, right):
            right[0, 0] = -99
            return left.as_strided((64,), (1,), 0)[right.storage_offset()].clone()
        assert run(generated.seed, mutate, sample) == -99
        assert y[0, 0] != -99
        y[0, 0] = -123
        flat = x.as_strided((64,), (1,), 0)
        assert flat[other.storage_offset()] == -123
    assert base[0, 0] == 0 and base[1, 1] == 9


def test_dynamic_alias_storage_budget_is_checked_before_clone():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    base = torch.zeros(100)
    graph = torch.fx.Graph()
    a, b = graph.placeholder('a'), graph.placeholder('b')
    graph.output((a, b))
    module = torch.fx.GraphModule({}, graph)
    generated = SimpleNamespace(
        seed=ABSeed.create(5, dynamic=True, targets=['aten.relu.default'], max_attempts=3,
            sampling=SamplingConfig(dim_min=1, dim_max=32, max_elem_per_tensor=16)),
        inputs=(base[:8], base[1:9]), graph=SimpleNamespace(inputs=['a', 'b'], nodes=[]),
        materialize=lambda: module)
    with pytest.raises(ValueError, match='shared storage exceeds seed bounds'):
        variants(generated)


def test_dynamic_reinterpret_views_share_bytes_across_dtypes():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.dynamic import variants
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    base = torch.arange(32, dtype=torch.float32)
    # Nonzero storage offset in *byte* elements, with a non-unit stride.
    narrow = base.view(torch.uint8)[4::4]
    ir = torch.fx.Graph()
    a, b = ir.placeholder('a'), ir.placeholder('b')
    ir.output((a, b))
    module = torch.fx.GraphModule({}, ir)
    seed = ABSeed.create(5, dynamic=True, sampling=SamplingConfig(dim_min=1, dim_max=64,
                         max_elem_per_tensor=128))
    g = SimpleNamespace(seed=seed, inputs=(base, narrow), graph=SimpleNamespace(inputs=['a','b'], nodes=[]),
                        materialize=lambda: module)
    sizes = variants(g)
    assert len({x.shape for x, _ in sizes}) == 3
    for x, y in sizes[1:]:
        assert y.storage_offset() == 4 and y.stride() == (4,)
        assert x.untyped_storage()._cdata == y.untyped_storage()._cdata != base.untyped_storage()._cdata
        torch.testing.assert_close(y, narrow[:y.numel()])
        def write_byte(left, right):
            right[0] = 37
            return left.view(torch.uint8)[4].item()
        assert run(seed, write_byte, (x, y)) == 37
        assert y[0].item() != 37
