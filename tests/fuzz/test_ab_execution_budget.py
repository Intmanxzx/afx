import pytest


def test_intermediate_budget_cannot_hide_behind_small_output():
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import budgeted_interpreter
    class Module(torch.nn.Module):
        def forward(self,x):
            return x.repeat(8).sum()
    graph=torch.fx.symbolic_trace(Module())
    x=torch.ones(4)
    assert graph(x).numel()==1
    with pytest.raises(ValueError,match='intermediate tensor.*repeat'):
        budgeted_interpreter(graph,16)(x)
    assert budgeted_interpreter(graph,32)(x)==32


def test_nested_intermediates_and_input_budget():
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import budgeted_interpreter
    class Module(torch.nn.Module):
        def forward(self,x):
            return torch.chunk(x,2)
    graph=torch.fx.symbolic_trace(Module())
    torch.testing.assert_close(budgeted_interpreter(graph,8)(torch.arange(8)),graph(torch.arange(8)))
    with pytest.raises(ValueError,match='budget at x'):
        budgeted_interpreter(graph,4)(torch.arange(8))


def test_fake_preflight_rejects_large_repeat_before_real_execution():
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Module(torch.nn.Module):
        def forward(self,x):
            return x.repeat(10**9).sum()
    module=torch.fx.symbolic_trace(Module())
    x=torch.ones(4)
    with pytest.raises(ValueError,match='intermediate tensor.*repeat'):
        preflight_budget(module,(x,),16)
    assert torch.equal(x,torch.ones(4))


def test_fake_preflight_checked_and_data_dependent_unavailable():
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Fixed(torch.nn.Module):
        def forward(self,x):return x+1
    class Variable(torch.nn.Module):
        def forward(self,x):return x.nonzero()
    x=torch.ones(4)
    assert preflight_budget(torch.fx.symbolic_trace(Fixed()),(x,),8)['status']=='checked'
    assert preflight_budget(torch.fx.symbolic_trace(Variable()),(x,),8)['status']=='unavailable'


def test_generation_preflight_blocks_huge_recipe_and_restores_context():
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import generation_budget
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    with generation_budget(16):
        with pytest.raises(ValueError,match='generation tensor exceeds'):
            graph_from_arguments('aten.repeat.default',{'self':torch.ones(4),'repeats':[10**9]})
    # The context must unwind even after an error.
    graph,inputs,outputs=graph_from_arguments('aten.repeat.default',{'self':torch.ones(4),'repeats':[8]})
    assert graph.values[outputs[0]].type.shape==(32,)


@pytest.mark.parametrize('target,status', [('aten.relu.default','checked'),('aten.nonzero.default','checked'),('aten._empty_affine_quantized.default','checked')])
def test_generation_records_preflight_coverage(target,status):
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    seed=ABSeed.create(1,sampling=SamplingConfig(dim_max=4),targets=[target])
    graph,_,_=make_case(seed,target)
    assert graph.nodes[0].attributes['budget_preflight']['status']==status


@pytest.mark.parametrize('target', ['aten.slice_inverse.default'])
def test_inverse_view_preflight_still_executes_real_kernel(target):
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from nnsmith.stateful_torch import materialize_fx
    seed=ABSeed.create(3,sampling=SamplingConfig(dim_max=8,max_elem_per_tensor=512),targets=[target])
    graph,inputs,outputs=make_case(seed,target)
    assert graph.nodes[0].attributes['budget_preflight']['status']=='checked'
    materialize_fx(graph,outputs)(*inputs)


def test_grouped_mm_graph_checks_batched_output_budget():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget, budgeted_interpreter
    g = torch.fx.Graph()
    x, y = g.placeholder('x'), g.placeholder('y')
    result = g.call_function(torch.ops.aten._grouped_mm.default, (x, y), {'out_dtype': torch.float16})
    g.output(result)
    module = torch.fx.GraphModule({}, g)
    inputs = (torch.ones(2, 16, 16, dtype=torch.float16),
              torch.ones(2, 16, 16, dtype=torch.float16).transpose(-1, -2))
    report = preflight_budget(module, inputs, 1024)
    assert report == {'status': 'checked'}
    output = budgeted_interpreter(module, 1024)(*inputs)
    torch.testing.assert_close(output, torch.full_like(output, 16))


def test_unique_incorrect_meta_extent_is_not_a_safety_proof():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget, preflight_operator, generation_budget
    x = torch.tensor([0, 1, 2, 3, 4], dtype=torch.uint8)
    op = torch.ops.aten._unique.default
    assert op(x, False, True)[0].numel() == 5
    with generation_budget(16):
        report = preflight_operator(op, (x, False, True), {})
    assert report == {'status': 'checked', 'reason': 'unique_output_upper_bounds'}
    graph = torch.fx.Graph()
    value = graph.placeholder('value')
    result = graph.call_function(op, (value, False, True))
    import operator
    values = graph.call_function(operator.getitem, (result, 0))
    out = graph.output(values)
    module = torch.fx.GraphModule({}, graph)
    assert preflight_budget(module, (x,), 16)['status'] == 'checked'
    with graph.inserting_before(out):
        clone = graph.call_function(torch.ops.aten.clone.default, (values,))
    out.args = (clone,)
    assert 'constant_one' in preflight_budget(torch.fx.GraphModule({}, graph), (x,), 16)['reason']


def test_known_meta_gap_does_not_hide_oversized_inputs():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    graph = torch.fx.Graph()
    value = graph.placeholder('value')
    result = graph.call_function(torch.ops.aten._unique.default, (value, False, True))
    graph.output(result)
    module = torch.fx.GraphModule({}, graph)
    with pytest.raises(ValueError, match='budget'):
        preflight_budget(module, (torch.ones(17),), 16)


def test_all_inputs_checked_before_first_operator_executes():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import budgeted_interpreter
    graph = torch.fx.Graph()
    a = graph.placeholder('a')
    node = graph.call_function(torch.ops.aten.add_.Tensor, (a, a))
    b = graph.placeholder('b')
    graph.output((node, b))
    module = torch.fx.GraphModule({}, graph)
    original = torch.ones(2)
    with pytest.raises(ValueError, match='budget'):
        budgeted_interpreter(module, 4)(original, {'nested': [torch.ones(5)]})
    torch.testing.assert_close(original, torch.ones(2), rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['uniform', 'log_scale', 'llm', 'recommendation'])
def test_value_sampler_rejects_before_allocation(mode, monkeypatch):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.value_sampling import tensor
    from autofusex.workloads.fuzz.nnsmith.v3.validation import generation_budget
    def forbidden(*args, **kwargs):
        raise AssertionError('allocation reached before budget rejection')
    monkeypatch.setattr(torch, 'rand', forbidden)
    monkeypatch.setattr(torch, 'randn', forbidden)
    with generation_budget(16), pytest.raises(ValueError, match='shape exceeds'):
        tensor((10**9, 10**9), dtype=torch.float32, generator=torch.Generator(), mode=mode)


def test_shape_budget_context_restoration_and_scalar_empty():
    from autofusex.workloads.fuzz.nnsmith.v3.validation import generation_budget, check_generation_shape
    with generation_budget(4):
        assert check_generation_shape(()) == ()
        assert check_generation_shape((0, 100)) == (0, 100)
        with generation_budget(1):
            with pytest.raises(ValueError, match='budget'): check_generation_shape((2,))
        assert check_generation_shape((4,)) == (4,)
        with pytest.raises(ValueError, match='nonnegative'): check_generation_shape((-1,))
    assert check_generation_shape((5,)) == (5,)


def test_public_runner_preflight_prevents_real_execution(monkeypatch):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen, execution
    from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    class Huge(torch.nn.Module):
        def forward(self, x):
            return x.repeat(10**9).sum()
    module = torch.fx.symbolic_trace(Huge())
    fake = SimpleNamespace(graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
        outputs=(), shape_samples=((torch.ones(4),),), reused_inputs=0,
        materialize=lambda: module)
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    def forbidden(*args, **kwargs):
        raise AssertionError('real execution occurred before budget rejection')
    monkeypatch.setattr(execution, 'run', forbidden)
    seed = ABSeed.create(1, sampling=SamplingConfig(max_elem_per_tensor=16))
    with pytest.raises(ValueError, match='budget.*repeat'):
        replay(str(seed))


def test_stats_interpreter_checks_intermediate_channel_before_dispatch():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.validation import budgeted_interpreter
    g = torch.fx.Graph()
    x, mean, var = [g.placeholder(k) for k in ('x', 'mean', 'var')]
    sliced = g.call_function(torch.ops.aten.slice.Tensor, (x, 1, 0, 2))
    g.output(g.call_function(torch.ops.aten.batch_norm_update_stats.default,
                             (sliced, mean, var, .1)))
    execute = budgeted_interpreter(torch.fx.GraphModule({}, g), 128)
    with pytest.raises(ValueError, match='channel/stat shape mismatch: running_var'):
        execute(torch.ones(2, 3, 4), torch.zeros(2), torch.ones(3))


@pytest.mark.parametrize('name', ['argwhere', 'nonzero', 'masked_select'])
def test_terminal_selection_bound_is_not_a_downstream_shape(name):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget, budgeted_interpreter
    g = torch.fx.Graph()
    source = g.placeholder('source')
    inputs = (torch.tensor([[0., 0.], [1., 0.]]),)
    args = (source,)
    if name == 'masked_select':
        args += (g.placeholder('mask'),)
        inputs = (torch.zeros(4, 1), torch.tensor([[True, False]]))
    selected = g.call_function(getattr(torch.ops.aten, name).default, args)
    g.output(selected)
    mod = torch.fx.GraphModule({}, g)
    assert preflight_budget(mod, inputs, 8)['status'] == 'checked'
    with pytest.raises(ValueError, match='selection output bound'):
        preflight_budget(mod, inputs, 7)
    result = budgeted_interpreter(mod, 8)(*inputs)
    assert result.numel() < 8
    out = next(n for n in g.nodes if n.op == 'output')
    with g.inserting_before(out):
        consumer = g.call_function(torch.ops.aten.clone.default, (selected,))
    out.args = (consumer,)
    assert preflight_budget(torch.fx.GraphModule({}, g), inputs, 8)['status'] == 'unavailable'


@pytest.mark.parametrize('packet', ['_unique', '_unique2', 'unique_dim', 'unique_consecutive', 'unique_dim_consecutive'])
def test_unique_bounds_cover_real_inverse_and_counts(packet):
    import math
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.validation import _unique_bounds
    op = getattr(torch.ops.aten, packet).default
    x = torch.tensor([[1, 0], [1, 0], [2, 0], [1, 0]])
    kwargs = {a.name: True for a in op._schema.arguments if a.name.startswith('return_')}
    if any(a.name == 'dim' for a in op._schema.arguments):
        kwargs['dim'] = -2
    actual = op(x, **kwargs)
    bounds = _unique_bounds(op, (x,), kwargs)
    for result, (_, shape, dtype) in zip(actual, bounds):
        assert result.numel() <= math.prod(shape) and result.dtype == dtype
    values, inverse = actual[:2]
    assert torch.equal(values[inverse], x)
    if len(actual) == 3:
        torch.testing.assert_close(actual[2], torch.bincount(inverse.flatten()))


@pytest.mark.parametrize('packet', ['quantile','nanquantile'])
@pytest.mark.parametrize('q', [.5, [0., 1.]])
@pytest.mark.parametrize('dim', [None, -1, 0])
@pytest.mark.parametrize('keep', [False, True])
def test_quantile_budget_shape_matches_real_output(packet, q, dim, keep):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.validation import _selection_bound
    x = torch.arange(12.).reshape(3, 4)
    op = getattr(torch.ops.aten, packet)
    for overload, quantiles in [(op.default, torch.tensor(q)), (op.scalar, .5)]:
        args = (x, quantiles, dim, keep)
        actual = overload(*args)
        _, shape, dtype = _selection_bound(overload, args, {})
        assert shape == tuple(actual.shape) and dtype == actual.dtype


def test_seed_forces_vector_quantiles_under_budget():
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2, dim_max=6, max_elem_per_tensor=96, max_nodes=1, value_dist_mode='uniform')
    seed = ABSeed.create(0, dynamic=True, targets=['aten.quantile.default'], sampling=cfg,
        distributions={'quantile_vector': Distribution('categorical', weights=(0, 1)),
                       'quantile': Distribution('categorical', weights=(0, 0, 0, 0, 1))})
    case = generate(seed)
    b = case.graph.nodes[0].attributes['bindings']
    for x, q in case.shape_samples:
        assert q.ndim == 1 and torch.all(q == 1)
        y, = case.materialize()(x, q)
        maximum = x.amax(b['dim']['literal'], keepdim=b['keepdim']['literal'])
        torch.testing.assert_close(y, maximum.expand(q.numel(), *maximum.shape))
        assert y.numel() <= cfg.max_elem_per_tensor


@pytest.mark.parametrize('shape', [(), (0,3), (2,3), (2,3,4)])
def test_where_coordinate_list_budget_and_real_coordinates(shape):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget, budgeted_interpreter
    g = torch.fx.Graph()
    x = g.placeholder('condition')
    result = g.call_function(torch.ops.aten.where.default, (x,))
    g.output(result)
    module = torch.fx.GraphModule({}, g)
    mask = torch.ones(shape, dtype=torch.bool)
    limit = max(1, mask.numel() * max(1, mask.ndim))
    assert preflight_budget(module, (mask,), limit)['status'] == 'checked'
    if limit > max(1, mask.numel()):
        with pytest.raises(ValueError, match='coordinate matrix bound'):
            preflight_budget(module, (mask,), limit-1)
    coords = budgeted_interpreter(module, limit)(mask)
    assert len(coords) == max(1, mask.ndim)
    torch.testing.assert_close(torch.stack(coords, dim=1), mask.reshape(shape or (1,)).nonzero())


@pytest.mark.parametrize('selected', [False, True])
def test_dynamic_where_mask_policy(selected):
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=512, dynamic_variants=2, max_nodes=1)
    case = generate(ABSeed.create(4, dynamic=True, sampling=cfg, targets=['aten.where.default'],
                    distributions={'mask_pattern': Distribution('categorical', weights=(0, int(not selected), int(selected))) }))
    for mask, in case.shape_samples:
        coords, = case.materialize()(mask)
        assert mask.eq(selected).all()
        assert len(coords) == mask.ndim
        matrix = torch.stack(coords, dim=1)
        assert matrix.shape == (mask.numel() if selected else 0, mask.ndim)
        torch.testing.assert_close(matrix, mask.nonzero())


def test_tensor_split_view_bound_only_for_terminal_index_vector():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    graph = torch.fx.Graph(); x = graph.placeholder('x'); indices = graph.placeholder('indices')
    result = graph.call_function(torch.ops.aten.tensor_split.tensor_indices_or_sections, (x, indices, -1))
    import operator
    part = graph.call_function(operator.getitem, (result, 0)); out = graph.output(part)
    module = torch.fx.GraphModule({}, graph)
    sample = torch.arange(6).reshape(2, 3)
    for cuts in (torch.tensor([1, 1]), torch.tensor([-1, 8])):
        assert preflight_budget(module, (sample, cuts), 6)['status'] == 'checked'
        actual = module(sample, cuts)
        torch.testing.assert_close(actual, sample[:, :int(cuts[0])])
        assert actual.untyped_storage()._cdata == sample.untyped_storage()._cdata
    assert preflight_budget(module, (sample, torch.tensor(2)), 6)['status'] == 'unavailable'
    with graph.inserting_before(out):
        consume = graph.call_function(torch.ops.aten.clone.default, (part,))
    out.args = (consume,)
    assert preflight_budget(torch.fx.GraphModule({}, graph), (sample, cuts), 6)['status'] == 'unavailable'


def test_repeat_counts_preflight_uses_exact_values_across_functional_nodes():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Module(torch.nn.Module):
        def forward(self, counts, other):
            x = torch.ops.aten.repeat_interleave.Tensor(counts)
            return torch.ops.aten.repeat_interleave.self_Tensor(x, other, 0)
    module = torch.fx.symbolic_trace(Module())
    inputs = (torch.tensor([1, 2]), torch.tensor([2]))
    assert module(*inputs).tolist() == [0, 0, 1, 1, 1, 1]
    assert preflight_budget(module, inputs, 6)['status'] == 'checked'
    with pytest.raises(ValueError, match='exceeds seed element budget'):
        preflight_budget(module, inputs, 5)


def test_repeat_counts_preflight_never_uses_stale_input_after_write():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Module(torch.nn.Module):
        def forward(self, counts):
            torch.ops.aten.add_.Scalar(counts, 1)
            return torch.ops.aten.repeat_interleave.Tensor(counts)
    counts = torch.zeros(3, dtype=torch.int64)
    assert preflight_budget(torch.fx.symbolic_trace(Module()), (counts,), 4)['status'] == 'unavailable'
    assert counts.tolist() == [0, 0, 0]


@pytest.mark.parametrize('name,enum,k', [('float16',5,8), ('bfloat16',15,8), ('float32',6,4)])
def test_grouped_mm_padded_cpu_shape_matches_preflight(name, enum, k):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import _grouped_output, preflight_budget
    op = torch.ops.aten._grouped_mm.default
    a = torch.ones(2, 11, k, dtype=getattr(torch,name))
    b = torch.ones(2, 9, k, dtype=a.dtype).mT
    g = torch.fx.Graph()
    x, y = g.placeholder('x'), g.placeholder('y')
    g.output(g.call_function(op, (x,y,None,None,enum)))
    module = torch.fx.GraphModule({},g)
    _, shape, strides = _grouped_output(op, (a,b,None,None,enum), {})
    actual = module(a,b)
    assert (tuple(actual.shape), actual.stride()) == (shape, strides)
    torch.testing.assert_close(actual, torch.full_like(actual,k))
    with pytest.raises(ValueError, match='intermediate tensor exceeds'):
        preflight_budget(module, (a,b), actual.numel()-1)


def test_slice_inverse_preflight_preserves_source_layout_on_self_storage():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import _inverse_view, preflight_budget
    op = torch.ops.aten.slice_inverse.default
    x = torch.arange(30).reshape(5,6)[:,1:]
    src = torch.arange(12).reshape(2,6).t()[1:4]
    args = (x,src,1,2,6,2)
    expected = op(*args)
    probe = _inverse_view(args,{})
    assert torch._C._is_alias_of(expected,x) and torch._C._is_alias_of(probe,x)
    assert probe.stride() == expected.stride() == (1,6)
    assert probe.storage_offset() == expected.storage_offset() == 1
    torch.testing.assert_close(probe,expected)
    graph = torch.fx.Graph()
    a,b = graph.placeholder('x'),graph.placeholder('src')
    graph.output(graph.call_function(op,(a,b,1,2,6,2)))
    assert preflight_budget(torch.fx.GraphModule({},graph),(x,src),30)['status']=='checked'
    with pytest.raises(ValueError, match='exceeds self storage'):
        preflight_budget(torch.fx.GraphModule({},graph),(torch.zeros(2),src),30)


def test_quantize_proxy_is_only_for_terminal_budget_checks():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    def module(consume):
        graph = torch.fx.Graph()
        x = graph.placeholder('x')
        result = graph.call_function(torch.ops.aten.quantize_per_tensor.default, (x, .25, 0, torch.qint8))
        if consume:
            result = graph.call_function(torch.ops.aten.int_repr.default, (result,))
        graph.output(result)
        return torch.fx.GraphModule({}, graph)
    inputs = (torch.arange(6, dtype=torch.float32).reshape(2, 3),)
    assert preflight_budget(module(False), inputs, 6)['status'] == 'checked'
    assert module(False)(*inputs).is_quantized
    assert preflight_budget(module(True), inputs, 6)['status'] == 'unavailable'
    assert module(True)(*inputs).dtype == torch.int8


def test_per_channel_quantize_preflight_rejects_wrong_qparam_extent():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    g = torch.fx.Graph()
    x, s, z = (g.placeholder(k) for k in ('x','s','z'))
    g.output(g.call_function(torch.ops.aten.quantize_per_channel.default, (x,s,z,1,torch.qint8)))
    with pytest.raises(ValueError, match='parameter extent mismatch'):
        preflight_budget(torch.fx.GraphModule({},g), (torch.ones(2,3), torch.ones(2), torch.zeros(2,dtype=torch.int64)), 6)


@pytest.mark.parametrize('packet', ['_reshape_alias','_reshape_alias_copy'])
def test_reshape_alias_runtime_shape_storage_and_copy_semantics(packet):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    target = 'aten.'+packet+'.default'
    cfg = SamplingConfig(dim_min=2, dim_max=8, dynamic_variants=2, max_nodes=1, max_elem_per_tensor=512)
    g = generate(ABSeed.create(0, dynamic=True, sampling=cfg, targets=[target]))
    fn = g.materialize()
    for x, carrier in g.shape_samples:
        assert tuple(carrier.shape) == tuple(reversed(x.shape))
        y, = fn(x,carrier)
        torch.testing.assert_close(y,x.reshape(carrier.shape))
        assert torch._C._is_alias_of(x,y) == (packet == '_reshape_alias')
    x = torch.arange(6)
    carrier = torch.empty_strided((2,3),(12,1))
    with pytest.raises(ValueError, match='exceeds source storage'):
        preflight_budget(fn,(x,carrier),512)


@pytest.mark.parametrize('p', [0., .5, 1.])
def test_fused_dropout_budget_independent_of_keep_probability(p):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import generation_budget, preflight_operator
    op = torch.ops.aten._fused_dropout.default
    x = torch.ones(2, 3)
    with generation_budget(6):
        assert preflight_operator(op, (), {'self': x, 'p': p})['status'] == 'checked'
    with generation_budget(5), pytest.raises(ValueError, match='exceeds'):
        preflight_operator(op, (x, p), {})


def test_quantized_terminal_branch_does_not_mask_other_allocations():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Module(torch.nn.Module):
        def forward(self, q, x):
            return (torch.ops.aten.int_repr.default(q),
                    torch.ops.aten.sum.default(torch.ops.aten.repeat.default(x, [3])))
    graph = torch.fx.symbolic_trace(Module())
    inputs = (torch.quantize_per_tensor(torch.ones(2), .25, 0, torch.qint8), torch.ones(2))
    assert preflight_budget(graph, inputs, 6)['status'] == 'checked'
    with pytest.raises(ValueError, match='intermediate tensor.*repeat'):
        preflight_budget(graph, inputs, 5)


def test_terminal_quantized_read_next_to_aten_tuple_projection():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Module(torch.nn.Module):
        def forward(self, q, x):
            vals = torch.ops.aten.max.dim(x, 1, False)
            return torch.ops.aten.int_repr.default(q), vals[0], vals[1]
    graph = torch.fx.symbolic_trace(Module())
    q = torch.quantize_per_tensor(torch.ones(2), .25, 0, torch.qint8)
    assert preflight_budget(graph, (q, torch.ones(2, 3)), 6)['status'] == 'checked'


def test_terminal_quantized_allocation_keeps_independent_branch_budget():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Module(torch.nn.Module):
        def forward(self, x, q):
            out = torch.ops.aten.empty_quantized.default(x.size(), q)
            filled = torch.ops.aten.fill.Scalar(out, 1)
            reduced = torch.ops.aten.sum.default(torch.ops.aten.repeat.default(x, [4]))
            values, indices = torch.ops.aten.max.dim(x, 0, False)
            return filled, reduced, values, indices
    graph = torch.fx.symbolic_trace(Module())
    x = torch.ones(3)
    inputs = x, torch.quantize_per_tensor(x, .25, 0, torch.qint8)
    assert preflight_budget(graph, inputs, 12)['status'] == 'checked'
    with pytest.raises(ValueError, match='intermediate tensor.*repeat'):
        preflight_budget(graph, inputs, 11)


@pytest.mark.parametrize('bounds', [[-1, 1, 3], [0, 2, 1], [0, 2, 4]])
def test_segment_offsets_checked_before_cpu_dispatch(bounds):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import generation_budget, preflight_operator
    with generation_budget(8), pytest.raises(ValueError, match='segment offsets'):
        preflight_operator(torch.ops.aten.segment_reduce.default, (torch.ones(3), 'sum'),
                           {'offsets': torch.tensor(bounds), 'axis': 0})


def test_selected_scalar_controls_real_preflight_extent():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Repeat(torch.nn.Module):
        def forward(self, data, sizes):
            length = torch.ops.aten.IntImplicit.default(torch.ops.aten.select.int(sizes, 0, 1))
            return torch.ops.aten.repeat.default(data, [length])
    fn = torch.fx.symbolic_trace(Repeat()); data = torch.ones(2)
    assert preflight_budget(fn, (data,torch.tensor([10,2])), 4)['status'] == 'checked'
    with pytest.raises(ValueError, match='intermediate tensor.*repeat'):
        preflight_budget(fn, (data,torch.tensor([2,10])), 4)


def test_scalar_preflight_does_not_read_past_possible_alias_write():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.validation import preflight_budget
    class Module(torch.nn.Module):
        def forward(self, data, size, alias):
            torch.ops.aten.fill_.Scalar(alias, 10)
            return torch.ops.aten.repeat.default(data, [torch.ops.aten.IntImplicit.default(size)])
    fn = torch.fx.symbolic_trace(Module()); size = torch.tensor(1)
    assert preflight_budget(fn, (torch.ones(2),size,size), 4)['status'] == 'unavailable'
    assert size.item() == 1
