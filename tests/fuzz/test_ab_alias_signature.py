import copy
import pytest


def test_alias_signature_distinguishes_equal_copies_from_views():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.alias_signature import signature
    base = torch.ones(4)
    view = base.view(2, 2)
    source = (base, view)
    assert signature(source) == signature(copy.deepcopy(source))
    assert signature(source) != signature((base, view.clone()))
    shared = [base]
    assert signature((shared, shared)) != signature(([base], [base]))
    assert signature((base, base)) != signature((base, base.view(4)))


def test_sparse_alias_signature_is_stable():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.alias_signature import signature
    value = torch.eye(3).to_sparse()
    assert signature(value) == signature(copy.deepcopy(value))
    compressed = value.to_sparse_csr()
    assert signature(compressed) == signature(torch.eye(3).to_sparse_csr())


def test_runner_rejects_equal_values_with_different_aliases(monkeypatch):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    value = torch.ones(2)
    graphs = iter([SimpleNamespace(shape_samples=((value, value),)),
                   SimpleNamespace(shape_samples=((value, value.clone()),))])
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: next(graphs))
    with pytest.raises(ValueError, match='alias topology'):
        replay(str(ABSeed.create(1)))


def test_runner_rejects_equal_outputs_with_different_aliases(monkeypatch):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    def module(clone):
        graph = torch.fx.Graph()
        x = graph.placeholder('x')
        other = graph.call_function(torch.ops.aten.clone.default, (x,)) if clone else x
        graph.output((x, other))
        return torch.fx.GraphModule({}, graph)
    modules = iter([module(False), module(True)])
    fake = SimpleNamespace(graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
        outputs=('a','b'), shape_samples=((torch.ones(2),),),
        materialize=lambda: next(modules))
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    with pytest.raises(ValueError, match='output alias topology'):
        replay(str(ABSeed.create(1)))


def test_runner_rejects_single_output_that_loses_input_alias(monkeypatch):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    def module(clone):
        graph = torch.fx.Graph()
        x = graph.placeholder('x')
        y = graph.call_function(torch.ops.aten.clone.default, (x,)) if clone else x
        graph.output(y)
        return torch.fx.GraphModule({}, graph)
    modules = iter([module(False), module(True)])
    fake = SimpleNamespace(graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
        outputs=('x',), shape_samples=((torch.ones(2),),), materialize=lambda: next(modules))
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    with pytest.raises(ValueError, match='input-output alias topology'):
        replay(str(ABSeed.create(1)))


def test_observation_captures_state_without_polluting_seed_inputs():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run, observe
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    original = torch.ones(3)
    state = {}
    def mutate(x):
        x.add_(2)
        return x[:2]
    result = run(ABSeed.create(1), observe(mutate, state), (original,))
    torch.testing.assert_close(original, torch.ones(3))
    torch.testing.assert_close(state['inputs_after'][0], torch.full((3,), 3.))
    assert result.untyped_storage()._cdata == state['inputs_after'][0].untyped_storage()._cdata


def test_runner_nonfinite_hidden_mutation_is_not_passed(monkeypatch):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    seed = ABSeed.create(1)
    graph = torch.fx.Graph()
    x = graph.placeholder('x')
    graph.call_function(torch.ops.aten.fill_.Scalar, (x, float('inf')))
    graph.output(1.)
    module = torch.fx.GraphModule({}, graph)
    fake = SimpleNamespace(seed=seed, graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
        outputs=('scalar',), shape_samples=((torch.ones(2),),), reused_inputs=0,
        materialize=lambda: module)
    monkeypatch.setattr(graph_gen, 'generate', lambda token: fake)
    result = replay(str(seed))
    assert result['status'] == 'nonfinite'
    assert result['shape_results'][0]['state_replay_verified']
    torch.testing.assert_close(fake.shape_samples[0][0], torch.ones(2))


def test_quantized_signature_distinguishes_equal_values_different_quantizers():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.alias_signature import signature
    x = torch.zeros(2, 2)
    a = torch.quantize_per_tensor(x, .1, 0, torch.qint8)
    b = torch.quantize_per_tensor(x, .2, 1, torch.qint8)
    torch.testing.assert_close(a.dequantize(), b.dequantize(), rtol=0, atol=0)
    assert signature(a) != signature(b)
    assert signature(a) == signature(copy.deepcopy(a))
    c = torch.quantize_per_channel(x, torch.tensor([.1,.2]), torch.tensor([0,1]), 0, torch.qint8)
    d = torch.quantize_per_channel(x, torch.tensor([.1,.2]), torch.tensor([0,1]), 1, torch.qint8)
    assert signature(c) != signature(d)
    assert signature(c) == signature(copy.deepcopy(c))


def test_lazy_view_bits_are_part_of_replay_signature():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.alias_signature import signature
    # Zero imaginary/value components hide the bit difference numerically.
    x=torch.ones(3,dtype=torch.complex64)
    torch.testing.assert_close(x,x.conj(),rtol=0,atol=0)
    assert signature(x)!=signature(x.conj())
    y=torch.zeros(3)
    neg=torch._neg_view(y)
    torch.testing.assert_close(y,neg,rtol=0,atol=0)
    assert signature(y)!=signature(neg)


def test_compiled_replay_cannot_drop_a_mutation_with_identical_return(monkeypatch):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import compiler, graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    graph = torch.fx.Graph()
    x = graph.placeholder('x')
    graph.call_function(torch.ops.aten.fill_.Scalar, (x, 2.))
    graph.output(1.)
    module = torch.fx.GraphModule({}, graph)
    sample = torch.ones(2)
    fake = SimpleNamespace(graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]), outputs=('scalar',),
                           shape_samples=((sample,),), materialize=lambda: module)
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    monkeypatch.setattr(compiler, 'compile_graph', lambda *a, **k: lambda x: 1.)
    with pytest.raises(AssertionError, match='not close'):
        replay(ABSeed.create(1), compiler='eager')
    torch.testing.assert_close(sample, torch.ones(2))


def test_compiled_alias_relation_rejects_copies_but_allows_private_result_layout():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.alias_signature import signature, check_compiled_aliases
    x = torch.ones(4, 4)
    def topology(result):
        return signature(((x,), (result,)))
    with pytest.raises(ValueError, match='alias topology'):
        check_compiled_aliases(topology(x.t()), topology(x.t().clone()))
    with pytest.raises(ValueError, match='alias topology'):
        check_compiled_aliases(topology(x[::2]), topology(x[1::2]))
    check_compiled_aliases(topology(x.t().clone()), topology(x.clone()))
