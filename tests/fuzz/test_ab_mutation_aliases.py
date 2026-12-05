import pytest


def test_foreach_mutation_maps_copied_list_storage_back_to_inputs():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    values = [torch.tensor([1., 2.]), torch.tensor([3., 4.])]
    graph, inputs, outputs = graph_from_arguments('aten._foreach_add_.Scalar',
        {'self': values, 'scalar': 2}, allow_mutation=True)
    # Inference must not mutate the actual seed inputs.
    torch.testing.assert_close(values[0], torch.tensor([1., 2.]))
    names = graph.nodes[0].inputs
    input_aliases = set(graph.values[names[0]].aliases)
    for output in graph.nodes[0].outputs:
        assert set(graph.values[output].aliases) <= input_aliases
    assert set(effect.alias for effect in graph.nodes[0].effects) <= input_aliases
    result = run(ABSeed.create(1), materialize_fx(graph, outputs), inputs)
    torch.testing.assert_close(result[-1], [torch.tensor([3., 4.]), torch.tensor([5., 6.])])
    torch.testing.assert_close(values[0], torch.tensor([1., 2.]))


def test_returned_mutable_list_has_no_spurious_copied_storage(monkeypatch):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    class MutableListOp:
        _schema = torch._C.parse_schema('aten::test_list_alias(Tensor(a!)[] self) -> Tensor(a!)[]')
        def __call__(self, values):
            for value in values:
                value.add_(1)
            return values
    monkeypatch.setattr(torch.ops.aten, 'test_list_alias',
                        SimpleNamespace(default=MutableListOp()), raising=False)
    base = torch.arange(4.)
    values = [base, base.view(2, 2)]
    graph, inputs, outputs = graph_from_arguments('aten.test_list_alias.default',
                                                  {'self': values}, allow_mutation=True)
    source = graph.values[graph.inputs[0]]
    result = graph.values[graph.nodes[0].outputs[0]]
    assert set(result.aliases) <= set(source.aliases)
    assert len(set(result.aliases) - {source.container_alias}) == 1
    torch.testing.assert_close(base, torch.arange(4.))


def test_batch_norm_stats_unannotated_writes_preserve_seed_initial_state():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    mean, variance = torch.zeros(2), torch.ones(2)
    args = dict(input=torch.arange(16.).reshape(2, 2, 4),
                running_mean=mean, running_var=variance, momentum=.5)
    graph, inputs, outputs = graph_from_arguments('aten.batch_norm_update_stats.default',
                                                  args, allow_mutation=True)
    torch.testing.assert_close(mean, torch.zeros(2))
    torch.testing.assert_close(variance, torch.ones(2))
    node = graph.nodes[0]
    assert len(node.effects) == 2 and len(outputs) == 4
    fn = materialize_fx(graph, outputs)
    first = run(ABSeed.create(2), fn, inputs)
    second = run(ABSeed.create(2), fn, inputs)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert not torch.equal(first[-2], mean)
    torch.testing.assert_close(mean, torch.zeros(2))
    torch.testing.assert_close(variance, torch.ones(2))
