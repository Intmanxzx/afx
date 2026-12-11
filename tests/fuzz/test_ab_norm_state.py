import copy
import json
import pytest
torch = pytest.importorskip('torch')
from nnsmith.stateful import StatefulGraph, Value
from nnsmith.stateful_torch import materialize_fx
from autofusex.workloads.fuzz.nnsmith.v3.norm_family import make_case
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed


@pytest.mark.parametrize('target', ['aten._batch_norm_with_update.default', 'aten._native_batch_norm_legit.default'])
def test_running_state_initial_inputs_and_dependent_read(target):
    seed = ABSeed.create(10, targets=[target])
    graph, inputs, outputs = make_case(seed, target)
    again, replay_inputs, _ = make_case(ABSeed.parse(str(seed)), target)
    torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
    assert graph.to_dict() == again.to_dict()
    bound = graph.nodes[0].attributes['bindings']
    mean_pos = bound['running_mean']['input']
    var_pos = bound['running_var']['input']
    assert torch.equal(inputs[mean_pos], torch.zeros_like(inputs[mean_pos]))
    assert torch.equal(inputs[var_pos], torch.ones_like(inputs[var_pos]))
    mean_name = graph.inputs[mean_pos]; value = graph.values[mean_name]
    graph.append('aten.alias.default', (mean_name,),
                 (Value('mean_after', value.type, value.aliases),),
                 attributes={'bindings': {'self': {'input': 0}}})
    assert graph.nodes[1].dependencies == (0,)
    graph = StatefulGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    materialized = materialize_fx(graph, outputs + ('mean_after',))
    running_inputs = copy.deepcopy(inputs)
    result = materialized(*running_inputs)
    assert result[-1].data_ptr() == running_inputs[mean_pos].data_ptr()
    assert not torch.equal(result[-1], inputs[mean_pos])


@pytest.mark.parametrize('target', ['aten.native_layer_norm_backward.default', 'aten.native_batch_norm_backward.default', 'aten._softmax_backward_data.default'])
def test_backward_reconstruction(target):
    seed = ABSeed.create(10, targets=[target])
    graph, inputs, outputs = make_case(seed, target)
    graph2, inputs2, outputs2 = make_case(str_seed := ABSeed.parse(str(seed)), target)
    torch.testing.assert_close(materialize_fx(graph, outputs)(*inputs), materialize_fx(graph2, outputs2)(*inputs2))


@pytest.mark.parametrize('target', ['aten._batch_norm_no_update.default',
    'aten._batch_norm_with_update_functional.default', 'aten.native_batch_norm_backward.default'])
def test_dynamic_batch_norm_variants_respect_channels(target):
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=1, dim_max=8, max_elem_per_tensor=128, max_nodes=1, dtype_mode='float32')
    for number in range(5):
        gen = generate(ABSeed.create(number, dynamic=True, sampling=cfg, targets=[target]))
        b = gen.graph.nodes[0].attributes['bindings']
        for sample in gen.shape_samples:
            x = sample[b['input']['input']]
            for k in ('weight', 'bias', 'running_mean', 'running_var'):
                if k in b: assert sample[b[k]['input']].shape == (x.shape[1],)
            if 'grad_out' in b: assert sample[b['grad_out']['input']].shape == x.shape
            if 'with_update' in target: assert x.numel() > x.shape[1]


def test_batch_norm_rejects_broadcastable_but_short_running_state():
    from autofusex.workloads.fuzz.nnsmith.v3.validation import generation_budget, preflight_operator
    op = torch.ops.aten._batch_norm_no_update.default
    x = torch.zeros(2, 4, 5); full = torch.ones(4); short = torch.zeros(1)
    with generation_budget(128), pytest.raises(ValueError, match='channel/stat shape mismatch: running_mean'):
        preflight_operator(op, (x, full, full, short, full, .1, .001), {})
