"""Seeded optimizer state transitions, checked against an independent formula."""
import pytest

from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution


@pytest.mark.parametrize('first', [False, True])
@pytest.mark.parametrize('nesterov', [False, True])
@pytest.mark.parametrize('maximize', [False, True])
def test_sgd_state_transition_and_seed_roundtrip(first, nesterov, maximize):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    target = 'aten._fused_sgd.default'
    def flag(value):
        return Distribution('categorical', weights=(int(not value), int(value)))
    policies = {'is_first_step': flag(first), 'nesterov': flag(nesterov),
                'maximize': flag(maximize), 'optimizer_amp': flag(False),
                'momentum': Distribution('categorical', weights=(0, 0, 1)),
                'dampening': Distribution('categorical', weights=(0, 1)),
                'dtype': Distribution('categorical', weights=(0, 0, 1, 0))}
    seed = ABSeed.create(13, targets=[target], distributions=policies,
                         sampling=SamplingConfig(dim_min=3, dim_max=9, max_elem_per_tensor=256))
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    def arg(name):
        b = bindings[name]
        return inputs[b['input']] if 'input' in b else b['literal']
    assert arg('is_first_step') is first
    assert arg('nesterov') is nesterov
    assert arg('dampening') == (0. if nesterov else .01)
    expected_params, expected_buffers = [], []
    for p, g, buf in zip(arg('self'), arg('grads'), arg('momentum_buffer_list')):
        grad = -g if maximize else g
        grad = grad + arg('weight_decay') * p
        new_buf = grad if first else arg('momentum') * buf + (1 - arg('dampening')) * grad
        update = grad + arg('momentum') * new_buf if nesterov else new_buf
        expected_params.append(p - arg('lr') * update)
        expected_buffers.append(new_buf)
    result = run(seed, materialize_fx(graph, outputs), inputs)
    torch.testing.assert_close(result[0], expected_params)
    torch.testing.assert_close(result[2], expected_buffers)
    rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
    assert graph.to_dict() == rebuilt.to_dict()
    torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
    torch.testing.assert_close(result, run(seed, materialize_fx(rebuilt, replay_outputs), replay_inputs), rtol=0, atol=0)


def test_no_momentum_disables_state_only_options():
    pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    target = 'aten._fused_sgd.default'
    seed = ABSeed.create(4, targets=[target],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_elem_per_tensor=64),
        distributions={'momentum': Distribution('categorical', weights=(1, 0, 0)),
                       'nesterov': Distribution('categorical', weights=(0, 1)),
                       'is_first_step': Distribution('categorical', weights=(0, 1))})
    graph, inputs, _ = make_case(seed, target)
    b = graph.nodes[0].attributes['bindings']
    assert inputs[b['momentum_buffer_list']['input']] == []
    assert b['nesterov']['literal'] is False
    assert b['is_first_step']['literal'] is False


@pytest.mark.parametrize('packet', ['_fused_sgd', '_fused_adagrad', '_fused_adam', '_fused_adamw'])
@pytest.mark.parametrize('skip', [False, True])
def test_amp_state_transition(packet, skip):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    target = f'aten.{packet}.default'
    def force(*weights):
        return Distribution('categorical', weights=weights)
    seed = ABSeed.create(7, targets=[target], sampling=SamplingConfig(dtype_mode='float32'),
        distributions={'optimizer_amp': force(0, 1), 'grad_scale': force(0, 0, 1, 0),
                       'found_inf': force(int(not skip), int(skip)), 'optimizer_step': force(0, 0, 0, 1)})
    graph, inputs, outputs = make_case(seed, target)
    bindings = graph.nodes[0].attributes['bindings']
    def arg(name):
        return inputs[bindings[name]['input']]
    assert arg('grad_scale').item() == 16 and arg('found_inf').item() == float(skip)
    if 'state_steps' in bindings:
        assert all(x.shape == () and x.item() == 64 for x in arg('state_steps'))
    out = run(seed, materialize_fx(graph, outputs), inputs)
    if skip:
        names = [a.name for a in getattr(torch.ops.aten, packet).default._schema.returns]
        torch.testing.assert_close(out, tuple(arg(n.removesuffix('_out')) for n in names), rtol=0, atol=0)
    else:
        torch.testing.assert_close(out[1], [g / 16 for g in arg('grads')], rtol=0, atol=0)
    rebuilt, values, results = make_case(ABSeed.parse(str(seed)), target)
    assert rebuilt.to_dict() == graph.to_dict()
    torch.testing.assert_close(values, inputs, rtol=0, atol=0)
    torch.testing.assert_close(run(seed, materialize_fx(rebuilt, results), values), out, rtol=0, atol=0)
