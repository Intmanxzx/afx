import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('target', ['aten._foreach_add.ScalarList', 'aten._foreach_addcmul.ScalarList', 'aten._foreach_addcmul.Tensor'])
@pytest.mark.parametrize('length', [1, 4])
def test_foreach_length_scalar_elements_and_replay(target, length):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from nnsmith.stateful_torch import materialize_fx
    seen = set()
    for number in range(6):
        seed = ABSeed.create(number, targets=[target],
            sampling=SamplingConfig(dim_min=2, dim_max=4, max_elem_per_tensor=64, dtype_mode='float32', value_dist_mode='uniform'),
            distributions={'foreach_length': Distribution('categorical', weights=tuple(int(n == length) for n in range(1, 5)))})
        graph, inputs, outputs = make_case(seed, target)
        bindings = graph.nodes[0].attributes['bindings']
        def arg(name):
            b = bindings[name]
            return inputs[b['input']] if 'input' in b else b['literal']
        scalars = arg('scalars')
        assert len(arg('self')) == len(scalars) == length
        seen.add(tuple(float(x) for x in scalars))
        if 'addcmul' in target:
            expected = [x + y * z * float(s) for x, y, z, s in zip(arg('self'), arg('tensor1'), arg('tensor2'), scalars)]
        else:
            expected = [x + float(s) for x, s in zip(arg('self'), scalars)]
        actual = materialize_fx(graph, outputs)(*inputs)[0]
        torch.testing.assert_close(actual, expected)
        rebuilt, replay_inputs, replay_outputs = make_case(ABSeed.parse(str(seed)), target)
        assert graph.to_dict() == rebuilt.to_dict()
        torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0)
        torch.testing.assert_close(actual, materialize_fx(rebuilt, replay_outputs)(*replay_inputs)[0], rtol=0, atol=0)
    if length > 1:
        assert any(len(set(scalars)) > 1 for scalars in seen)


@pytest.mark.parametrize('packet', ['_foreach_addcdiv','_foreach_addcmul'])
def test_dynamic_tensor_coefficients_match_list_arity_and_real_values(packet):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_elem_per_tensor=512, max_nodes=1,
                         dtype_mode='float32', value_dist_mode='uniform', dynamic_variants=3)
    seed = ABSeed.create(1, dynamic=True, sampling=cfg, targets=['aten.' + packet + '.Tensor'],
                         distributions={'foreach_length': Distribution('categorical', weights=(0,0,0,1))})
    case = generate(seed)
    assert case.graph.nodes[0].attributes['budget_preflight']['status'] == 'checked'
    for a, b, c, coeff in case.shape_samples:
        torch.testing.assert_close(coeff, case.inputs[-1])
        assert len(a) == len(b) == len(c) == coeff.numel() == 4
        fn = torch.addcdiv if packet.endswith('div') else torch.addcmul
        actual, = case.materialize()(a, b, c, coeff)
        expected = [fn(x, y, z, value=s.item()) for x,y,z,s in zip(a,b,c,coeff)]
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('packet', ['_foreach_addcdiv','_foreach_addcmul'])
def test_tensor_coeff_preflight_rejects_oversized_broadcast_and_wrong_arity(packet):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.validation import generation_budget, preflight_operator
    op = getattr(torch.ops.aten, packet).Tensor
    columns = [torch.ones(8, 1)]; rows = [torch.ones(1, 8)]
    with generation_budget(32):
        with pytest.raises(ValueError, match='exceeds seed element budget'):
            preflight_operator(op, (columns, rows, columns, torch.ones(1)), {})
        with pytest.raises(ValueError, match='one coefficient'):
            preflight_operator(op, (columns, rows, columns, torch.ones(2)), {})
