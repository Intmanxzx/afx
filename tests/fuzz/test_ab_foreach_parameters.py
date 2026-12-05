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
