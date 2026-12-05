import pytest
torch = pytest.importorskip('torch')
from nnsmith.stateful_torch import materialize_fx
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.factory_family import make_case
from autofusex.workloads.fuzz.nnsmith.v3.execution import run


@pytest.mark.parametrize('target', ['aten.rand.default', 'aten.randn.default', 'aten.randint.default', 'aten.rand_like.default', 'aten.native_dropout.default'])
def test_graph_random_is_seeded_without_changing_global_rng(target):
    seed = ABSeed.create(4, targets=[target])
    state = torch.random.get_rng_state().clone()
    graph, inputs, outputs = make_case(seed, target)
    assert torch.equal(state, torch.random.get_rng_state())
    function = materialize_fx(graph, outputs)
    result = run(seed, function, inputs)
    assert torch.equal(state, torch.random.get_rng_state())
    torch.rand(23)
    state2 = torch.random.get_rng_state().clone()
    replay = run(ABSeed.parse(str(seed)), function, inputs)
    torch.testing.assert_close(result, replay, rtol=0, atol=0)
    assert torch.equal(state2, torch.random.get_rng_state())
