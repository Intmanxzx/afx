import pytest


@pytest.mark.parametrize('packet', ['rand', 'randn', 'ones', 'zeros', 'rand_like'])
def test_factory_all_dtype_mode_samples_family_domain(packet):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.factory_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    target = 'aten.' + packet + '.default'
    seen = set()
    for number in range(50):
        seed = ABSeed.create(number, targets=[target], sampling=SamplingConfig(
            dim_min=2, dim_max=4, dtype_mode='all', value_dist_mode='uniform'))
        graph, inputs, outputs = make_case(seed, target)
        fn = materialize_fx(graph, outputs)
        result = run(seed, fn, inputs)
        replay = run(ABSeed.parse(str(seed)), fn, inputs)
        torch.testing.assert_close(result, replay, rtol=0, atol=0)
        seen.add(result[0].dtype)
    assert {torch.float16, torch.float32, torch.float64, torch.complex64} <= seen
    if packet in {'ones', 'zeros'}:
        assert torch.bool in seen and torch.int64 in seen


@pytest.mark.parametrize('target', ['aten.randint.default', 'aten.arange.start_step'])
def test_integer_factory_domains_execute_and_replay(target):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.factory_family import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    seen = set()
    for number in range(50):
        seed = ABSeed.create(number, targets=[target], sampling=SamplingConfig(
            dim_min=2, dim_max=4, dtype_mode='all', value_dist_mode='uniform'))
        graph, inputs, outputs = make_case(seed, target)
        fn = materialize_fx(graph, outputs)
        result = run(seed, fn, inputs)
        torch.testing.assert_close(result, run(seed, fn, inputs), rtol=0, atol=0)
        seen.add(result[0].dtype)
    assert {torch.int8, torch.int64, torch.float32} <= seen
