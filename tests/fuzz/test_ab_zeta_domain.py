import pytest


@pytest.mark.parametrize('target', ['aten.special_zeta.self_scalar', 'aten.special_zeta.other_scalar'])
def test_zeta_scalar_parameters_respect_real_finite_domain(target):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from nnsmith.stateful_torch import materialize_fx
    observed = set()
    for number in range(20):
        seed = ABSeed.create(number, targets=[target], sampling=SamplingConfig(dim_max=4, dtype_mode='float32'))
        graph, inputs, outputs = make_case(seed, target)
        scalar = 'self' if target.endswith('self_scalar') else 'other'
        value = graph.nodes[0].attributes['bindings'][scalar]['literal']
        observed.add(value)
        assert value > (1 if scalar == 'self' else 0)
        assert all(torch.isfinite(x).all() for x in materialize_fx(graph, outputs)(*inputs))
    assert len(observed) > 1
