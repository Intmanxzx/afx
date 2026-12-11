import pytest
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution


@pytest.mark.parametrize('target,name,count', [('aten.rrelu.default','training',2),
    ('aten.elu_backward.default','is_result',2), ('aten.mvlgamma.default','p',3)])
def test_seeded_activation_modes_and_independent_reference(target,name,count):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.registry import make_case
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from nnsmith.stateful_torch import materialize_fx
    for k in range(count):
        seed = ABSeed.create(13, targets=[target], distributions={name: Distribution('categorical',
            weights=tuple(int(k == j) for j in range(count)))}, sampling=SamplingConfig(dim_min=5,
            dim_max=5, dtype_mode='float32', value_dist_mode='log_scale'))
        rng = torch.get_rng_state().clone()
        graph, xs, outs = make_case(seed,target)
        b = graph.nodes[0].attributes['bindings']; literal = lambda key: b[key]['literal']
        (actual,) = run(seed,materialize_fx(graph,outs),xs)
        assert literal(name) == (k+1 if name=='p' else bool(k))
        if name=='p':
            from math import log, pi
            p = k+1; x, = xs
            expected = p*(p-1)*log(pi)/4 + sum(torch.lgamma(x-i/2) for i in range(p))
        elif name=='is_result':
            grad,x = xs; a,s,i = (literal(key) for key in ('alpha','scale','input_scale'))
            negative = i*(x+s*a) if k else a*s*i*torch.exp(torch.minimum(x, torch.zeros_like(x))*i)
            expected = grad*torch.where(x>0,s,negative)
        else:
            x, = xs; expected = torch.where(x>=0,x,x*(literal('lower')+literal('upper'))/2)
            if k:
                slopes = actual[x<0]/x[x<0]; assert slopes.numel() and slopes.min()>=literal('lower') and slopes.max()<=literal('upper')
                expected = run(ABSeed.parse(str(seed)),materialize_fx(graph,outs),xs)[0]
        torch.testing.assert_close(actual,expected)
        assert torch.equal(torch.get_rng_state(),rng)
