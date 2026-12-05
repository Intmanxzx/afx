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


@pytest.mark.parametrize('packet', ['rand', 'randn', 'randint', 'ones', 'zeros'])
def test_b_factory_keeps_overload_and_reads_current_shape(packet):
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    target = 'aten.' + packet + '.default'
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_nodes=1, max_elem_per_tensor=512, dynamic_variants=2)
    for dynamic in (False, True):
        seed = ABSeed.create(4, dynamic=dynamic, targets=[target], sampling=cfg)
        c = generate(seed)
        node, = c.graph.nodes
        assert node.target == target
        assert ('shape_of' if dynamic else 'literal') in node.attributes['bindings']['size']
        fn = c.materialize()
        for sample in c.shape_samples:
            y, = run(seed, fn, sample)
            if dynamic:
                x, = sample
                assert y.shape == x.shape
                torch.testing.assert_close(run(seed, fn, (torch.zeros_like(x),))[0], y, rtol=0, atol=0)
            else:
                assert sample == ()


@pytest.mark.parametrize('overload', ['default','start','start_step'])
def test_b_arange_uses_runtime_length_without_changing_overload(overload):
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    target = 'aten.arange.' + overload
    cfg = SamplingConfig(dim_min=2,dim_max=8,max_nodes=1,max_elem_per_tensor=512,dynamic_variants=3)
    seed = ABSeed.create(4,dynamic=True,targets=[target],sampling=cfg)
    graph = generate(seed)
    assert graph.graph.to_dict() == generate(str(seed)).graph.to_dict()
    node, = graph.graph.nodes
    assert node.target == target
    b = node.attributes['bindings']['end']
    fn = graph.materialize()
    for carrier, in graph.shape_samples:
        n = carrier.numel()
        y, = fn(carrier)
        ref = torch.arange(b['offset'],b['offset'] + n*b['scale'],b['scale'],dtype=y.dtype)
        torch.testing.assert_close(y,ref,rtol=0,atol=0)
        assert y.numel() == n


@pytest.mark.parametrize('target', ['aten.Bool.Tensor','aten.Float.Tensor','aten.Int.Tensor',
                                    'aten.FloatImplicit.default','aten.IntImplicit.default'])
@pytest.mark.parametrize('index', [0,-1])
def test_dynamic_scalar_extraction_reads_selected_element(target,index):
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    cfg = SamplingConfig(dim_min=2,dim_max=12,max_nodes=1,dynamic_variants=2)
    seed = ABSeed.create(1,dynamic=True,sampling=cfg,targets=[target],distributions={
        'scalar_index': Distribution('categorical',weights=(1,0) if index==0 else (0,1))})
    case = generate(seed); select, cast = case.graph.nodes
    assert select.target == 'aten.select.int' and cast.target == target and select.outputs == cast.inputs
    fn = case.materialize()
    assert len({x.numel() for x, in case.shape_samples}) == 2
    _,packet,overload = target.split('.')
    op = getattr(getattr(torch.ops.aten,packet),overload)
    for x, in case.shape_samples:
        probe = torch.arange(x.numel(), dtype=x.dtype)
        got, = fn(probe); want = op(probe[index])
        assert got == want and type(got) is type(want)
