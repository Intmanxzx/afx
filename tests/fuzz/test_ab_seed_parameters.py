import json
import random
import pytest

from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.contracts import Seed
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed, canonical
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
from autofusex.workloads.fuzz.nnsmith.v3.parameters import generate, ParameterContext


@pytest.mark.parametrize('dynamic', [False, True])
def test_self_contained_roundtrip(dynamic):
    seed = ABSeed.create(42, dynamic=dynamic, distributions={
        'axis': Distribution('boundary_weighted', boundary_probability=.8),
        'keepdim': Distribution('categorical', weights=(3, 7))})
    restored = ABSeed.parse(str(seed))
    assert restored == seed
    before = random.getstate()
    for kind in ('axis', 'keepdim', 'axes', 'split_size'):
        for node in range(40):
            context = ParameterContext(4, 13)
            assert generate(kind, seed, f'{node}/{kind}', context) == generate(kind, restored, f'{node}/{kind}', context)
    assert before == random.getstate()


def test_policy_changes_identity():
    assert ABSeed.create(1) != ABSeed.create(1, distributions={'axis': Distribution('boundary_weighted')})


@pytest.mark.parametrize('dynamic', [False, True])
def test_a_b_zero_are_canonical_and_old_spellings_are_compatibility_aliases(dynamic):
    # The compact scheme applies to the frozen default protocol only.
    seed = ABSeed.create(17, dynamic=dynamic)
    canonical_token = str(seed)
    compatibility_token = seed.identity_token
    old_token = seed.old_short
    assert canonical_token.startswith('B' if dynamic else 'A')
    assert len(canonical_token) == 27
    assert compatibility_token.startswith('B1-' if dynamic else 'A1-')
    assert old_token == canonical_token
    assert ABSeed.parse(canonical_token) == seed
    assert ABSeed.parse(compatibility_token) == seed
    assert ABSeed.parse(old_token) == seed
    assert ABSeed.parse(compatibility_token).rng('node/axis').random() == seed.rng('node/axis').random()
    assert ABSeed.parse(old_token).rng('node/axis').random() == seed.rng('node/axis').random()


def test_independent_streams():
    seed = ABSeed.create(1)
    a = seed.rng('node/axis').random()
    seed.rng('unrelated').random()
    assert a == seed.rng('node/axis').random()


@pytest.mark.parametrize('rank', [1, 2, 5])
def test_axis_domains(rank):
    seed = ABSeed.create(1)
    for i in range(100):
        axis = generate('axis', seed, str(i), ParameterContext(rank))
        assert -rank <= axis < rank
        axes = generate('axes', seed, str(i), ParameterContext(rank))
        assert len({d % rank for d in axes}) == len(axes) and all(-rank <= d < rank for d in axes)


@pytest.mark.parametrize('token', ['A16', 'B16', 'A2-abc', 'A1-!', 'A1-e30', 'a00000000000000000000000000'])
def test_invalid_seed(token):
    with pytest.raises(ValueError):
        ABSeed.parse(token)


def test_compact_boundaries_roundtrip():
    for dynamic in (False, True):
        for number in (0, 1, 36 ** 26 - 1):
            token = str(ABSeed.create(number, dynamic=dynamic))
            assert len(token) == 27 and token[0] == ('B' if dynamic else 'A')
            assert ABSeed.parse(token) == ABSeed.create(number, dynamic=dynamic)


def test_missing_sampling_field_rejected():
    seed = ABSeed.create(1)
    data = json.loads(seed.payload)
    del data['sampling']['dtype_mode']
    with pytest.raises(ValueError):
        ABSeed(False, canonical(data))


@pytest.mark.parametrize('weights', [(), (0, 0), (-1, 2), (float('nan'), 1)])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        Distribution('categorical', weights=weights)


def test_frozen_legacy_identity():
    token = '14615016373650978276328604632813839116929039597610'
    assert Seed.parse(token).short == 'E0F8A5E5JE7A4QBAOWXZCIT10YY'
    for dynamic in (False, True):
        seed = SamplingConfig().seed(42, dynamic)
        assert Seed.parse(seed.short) == seed


def test_real_schema_distinguishes_tensor_and_axis_list():
    pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.schema import inspect, parameter_kind
    args = {a.name: a for a in inspect('aten.sum.dim_IntList')}
    assert parameter_kind(args['self']) is None
    assert parameter_kind(args['dim']) == 'axes'
    assert parameter_kind(args['keepdim']) == 'keepdim'


@pytest.mark.parametrize('target', ['aten.acos.Scalar', 'aten.pow.int_to_int', 'aten.sort.int'])
def test_scalar_graph_exact_fx_overload_and_mutation(target):
    torch = pytest.importorskip('torch')
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.v3.scalar_family import make_case
    seed = ABSeed.create(42, targets=[target])
    graph, values, outputs = make_case(seed, target)
    fn = materialize_fx(graph, outputs)
    if target != 'aten.sort.int':
        _, packet, overload = target.split('.')
        op = getattr(getattr(torch.ops.aten, packet), overload)
        assert any(n.target is op for n in fn.graph.nodes)
        torch.testing.assert_close(fn(*values), (op(*values),))
    else:
        expected = sorted(values[0], reverse=values[1])
        assert graph.observable_effects()
        result = fn(*values)
        assert result[0] == expected


def test_large_integer_parameter_domain_remains_lazy():
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.parameters import generate, ParameterContext
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    seed = ABSeed.create(1, distributions={'nnz': Distribution('boundary_weighted', boundary_probability=1)})
    assert generate('nnz', seed, 'huge', ParameterContext(2), candidates=range(10**12)) in {0, 10**12-1}
