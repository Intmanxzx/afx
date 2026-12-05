import json
import subprocess
import sys
import pytest
from autofusex.workloads.fuzz.nnsmith.v3.case_spec import ABCaseSpec, encode, decode, describe, MAX_CASE_BYTES
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


@pytest.mark.parametrize('dynamic', [False, True])
def test_seed_only_case_roundtrip(dynamic):
    torch = pytest.importorskip('torch')
    seed = ABSeed.create(3, dynamic=dynamic, targets=['aten.relu.default'],
        sampling=SamplingConfig(dim_min=1, dim_max=32, max_nodes=2, dtype_mode='float32'))
    spec = ABCaseSpec(seed)
    restored = decode(encode(spec))
    assert restored == spec and restored.case_id == spec.case_id
    assert set(json.loads(encode(spec))) == {'dialect', 'version', 'seed'}
    a, b = spec.rebuild(), restored.rebuild()
    assert a.graph.to_dict() == b.graph.to_dict()
    torch.testing.assert_close(a.shape_samples, b.shape_samples, rtol=0, atol=0)
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    for node in describe(a)['nodes']:
        row = CURRENT_BY_TARGET[node['target']]
        assert (node['display_name'], node['category']) == (row.display_name, row.category)


@pytest.mark.parametrize('change', ['extra', 'version', 'bool_version', 'dialect', 'seed_type', 'legacy'])
def test_case_rejects_invalid_fields(change):
    value = json.loads(encode(ABCaseSpec(ABSeed.create(1))))
    if change == 'extra': value['graph'] = {}
    elif change == 'version': value['version'] = 2
    elif change == 'bool_version': value['version'] = True
    elif change == 'dialect': value['dialect'] = 'nnsmith-aten/2'
    elif change == 'seed_type': value['seed'] = 1
    else: value['seed'] = 'E0F8A5E5JE7A4QBAOWXZCIT10YY'
    with pytest.raises(ValueError): decode(json.dumps(value))


def test_bounded_decoder():
    raw = '{' + chr(34) + 'seed' + chr(34) + ':1,' + chr(34) + 'seed' + chr(34) + ':2}'
    with pytest.raises(ValueError, match='duplicate'): decode(raw)
    with pytest.raises(ValueError, match='limit'): decode(' ' * (MAX_CASE_BYTES + 1))


def test_lightweight_codec():
    code = '''
import sys
from autofusex.workloads.fuzz.nnsmith.v3.case_spec import ABCaseSpec, encode, decode
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
s = ABCaseSpec(ABSeed.create(7))
assert decode(encode(s)) == s
assert 'torch' not in sys.modules
assert 'nnsmith' not in sys.modules
assert 'requests' not in sys.modules
'''
    result = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_cli_exports_only_seed_contract(capsys):
    from autofusex.workloads.fuzz.nnsmith.v3.cli import main
    seed = ABSeed.create(42)
    assert main(['case', str(seed)]) == 0
    assert decode(capsys.readouterr().out) == ABCaseSpec(seed)


@pytest.mark.parametrize('dynamic', [False, True])
def test_full_operator_selection_and_weights_fit_seed(dynamic, tmp_path):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    from autofusex.workloads.fuzz.nnsmith.v3.batch import read_seeds
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
    targets = sorted(CURRENT_BY_TARGET)
    weights = tuple(int(t == 'aten.relu.default') for t in targets)
    seed = ABSeed.create(7, dynamic=dynamic, targets=targets,
        distributions={'operator': Distribution('categorical', weights=weights)},
        sampling=SamplingConfig(dim_min=2, dim_max=8, max_nodes=1, dtype_mode='float32'))
    assert len(json.loads(seed.payload)['targets']) == len(weights) == 975
    spec = ABCaseSpec(seed)
    assert decode(encode(spec)) == spec
    source = tmp_path/'seeds'
    source.write_text(str(seed) + chr(10))
    restored, = read_seeds(source)
    result = replay(restored)
    assert result['status'] == 'passed'
    assert [node['target'] for node in result['graph']['nodes']] == ['aten.relu.default']
    assert len(result['shape_results']) == (json.loads(seed.payload)['sampling']['dynamic_variants'] if dynamic else 1)
