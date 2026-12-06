import json
import sys
from types import SimpleNamespace
import pytest


def test_finite_handles_sparse_storage_and_nested_values():
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import finite
    x=torch.sparse_coo_tensor(torch.tensor([[0],[1]]),torch.tensor([1.]),(2,2)).coalesce()
    assert finite({'x':[x]})
    assert finite(x.to_sparse_csr())
    x.values()[0]=float('inf')
    assert not finite(x)
    assert not finite({'x':complex(0,float('nan'))})


def test_audit_nonfinite_does_not_count_as_pass(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith import operator_metadata
    from autofusex.workloads.fuzz.nnsmith.v3 import registry
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import main
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    target='aten.relu.default'
    monkeypatch.setattr(operator_metadata,'OPERATORS',[SimpleNamespace(target=target)])
    def build(seed,target):
        return graph_from_arguments(target,{'self':torch.tensor([float('nan')])})
    monkeypatch.setattr(registry,'family_for',lambda target:SimpleNamespace(make_case=build))
    path=tmp_path/'audit.json'
    monkeypatch.setattr(sys,'argv',['audit','--output',str(path),'--seeds','1'])
    assert main()==1
    row=json.loads(path.read_text())['rows'][0]
    assert row['status']=='nonfinite'
    assert row['cases'][0]['replay_verified']
    assert not row['cases'][0]['finite_input']


def test_finite_float8_validation():
    torch=pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import finite
    assert finite(torch.tensor([1.,2.]).to(torch.float8_e4m3fn))
    assert not finite(torch.tensor([float('nan')]).to(torch.float8_e4m3fn))


def test_generation_backend_gap_is_unavailable_not_pass():
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import classify_generation_failure
    exc = NotImplementedError(
        "aten::batch_norm_stats: attempted to run this operator with Meta tensors, "
        "but there was no fake impl or Meta kernel registered")
    reason = classify_generation_failure(exc, 'generation')
    assert reason and reason.startswith('local CPU/Meta dispatch unavailable:')
    assert classify_generation_failure(exc, 'execution') is None
    assert classify_generation_failure(
        TypeError("unsupported operand type(s) for *: 'torch.dtype' and 'FakeTensor'"),
        'generation')


def test_dynamic_audit_records_same_graph_replay(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import main
    path = tmp_path / 'dynamic-audit.json'
    monkeypatch.setattr(sys, 'argv', ['audit', '--output', str(path), '--dynamic',
                                      '--seeds', '1', '--targets', 'aten.relu.default',
                                      '--sampling', json.dumps({
                                          'dim_min': 2, 'dim_max': 8,
                                          'max_elem_per_tensor': 256,
                                          'dtype_mode': 'float32',
                                          'value_dist_mode': 'uniform',
                                          'dynamic_variants': 2})])
    assert main() == 0
    row = json.loads(path.read_text())['rows'][0]
    case = row['cases'][0]
    assert row['status'] == 'passed' and case['dynamic']
    assert case['replay_verified'] and case['shape_samples'] == 2


def test_audit_replay_requires_exact_values(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith import operator_metadata
    from autofusex.workloads.fuzz.nnsmith.v3 import registry, execution
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import main
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    target = 'aten.relu.default'
    monkeypatch.setattr(operator_metadata, 'OPERATORS', [SimpleNamespace(target=target)])
    def build(seed, target):
        return graph_from_arguments(target, {'self': torch.tensor([1.])})
    monkeypatch.setattr(registry, 'family_for', lambda target: SimpleNamespace(make_case=build))
    # Smaller than default assert_close tolerance, but not an exact seed replay.
    calls = iter([torch.tensor([1.]), torch.tensor([1. + 1e-6])])
    monkeypatch.setattr(execution, 'run', lambda *args: next(calls))
    path = tmp_path / 'audit.json'
    monkeypatch.setattr(sys, 'argv', ['audit', '--output', str(path), '--seeds', '1'])
    assert main() == 1
    case = json.loads(path.read_text())['rows'][0]['cases'][0]
    assert case['status'] == 'failed'
    assert case['phase'] == 'replay_comparison'


def test_audit_embeds_parameter_policies(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith import operator_metadata
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import main
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    monkeypatch.setattr(operator_metadata, 'OPERATORS', [SimpleNamespace(target='aten.sum.int')])
    policies = {'list_length': {'kind': 'categorical', 'weights': [1, 0, 0, 0, 0, 0]}}
    path = tmp_path / 'audit.json'
    monkeypatch.setattr(sys, 'argv', ['audit', '--output', str(path), '--seeds', '1',
        '--distributions', json.dumps(policies)])
    assert main() == 0
    case = json.loads(path.read_text())['rows'][0]['cases'][0]
    assert case['status'] == 'passed'
    assert json.loads(ABSeed.parse(case['seed']).payload)['distributions'] == policies


def test_input_signature_records_actual_dtype_shape_stride_without_values():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import input_signature
    tensor = torch.arange(12, dtype=torch.int16).reshape(3, 4).t()
    signature = input_signature(([tensor], 2, None))
    item = signature['elements'][0]['elements'][0]
    assert item['dtype'] == 'torch.int16'
    assert item['shape'] == [4, 3] and item['stride'] == [1, 4]
    assert 'value' not in item
    assert signature['elements'][1] == dict(kind='int', value='2')


def test_dtype_stub_only_classified_during_generation():
    from autofusex.workloads.fuzz.nnsmith.v3.local_audit import classify_generation_failure
    message = '"rrelu_with_noise_out_cpu" not implemented for \'Half\''
    assert classify_generation_failure(NotImplementedError(message), 'generation')
    assert not classify_generation_failure(ValueError(message), 'generation')
    assert not classify_generation_failure(NotImplementedError(message), 'compiled_execution')
    assert not classify_generation_failure(NotImplementedError('unknown recipe'), 'generation')


def test_fuzz_missing_dispatch_keeps_traceback_seed_and_unsuccessful_exit(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen, local_fuzz
    def missing(seed):
        raise NotImplementedError('"rrelu_with_noise_out_cpu" not implemented for \'Half\'')
    monkeypatch.setattr(graph_gen, 'generate', missing)
    path = tmp_path/'audit.jsonl'
    monkeypatch.setattr(sys,'argv',['fuzz','--cases','1','--output',str(path)])
    assert local_fuzz.main() == 1
    row = json.loads(path.read_text())
    assert row['status'] == 'unavailable' and row['seed'].startswith('A0-')
    assert row['phase'] == 'generation' and 'NotImplementedError' in row['error']
    assert 'rrelu_with_noise_out_cpu' in row['unavailable_reason']
