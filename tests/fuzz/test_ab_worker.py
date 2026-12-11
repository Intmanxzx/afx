import pytest
from autofusex.workloads.fuzz.nnsmith.v3.case_spec import ABCaseSpec, encode
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


def test_worker_rebuilds_seed_only_case():
    from autofusex.workloads.fuzz.scheduling.stage_worker import perform
    seed = ABSeed.create(9, targets=['aten.relu.default'],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_nodes=2, dtype_mode='float32'))
    job = dict(kind='ab_replay', case=encode(ABCaseSpec(seed)), compiler='eager')
    result = perform(job)
    assert result['seed'] == str(seed)
    assert result['status'] == 'passed' and result['uploaded'] is False
    assert result['runtime']['npu_validated'] is False
    assert len(result['runtime']['generator_sha256']) == 64
    assert all(s['budget_preflight']['status'] == 'checked' for s in result['shape_results'])
    assert all(s['replay_verified'] and s['compiled_verified'] for s in result['shape_results'])


def test_worker_rejects_unsupported_execution_fields():
    from autofusex.workloads.fuzz.scheduling.stage_worker import perform
    with pytest.raises(ValueError, match='unknown A/B'):
        perform(dict(kind='ab_replay', case=encode(ABCaseSpec(ABSeed.create(1))), upload=True))


def test_seed_case_over_real_worker_socket():
    import socket
    import subprocess
    import sys
    from autofusex.workloads.fuzz.scheduling.stage_worker import send, receive
    seed = ABSeed.create(3, targets=['aten.relu.default'],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_nodes=1, dtype_mode='float32'))
    parent, child = socket.socketpair()
    parent.settimeout(30)
    process = subprocess.Popen([sys.executable, '-m',
        'autofusex.workloads.fuzz.scheduling.stage_worker', str(child.fileno())],
        pass_fds=(child.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    child.close()
    try:
        job = dict(kind='ab_replay', case=encode(ABCaseSpec(seed)))
        send(parent, job)
        first = receive(parent)
        send(parent, job)
        second = receive(parent)
        assert first['ok'] and second['ok']
        assert first['value'] == second['value']
        assert first['value']['status'] == 'passed'
        assert first['temperature'] == 'cold' and second['temperature'] == 'warm'
    finally:
        parent.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(timeout=10)
    assert process.returncode == 0


def test_worker_result_uses_only_canonical_operator_metadata():
    from autofusex.workloads.fuzz.scheduling.stage_worker import perform
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    seed = ABSeed.create(3, targets=['aten.relu.default'],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_nodes=2, dtype_mode='float32'))
    result = perform(dict(kind='ab_replay', case=encode(ABCaseSpec(seed))))
    assert result['graph']['case_id'] == ABCaseSpec(seed).case_id
    assert result['graph']['seed'] == str(seed)
    for node in result['graph']['nodes']:
        metadata = CURRENT_BY_TARGET[node['target']]
        assert node['display_name'] == metadata.display_name
        assert node['category'] == metadata.category
