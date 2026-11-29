import copy
import json
from unittest.mock import Mock
import pytest
from autofusex.client.store import Store
from autofusex.client.configuration import validate
from autofusex.client.startup_configuration import current, apply
from autofusex.execution.task_policy import refresh_queue_runtime
from autofusex.execution.scheduling.budgets import Budget, read_policy
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig


def test_managed_start_fetches_each_time_and_preserves_task(tmp_path, monkeypatch):
    store = Store(tmp_path)
    (tmp_path/'client.json').write_text(json.dumps(dict(mode='managed',endpoint='https://fixture.invalid',token='fixture')))
    spec = validate(dict(schema_version=1,kind='fuzz_task',environment='local',workload=dict(mode='generate')))
    latest = copy.deepcopy(spec)
    latest['execution']['resources'] = dict(policy='manual',workers=8,compile_threads=3,worker_max_tasks=100)
    api = Mock()
    api.call.return_value = dict(config=latest,revision='new',source='administrator_default')
    monkeypatch.setattr('autofusex.client.platform_transport.API', lambda *a, **k: api)
    old = copy.deepcopy(spec)
    old['execution']['backends'] = ['af-mlir']
    result = apply(store, old)
    assert result['execution']['resources']['compile_threads'] == 3
    assert result['execution']['backends'] == ['af-mlir']
    assert old['execution']['resources']['policy'] == 'auto'
    current(store)
    assert api.call.call_count == 2
    api.call.side_effect = OSError('offline')
    with pytest.raises(OSError):
        current(store)


def test_queue_refresh_preserves_results_identity_and_claims(tmp_path, monkeypatch):
    monkeypatch.setattr(Budget, 'admit', lambda *a: None)
    ledger = TaskLedger(tmp_path/'tasks.sqlite')
    seed = 'F0SQR0WLFHGE5JG59LC7NA60RQ1'
    pending = ledger.enqueue(seed, ExecutionConfig('af-mlir','npu:1',1), EvaluationConfig())
    done = ledger.enqueue(seed, ExecutionConfig('af-mlir','npu:1',1), EvaluationConfig())
    claim = ledger.claim(done)
    ledger.complete(done,claim['claim'])
    before = dict(ledger.get(done))
    seed_before = ledger.get(pending)['seed']
    refresh_queue_runtime(ledger, Budget(cpu_workers=8,compile_threads=3,worker_max_tasks=100), ['npu:0'])
    row = ledger.get(pending)
    assert row['state'] == 'pending' and row['seed'] == seed_before
    assert json.loads(row['execution'])['compile_threads'] == 3
    assert json.loads(row['execution'])['device'] == 'npu:0'
    assert dict(ledger.get(done)) == before
    assert read_policy(ledger).worker_max_tasks == 100
