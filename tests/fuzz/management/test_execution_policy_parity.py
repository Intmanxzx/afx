import json
from dataclasses import asdict

from autofusex.client.store import Store
from autofusex.client.retest_queue import submit
from autofusex.execution.task_policy import resolve_resources, budget_for, execution_for, evaluation_for
from autofusex.execution.scheduling.budgets import read_policy
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
from autofusex.workloads.fuzz.contracts import Seed


def test_retest_uses_fuzz_policy_and_execution_contract(tmp_path, monkeypatch):
    from autofusex.execution import resources
    monkeypatch.setattr(resources, 'npu_resource_plan', lambda *args: {
        'selected': {'cpu_workers': 8, 'compile_threads': 4}, 'budget_limits': {}})
    Store(tmp_path)
    spec = dict(execution=dict(devices=['npu:0', 'npu:1'], backends=['af-mlir'],
                static_only=False, dump=True, timeout='87s', resources=dict(policy='auto', worker_max_tasks=100)),
                evaluation=dict(performance=dict(enabled=True, warmup_steps=7, measured_steps=11)))
    (tmp_path/'task.json').write_text(json.dumps(spec))
    task = dict(task_id=1, lease_id='lease', run_uuid='run',
                case_key='F0SQR0WLFHGE5JG59LC7NA60RQ1', backends=['af-mlir'])
    saved = submit(tmp_path, task, independent=True)
    resolve_resources(tmp_path, spec)
    budget = budget_for(spec)
    ledger = TaskLedger(saved['queue'])
    assert read_policy(ledger) == budget
    row = ledger.get(saved['task_ids'][0])
    actual = json.loads(row['execution'])
    assert actual.pop('dump_group')
    expected = asdict(execution_for(spec, 'af-mlir', budget, 'run', seed=Seed.parse(task['case_key'])))
    expected.pop('dump_group')
    assert actual == expected
    assert json.loads(row['evaluation']) == asdict(evaluation_for(spec))
    assert saved['timeout'] == '87s'
    assert budget.cpu_workers == 8 and budget.compile_threads == 4


def test_manual_retest_budget_and_independent_stop(tmp_path):
    from autofusex.client.workload_control import receive
    store = Store(tmp_path)
    spec = dict(execution=dict(devices=['npu:0'], backends=['af-mlir'], static_only=False,
                resources=dict(policy='manual', workers=2, compile_threads=3, worker_max_tasks=7)),
                evaluation=dict(performance=dict(enabled=False, warmup_steps=1, measured_steps=1)))
    (tmp_path/'task.json').write_text(json.dumps(spec))
    saved = submit(tmp_path, dict(task_id=2, lease_id='lease', run_uuid='run',
                   case_key='F0SQR0WLFHGE5JG59LC7NA60RQ1', backends=['af-mlir']), independent=True)
    ledger = TaskLedger(saved['queue'])
    receive(store, dict(fuzz=dict(state='stopped', request_id='f1')))
    assert ledger.get(saved['task_ids'][0])['state'] == 'pending'
    assert read_policy(ledger).compile_threads == 3
    assert not hasattr(read_policy(ledger), 'worker_max_tasks')
    receive(store, dict(retest=dict(state='stopped', request_id='r1')))
    assert ledger.get(saved['task_ids'][0])['state'] == 'cancelled'
    assert json.loads((tmp_path/'daemon-control.json').read_text())['request_id'] == 'f1'
