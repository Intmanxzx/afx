import json
import threading
from unittest.mock import Mock

import pytest

from autofusex.client.platform_retests import JournalAPI
from autofusex.client.retest_pipeline import Executor
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig


def test_refill_recovers_lost_response_without_losing_receipts(tmp_path):
    api = Mock()
    api.call.side_effect = [dict(tasks=[dict(task_id=1)]), OSError('offline'),
                           {}, dict(tasks=[dict(task_id=2)])]
    path = tmp_path/'claims.json'
    journal = JournalAPI(api, path)
    journal.claim_more(dict(request_key='first'))
    with pytest.raises(OSError):
        journal.claim_more(dict(request_key='second'))
    journal.call('POST', '/api/client/retests/1/complete', {})
    restarted = JournalAPI(api, path)
    restarted.claim_more(dict(request_key='third'))
    assert api.call.call_args.args[2]['request_key'] == 'second'
    assert [t['task_id'] for t in restarted.pending()] == [2]
    assert 'request' not in json.loads(path.read_text())


def test_executor_keeps_pool_while_coordinator_adds_next_batch(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.scheduling import staged
    ledger = TaskLedger(tmp_path/'tasks.sqlite')
    seed = 'F0SQR0WLFHGE5JG59LC7NA60RQ1'
    first = ledger.enqueue(seed, ExecutionConfig('cpu', 'cpu'), EvaluationConfig())
    entered = threading.Event()
    release = threading.Event()
    observed = []

    def drain(queue, database, *, keep_alive, admission_lock, **kwargs):
        row = queue.claim(first)
        queue.complete(first, row['claim'])
        entered.set()
        assert release.wait(5)
        assert keep_alive()
        with admission_lock:
            rows = queue.page()['items']
            for item in rows:
                if item['state'] == 'pending':
                    observed.append(item['id'])
                    row = queue.claim(item['id'])
                    queue.complete(item['id'], row['claim'])
    fake = Mock(side_effect=drain)
    monkeypatch.setattr(staged, 'drain', fake)
    executor = Executor()
    saved = dict(standalone=True, queue=str(ledger.path), database=str(tmp_path/'results.sqlite'))
    try:
        executor.submit_all([saved])
        assert entered.wait(5)
        with executor.condition:
            second = ledger.enqueue(seed, ExecutionConfig('cpu', 'cpu'), EvaluationConfig())
            executor.submit_all([saved])
        release.set()
        # Wait for fake drain completion, without stopping keep_alive early.
        executor.thread.join(.1)
    finally:
        release.set()
        executor.close()
    assert observed == [second]
    assert fake.call_count == 1


@pytest.mark.parametrize("case_source", ["nnsmith", "baize_torch"])
def test_coordinator_claims_ahead_while_receipts_are_pending(tmp_path, monkeypatch, case_source):
    from types import SimpleNamespace
    from autofusex.client import retest_pipeline as pipeline, retest_queue, platform_transport
    tasks = []
    claims = []
    rounds = []
    api = Mock()
    api.pending.side_effect = lambda: list(tasks)
    def claim(body):
        claims.append(body)
        start = len(tasks)
        tasks.extend(dict(task_id=i, case_source=case_source) for i in range(start, start+20))
        return dict(tasks=tasks[-20:])
    api.claim_more.side_effect = claim
    client = SimpleNamespace(api=api, identity=lambda: {'device_model':'test'})
    monkeypatch.setattr(pipeline, 'enabled', lambda home: True)
    monkeypatch.setattr(pipeline, 'unfinished', lambda home, values: len(values))
    monkeypatch.setattr(platform_transport, 'fresh_installed', lambda: {'af-mlir':{}})
    monkeypatch.setattr(pipeline, 'Executor', Mock)
    monkeypatch.setattr(pipeline.time, 'sleep', lambda _: None)
    def sync(client, home, *, executor, tasks):
        rounds.append(len(tasks))
        if len(rounds)==3:
            raise RuntimeError('end probe')
        return 0
    monkeypatch.setattr(retest_queue, 'synchronize', sync)
    monkeypatch.setattr(retest_queue, 'admit_pending', lambda *args: {})
    with pytest.raises(RuntimeError, match='end probe'):
        pipeline.run(client, tmp_path)
    assert rounds == [20, 40, 40]
    assert all(body["case_sources"] == ["nnsmith", "baize_torch"] for body in claims)
    assert len(claims)==2


def test_executor_shutdown_interrupts_owned_tasks(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.scheduling import staged
    ledger = TaskLedger(tmp_path/'tasks.sqlite')
    identity = ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu','cpu'), EvaluationConfig())
    ready = threading.Event()
    def drain(queue, database, **kwargs):
        row = queue.claim(identity)
        ready.set()
        import time
        deadline = time.monotonic()+5
        while queue.get(identity)['state'] != 'stop_requested':
            assert time.monotonic()<deadline
            time.sleep(.01)
        queue.interrupt(identity,row['claim'],'user_stop')
    monkeypatch.setattr(staged,'drain',drain)
    executor = Executor()
    executor.submit_all([dict(standalone=True,queue=str(ledger.path),database=str(tmp_path/'results.sqlite'))])
    assert ready.wait(5)
    executor.cancel()
    executor.close()
    assert ledger.get(identity)['state']=='interrupted'


def test_refill_preserves_existing_tasks(tmp_path):
    api = Mock()
    api.call.side_effect = [dict(tasks=[dict(task_id=1)]), dict(tasks=[dict(task_id=2)])]
    journal = JournalAPI(api,tmp_path/'claims.json')
    journal.claim_more(dict(request_key='one'))
    journal.claim_more(dict(request_key='two'))
    assert [t['task_id'] for t in journal.pending()] == [1,2]


def test_executor_passes_client_home_to_nested_queue(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.scheduling import staged
    ledger = TaskLedger(tmp_path/'retest'/'shared-group-test'/'tasks.sqlite')
    identity = ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu','cpu'), EvaluationConfig())
    seen = threading.Event()
    def drain(queue, database, **kwargs):
        assert kwargs['home'] == tmp_path
        task=queue.claim(identity);queue.complete(identity,task['claim']);seen.set()
    monkeypatch.setattr(staged, 'drain', drain)
    executor=Executor(home=tmp_path)
    try:
        executor.submit_all([dict(standalone=True,queue=str(ledger.path),database=str(tmp_path/'results.sqlite'))])
        assert seen.wait(5)
    finally:
        executor.close()


def test_stale_claim_diagnostic_preserves_new_attempt(tmp_path):
    ledger=TaskLedger(tmp_path/'tasks.sqlite')
    identity=ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1',ExecutionConfig('cpu','cpu'),EvaluationConfig())
    old=ledger.claim(identity)
    ledger.interrupt(identity,old['claim'])
    ledger.resume(identity)
    current=ledger.claim(identity)
    with pytest.raises(ValueError,match='target=completed state=running revision='):
        ledger.complete(identity,old['claim'])
    assert ledger.get(identity)['claim'] == current['claim']
    assert ledger.get(identity)['state'] == 'running'


def test_pipeline_releases_retention_lock_between_ticks(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from autofusex.client import retest_pipeline as pipeline, retest_queue
    from autofusex.client.cleanup import access
    client=SimpleNamespace(api=SimpleNamespace(pending=lambda:[dict(task_id=1,case_source='nnsmith')]))
    monkeypatch.setattr(pipeline,'Executor',Mock)
    monkeypatch.setattr(pipeline,'enabled',lambda home:True)
    monkeypatch.setattr(pipeline,'MAX_OUTSTANDING',1)
    monkeypatch.setattr(retest_queue,'synchronize',lambda *a,**kw:0)
    monkeypatch.setattr(retest_queue,'admit_pending',lambda *a,**kw:{})
    def sleep(_):
        with access(tmp_path,exclusive=True):
            pass
        raise RuntimeError('finished probe')
    monkeypatch.setattr(pipeline.time,'sleep',sleep)
    with pytest.raises(RuntimeError,match='finished probe'):
        pipeline.run(client,tmp_path)


def test_refill_uses_freed_receipt_slots_before_next_delivery(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from autofusex.client import retest_pipeline as pipeline,retest_queue,platform_transport
    tasks=[dict(task_id=i,case_source='nnsmith') for i in range(60)]
    order=[]
    api=Mock();api.pending.side_effect=lambda:list(tasks)
    def claim(body):
        order.append(('claim',body['limit']))
        assert len(tasks)==52 and body['limit']==8
        tasks.extend(dict(task_id=i,case_source='nnsmith') for i in range(60,68))
        return dict(tasks=tasks[-8:])
    api.claim_more.side_effect=claim
    client=SimpleNamespace(api=api,identity=lambda:{})
    monkeypatch.setattr(pipeline,'Executor',Mock)
    monkeypatch.setattr(pipeline,'enabled',lambda _:True)
    monkeypatch.setattr(pipeline,'unfinished',lambda *a:12)
    monkeypatch.setattr(platform_transport,'fresh_installed',lambda:{'af-mlir':{}})
    monkeypatch.setattr(retest_queue,'admit_pending',lambda *a:{})
    monkeypatch.setattr(pipeline.time,'sleep',lambda _:None)
    def sync(*a,**kw):
        order.append(('delivery',len(tasks)))
        if len(order)>1:raise RuntimeError('end')
        del tasks[:8]
        return 8
    monkeypatch.setattr(retest_queue,'synchronize',sync)
    with pytest.raises(RuntimeError,match='end'):pipeline.run(client,tmp_path)
    assert order==[('delivery',60),('claim',8),('delivery',60)]
