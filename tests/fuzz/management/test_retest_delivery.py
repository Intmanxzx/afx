import json
import sqlite3
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autofusex.client import retest_queue as queue, platform_transport as transport
from autofusex.client.artifacts import atomic
from autofusex.client.platform_retests import JournalAPI
from autofusex.client.retest_delivery import BatchTransport
from autofusex.client.store import Store
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger


def setup(home, monkeypatch, count=10):
    Store(home)
    database = home/'results.sqlite'
    conn = sqlite3.connect(database)
    conn.row_factory = sqlite3.Row
    conn.executescript('CREATE TABLE attempts(id TEXT,created_at TEXT,execution_id TEXT,error_summary TEXT); CREATE TABLE shapes(attempt_id TEXT,error_summary TEXT);')
    ledger = TaskLedger(home/'tasks.sqlite')
    tasks = []
    for number in range(1, count+1):
        identity = ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu','cpu'), EvaluationConfig())
        row = ledger.claim(identity)
        ledger.complete(identity, row['claim'])
        attempt = row['attempt_id']
        conn.execute('INSERT INTO attempts VALUES (?,?,?,?)', (attempt, datetime.now(timezone.utc).isoformat(), 'context', ''))
        saved = dict(lease_id='lease',standalone=True,queue=str(ledger.path),database=str(database),task_ids=[identity],devices=['npu:0'],specifications=[])
        atomic(home/'retest'/f'task-{number}.json',saved)
        tasks.append(dict(task_id=number,lease_id='lease',case_source='nnsmith',run_uuid=f'retest-t{number}',run_kind='retest'))
    conn.commit()
    atomic(home/'retest/claims.json',dict(tasks=tasks))
    def mapper(_):
        db = sqlite3.connect(database);db.row_factory=sqlite3.Row
        def item(row):
            return dict(exec_uuid=row['id'],created_at=1),dict(machine_id='probe',npu_arch='910b',afx_version='test',run={})
        return SimpleNamespace(conn=db,context=lambda _: {},item=item)
    monkeypatch.setattr(transport,'Mapper',mapper)
    monkeypatch.setattr(transport,'fresh_installed',lambda:{'af-mlir':{}})
    return tasks, ledger


class API:
    def __init__(self, home):
        self.home=home;self.calls=[];self.accepted=set();self.fail_complete=None;self.lose_upload=False
    def call(self, method, route, body=None, **kwargs):
        self.calls.append((route,body))
        if route=='/api/client/protocol':
            return dict(protocol_versions=[2],client_batch=dict(max_operations=16))
        assert route=='/api/client/batch'
        results=[]
        for index,op in enumerate(body['operations']):
            if op['kind']=='upload':
                payload=op['body'];run=payload['run']['run_uuid']
                assert run.startswith('retest-t')
                rows=[]
                for i,item in enumerate(payload['items']):
                    identity=item['exec_uuid']
                    rows.append(dict(index=i,status='duplicate' if identity in self.accepted else 'accepted'))
                    self.accepted.add(identity)
                results.append(dict(index=index,data=dict(results=rows,accepted=len(rows))))
            else:
                n=op['task_id'];saved=json.loads((self.home/'retest'/f'task-{n}.json').read_text())
                assert set(op['body']['exec_uuids']) <= set(saved['uploaded_exec_uuids']) <= self.accepted
                if n==self.fail_complete:
                    results.append(dict(index=index,error=dict(status=503,code='offline',message='injected')))
                else:
                    results.append(dict(index=index,data=dict(task_id=n,result='pass')))
        if self.lose_upload and body['operations'][0]['kind']=='upload':
            self.lose_upload=False
            raise TimeoutError('lost upload response')
        return dict(results=results)


def client(home,api):
    return SimpleNamespace(api=JournalAPI(api,home/'retest/claims.json'),devices=['npu:0'],identity=lambda:{},state=transport.State(home/'upload.sqlite'),counters=transport.Counters())


def test_batches_eight_distinct_runs_and_completions_then_yields(tmp_path,monkeypatch):
    tasks,ledger=setup(tmp_path,monkeypatch)
    api=API(tmp_path);value=client(tmp_path,api);executor=SimpleNamespace(submit_all=lambda _:None)
    assert queue.synchronize(value,tmp_path,executor=executor,tasks=tasks)==8
    assert [r for r,_ in api.calls]==['/api/client/protocol','/api/client/batch','/api/client/batch']
    assert [len(b['operations']) for r,b in api.calls if r.endswith('/batch')]==[8,8]
    assert len(value.api.pending())==2
    assert queue.synchronize(value,tmp_path,executor=executor,tasks=value.api.pending())==2
    assert len(api.calls)==5  # capability query stays cached across ticks
    assert not value.api.pending()
    value.state.conn.close()


def test_expired_receipts_are_not_starved_by_active_claims(tmp_path, monkeypatch):
    Store(tmp_path)
    tasks = [dict(task_id=i, lease_id='lease', claimed_at=time.time()) for i in range(8)]
    tasks += [dict(task_id=i, lease_id='lease', expired=True) for i in range(8, 20)]
    finish = Mock()
    monkeypatch.setattr(queue, 'finish_expired', finish)
    monkeypatch.setattr(transport, 'fresh_installed', lambda: {})
    monkeypatch.setattr(queue, 'reject_changed_task', lambda *args: False)
    queue.synchronize(SimpleNamespace(api=Mock()), tmp_path, tasks=tasks)
    assert [task['task_id'] for task in finish.call_args.args[1]] == list(range(8, 16))


def test_partial_completion_failure_retries_without_reupload(tmp_path,monkeypatch):
    tasks,_=setup(tmp_path,monkeypatch,3)
    api=API(tmp_path);api.fail_complete=2;value=client(tmp_path,api);executor=SimpleNamespace(submit_all=lambda _:None)
    with pytest.raises(transport.APIError,match='offline'):
        queue.synchronize(value,tmp_path,executor=executor,tasks=tasks)
    assert [t['task_id'] for t in value.api.pending()]==[2]
    assert json.loads((tmp_path/'retest/task-1.json').read_text())['delivered']
    assert not json.loads((tmp_path/'retest/task-2.json').read_text()).get('delivered')
    api.fail_complete=None;before=len(api.calls)
    assert queue.synchronize(value,tmp_path,executor=executor,tasks=value.api.pending())==1
    assert len(api.calls)==before+1
    assert all(op['kind']=='complete' for op in api.calls[-1][1]['operations'])
    value.state.conn.close()


def test_lost_upload_response_replays_same_keys_after_restart(tmp_path,monkeypatch):
    tasks,_=setup(tmp_path,monkeypatch,2)
    api=API(tmp_path);api.lose_upload=True;value=client(tmp_path,api);executor=SimpleNamespace(submit_all=lambda _:None)
    with pytest.raises(TimeoutError):
        queue.synchronize(value,tmp_path,executor=executor,tasks=tasks)
    first=api.calls[-1][1]
    assert len(value.api.pending())==2
    assert not json.loads((tmp_path/'retest/task-1.json').read_text()).get('uploaded_exec_uuids')
    value.state.conn.close();value=client(tmp_path,api)
    assert queue.synchronize(value,tmp_path,executor=executor,tasks=value.api.pending())==2
    assert api.calls[-2][1]==first
    value.state.conn.close()


def test_byte_budget_splits_without_losing_operations():
    from autofusex.client.retest_delivery import Deferred
    api=Mock();api.call.side_effect=lambda m,r,b:dict(results=[dict(index=i,data={}) for i,_ in enumerate(b['operations'])])
    batch=BatchTransport(api)
    for i in range(3):
        with pytest.raises(Deferred):
            batch.call('POST','/api/client/executions',dict(request_key=str(i),items=[{'text':'x'*800000}]))
    batch.flush()
    assert api.call.call_count==3
    assert len(batch.responses)==3


def test_runpy_journal_class_enables_batch_and_single_attempt(tmp_path,monkeypatch):
    import runpy
    from autofusex.client import platform_retests
    tasks,_=setup(tmp_path,monkeypatch,2)
    isolated=runpy.run_path(platform_retests.__file__)
    api=API(tmp_path);value=client(tmp_path,api)
    value.api=isolated['JournalAPI'](api,tmp_path/'retest/claims.json')
    from autofusex.client.retest_delivery import journal_api
    assert not isinstance(value.api,JournalAPI)
    assert journal_api(value.api)
    assert queue.synchronize(value,tmp_path,executor=SimpleNamespace(submit_all=lambda _:None),tasks=tasks)==2
    assert [r for r,_ in api.calls]==['/api/client/protocol','/api/client/batch','/api/client/batch']
    value.state.conn.close()


