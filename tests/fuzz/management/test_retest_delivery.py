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
    conn.executescript('CREATE TABLE attempts(id TEXT,created_at TEXT,execution_id TEXT,error_summary TEXT); CREATE TABLE shapes(attempt_id TEXT,error_summary TEXT); CREATE TABLE contexts(id TEXT PRIMARY KEY,payload TEXT);')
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
    ready = transport.Mapper.upload_ready
    attempts_after = transport.Mapper.attempts_after
    def mapper(_):
        db = sqlite3.connect(database);db.row_factory=sqlite3.Row
        def item(row):
            return dict(exec_uuid=row['id'],created_at=1),dict(machine_id='probe',npu_arch='910b',afx_version='test',run={})
        class Mapper:
            upload_ready = ready
            def attempts_after(self, cursor):
                return attempts_after(self, cursor)
        value = Mapper()
        value.conn = db
        value.context = lambda identity: json.loads(row[0]) if (row := db.execute('SELECT payload FROM contexts WHERE id=?', (identity,)).fetchone()) else {}
        value.item = item
        return value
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


def staged_case(home, ledger, identities, *, finalize=False):
    """Publish the same atomic completion mapping as the stage fact writer."""
    with sqlite3.connect(home/'results.sqlite') as db:
        db.executescript('CREATE TABLE IF NOT EXISTS stage_attempts_v1(attempt_id TEXT PRIMARY KEY,case_id TEXT,window_id TEXT);'
                        'CREATE TABLE IF NOT EXISTS stage_facts_v1(case_id TEXT,payload TEXT);')
        for identity in identities:
            attempt = ledger.get(identity)['attempt_id']
            execution = dict(scheduling='staged',round_id=identity)
            db.execute('INSERT OR REPLACE INTO contexts VALUES (?,?)', (identity,json.dumps(execution)))
            db.execute('UPDATE attempts SET execution_id=? WHERE id=?', (identity,attempt))
            if finalize:
                db.execute('INSERT OR IGNORE INTO stage_attempts_v1 VALUES (?,?,?)', (attempt,identity,'window'))


def test_unfinished_cases_do_not_starve_bulk_receipts(tmp_path, monkeypatch):
    tasks, ledger = setup(tmp_path, monkeypatch, 10)
    identities = [t['id'] for t in ledger.page()['items']]
    staged_case(tmp_path, ledger, identities[:8])
    staged_case(tmp_path, ledger, identities[8:], finalize=True)
    api = API(tmp_path); value = client(tmp_path, api)
    executor = SimpleNamespace(submit_all=lambda _: None)
    assert queue.synchronize(value, tmp_path, executor=executor, tasks=tasks) == 2
    assert len(api.accepted) == 2
    assert len(value.api.pending()) == 8
    staged_case(tmp_path, ledger, identities[:8], finalize=True)
    assert queue.synchronize(value, tmp_path, executor=executor, tasks=value.api.pending()) == 8
    assert not value.api.pending()
    assert [len(b['operations']) for r,b in api.calls if r.endswith('/batch')] == [2,2,8,8]
    value.state.conn.close()


def test_bulk_waits_for_auxiliary_result_and_facts_then_retries_identical_payload(tmp_path, monkeypatch):
    tasks, ledger = setup(tmp_path, monkeypatch, 2)
    identities = [t['id'] for t in ledger.page()['items']]
    staged_case(tmp_path, ledger, identities, finalize=True)
    first = ledger.get(identities[0])['attempt_id']
    with sqlite3.connect(tmp_path/'results.sqlite') as db:
        execution = json.loads(db.execute('SELECT payload FROM contexts WHERE id=?',(identities[0],)).fetchone()[0])
        execution['diagnostics'] = json.dumps(dict(accuracy_evidence=dict(comparisons=[dict(reference_exec_uuid='aux')])))
        db.execute('UPDATE contexts SET payload=? WHERE id=?',(json.dumps(execution),identities[0]))
        db.execute('DELETE FROM stage_attempts_v1 WHERE case_id=?',(identities[0],))
    api = API(tmp_path); value = client(tmp_path, api)
    executor = SimpleNamespace(submit_all=lambda _:None)
    assert queue.synchronize(value,tmp_path,executor=executor,tasks=tasks) == 1
    assert first not in api.accepted
    with sqlite3.connect(tmp_path/'results.sqlite') as db:
        db.execute('INSERT INTO contexts VALUES (?,?)',('aux',json.dumps(dict(scheduling='staged',round_id=identities[0]))))
        db.execute('INSERT INTO attempts VALUES (?,?,?,?)',('aux',datetime.now(timezone.utc).isoformat(),'aux',''))
    assert queue.synchronize(value,tmp_path,executor=executor,tasks=value.api.pending()) == 0
    with sqlite3.connect(tmp_path/'results.sqlite') as db:
        db.execute('INSERT INTO stage_attempts_v1 VALUES (?,?,?)',('aux',identities[0],'window'))
        db.execute('INSERT INTO stage_attempts_v1 VALUES (?,?,?)',(first,identities[0],'window'))
    api.lose_upload = True
    with pytest.raises(TimeoutError):
        queue.synchronize(value,tmp_path,executor=executor,tasks=value.api.pending())
    sent = api.calls[-1][1]
    assert {i['exec_uuid'] for i in sent['operations'][0]['body']['items']} == {first,'aux'}
    value.state.conn.close(); value = client(tmp_path,api)
    assert queue.synchronize(value,tmp_path,executor=executor,tasks=value.api.pending()) == 1
    assert api.calls[-2][1] == sent
    value.state.conn.close()


def test_fuzz_cursor_defers_unfinished_case_without_blocking_ready_case(tmp_path, monkeypatch):
    _, ledger = setup(tmp_path, monkeypatch, 2)
    identities = [t['id'] for t in ledger.page()['items']]
    staged_case(tmp_path,ledger,identities[:1])
    staged_case(tmp_path,ledger,identities[1:],finalize=True)
    class DirectAPI:
        def __init__(self): self.items=[]
        def call(self,method,route,body=None):
            if route.endswith('/protocol'):return dict(protocol_versions=[2])
            self.items.extend(i['exec_uuid'] for i in body['items'])
            return dict(results=[dict(index=i,status='accepted') for i in range(len(body['items']))])
    api=DirectAPI(); state=transport.State(tmp_path/'upload.sqlite')
    def tick():
        mapper=transport.Mapper(str(tmp_path/'results.sqlite'))
        try:return transport.upload_new(api,mapper,state,transport.Counters(),key_prefix='fuzz',run_override=dict(run_uuid='fuzz',kind='fuzz'))
        finally:mapper.conn.close()
    attempts=[ledger.get(i)['attempt_id'] for i in identities]
    # Normal fuzz scanning has no explicit IDs; use the same grouping metadata.
    assert tick() == {attempts[0]:'pending',attempts[1]:'accepted'}
    assert state.get('fuzz:cursor') == 2
    assert api.items == [attempts[1]]
    staged_case(tmp_path,ledger,identities[:1],finalize=True)
    assert tick() == {attempts[0]:'accepted'}
    assert api.items == [attempts[1],attempts[0]]
    assert state.get('fuzz:cursor') == 2
    assert not state.conn.execute('SELECT * FROM deferred_uploads').fetchall()
    state.conn.close()


def test_combined_deferred_and_new_rows_keep_hundred_item_upload_limit(tmp_path, monkeypatch):
    setup(tmp_path,monkeypatch,101)
    mapper=transport.Mapper(str(tmp_path/'results.sqlite'))
    state=transport.State(tmp_path/'upload.sqlite')
    try:
        rows=mapper.conn.execute('SELECT rowid,* FROM attempts ORDER BY rowid').fetchall()
        bodies,local=transport.prepare_upload(mapper,state,rows,key_prefix='fuzz',
            run_override=dict(run_uuid='fuzz',kind='fuzz'))
        assert not local
        assert [len(b['items']) for b in bodies] == [100,1]
    finally:
        mapper.conn.close();state.conn.close()


