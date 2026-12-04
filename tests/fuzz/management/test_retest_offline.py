import json
import uuid
import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autofusex.client import retest_pipeline as pipeline, retest_queue as queue, platform_transport as transport
from autofusex.client.artifacts import atomic
from autofusex.client.platform_retests import JournalAPI
from autofusex.client.store import Store
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger


def receipt(home, identity=1):
    Store(home)
    import sqlite3
    sqlite3.connect(home/'results.sqlite').close()
    task = dict(task_id=identity, lease_id='lease', case_source='nnsmith', run_uuid='probe', run_kind='retest')
    saved = dict(standalone=True, lease_id='lease', queue=str(home/'queue.sqlite'), database=str(home/'results.sqlite'),
                 devices=['npu:0'], task_ids=[str(uuid.UUID(int=identity))], specifications=[('F0SQR0WLFHGE5JG59LC7NA60RQ1',
                 asdict(ExecutionConfig('cpu', 'cpu')), asdict(EvaluationConfig()), str(uuid.UUID(int=identity)))])
    atomic(home/'retest'/f'task-{identity}.json', saved)
    return task, saved


class FakeExecutor:
    def __init__(self, *args, **kwargs):
        self.condition = threading.Condition()
        self.submitted = []
    def submit_all(self, receipts):
        for saved in receipts:
            self.submitted.append(saved)
            ledger = TaskLedger(saved['queue'])
            for identity in saved['task_ids']:
                row = ledger.claim(identity)
                ledger.interrupt(identity, row['claim'], 'probe')
    def check(self): pass
    def cancel(self): pass
    def close(self): pass


@pytest.mark.parametrize('isolated', [False, True])
def test_offline_claim_and_completion_recover_before_new_claim(tmp_path, monkeypatch, isolated):
    task, saved = receipt(tmp_path)
    atomic(tmp_path/'claims.json', {'tasks':[task]})
    executor = FakeExecutor()
    now = [0.0]
    calls = []
    class API:
        def call(self, method, route, body=None, **kwargs):
            assert kwargs['attempts'] == 1
            assert not executor.condition._is_owned()
            assert TaskLedger(saved['queue']).get(saved['task_ids'][0])['state'] == 'interrupted'
            calls.append((now[0], route))
            if now[0] < 3:
                raise transport.APIError(503, 'offline', 'probe')
            if route.endswith('/claim'):
                return {'tasks': []}
            if route == '/api/client/protocol':
                return {'protocol_versions': [2]}
            assert route.endswith('/complete')
            raise transport.APIError(409, 'lease_lost', 'probe')
    journal = JournalAPI
    if isolated:
        import runpy
        from autofusex.client import platform_retests
        journal = runpy.run_path(platform_retests.__file__)['JournalAPI']
    client = SimpleNamespace(api=journal(API(),tmp_path/'claims.json'), devices=['npu:0'], identity=lambda:{})
    monkeypatch.setattr(pipeline,'Executor',lambda *a,**k:executor)
    monkeypatch.setattr(pipeline,'enabled',lambda _:bool(client.api.pending()))
    monkeypatch.setattr(pipeline.time,'monotonic',lambda:now[0])
    def sleep(_):
        now[0] += 1
        assert now[0] < 10
    monkeypatch.setattr(pipeline.time,'sleep',sleep)
    monkeypatch.setattr(transport,'fresh_installed',lambda:{'af-mlir':{}})
    pipeline.run(client,tmp_path)
    assert len(executor.submitted) == 1
    assert not client.api.pending()
    final = json.loads((tmp_path/'retest/task-1.json').read_text())
    assert final['completion_state'] == 'lease_lost'
    assert final['delivered'] and 'uploaded_exec_uuids' not in final
    assert [t for t,r in calls if r.endswith('/claim')] == [0,1,3]


@pytest.mark.parametrize('reply,proof',[({'state':'completed'},True),({'task_id':1,'result':'pass'},True),({'state':'lease_lost'},False)])
def test_upload_proof_survives_complete_outage(tmp_path, monkeypatch, reply, proof):
    task,saved = receipt(tmp_path)
    executor = SimpleNamespace(condition=threading.Condition(), submit_all=lambda _:None)
    queue.admit_pending(None,tmp_path,executor,[task])
    ledger = TaskLedger(saved['queue']); row=ledger.claim(saved['task_ids'][0]); ledger.complete(saved['task_ids'][0],row['claim'])
    from datetime import datetime, timezone
    mapper=Mock(); mapper.conn.execute.return_value.fetchone.return_value={'execution_id':'context', 'created_at':datetime.now(timezone.utc).isoformat()}
    mapper.context.return_value={'diagnostics':json.dumps({'baseline_exec_uuid':'baseline'})}
    monkeypatch.setattr(transport,'Mapper',lambda _:mapper)
    monkeypatch.setattr(transport,'fresh_installed',lambda:{'af-mlir':{}})
    monkeypatch.setattr(queue,'completed',lambda _:['main'])
    upload=Mock(return_value={'main':'accepted','baseline':'duplicate'})
    monkeypatch.setattr(transport,'upload_new',upload)
    api=Mock(); api.call.side_effect=TimeoutError('offline')
    client=SimpleNamespace(api=api,devices=['npu:0'],identity=lambda:{},state=Mock(),counters=Mock())
    with pytest.raises(TimeoutError):
        queue.synchronize(client,tmp_path,executor=executor,tasks=[task])
    final=json.loads((tmp_path/'retest/task-1.json').read_text())
    assert final['uploaded_exec_uuids']==['baseline','main']
    assert not final.get('delivered')
    assert 'delivered_exec_uuids' not in final
    api.call.side_effect=None;api.call.return_value=reply
    assert queue.synchronize(client,tmp_path,executor=executor,tasks=[task])==1
    assert upload.call_count == 1
    final=json.loads((tmp_path/'retest/task-1.json').read_text())
    assert bool(final.get('delivered_exec_uuids')) == proof
    if proof:
        assert final['delivered_exec_uuids']==['baseline','main']


@pytest.mark.parametrize('status',[408,429,500,503])
def test_transient_http(status):
    assert pipeline.transient(transport.APIError(status,'temporary',''))
    assert not pipeline.transient(OSError('disk failure'))
    assert not pipeline.transient(transport.APIError(401,'auth',''))


@pytest.mark.parametrize('count,free',[(60,10**12),(1,0)])
def test_delivery_backpressure_and_disk_reserve_block_claim(tmp_path,monkeypatch,count,free):
    tasks=[]
    for identity in range(1,count+1):
        task,_=receipt(tmp_path,identity)
        tasks.append(task)
    atomic(tmp_path/'claims.json',{'tasks':tasks})
    executor=FakeExecutor()
    api=Mock()
    client=SimpleNamespace(api=JournalAPI(api,tmp_path/'claims.json'),devices=['npu:0'],identity=lambda:{})
    monkeypatch.setattr(pipeline,'Executor',lambda *a,**k:executor)
    monkeypatch.setattr(pipeline,'enabled',lambda _:True)
    monkeypatch.setattr(pipeline.shutil,'disk_usage',lambda _:SimpleNamespace(free=free))
    def delivery(*a,**kw):
        assert len(executor.submitted)==count
        raise RuntimeError('done')
    monkeypatch.setattr(queue,'synchronize',delivery)
    with pytest.raises(RuntimeError,match='done'):
        pipeline.run(client,tmp_path)
    api.call.assert_not_called()


def test_omitted_unavailable_task_retries_rejection_without_pool_lock(tmp_path,monkeypatch):
    Store(tmp_path)
    task=dict(task_id=9,lease_id='old',case_source='nnsmith',required={'backend':'af-mlir'})
    executor=FakeExecutor()
    monkeypatch.setattr(transport,'fresh_installed',lambda:{'eager-npu':{}})
    api=Mock()
    def failed(*a,**kw):
        assert not executor.condition._is_owned()
        raise TimeoutError('offline rejection')
    api.call.side_effect=failed
    client=SimpleNamespace(api=api,devices=['npu:0'],identity=lambda:{})
    with pytest.raises(TimeoutError,match='offline rejection'):
        queue.synchronize(client,tmp_path,executor=executor,tasks=[task])
    assert not executor.submitted
    assert pipeline.transient(TimeoutError())


def test_claim_age_survives_lost_response_and_restart(tmp_path, monkeypatch):
    from autofusex.client import platform_retests
    clock=[10.0]
    monkeypatch.setattr(platform_retests.time,'time',lambda:clock[0])
    api=Mock();api.call.side_effect=[TimeoutError(),{'tasks':[{'task_id':1,'lease_id':'a'}]}]
    path=tmp_path/'claims.json'
    journal=JournalAPI(api,path)
    with pytest.raises(TimeoutError):
        journal.claim_more({'request_key':'first'})
    clock[0]=1000.0
    JournalAPI(api,path).claim_more({'request_key':'second'})
    assert JournalAPI(api,path).pending()[0]['claimed_at']==10.0
    assert api.call.call_args.args[2]['request_key']=='first'


def test_independent_retest_invokes_targeted_replay_queue(tmp_path, monkeypatch):
    from autofusex.client.platform_transport import Client
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    import autofusex.client.platform_transport as transport
    seed = SamplingConfig().seed(7).short
    client = Client(Mock(), str(tmp_path / 'results.sqlite'), tmp_path / 'state.sqlite',
                    devices=['npu:0'], afx_command=['afx-test'])
    task = {'task_id': 1, 'lease_id': 'lease', 'case_source': 'nnsmith', 'case_key': seed,
            'backends': ['af-mlir'], 'run_uuid': 'run', 'run_kind': 'retest'}
    monkeypatch.setattr(client, '_reject_changed_task', lambda task, installed: False)
    mapper = Mock(max_rowid=lambda: 0)
    cursor = Mock()
    cursor.fetchall.return_value = [('attempt', '')]
    cursor.__iter__ = lambda self: iter([])
    mapper.conn.execute.return_value = cursor
    monkeypatch.setattr(transport, 'Mapper', lambda path: mapper)
    def execute(command, **kwargs):
        Path(client.retest_db).parent.mkdir(parents=True, exist_ok=True)
        Path(client.retest_db).touch()
        return Mock(returncode=0, stderr='')
    run = Mock(side_effect=execute)
    monkeypatch.setattr(transport.subprocess, 'run', run)
    monkeypatch.setattr(transport, 'upload_new', lambda *args, **kwargs: {'attempt': 'accepted'})
    client._run_task(task, 'npu:0', {'af-mlir': {}})
    command = run.call_args.args[0]
    assert command[:4] == ['afx-test', '--data-dir', str(client.home()), 'replay']
    assert '--no-upload' in command and '--wait' in command
    assert '--save' not in command and 'fuzz' not in command


def test_expiry_stops_admission_and_keeps_only_terminal_retry(tmp_path, monkeypatch):
    task,saved=receipt(tmp_path)
    task['claimed_at']=1
    task['large_payload']='x'*100000
    atomic(tmp_path/'claims.json',{'tasks':[task]})
    api=Mock();api.call.side_effect=TimeoutError('offline')
    client=SimpleNamespace(api=JournalAPI(api,tmp_path/'claims.json'))
    monkeypatch.setattr(queue.time,'time',lambda:queue.MAX_LOCAL_AGE+2)
    tasks=queue.expire_pending(client,tmp_path,client.api.pending())
    assert tasks[0]['expired']
    assert 'large_payload' not in client.api.pending()[0]
    executor=FakeExecutor()
    assert queue.admit_pending(client,tmp_path,executor,tasks)=={}
    with pytest.raises(TimeoutError):
        queue.finish_expired(client,tasks)
    assert client.api.pending()[0]['claimed_at']==1
    api.call.side_effect=transport.APIError(409,'lease_lost','expired')
    queue.finish_expired(client,client.api.pending())
    assert not client.api.pending()
    body=api.call.call_args.args[2]
    assert body['terminal_reason']=='local_retention_expired' and body['exec_uuids']==[]
    final=json.loads((tmp_path/'retest/task-1.json').read_text())
    assert not final.get('delivered_exec_uuids')
    assert final['created_at']==1


def test_upload_hard_expiry_never_maps_or_sends(tmp_path):
    import sqlite3
    mapper=Mock()
    mapper.conn=sqlite3.connect(':memory:');mapper.conn.row_factory=sqlite3.Row
    mapper.conn.execute('CREATE TABLE attempts(id TEXT,created_at TEXT)')
    mapper.conn.execute("INSERT INTO attempts VALUES ('old','2000-01-01T00:00:00+00:00')")
    api,state,counters=Mock(),Mock(),Mock()
    assert transport.upload_new(api,mapper,state,counters,key_prefix='probe',attempt_ids=['old'])=={'old':'expired'}
    api.call.assert_not_called()
    mapper.item.assert_not_called()
    state.conn.execute.assert_not_called()
    mapper.conn.close()


def test_expired_upload_becomes_terminal_not_success(tmp_path,monkeypatch):
    task,saved=receipt(tmp_path)
    executor=SimpleNamespace(submit_all=lambda _:None)
    queue.admit_pending(None,tmp_path,executor,[task])
    ledger=TaskLedger(saved['queue']);identity=saved['task_ids'][0]
    row=ledger.claim(identity);ledger.complete(identity,row['claim'])
    atomic(tmp_path/'claims.json',{'tasks':[task]})
    api=Mock();api.call.return_value={'task_id':1,'result':'invalid'}
    client=SimpleNamespace(api=JournalAPI(api,tmp_path/'claims.json'),devices=['npu:0'],identity=lambda:{},state=Mock(),counters=Mock())
    mapper=Mock();mapper.conn.execute.return_value.fetchone.return_value={'execution_id':'old'}
    mapper.context.return_value = {}
    monkeypatch.setattr(transport,'Mapper',lambda _:mapper)
    monkeypatch.setattr(transport,'fresh_installed',lambda:{'af-mlir':{}})
    monkeypatch.setattr(transport,'upload_new',lambda *a,**k:{'old':'expired'})
    monkeypatch.setattr(queue,'completed',lambda _:['old'])
    queue.synchronize(client,tmp_path,executor=executor,tasks=[task])
    assert not client.api.pending()
    assert api.call.call_args.args[2]['terminal_reason']=='local_retention_expired'
    final=json.loads((tmp_path/'retest/task-1.json').read_text())
    assert not final.get('delivered_exec_uuids') and not final.get('uploaded_exec_uuids')
