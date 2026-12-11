import json

import pytest
from test_platform import env, http, item, body

from retest_plan_helpers import queue_cases
from autofusex.server import client_access, retests
from autofusex.server.client_batch import execute
from autofusex.server.ingest import UploadError
from autofusex.server.issues import IssueError



def test_http_batch_preserves_distinct_run_ownership_and_idempotence(http,env):
    ops=[dict(kind='upload',body=body([item('batch-one')],key='batch-one',run='retest-t1',kind='retest')),
         dict(kind='upload',body=body([item('batch-two')],key='batch-two',run='retest-t2',kind='retest'))]
    code,response=http('POST','/api/client/batch',dict(operations=ops))
    assert code==200
    assert [r['data']['accepted'] for r in response['data']['results']]==[1,1]
    assert http('POST','/api/client/batch',dict(operations=ops))==(code,response)
    store,_,_=env
    rows=store.reader().execute('SELECT e.exec_uuid,r.run_uuid FROM executions e JOIN runs r USING(run_id) ORDER BY e.exec_uuid').fetchall()
    assert [tuple(r) for r in rows]==[('batch-one','retest-t1'),('batch-two','retest-t2')]
    assert http('GET','/api/client/protocol')[1]['data']['client_batch']['max_operations']==16


def test_batch_partial_failures_do_not_rollback_other_runs(env):
    store,ingestor,principal=env
    ops=[dict(kind='upload',body=body([item('partial-one')],key='same-key')),
         dict(kind='upload',body=body([item('partial-two')],key='same-key')),
         dict(kind='upload',body=body([item('partial-three')],key='other-key'))]
    response=execute(store,ingestor,principal,ops)
    assert response['results'][1]['error']['status']==409
    assert response['results'][2]['data']['accepted']==1
    assert store.reader().execute('SELECT count(*) FROM executions').fetchone()[0]==2


def test_batch_completion_validates_independent_leases(env,monkeypatch):
    store,ingestor,principal=env
    seen=[]
    def complete(store,principal,task_id,payload):
        seen.append((task_id,payload['lease_id']))
        if task_id==2:
            raise IssueError('lease_lost','expired',409)
        return dict(task_id=task_id,result='pass')
    monkeypatch.setattr(retests,'complete',complete)
    ops=[dict(kind='complete',task_id=i,body=dict(request_key=f'c{i}',lease_id=f'l{i}',installed={},exec_uuids=['exec'])) for i in range(1,4)]
    rows=execute(store,ingestor,principal,ops)['results']
    assert seen==[(1,'l1'),(2,'l2'),(3,'l3')]
    assert rows[1]['error']['code']=='lease_lost'
    assert rows[2]['data']['task_id']==3


@pytest.mark.parametrize('invalid',[[],[dict(kind='bad',body={})],[dict(kind='complete',task_id=True,body={})]])
def test_invalid_batch_rejected_before_writes(env,invalid):
    store,ingestor,principal=env
    with pytest.raises(UploadError):execute(store,ingestor,principal,invalid)
    assert store.reader().execute('SELECT count(*) FROM executions').fetchone()[0]==0


def test_preflight_catches_later_invalid_completion_before_first_upload(env):
    store,ingestor,principal=env
    ops=[dict(kind='upload',body=body([item('preflight')])),dict(kind='complete',task_id=1,body={})]
    with pytest.raises(UploadError):execute(store,ingestor,principal,ops)
    assert store.reader().execute('SELECT count(*) FROM executions').fetchone()[0]==0


def test_batch_cannot_bypass_client_admission(http,env):
    store,_,_=env
    client_access.write(store.dir,dict(enabled=True,clients=[dict(user_id='alice',machine_id='m1')]))
    allowed=body([item('admitted')],key='admitted')
    blocked=body([item('blocked')],key='blocked');blocked['client']['machine_id']='another'
    assert http('POST','/api/client/batch',dict(operations=[dict(kind='upload',body=allowed),dict(kind='upload',body=blocked)]))[0]==503
    assert store.reader().execute('SELECT count(*) FROM executions').fetchone()[0]==0
    assert http('POST','/api/client/batch',dict(operations=[dict(kind='upload',body=allowed)]))[0]==200
    assert http('POST','/api/client/batch',dict(operations=[dict(kind='upload',body=allowed)]),token=None)[0]==401


def test_real_retest_batch_upload_and_complete_keep_task_run_matching(env):
    store,ingestor,principal=env
    ingestor.upload(principal,body([item('original-case')]),json.dumps(body([item('original-case')])).encode())
    from test_platform import SEED_A
    queue_cases(store,principal,dict(request_key='manual-batch',case_keys=[SEED_A],backends=['af-mlir'],repetitions=2))
    installed={'af-mlir':dict(version='test',sha256='a'*64)}
    tasks=retests.claim(store,principal,dict(request_key='claim-batch',machine_id='m1',npu_arch='910b',installed=installed,limit=20))['tasks']
    assert len(tasks)==2
    uploads=[];completes=[]
    for task in tasks:
        identity=f"result-{task['task_id']}"
        uploads.append(dict(kind='upload',body=body([item(identity)],key=identity,run=task['run_uuid'],kind='retest')))
        completes.append(dict(kind='complete',task_id=task['task_id'],body=dict(request_key='done-'+identity,lease_id=task['lease_id'],installed=installed,exec_uuids=[identity])))
    assert all(r['data']['accepted']==1 for r in execute(store,ingestor,principal,uploads)['results'])
    results=execute(store,ingestor,principal,completes)
    assert all(r['data']['result']=='pass' for r in results['results'])
    assert execute(store,ingestor,principal,completes)==results


def test_batch_source_result_and_artifact_are_one_delivery_protocol(http, env, tmp_path):
    store, _, _ = env
    from autofusex.server import source_jobs
    from autofusex.workloads.imported.registry import register, export
    source = tmp_path / 'case.py'; source.write_text('print(1)')
    case = register(tmp_path / 'client', source, workload='model')
    _, _, principal = env
    source_jobs.register(store, principal, export(tmp_path / 'client', case['case_key']))
    spec = dict(schema_version=1, kind='model_task', environment='local',
                workload=dict(case_key=case['case_key'], revision=case['revision']))
    job = http('POST', '/api/source-jobs', dict(request_key='batch-source', spec=spec))[1]['data']
    lease = http('POST', '/api/source-jobs/claim', dict(machine_id='m1'))[1]['data']['job']
    import hashlib, base64
    raw = b'report'; item = dict(path='report.txt', size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    result = dict(case=case, status='passed', artifacts=[item])
    response = http('POST', '/api/client/batch', dict(operations=[
        dict(kind='source_result', body=dict(job_id=job['job_id'], lease_id=lease['lease_id'], result=result)),
        dict(kind='source_artifact', body=dict(job_id=job['job_id'], lease_id=lease['lease_id'],
                                               path=item['path'], data=base64.b64encode(raw).decode()))]))
    assert [row['data']['state'] if i == 0 else row['data']['path']
            for i, row in enumerate(response[1]['data']['results'])] == ['completed', 'report.txt']
    assert http('POST', '/api/source-results', dict(spec=spec, result=result))[0] == 404
