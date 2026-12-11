"""Baize assets enter the existing retest queue and execution heads."""
import base64
import json
from test_issues import World, INSTALLED
from retest_plan_helpers import queue_cases
from autofusex.server import baize_imports, retests, queries
from autofusex.server.ingest import upsert_client

SOURCE = '''import torch
class Model(torch.nn.Module):
    def forward(self, x): return x + 1
def test_case():
    inputs = {'x': {'shape': (4,), 'dtype': 'float32'}}
    run_af(inputs, Model(), 0, '', '', '', {}, framework='pytorch')
'''


def test_shared_first_retest_and_source_query(tmp_path):
    w = World(tmp_path)
    record = baize_imports.upload(w.store,w.admin,dict(path='nested/test.py', data=base64.b64encode(SOURCE.encode()).decode()))
    key = 'B:'+record['import_key']
    assert baize_imports.listing(w.store,w.client,keys_only=True)['case_keys'] == [key]
    with w.store.write() as conn:
        upsert_client(conn,'dev',dict(machine_id='baize-client',npu_arch='910b'))
    body = dict(request_key='baize-test',case_keys=[key],backends=['af-mlir'])
    assert queue_cases(w.store,w.client,dict(body))['tasks'] == 1
    assert queue_cases(w.store,w.client,dict(body))['tasks'] == 1
    task = retests.claim(w.store,w.client,dict(request_key='claim-baize',case_sources=['nnsmith','baize_torch'],machine_id='baize-client',npu_arch='910b',installed=INSTALLED))['tasks'][0]
    assert task['case_source'] == 'baize_torch' and task['spec']['format'] == 'baize-factory/1'
    from autofusex.client.baize_retests import upload_items
    output = dict(created_at=1000, results=[dict(backend='af-mlir', status='ok', shape_results=[
        dict(shape_index=0,correctness='pass',first_call_combined_ns=1)], execution={})])
    items = upload_items(task,output,{})
    request=dict(protocol_version=2,request_key='upload-baize',client=dict(machine_id='baize-client',npu_arch='910b'),
                 run=dict(run_uuid=task['run_uuid'],kind='retest'),items=items)
    assert w.ingestor.upload(w.client,request,json.dumps(request).encode())['accepted'] == 1
    assert retests.complete(w.store,w.client,task['task_id'],dict(request_key='complete-baize',lease_id=task['lease_id'],installed=INSTALLED,exec_uuids=[items[0]['exec_uuid']]))['result']=='pass'
    assert queries.case_page(w.store,q='source:baize',keys_only=True)['case_keys']==[key]
    assert queries.case_page(w.store,q='source:nnsmith',keys_only=True)['case_keys']==[]
    assert retests.list_manual(w.store,w.client)[0]['tasks']==1
    batch = retests.list_manual_batch(w.store, w.client, 'baize-test')
    assert batch['items'][0]['external_ref'] == 'nested/test.py'
    assert batch['items'][0]['case_source'] == 'baize_torch'
    assert batch['items'][0]['case_key'] == key


def test_first_baize_retest_uses_participant_clients_and_source_capability(tmp_path):
    w = World(tmp_path)
    record = baize_imports.upload(w.store,w.admin,dict(path='case.py',data=base64.b64encode(SOURCE.encode()).decode()))
    with w.store.write() as conn:
        upsert_client(conn,'dev',dict(machine_id='participant-client',npu_arch='910b'))
    result = queue_cases(w.store,w.admin,dict(request_key='participant-baize',
        case_keys=['B:'+record['import_key']],backends=['af-mlir'],user_ids=['root','dev']))
    assert result['tasks'] == 1
    request = dict(machine_id='participant-client',npu_arch='910b',installed=INSTALLED)
    assert retests.claim(w.store,w.client,dict(request,request_key='old-client'))['tasks'] == []
    tasks = retests.claim(w.store,w.client,dict(request,request_key='new-client',case_sources=['nnsmith','baize_torch']))['tasks']
    assert len(tasks) == 1 and tasks[0]['case_source'] == 'baize_torch'
