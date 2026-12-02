"""Credential-free real af-mlir offline/restart probe; requires an unused home.

Run in the MLIR execution environment:
  python tools/fuzz/offline_retest_probe.py /absolute/new/probe-home
No production endpoint, credentials, heartbeat, or service outage is used.
"""
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
import uuid
from dataclasses import asdict
from unittest.mock import patch

from autofusex.client import retest_pipeline as pipeline
from autofusex.client.artifacts import atomic
from autofusex.client.platform_retests import JournalAPI
from autofusex.client.platform_transport import APIError, Client
from autofusex.client.store import Store
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.execution.scheduling.budgets import Budget, write_policy
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger


class Restart(Exception):
    pass


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    os.environ['AFX_TASK_HOME'] = str(root)
    os.environ['AUTOFUSEX_HOME'] = str(root)
    store = Store(root)
    atomic(root/'config.json', dict(version=1,cpu_workers=2,source_id=str(uuid.uuid4()),identity={}))
    store.put('retest_control', {'state':'running'})
    ledger = TaskLedger(root/'retest/shared/tasks.sqlite')
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    write_policy(ledger, Budget(cpu_workers=2,compile_threads=1))
    database = root/'retest/shared/results.sqlite'
    tasks = []
    for index, device in enumerate(['npu:0','npu:1'],1):
        identity = str(uuid.uuid4())
        seed = SamplingConfig.profile('small',max_nodes=3,dtype_mode='float32').seed(42).short
        task = dict(task_id=index,lease_id=str(uuid.uuid4()),case_source='nnsmith',run_uuid='offline-'+str(index),run_kind='retest')
        tasks.append(task)
        # Persist BEFORE enqueue to exercise recovery of interrupted admission.
        atomic(root/'retest'/f'task-{index}.json',dict(standalone=True,lease_id=task['lease_id'],
            queue=str(ledger.path),database=str(database),devices=[device],timeout='120s',task_ids=[identity],
            specifications=[(seed,asdict(ExecutionConfig('af-mlir',device,1,scheduling='staged',static_only=True,
                batch_id='offline-'+device)),asdict(EvaluationConfig()),identity)]))
    atomic(root/'retest/claims.json',{'tasks':tasks})
    events=[]
    started=time.monotonic()
    class FakeAPI:
        restart=False
        recovered=False
        upload_failed=False
        complete_failed=False
        accepted=set()
        def call(self, method, route, body=None, **kwargs):
            assert kwargs.get('attempts') == 1
            assert time.monotonic()-started < 600, 'probe timeout'
            events.append(dict(at=time.monotonic()-started,route=route))
            if route.endswith('/claim'):
                assert len(ledger.page()['items']) == 2, 'claim preceded durable admission'
                if self.restart:
                    self.restart=False
                    raise Restart('restart after lost completion response')
                if not self.recovered:
                    raise APIError(503,'offline','injected claim outage')
                return {'tasks':[]}
            if route == '/api/client/protocol':
                return {'protocol_versions':[2]}
            if route == '/api/client/executions':
                if not self.upload_failed:
                    self.upload_failed=True
                    raise TimeoutError('injected upload outage')
                results=[]
                for i,item in enumerate(body['items']):
                    key=item['exec_uuid']
                    results.append(dict(index=i,status='duplicate' if key in self.accepted else 'accepted'))
                    self.accepted.add(key)
                return dict(results=results,accepted=len(results))
            if route.endswith('/complete'):
                identity=int(route.split('/')[-2])
                saved=json.loads((root/'retest'/f'task-{identity}.json').read_text())
                assert saved.get('uploaded_exec_uuids'), saved
                assert set(saved['uploaded_exec_uuids']) <= self.accepted
                if not self.complete_failed:
                    self.complete_failed=True
                    self.restart=True
                    raise TimeoutError('injected complete outage after upload')
                return {'state':'completed'}
            raise AssertionError('unexpected route (including heartbeat): '+route)
    api=FakeAPI()
    def client():
        value=Client(JournalAPI(api,root/'retest/claims.json'),str(database),root/'retest/upload.sqlite',devices=['npu:0','npu:1'])
        return value
    first=client()
    try:
        try:
            pipeline.run(first,root)
        except Restart:
            pass
        else:
            raise AssertionError('restart phase not reached')
    finally:
        first.state.conn.close()
    api.recovered=True
    second=client()
    try:
        with patch.object(pipeline,'enabled',lambda _:bool(second.api.pending())):
            pipeline.run(second,root)
    finally:
        second.state.conn.close()
    rows=ledger.page()['items']
    assert len(rows)==2 and all(r['state']=='completed' for r in rows), rows
    with sqlite3.connect(database) as db:
        attempts=db.execute('SELECT backend,status,count(*) FROM attempts GROUP BY backend,status').fetchall()
    assert any(b=='af-mlir' and status=='ok' for b,status,n in attempts), attempts
    report=dict(elapsed=time.monotonic()-started,attempts=attempts,events=events,
                receipts=[json.loads((root/'retest'/f'task-{i}.json').read_text()) for i in (1,2)])
    assert all(r.get('delivered') and r.get('uploaded_exec_uuids') for r in report['receipts'])
    atomic(root/'report.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
