"""Two incremental batches on real devices; no platform credentials or uploads."""
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

from autofusex.client.retest_pipeline import Executor
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.execution.scheduling.budgets import Budget, write_policy
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=False)
os.environ['AFX_TASK_HOME'] = str(root)
from autofusex.client.store import Store
Store(root)
# Execution provenance needs a valid isolated installation identity.
(root/'config.json').write_text(json.dumps({'version':1,'cpu_workers':2,'source_id':str(__import__('uuid').uuid4()),'identity':{}}))
ledger = TaskLedger(root/'tasks.sqlite')
write_policy(ledger, Budget(cpu_workers=2, compile_threads=1, worker_max_tasks=100))
saved = dict(standalone=True, queue=str(ledger.path), database=str(root/'results.sqlite'), timeout='120s')
executor = Executor()
started = time.monotonic()
try:
    for batch in range(2):
        ids = []
        with executor.condition:
            for device in ['npu:0', 'npu:1']:
                seed = SamplingConfig.profile('small', max_nodes=3, dtype_mode='float32').seed(42).short
                ids.append(ledger.enqueue(seed, ExecutionConfig('af-mlir', device, 1,
                    scheduling='staged', static_only=True, batch_id=f'probe-{batch}-{device}'), EvaluationConfig()))
            executor.submit_all([saved])
        deadline = time.monotonic() + 300
        while any(ledger.get(i)['state'] not in {'completed','cancelled','interrupted'} for i in ids):
            executor.check()
            if time.monotonic() > deadline:
                raise TimeoutError('probe batch')
            time.sleep(.2)
        print(json.dumps({'batch':batch,'elapsed':time.monotonic()-started,'states':[ledger.get(i)['state'] for i in ids]}),flush=True)
        assert all(ledger.get(i)['state']=='completed' for i in ids)
        time.sleep(2)
finally:
    executor.close()
with sqlite3.connect(root/'results.sqlite') as db:
    facts = [json.loads(r[0]) for r in db.execute('SELECT payload FROM stage_facts_v1')]
    report = dict(elapsed=time.monotonic()-started, windows=db.execute('SELECT count(*) FROM stage_windows_v1').fetchone()[0],
        attempts=db.execute('SELECT backend,status,count(*) FROM attempts GROUP BY backend,status').fetchall(),
        workers=sorted({f.get('worker_pid') for f in facts if f.get('worker_pid')}),
        temperatures=[f.get('temperature') for f in facts if f['kind']=='first_call_combined'])
(root/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
assert report['windows']==1, report
