"""Submit platform retests to the active run; never launch another executor."""
import json
import uuid
import time
from dataclasses import asdict
from pathlib import Path

from autofusex.client.store import Store
from autofusex.client.artifacts import atomic
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.workloads.fuzz.seed_dispatch import managed_seed
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
from autofusex.execution.scheduling.budgets import read_policy
from autofusex.client.paths import retest_directory


MAX_LOCAL_AGE = 7 * 86400


def expired(task, now=None):
    return bool(task.get('expired')) or (task.get('claimed_at') is not None and
        (time.time() if now is None else now) - task['claimed_at'] >= MAX_LOCAL_AGE)


def expire_pending(client, home, tasks):
    """Fence execution before shrinking claims; retention owns payload deletion."""
    result = []
    for task in tasks:
        record = retest_directory(home) / ('task-' + str(task['task_id']) + '.json')
        saved = json.loads(record.read_text()) if record.exists() else {}
        if saved and saved.get('lease_id') == task.get('lease_id'):
            origin = saved.get('created_at', task.get('claimed_at', record.stat().st_mtime))
            if 'created_at' not in saved:
                saved['created_at'] = origin
                atomic(record, saved)
            task = dict(task, claimed_at=min(origin, task.get('claimed_at', origin)))
        if expired(task):
            if saved and saved.get('lease_id') == task.get('lease_id') and Path(saved['queue']).exists():
                ledger = TaskLedger(saved['queue'])
                with ledger._connection() as db:
                    ids = [r[0] for r in db.execute("SELECT id FROM tasks WHERE state IN ('pending','running')")
                           if r[0] in saved.get('task_ids', [])]
                for identity in ids:
                    ledger.stop(identity)
            from autofusex.client.retest_delivery import journal_api
            if journal_api(client.api):
                client.api.expire(task['task_id'], task['lease_id'], task.get('claimed_at', 0))
            task = dict(task_id=task['task_id'], lease_id=task['lease_id'],
                case_source=task.get('case_source', 'nnsmith'), claimed_at=task.get('claimed_at', 0),
                expired=True, terminal_reason='local_retention_expired')
        result.append(task)
    return result


def finish_expired(client, tasks):
    for task in tasks:
        if expired(task):
            client.api.call('POST', f"/api/client/retests/{task['task_id']}/complete", {
                'request_key': f"expired-{task['task_id']}-{task['lease_id']}",
                'lease_id': task['lease_id'], 'exec_uuids': [], 'installed': {},
                'terminal_reason': 'local_retention_expired'})


def submit(home, task, *, independent=False):
    from autofusex.client.cleanup import retest_access
    with retest_access(home):
        return _submit(home, task, independent=independent)


def _submit(home, task, *, independent=False):
    store = Store(home)
    record_dir = retest_directory(store.home)
    record = record_dir / ('task-' + str(int(task['task_id'])) + '.json')
    if record.exists():
        saved = json.loads(record.read_text())
        if saved['lease_id'] == task['lease_id']:
            return saved if saved.get('delivered') else admit(record, saved)
    with store.connect() as db:
        runs = list(db.execute("SELECT id FROM runs WHERE state='running'"))
    if independent or not runs:
        return standalone(store, task, record)
    if len(runs) != 1:
        raise ValueError('retest requires one active run')
    directory = store.home / 'runs' / runs[0]['id']
    if json.loads((directory / 'control.json').read_text())['action'] != 'run':
        raise ValueError('run is stopping or reconfiguring')
    prepared = json.loads((directory / 'spec.json').read_text())
    spec = prepared['spec']
    ledger = TaskLedger(directory / 'tasks.sqlite')
    budget = read_policy(ledger)
    if budget is None:
        raise ValueError('run is not ready')
    binding = json.loads((directory / 'tasks.sqlite.results.json').read_text())
    seed = managed_seed(task['case_key'])
    ex = spec['execution']; perf = spec['evaluation']['performance']
    from autofusex.execution.task_policy import evaluation_for, execution_for
    evaluation = evaluation_for(spec)
    batch = 'platform-retest:' + str(task['task_id']) + ':' + task['lease_id']
    tasks = []
    for backend in task['backends']:
        if backend == 'cpu':
            continue
        identity = str(uuid.uuid5(uuid.NAMESPACE_URL, batch + ':' + backend))
        execution = execution_for(spec, backend, budget, batch, seed=seed)
        if execution.dump:
            from dataclasses import replace
            from autofusex.workloads.fuzz.scheduling.debug import bind
            with ledger._connection() as conn:
                group = bind(conn, dict(dump=True, batch_id=task['run_uuid']))['dump_group']
            execution = replace(execution, dump_group=group)
        tasks.append((seed, execution, evaluation, identity))
    if not tasks:
        raise ValueError('retest has no executable backend')
    saved = dict(task_class=task.get('run_kind') or 'retest', priority=task.get('priority', {'verify':100,'regress':80}.get(task.get('run_kind'),50)), lease_id=task['lease_id'], queue=str(ledger.path), database=binding['database'], evidence_version=1,
                 task_ids=[t[3] for t in tasks], devices=ex['devices'],
                 specifications=[(str(t[0]), asdict(t[1]), asdict(t[2]), t[3]) for t in tasks])
    saved['created_at'] = task.get('claimed_at', time.time())
    atomic(record, saved)
    return admit(record, saved)


def standalone(store, task, record):
    """Prepare a finite replay queue when no fuzz executor owns a run."""
    from autofusex.execution.scheduling.budgets import write_policy
    spec = json.loads((store.home / 'task.json').read_text())
    ex = spec['execution']; perf = spec['evaluation']['performance']
    devices = execution_devices(ex['devices'])
    group = task.get('execution_group')
    # Verification, regression and manual replay share one durable admission
    # queue. Batch/issue/round remain in task context and completion receipts.
    directory = record.parent / 'shared'
    directory.mkdir(exist_ok=True)
    ledger = TaskLedger(directory / 'tasks.sqlite')
    from autofusex.execution.task_policy import resolve_resources, budget_for, evaluation_for, execution_for
    ex['devices'] = devices
    ex.setdefault('backends', task['backends'])
    budget = read_policy(ledger)
    if budget is None:
        resolve_resources(store.home, spec)
        budget = budget_for(spec)
        write_policy(ledger, budget)
    seed = managed_seed(task['case_key'])
    evaluation = evaluation_for(spec)
    tasks = []
    for backend in task['backends']:
        if backend == 'cpu':
            continue
        identity = str(uuid.uuid5(uuid.NAMESPACE_URL, str(directory) + ':' + str(task['task_id']) + ':' + task['lease_id'] + ':' + backend))
        execution = execution_for(spec, backend, budget, json.dumps(group) if group else task['run_uuid'], seed=seed)
        tasks.append((seed, execution, evaluation, identity))
    if not tasks:
        raise ValueError('retest has no executable backend')
    saved = dict(task_class=task.get('run_kind') or 'retest', priority=task.get('priority', {'verify':100,'regress':80}.get(task.get('run_kind'),50)), lease_id=task['lease_id'], queue=str(ledger.path), database=str(directory/'results.sqlite'),
                 evidence_version=1, standalone=True, task_ids=[t[3] for t in tasks], devices=devices, timeout=ex.get('timeout', '120s'),
                 specifications=[(str(t[0]), asdict(t[1]), asdict(t[2]), t[3]) for t in tasks])
    saved['created_at'] = task.get('claimed_at', time.time())
    atomic(record, saved)
    return admit(record, saved)


def execution_devices(selection):
    if 'all' in selection:
        from autofusex.execution.scheduling.devices import device_inventory_info
        selection = device_inventory_info()['devices']
    if not selection or any(not device.startswith('npu:') or not device[4:].isdigit() for device in selection):
        raise ValueError('retest requires explicit logical NPU devices')
    return list(selection)


def admit(record, saved):
    ledger = TaskLedger(Path(saved['queue']))
    if saved.get('standalone') and 'all' in saved['devices']:
        devices = execution_devices(saved['devices'])
        saved['devices'] = devices
        for _, execution, _, _ in saved['specifications']:
            execution['device'] = devices[0]
        with ledger._connection() as db:
            for identity in saved['task_ids']:
                row = db.execute('SELECT execution,state FROM tasks WHERE id=?', (identity,)).fetchone()
                if row and row['state'] == 'pending':
                    execution = json.loads(row['execution']); execution['device'] = devices[0]
                    db.execute('UPDATE tasks SET execution=? WHERE id=?', (json.dumps(execution), identity))
                    db.execute('UPDATE task_devices SET devices=? WHERE task_id=?', (json.dumps(devices), identity))
        atomic(record, saved)
    # Only the manager admits retests. A persisted record survives a crash before enqueue.
    with ledger._connection() as db:
        existing = {r[0] for r in db.execute('SELECT id FROM tasks')}
    tasks = [(seed, ExecutionConfig(**ex), EvaluationConfig(**ev), identity)
             for seed, ex, ev, identity in saved['specifications'] if identity not in existing]
    if tasks:
        ledger.enqueue_many(tasks, priority=saved.get('priority', 50), devices=saved['devices'])
    from autofusex.contracts.priorities import task_class
    ledger.set_class(saved['task_ids'], task_class(saved.get('task_class', 'retest')))
    return saved


def completed(saved):
    ledger = TaskLedger(Path(saved['queue']))
    rows = [ledger.get(identity) for identity in saved['task_ids']]
    if not all(row['state'] == 'completed' for row in rows):
        return []
    return [row['attempt_id'] for row in rows]


def admit_pending(client, home, executor, tasks):
    """Resume durable claims without network work or holding the pool lock."""
    from autofusex.client.cleanup import retest_access
    from autofusex.client.platform_transport import fresh_installed, task_package_changed
    prepared = {}
    fresh = []
    installed = None
    recovered = getattr(executor, '_admitted_receipts', None)
    if not isinstance(recovered, set):
        recovered = executor._admitted_receipts = set()
    recovered.intersection_update((t['task_id'], t.get('lease_id')) for t in tasks)
    with retest_access(home):
        for task in tasks:
            if expired(task) or task.get('case_source', 'nnsmith') != 'nnsmith':
                continue
            record = retest_directory(home) / ('task-' + str(task['task_id']) + '.json')
            saved = json.loads(record.read_text()) if record.exists() else {}
            if saved and saved.get('lease_id') == task.get('lease_id'):
                if not saved.get('delivered') and (task['task_id'], task['lease_id']) not in recovered:
                    saved = admit(record, saved)
            else:
                if installed is None:
                    installed = fresh_installed()
                backend = task.get('required', {}).get('backend')
                if not installed or (backend and backend not in installed) or task_package_changed(task, installed):
                    continue
                saved = submit(home, task, independent=True)
            if (task['task_id'], task['lease_id']) not in recovered:
                fresh.append(saved)
            recovered.add((task['task_id'], task['lease_id']))
            prepared[task['task_id']] = saved
        # If the executor discarded an empty queue during enqueue, registration
        # below wakes it again. Probes and disk preparation need no pool mutex.
        if fresh:
            executor.submit_all(fresh)
    return prepared


def synchronize(client, home, *, executor=None, tasks=None):
    """Coordinate remote leases and receipts without starting execution processes."""
    from autofusex.client.upgrade_drain import BUSY
    if Store(home).get('client_switch', {}).get('state') in BUSY:
        return 0
    from autofusex.client.cleanup import access, retest_access
    with access(home), retest_access(home):
        return _synchronize(client, home, executor=executor, tasks=tasks)


def _synchronize(client, home, *, executor=None, tasks=None):
    from autofusex.client.platform_transport import Mapper, upload_new, fresh_installed
    from autofusex.client.daemon import request
    if tasks is not None:
        tasks = expire_pending(client, home, tasks)
        finish_expired(client, [task for task in tasks if expired(task)][:8])
        tasks = [task for task in tasks if not expired(task)]
        if not tasks:
            return 0
    installed = fresh_installed()
    with Store(home).connect() as db:
        if db.execute("SELECT 1 FROM runs WHERE state IN ('preparing','draining','cancelling','needs_attention') LIMIT 1").fetchone():
            return 0
    if not installed:
        for task in tasks or []:
            reject_changed_task(client, task, installed)
        return 0
    if not client.devices:
        return 0
    env = client.identity()
    if tasks is None:
        tasks = client.api.call('POST', '/api/client/retests/claim', {
            'request_key': 'claim-' + str(uuid.uuid4()),
            'machine_id': env.get('installation_id') or __import__('socket').gethostname(),
            'npu_arch': env.get('device_model') or 'unknown',
            'installed': installed, 'case_sources': ['nnsmith', 'baize_torch'], 'coverage_environment': env, 'limit': 20, 'group_case': True})['tasks']
    prepared = admit_pending(client, home, executor, tasks) if executor is not None else {}
    if executor is None:
        for task in tasks:
            if task.get('execution_group') and task['case_source'] == 'nnsmith':
                if not reject_changed_task(client, task, installed):
                    prepared[task['task_id']] = request(home, {'action': 'platform_retest', 'task': task})
    # Select ready receipts, not the first N claims (which may still execute).
    # This bounds networking and returns to refill admission between batches.
    ready = []
    for task in tasks:
        saved = prepared.get(task['task_id'])
        if saved and saved.get('delivered'):
            continue
        if saved and not saved.get('delivered'):
            ledger = TaskLedger(saved['queue'])
            if not all(ledger.get(i)['state'] in {'completed', 'cancelled', 'interrupted'} for i in saved['task_ids']):
                continue
            # Old/recovered ledgers may already say completed. Do not let an
            # unfinished Case consume one of the eight bulk receipt slots.
            attempts = completed(saved)
            if attempts:
                mapper = Mapper(saved['database'])
                try:
                    rows = [mapper.conn.execute('SELECT * FROM attempts WHERE id=?', (i,)).fetchone()
                            for i in attempts]
                    if any(row is None or not mapper.upload_ready(row) for row in rows):
                        continue
                finally:
                    mapper.conn.close()
        ready.append(task)
        if len(ready) >= 8:
            break

    def action(task):
        if task['case_source'] == 'baize_torch':
            from autofusex.client.baize_retests import synchronize as replay_baize
            replay_baize(client, home, task, installed)
            return 1
        if task['case_source'] != 'nnsmith':
            return 0
        if executor is None and reject_changed_task(client, task, installed):
            return 1
        if executor is not None and task['task_id'] not in prepared:
            if reject_changed_task(client, task, installed):
                return 1
            return 0
        saved = prepared.get(task['task_id']) or request(home, {'action': 'platform_retest', 'task': task})
        if saved.get('delivered'):
            return 0
        ledger = TaskLedger(Path(saved['queue']))
        if saved.get('standalone') and executor is None:
            saved = admit(retest_directory(home) / ('task-' + str(task['task_id']) + '.json'), saved)
            from autofusex.execution.task_policy import run_queue
            run_queue(ledger, saved['database'], [], devices=saved['devices'], timeout=saved.get('timeout', '120s'))
        rows = [ledger.get(identity) for identity in saved['task_ids']]
        if all(row['state'] in {'completed', 'cancelled', 'interrupted'} for row in rows) and any(row['state'] in {'cancelled', 'interrupted'} for row in rows):
            reason = '; '.join(sorted({row['reason'] or row['state'] for row in rows if row['state'] in {'cancelled', 'interrupted'}}))
            evidence = skipped_evidence(saved)
            # The async fact writer commits after the ledger cancellation.
            if reason == 'no_autofuse_coverage' and saved.get('evidence_version') == 1 and not evidence:
                return 0
            observed_environment = next((e['environment'] for e in evidence if e.get('environment')), env)
            completion = client.api.call('POST', f"/api/client/retests/{task['task_id']}/complete", {
                'request_key': f"terminal-{task['task_id']}-{task['lease_id'][:8]}",
                'lease_id': task['lease_id'], 'exec_uuids': [], 'installed': installed,
                'terminal_reason': reason[:500], 'coverage_environment': observed_environment,
                'coverage_evidence': evidence})
            saved['completion_state'] = completion.get('state', completion.get('result'))
            saved['delivered'] = True
            atomic(retest_directory(home) / ('task-' + str(task['task_id']) + '.json'), saved)
            return 1
        ids = completed(saved)
        if not ids:
            return 0
        if reject_changed_task(client, task, installed):
            return 1
        mapper = Mapper(saved['database'])
        auxiliary = []
        for identity in ids:
            row = mapper.conn.execute('SELECT execution_id FROM attempts WHERE id=?', (identity,)).fetchone()
            if row:
                context = mapper.context(row['execution_id'])
                diagnostics = json.loads(context.get('diagnostics') or '{}')
                if diagnostics.get('baseline_exec_uuid'):
                    auxiliary.append(diagnostics['baseline_exec_uuid'])
                auxiliary.extend(c['reference_exec_uuid'] for c in diagnostics.get('accuracy_evidence', {}).get('comparisons', []) if c.get('reference_exec_uuid'))

        try:
            identities = list(dict.fromkeys(auxiliary + ids))
            proof = saved.get('uploaded_exec_uuids', [])
            if set(identities) <= set(proof):
                from autofusex.client.platform_transport import _ms
                cutoff = (time.time() - MAX_LOCAL_AGE) * 1000
                statuses = {}
                for identity in identities:
                    row = mapper.conn.execute('SELECT created_at FROM attempts WHERE id=?', (identity,)).fetchone()
                    statuses[identity] = 'expired' if row and _ms(row['created_at']) <= cutoff else 'accepted'
            else:
                statuses = upload_new(client.api, mapper, client.state, client.counters,
                    key_prefix='task' + str(task['task_id']), attempt_ids=identities,
                    run_override={'run_uuid': task['run_uuid'][:64], 'kind': task['run_kind']})
        finally:
            mapper.conn.close()
        if any(statuses.get(i) == 'expired' for i in auxiliary + ids):
            # Persist the terminal retry before attempting its HTTP completion.
            task = dict(task, expired=True)
            expired_tasks = expire_pending(client, home, [task])
            finish_expired(client, expired_tasks)
            return 1
        # Permanent upload failures must release the lease instead of filling
        # the admission window forever. Preserve the reason, not a test result.
        failed = {i: statuses[i] for i in dict.fromkeys(auxiliary + ids)
                  if statuses.get(i) in {'environment', 'skipped', 'rejected', 'conflict'}}
        if failed:
            details = []
            for identity, status in failed.items():
                row = client.state.conn.execute(
                    'SELECT reason FROM rejected WHERE attempt_id=?', (identity,)).fetchone()
                details.append(str(row[0]) if row else status)
            reason = 'upload_failed: ' + '; '.join(sorted(set(details)))
            completion = client.api.call('POST', f"/api/client/retests/{task['task_id']}/complete", {
                'request_key': f"upload-failed-{task['task_id']}-{task['lease_id'][:8]}",
                'lease_id': task['lease_id'], 'exec_uuids': [], 'installed': installed,
                'terminal_reason': reason[:500], 'coverage_environment': env})
            saved['completion_state'] = completion.get('state', completion.get('result'))
            saved['delivered'] = True
            atomic(retest_directory(home) / ('task-' + str(task['task_id']) + '.json'), saved)
            return 1
        uploaded = [i for i in ids if statuses.get(i) in {'accepted', 'duplicate'}]
        if len(uploaded) != len(ids) or any(statuses.get(i) not in {'accepted','duplicate'} for i in auxiliary):
            return 0
        # Receipt-local proof includes reference/baseline attempts. Commit before
        # completion: a lost response or lease_lost must not erase upload proof.
        saved['uploaded_exec_uuids'] = list(dict.fromkeys(auxiliary + ids))
        atomic(retest_directory(home) / ('task-' + str(task['task_id']) + '.json'), saved)
        if reject_changed_task(client, task, installed):
            return 1
        completion = client.api.call('POST', f"/api/client/retests/{task['task_id']}/complete", {
            'request_key': f"complete-{task['task_id']}-{task['lease_id'][:8]}",
            'lease_id': task['lease_id'], 'exec_uuids': uploaded, 'installed': installed,
            'coverage_environment': env})
        saved['completion_state'] = completion.get('state', completion.get('result'))
        # A normal completion reply acknowledges the task's executions. The
        # journal synthesizes lease_lost; that is final, but is NOT delivery proof.
        if (completion.get('state') in {'completed', 'done'} or
                (completion.get('task_id') == task['task_id'] and 'result' in completion)) and completion.get('state') != 'lease_lost':
            saved['delivered_exec_uuids'] = list(saved['uploaded_exec_uuids'])
        saved['delivered'] = True
        atomic(Path(home) / 'retest' / ('task-' + str(task['task_id']) + '.json'), saved)
        return 1
    from autofusex.client.retest_delivery import deliver
    if executor is None:
        return sum(action(task) for task in ready)
    nnsmith = [task for task in ready if task['case_source'] == 'nnsmith']
    return deliver(client, nnsmith, action) + sum(action(task) for task in ready if task['case_source'] != 'nnsmith')



def reject_changed_task(client, task, installed):
    from autofusex.client.platform_transport import Client
    return Client._reject_changed_task(client, task, installed)


def skipped_evidence(saved):
    """Find audit facts by task identity, never by seed or newest result."""
    import sqlite3
    from contextlib import closing
    database = saved.get('database')
    if not database:
        return []
    with closing(sqlite3.connect(Path(database).as_uri() + '?mode=ro', uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='skipped_cases_v1'").fetchone():
            return []
        result = []
        for (payload,) in db.execute('SELECT payload FROM skipped_cases_v1 ORDER BY rowid DESC LIMIT 2048'):
            value = json.loads(payload)
            if any(t.get('task_id') in saved['task_ids'] for t in value.get('tasks', [])):
                result.extend(value.get('evidence', []))
        return result[:8]
