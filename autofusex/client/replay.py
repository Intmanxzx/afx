"""Explicit local retest batches owned by the client's shared retest executor."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import uuid

from autofusex.client.artifacts import atomic
from autofusex.client.cleanup import reader
from autofusex.client.paths import retest_directory
from autofusex.execution.scheduling.budgets import read_policy, write_policy
from autofusex.workloads.fuzz.seed_dispatch import managed_seed
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger


@reader
def submit(store, seeds, *, dump=False, backends=None, database=None, no_upload=False,
           device=None, static_only=False, performance=None):
    from autofusex.client.cleanup import retest_access
    with retest_access(store.home):
        return _submit(store, seeds, dump=dump, backends=backends, database=database,
                       no_upload=no_upload, device=device, static_only=static_only, performance=performance)


def _submit(store, seeds, *, dump, backends, database, no_upload, device, static_only, performance):
    if type(dump) is not bool or type(no_upload) is not bool:
        raise ValueError('dump and no_upload must be boolean')
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 1000:
        raise ValueError('replay requires 1..1000 explicit seeds')
    if backends is not None and (not isinstance(backends, list) or not backends):
        raise ValueError('backends must be a nonempty list')
    seeds = list(dict.fromkeys(str(managed_seed(seed)) for seed in seeds))
    path = store.home / 'task.json'
    if not path.exists():
        raise ValueError('run afx init first')
    spec = json.loads(path.read_text())
    from autofusex.execution.backends import BACKEND_NAMES
    selected = list(dict.fromkeys(backends or spec['execution']['backends']))
    if not selected or any(b not in BACKEND_NAMES for b in selected):
        raise ValueError('unknown replay backend')
    ex = spec['execution']
    from autofusex.client.retest_queue import execution_devices
    devices = execution_devices(ex['devices']) if any(b != 'cpu' for b in selected) else []
    if device:
        if device not in devices:
            raise ValueError('replay device unavailable in client configuration')
        devices = [device]
    ex.update(backends=selected, devices=devices)
    from autofusex.execution.task_policy import resolve_resources, budget_for, evaluation_for, execution_for
    directory = retest_directory(store.home) / 'shared'
    directory.mkdir(parents=True, exist_ok=True)
    ledger = TaskLedger(directory / 'tasks.sqlite')
    result_database = Path(database).expanduser().resolve() if database else directory / 'results.sqlite'
    if result_database == ledger.path or result_database.name in {'manager.sqlite', 'tasks.sqlite'}:
        raise ValueError('diagnostic database must be separate from client queues and state')
    budget = read_policy(ledger)
    if budget is None:
        resolve_resources(store.home, spec)
        budget = budget_for(spec)
        write_policy(ledger, budget)
    evaluation = evaluation_for(spec)
    if performance is not None:
        evaluation = replace(evaluation, performance=performance)
    request_id = str(uuid.uuid4())
    client_path = store.home / 'client.json'
    client = json.loads(client_path.read_text()) if client_path.exists() else {}
    exclude_upload = no_upload or client.get('mode') != 'managed' or not spec['results']['upload']
    tasks = []
    for seed in seeds:
        for backend in selected:
            config = execution_for(spec, backend, budget, request_id, seed=managed_seed(seed))
            config = replace(config, dump=dump, save_results=True,
                             static_only=static_only or config.static_only,
                             result_database=str(result_database), no_upload=exclude_upload)
            tasks.append((seed, config, evaluation, str(uuid.uuid4())))
    saved = dict(request_id=request_id, queue=str(ledger.path), database=str(result_database),
                 standalone=True, local_replay=True, task_ids=[t[3] for t in tasks], devices=devices,
                 timeout=ex['timeout'], priority=50, task_class='retest', no_upload=exclude_upload,
                 created_at=time.time(),
                 specifications=[(s, asdict(c), asdict(e), i) for s,c,e,i in tasks])
    record = retest_directory(store.home) / ('local-' + request_id + '.json')
    atomic(record, saved)
    from autofusex.client.retest_queue import admit
    try:
        admit(record, saved)
    except Exception:
        record.unlink(missing_ok=True)
        raise
    return status(store.home, request_id)


def records(home):
    return sorted(retest_directory(home).glob('local-*.json'))


def status(home, request_id):
    request_id = str(uuid.UUID(request_id))
    saved = json.loads((retest_directory(home) / ('local-' + request_id + '.json')).read_text())
    ledger = TaskLedger(saved['queue'])
    rows = [ledger.get(i) for i in saved['task_ids']]
    from autofusex.workloads.fuzz.scheduling.debug import describe
    return dict(request_id=request_id, queue=saved['queue'], database=saved['database'],
                no_upload=saved['no_upload'], task_ids=saved['task_ids'],
                attempt_ids=[r['attempt_id'] for r in rows], states=[r['state'] for r in rows], reasons=[r['reason'] for r in rows],
                **describe(ledger, saved['task_ids'], Path(home)))


def admit_local(home, executor):
    """Recover local receipts in the same executor as platform retests."""
    from autofusex.client.cleanup import retest_access
    with retest_access(home):
        return _admit_local(home, executor)


def _admit_local(home, executor):
    from autofusex.client.retest_queue import admit
    pending = False
    for record in records(home):
        saved = json.loads(record.read_text())
        if saved.get('finished'):
            continue
        saved = admit(record, saved)
        rows = [TaskLedger(saved['queue']).get(i) for i in saved['task_ids']]
        if all(r['state'] in {'completed', 'cancelled', 'interrupted'} for r in rows):
            if not saved['no_upload']:
                config = json.loads((Path(home) / 'client.json').read_text())
                from autofusex.client.platform_transport import API, Client, Mapper, upload_new
                client = Client(API(config['endpoint'], config['token']), saved['database'],
                                retest_directory(home) / ('local-upload-' + saved['request_id'] + '.sqlite'))
                mapper = None
                try:
                    ids = [r['attempt_id'] for r in rows if r['state'] == 'completed']
                    mapper = Mapper(saved['database']) if ids else None
                    result = upload_new(client.api, mapper, client.state, client.counters,
                                        key_prefix='replay-' + saved['request_id'], attempt_ids=ids) if ids else {}
                    if any(result.get(i) not in {'accepted', 'duplicate'} for i in ids):
                        pending = True
                        continue
                finally:
                    if mapper is not None:
                        mapper.conn.close()
                    client.state.conn.close()
            saved['finished'] = True
            atomic(record, saved)
        else:
            executor.submit_all([dict(saved, database=str(Path(saved['queue']).parent / 'results.sqlite'))])
            pending = True
    return pending


def run_local(home):
    """Called only by the client-owned retest subprocess, including offline mode."""
    from autofusex.client.retest_pipeline import Executor
    executor = Executor(home=home)
    import signal
    previous = signal.getsignal(signal.SIGTERM)
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        while True:
            try:
                pending = admit_local(home, executor)
            except Exception as exc:
                from autofusex.client.retest_pipeline import transient
                if not transient(exc):
                    raise
                pending = True
            executor.check()
            if not pending:
                break
            time.sleep(.2)
    except (KeyboardInterrupt, SystemExit):
        executor.cancel()
        raise
    finally:
        try:
            executor.close()
        finally:
            signal.signal(signal.SIGTERM, previous)
