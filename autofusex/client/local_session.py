"""Start a configured session using the current Python/CANN environment."""
import json
import uuid
from autofusex.contracts.configuration import canonical
from autofusex.client.configuration import load


def _local_manifest(existing=None):
    """Register the environment needed by isolated execution runners."""
    if existing is not None:
        return dict(existing)
    from autofusex.client.execution_environment import capture
    return dict(id='local', name='local', **capture())


def refresh(store):
    """Read the registration without inheriting daemon paths."""
    with store.connect() as db:
        row = db.execute("SELECT manifest FROM environments WHERE id='local' AND state='ready'").fetchone()
    if row is None:
        return None
    return json.loads(row['manifest'])


def start(manager, dump=None, fuzz_only=False):
    store=manager.store
    processes = manager.processes
    if fuzz_only:
        with store.connect() as db:
            processes = {run: process for run, process in manager.processes.items()
                         if (row := db.execute('SELECT spec FROM runs WHERE id=?', (run,)).fetchone())
                         and json.loads(row['spec']).get('spec', {}).get('kind') == 'fuzz_task'}
    if processes:
        if dump is not None:
            with store.connect() as db:
                current = [json.loads(row['spec'])['spec']['execution'].get('dump',False) for row in db.execute("SELECT spec FROM runs WHERE state IN ('running','preparing','paused','pausing')")]
            if any(value != dump for value in current):
                raise ValueError('dump mode differs from active task; use afx restart --dump')
        return dict(state='running',run_ids=list(processes))
    from autofusex.client.startup_configuration import current
    spec = current(store) or load(store.home/'task.json')
    if dump is not None:
        if type(dump) is not bool: raise ValueError('dump must be boolean')
        spec['execution']['dump']=dump
    client=json.loads((store.home/'client.json').read_text())
    if client['mode']=='local' and spec['results']['upload']:
        raise ValueError('local mode cannot upload results')
    # The local user explicitly selected this configuration. Register only the
    # current interpreter, not a fabricated remote environment installation.
    if spec['environment']=='local':
        with store.connect() as db:
            existing = db.execute("SELECT manifest FROM environments WHERE id='local'").fetchone()
        if existing:
            manifest = _local_manifest(json.loads(existing['manifest']))
        else:
            manifest = _local_manifest()
        with store.connect() as db:
            db.execute("INSERT OR REPLACE INTO environments VALUES (?,?,?,'ready')",('local','local',canonical(manifest)))
    from autofusex.client.tasks import start as start_task
    return start_task(store,spec,'local-start:'+str(uuid.uuid4()),manager.processes, configuration_fetched=True)
