"""Start a configured session using the current Python/CANN environment."""
import json
import sys
import uuid
import os
from autofusex.contracts.configuration import canonical
from autofusex.client.configuration import load


_EXECUTION_ENV_KEYS = (
    'ASCEND_HOME_PATH', 'ASCEND_OPP_PATH', 'ASCEND_TOOLKIT_HOME',
    'LD_LIBRARY_PATH', 'PYTHONPATH', 'PATH',
)

# Colon-separated search paths are reconciled with the live environment.
# PYTHONPATH is deliberately excluded: appending a live control-venv path could
# shadow the registered execution packages, so imports keep "registered wins".
_PATH_ENV_KEYS = ('LD_LIBRARY_PATH', 'PATH')
# PATH keeps the registered compiler selection first: a daemon's login PATH
# must not redirect the toolchain. The runtime loader path follows the live
# environment instead, because the daemon itself resolves libraries with it: a
# registered entry left behind by an older toolchain (for example a gcc-13
# libstdc++ without CXXABI_1.3.15) must not sit in front of the live gcc-15
# one and make the newly installed AF backend fail to import.
_LIVE_FIRST_PATH_KEYS = ('LD_LIBRARY_PATH',)


def _merge_path(registered, live, live_first=False):
    """Join both sides without duplicates. The winning side keeps its order
    (registered by default, live when live_first) and the other side's unseen
    entries are appended."""
    if live_first:
        registered, live = live, registered
    entries = [item for item in (registered or '').split(os.pathsep) if item]
    seen = set(entries)
    for item in (live or '').split(os.pathsep):
        if item and item not in seen:
            entries.append(item)
            seen.add(item)
    return os.pathsep.join(entries)


def _local_manifest(existing=None):
    """Register the environment needed by isolated execution runners."""
    manifest = dict(existing or {})
    # A local session runs inside the control interpreter, but an existing
    # registered environment may point at an isolated execution interpreter.
    # Preserve that selection: replacing it with the control venv prevents
    # NPU discovery and worker startup after a control-only upgrade.
    manifest.setdefault('python', sys.executable)
    manifest.update(id='local', name='local')
    env = dict(manifest.get('env') or {})
    # A daemon's login PATH must not replace the registered compiler paths, so
    # registered entries keep their order and only missing entries are added.
    # The loader path follows the live environment, see _LIVE_FIRST_PATH_KEYS.
    for key in _EXECUTION_ENV_KEYS:
        live = os.environ.get(key)
        if not live:
            continue
        if key in _PATH_ENV_KEYS:
            merged = _merge_path(env.get(key), live, live_first=key in _LIVE_FIRST_PATH_KEYS)
            if merged:
                env[key] = merged
        else:
            env.setdefault(key, live)
    manifest['env'] = env
    return manifest


def refresh(store):
    """Reconcile the registered local environment with the live one.

    The manifest used to be written once and never revisited, so an incomplete
    first registration (for example a daemon started from a shell without the
    toolchain runtime library path) survived every later restart. Merging the
    live environment repairs it without demoting registered entries.
    """
    with store.connect() as db:
        row = db.execute("SELECT manifest FROM environments WHERE id='local' AND state='ready'").fetchone()
    if row is None:
        return None
    registered = json.loads(row['manifest'])
    manifest = _local_manifest(registered)
    if manifest != registered:
        with store.connect() as db:
            db.execute("UPDATE environments SET manifest=? WHERE id='local'", (canonical(manifest),))
            # Cached facts were probed with the stale environment.
            db.execute("DELETE FROM metadata WHERE key='execution_facts'")
    return manifest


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
