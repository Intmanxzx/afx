"""Authoritative execution environment snapshots shared by all client workers."""
import os
import sys
from pathlib import Path


KEYS = {'PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD', 'LIBRARY_PATH',
        'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'CONDA_PREFIX',
        'CC', 'CXX', 'CMAKE_PREFIX_PATH', 'CPATH', 'CPLUS_INCLUDE_PATH'}


def managed_key(key):
    return key in KEYS or key.startswith(('ASCEND_', 'CANN_', 'TOOLCHAIN_'))


def capture():
    return dict(id='local', name='local', python=sys.executable,
                env={k: v for k, v in os.environ.items() if managed_key(k)})


def replace_local(store, value):
    """Replace only the environment, requiring a stopped management daemon."""
    import fcntl
    import uuid
    from autofusex.contracts.configuration import canonical
    from autofusex.client.upgrade_drain import task_processes
    if not isinstance(value, dict) or set(value) != {'python', 'env'}:
        raise ValueError('environment requires exactly python and env')
    python = value['python']
    env = value['env']
    if not isinstance(python, str) or not Path(python).is_absolute() or not Path(python).is_file() or not os.access(python, os.X_OK):
        raise ValueError('python must be an absolute executable path')
    if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str)
            or not managed_key(k) or '=' in k or '\0' in k + v for k, v in env.items()):
        raise ValueError('env must contain managed string variables only')
    if not env.get('PATH'):
        raise ValueError('complete environment requires PATH')
    manifest = dict(id='local', name='local', python=python, env=dict(env), revision=str(uuid.uuid4()))
    with (store.home/'launcher.lock').open('a') as launcher, (store.home/'manager.lock').open('a') as manager, (store.home/'managed-task.lock').open('a') as tasks:
        try:
            for lock in (launcher, manager, tasks):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('environment_in_use: stop the client and execution processes before replacing local') from None
        if sys.platform == 'linux' and task_processes(store.home):
            raise ValueError('environment_in_use: execution processes are still running')
        switch = store.get('client_switch', {})
        if switch.get('state') in {'draining', 'staging', 'requested', 'activating'}:
            raise ValueError('environment_in_use: client upgrade is in progress')
        with store.connect() as db:
            db.execute("INSERT OR REPLACE INTO environments VALUES ('local','local',?,'ready')", (canonical(manifest),))
            db.execute("DELETE FROM metadata WHERE key IN ('execution_facts','environment_versions')")
    return manifest
