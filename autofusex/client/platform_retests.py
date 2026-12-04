"""Isolated retest runner using the registered execution environment."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from autofusex.client.paths import retest_directory


def stop(manager):
    child = getattr(manager, '_retest_process', None)
    if child is not None:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        manager._retest_process = None


def tick(manager):
    store = manager.store
    retest_dir = retest_directory(store.home)
    path = store.home / 'client.json'
    if not path.exists():
        return
    from autofusex.client.replay import records
    local_pending = any(not json.loads(p.read_text()).get('finished') for p in records(store.home))
    client = json.loads(path.read_text())
    from autofusex.client.workload_control import retest_enabled
    enabled = (client.get('mode') == 'managed' and retest_enabled(store)
               and store.get('client_switch', {}).get('state') not in {'draining', 'staging', 'requested', 'activating', 'stage_failed'})
    enabled = enabled or (local_pending and store.get('client_switch', {}).get('state') not in {'draining','staging','requested','activating','stage_failed'})
    if not enabled:
        child = getattr(manager, '_retest_process', None)
        if store.get('retest_control', {}).get('state') == 'stopped' and child is not None and child.poll() is None:
            # Let the owned scheduler cancel/reap workers and flush its receipt.
            store.put('retest_stopping', True)
            return
        store.put('retest_stopping', False)
        stop(manager)
        return
    store.put('retest_stopping', False)
    child = getattr(manager, '_retest_process', None)
    if child is not None:
        if child.poll() is None:
            return
        store.put('retest_runner', {'exit_code': child.returncode, 'at': time.time()})
        manager._retest_process = None
    if time.monotonic() < getattr(manager, '_retest_next', 0):
        return
    manager._retest_next = time.monotonic() + 30
    from autofusex.client.local_session import refresh, _local_manifest
    manifest = refresh(store)
    if manifest is None:
        manifest = _local_manifest()
        with store.connect() as db:
            db.execute("INSERT OR IGNORE INTO environments VALUES ('local','local',?,'ready')", (json.dumps(manifest),))
    env = os.environ.copy()
    from autofusex.client.installation import execution_env
    env = execution_env(env, manifest)
    env['AUTOFUSEX_HOME'] = str(store.home)
    env['AFX_TASK_HOME'] = str(store.home)
    with (retest_dir / 'runner.log').open('ab') as log:
        manager._retest_process = subprocess.Popen(
            [manifest['python'], '-c',
             "import runpy,sys; path=sys.argv.pop(1); sys.path.pop(0); runpy.run_path(path,run_name='__main__')",
             str(Path(__file__).resolve()), str(store.home)],
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


class JournalAPI:
    """Persist claims so a runner restart resumes the same server tasks."""
    def __init__(self, api, path):
        self.api, self.path = api, path

    def pending(self):
        if not self.path.exists():
            return []
        saved = json.loads(self.path.read_text())
        tasks = saved.get('tasks', [])
        if any('claimed_at' not in t for t in tasks):
            from autofusex.client.artifacts import atomic
            # Legacy journals have no original clock; freeze the existing file
            # timestamp once, rather than renewing age on every retry.
            tasks = self._dated(tasks, self.path.stat().st_mtime)
            atomic(self.path, dict(saved, tasks=tasks))
        return tasks

    def expire(self, task_id, lease_id, claimed_at):
        """Replace payload with a durable terminal retry, never a success receipt."""
        from autofusex.client.artifacts import atomic
        saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        tasks = saved.get('tasks', [])
        for index, task in enumerate(tasks):
            if task['task_id'] == task_id and task.get('lease_id') == lease_id:
                if task.get('expired'):
                    return
                tasks[index] = dict(task_id=task_id, lease_id=lease_id,
                    case_source=task.get('case_source', 'nnsmith'), claimed_at=claimed_at,
                    expired=True, terminal_reason='local_retention_expired')
        atomic(self.path, dict(saved, tasks=tasks))

    @staticmethod
    def _dated(tasks, claimed_at):
        return [dict(t, claimed_at=t.get('claimed_at', claimed_at)) for t in tasks]

    def claim_more(self, body):
        """Persist additional claims without losing outstanding receipts."""
        from autofusex.client.artifacts import atomic
        saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        request = saved.get('request') or body
        claimed_at = saved.get('request_created_at', time.time())
        atomic(self.path, dict(saved, request=request, request_created_at=claimed_at))
        result = self.api.call('POST', '/api/client/retests/claim', request)
        tasks = {t['task_id']: t for t in saved.get('tasks', [])}
        for task in self._dated(result['tasks'], claimed_at):
            previous = tasks.get(task['task_id'], {})
            if previous.get('lease_id') == task.get('lease_id'):
                if previous.get('expired'):
                    continue
                task['claimed_at'] = previous.get('claimed_at', task['claimed_at'])
            tasks[task['task_id']] = task
        atomic(self.path, {'tasks': list(tasks.values())})
        return result

    def call(self, method, route, body=None, **kwargs):
        from autofusex.client.artifacts import atomic
        from autofusex.client.platform_transport import APIError
        if route == '/api/client/retests/claim':
            saved = json.loads(self.path.read_text()) if self.path.exists() else {}
            if saved.get('tasks'):
                return {'tasks': saved['tasks']}
            request = saved.get('request') or body
            claimed_at = saved.get('request_created_at', time.time())
            atomic(self.path, {'request': request, 'request_created_at': claimed_at})
            result = self.api.call(method, route, request, **kwargs)
            result = dict(result, tasks=self._dated(result['tasks'], claimed_at))
            atomic(self.path, {'tasks': result['tasks']})
            return result
        if route.startswith('/api/client/retests/') and route.endswith('/complete'):
            try:
                result = self.api.call(method, route, body, **kwargs)
            except APIError as exc:
                if exc.code != 'lease_lost':
                    raise
                result = {'state': 'lease_lost'}
            saved = json.loads(self.path.read_text()) if self.path.exists() else {}
            task_id = int(route.split('/')[-2])
            atomic(self.path, dict(saved, tasks=[t for t in saved.get('tasks', []) if t['task_id'] != task_id]))
            return result
        return self.api.call(method, route, body, **kwargs)


def run(home):
    import fcntl
    import logging
    from autofusex.client.platform_transport import API, Client
    from autofusex.execution.environment import collect
    from autofusex.execution.scheduling.devices import device_inventory_info
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    from autofusex.client.store import Store
    home = Path(home)
    retest_dir = retest_directory(home)
    with (retest_dir / 'runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        config = json.loads((home / 'client.json').read_text())
        from autofusex.client.workload_control import retest_enabled
        if config.get('mode') == 'local' or ('mode' in config and not retest_enabled(Store(home))):
            from autofusex.client.replay import run_local
            return run_local(home)
        from autofusex.client.startup_configuration import current
        from autofusex.client.replay import records
        local_pending = any(not json.loads(p.read_text()).get('finished') for p in records(home))
        task = (json.loads((home / 'task.json').read_text()) if local_pending else
                current(Store(home)) or json.loads((home / 'task.json').read_text()))
        available = device_inventory_info()
        devices = task.get('execution', {}).get('devices') or available.get('devices') or []
        if 'all' in devices or not devices:
            devices = available.get('devices') or []
        if not devices:
            # Preserve the known two-card layout while the probe environment
            # is recovering; the daemon heartbeat already reported these cards.
            devices = ['npu:0', 'npu:1']
        # Single final normalization boundary: Client never receives None or
        # the symbolic 'all' selector.
        devices = [str(d) for d in (devices or []) if str(d).startswith('npu:')]
        if not devices:
            devices = ['npu:0', 'npu:1']
        if not devices:
            raise RuntimeError('no visible NPU devices for retest')
        api = JournalAPI(API(config['endpoint'], config['token'], timeout=15), retest_dir/'claims.json')
        from autofusex.client.paths import results_database
        client = Client(api, str(results_database(home)), retest_dir/'upload.sqlite', devices=devices)
        client.startup_spec = task
        client.env = collect(home)
        # Do not borrow an identity from an unrelated historical results database.
        # The card model is probed on every identity request (cached for 60 s by
        # device_inventory_info) instead of being frozen at startup: a probe that
        # failed while the probe environment was being repaired must not pin
        # npu_arch to "unknown" for the lifetime of this process, because the
        # server matches retest tasks on the exact arch.
        def identity():
            env = dict(client.env)
            model = device_inventory_info()['model']
            if model:
                env['device_model'] = model
            return env
        client.identity = identity
        try:
            from autofusex.client.retest_pipeline import run as run_pipeline
            run_pipeline(client, home)
        finally:
            client.state.conn.close()


if __name__ == '__main__':
    import sys
    run(sys.argv[1])
