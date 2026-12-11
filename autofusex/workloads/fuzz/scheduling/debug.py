"""Durable diagnostic batches, independent of worker process identities."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import uuid

from autofusex.client.artifacts import atomic
from autofusex.workloads.fuzz.seed_dispatch import managed_seed


def bind(conn, execution):
    if not execution.get('dump'):
        return execution
    conn.execute('CREATE TABLE IF NOT EXISTS debug_batches (id TEXT PRIMARY KEY, directory TEXT NOT NULL)')
    batch = execution.get('batch_id') or execution.get('dump_group') or str(uuid.uuid4())
    row = conn.execute('SELECT directory FROM debug_batches WHERE id=?', (batch,)).fetchone()
    if row and not execution.get('dump_group'):
        group = row[0]
    else:
        group = execution.get('dump_group') or (str(uuid.uuid4()) + '-' +
            datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S'))
        conn.execute('INSERT OR REPLACE INTO debug_batches VALUES (?,?)', (batch, group))
    return dict(execution, dump_group=group)


def case_root(home, tasks, seed):
    groups = {json.loads(t['execution']).get('dump_group') for t in tasks
              if json.loads(t['execution']).get('dump')}
    if not groups:
        return None
    if len(groups) != 1 or None in groups:
        raise ValueError('dump tasks must share one diagnostic batch')
    group = groups.pop()
    root = Path(home) / 'debug' / group
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'manifest.json'
    import fcntl
    with (root / '.manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest.exists():
            atomic(manifest, dict(replay_id=group[:-16], directory=str(root),
                                 started_at=datetime.strptime(group[-15:], '%Y%m%d-%H%M%S').replace(
                                     tzinfo=timezone(timedelta(hours=8))).isoformat(), timezone='Asia/Shanghai'))
    # Directory names use the same short seed as `cases/<seed>/` logs and
    # `afx replay <seed>`; the manifest keeps the canonical decimal identity.
    path = root / managed_seed(seed).short
    path.mkdir(exist_ok=True)
    return path


def backend_root(root, task):
    return root / json.loads(task['execution'])['backend'] / ('attempt-' + task['attempt_id'])


def register_case(home, tasks, seed, case_id):
    import fcntl
    root = case_root(home, tasks, seed)
    if root is None:
        return None
    lease = (root / '.active.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_SH)
    with (root.parent / '.manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = root.parent / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest.setdefault('cases', {})[case_id] = dict(seed=seed, seed_short=managed_seed(seed).short, tasks=[
            dict(task_id=t['id'], attempt_id=t['attempt_id'],
                 backend=json.loads(t['execution'])['backend'],
                 directory=str(backend_root(root, t))) for t in tasks])
        atomic(manifest_path, manifest)
    return lease


def describe(ledger, identities, home):
    rows = [ledger.get(identity) for identity in identities]
    groups = sorted({json.loads(row['execution']).get('dump_group') for row in rows
                     if json.loads(row['execution']).get('dump_group')})
    if not groups:
        return {}
    return dict(debug_directories=[str(Path(home) / 'debug' / group) for group in groups],
                replay_ids=[group[:-16] for group in groups])
