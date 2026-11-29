"""Retain acknowledged retest artifacts and obsolete upgrade wheelhouses."""
import json
from pathlib import Path
import shutil
import sqlite3
import uuid


def sweep_artifacts(store, days, now, report):
    from autofusex.client.cleanup import retest_access, _measure, _queue_idle, _read_db
    if not days:
        return
    cutoff = now - days * 86400
    try:
        with retest_access(store.home, exclusive=True):
            root = store.home / 'retest'
            if root.exists():
                if root.is_symlink():
                    raise ValueError('symlink retest root')
                claims = root / 'claims.json'
                pending = json.loads(claims.read_text()).get('tasks', []) if claims.exists() else []
                protected = {str(t['task_id']) for t in pending}
                records = []
                for path in root.glob('task-*.json'):
                    if path.is_symlink():
                        raise ValueError('symlink retest receipt')
                    saved = json.loads(path.read_text())
                    expired = (saved.get('delivered') is True and path.stat().st_mtime < cutoff
                               and path.stem.removeprefix('task-') not in protected)
                    records.append((path, saved, expired))
                # Inspect every receipt first. An unreadable receipt must never
                # turn its queue into an apparently unreferenced directory.
                references = {}
                for path, saved, expired in records:
                    for key in ('queue', 'database'):
                        references.setdefault(Path(saved[key]).parent, []).append(expired)
                for directory, statuses in references.items():
                    if (directory.parent != root or not directory.name.startswith(('queue-', 'group-', 'shared-group-'))
                            or not all(statuses) or not directory.exists()):
                        continue
                    try:
                        newest, size = _measure(directory)
                        if newest >= cutoff:
                            continue
                        with _queue_idle(directory):
                            queue = directory / 'tasks.sqlite'
                            if not queue.exists():
                                continue
                            with _read_db(queue) as db:
                                active = db.execute("SELECT 1 FROM tasks WHERE state NOT IN ('completed','cancelled','interrupted') LIMIT 1").fetchone()
                            if active:
                                continue
                            shutil.rmtree(directory)
                        report['retest_queues_removed'] += 1
                        report['bytes_removed'] += size
                    except BlockingIOError:
                        report['lock_busy'] += 1
                        report['artifacts_skipped'] += 1
                    except (OSError, ValueError, sqlite3.Error):
                        report['artifacts_skipped'] += 1
                for path, saved, expired in records:
                    # Keep receipts while their independent queue remains, so
                    # later sweeps can still prove that every reference is safe.
                    independent = Path(saved['queue']).parent
                    if expired and not (independent.parent == root and independent.exists()):
                        size = path.stat().st_size
                        path.unlink()
                        report['retest_receipts_removed'] += 1
                        report['bytes_removed'] += size
    except BlockingIOError:
        report['artifacts_skipped'] += 1
        report['lock_busy'] += 1
    # Upgrade cleanup has no dependency on task/receipt readers. A short
    # metadata transaction fences the switch reference recheck and rename.
    sweep_updates(store, cutoff, report)


def sweep_updates(store, cutoff, report):
    from autofusex.client.cleanup import _measure
    root = store.home / 'update-artifacts'
    if not root.exists():
        return
    if root.is_symlink():
        raise ValueError('symlink update root')
    for directory in root.iterdir():
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            newest, size = _measure(directory)
            if newest >= cutoff:
                continue
            with store.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                row = db.execute("SELECT value FROM metadata WHERE key='client_switch'").fetchone()
                switch = json.loads(row[0]) if row else {}
                if switch.get('state') not in {None, 'succeeded', 'completed', 'idle'}:
                    continue
                protected = {Path(switch[k]['wheels']).parent for k in ('target', 'previous')
                             if switch.get(k, {}).get('wheels')}
                if directory in protected:
                    continue
                trash = root / ('.cleanup-' + str(uuid.uuid4()))
                directory.rename(trash)
            shutil.rmtree(trash)
            report['update_artifacts_removed'] += 1
            report['bytes_removed'] += size
        except (OSError, ValueError, sqlite3.Error):
            report['artifacts_skipped'] += 1
