"""Retain acknowledged retest artifacts and obsolete upgrade wheelhouses."""
import json
from pathlib import Path
import shutil
import sqlite3
import uuid
from datetime import datetime


def _upload_proof(saved):
    proof = saved.get('delivered_exec_uuids')
    return (saved.get('delivered') is True and isinstance(proof, list)
            and bool(proof) and all(isinstance(i, str) and i for i in proof))


def _independent_delivered(directory, records, cutoff):
    """Whole-tree deletion needs proof for every task, result and auxiliary.

    Legacy/incomplete receipts fail closed. Never infer upload from a terminal
    lease receipt: upload_failed and lease_lost can also mark it delivered.
    """
    from autofusex.client.cleanup import _read_db
    relevant = [(saved, expired) for _, saved, expired in records
                if directory in (Path(saved['queue']).parent, Path(saved['database']).parent)]
    proof, task_ids = set(), set()
    for saved, expired in relevant:
        ids = saved.get('task_ids')
        if (not expired or not _upload_proof(saved) or not isinstance(ids, list) or not ids
                or any(not isinstance(i, str) or not i for i in ids)
                or Path(saved['queue']) != directory / 'tasks.sqlite'
                or Path(saved['database']) != directory / 'results.sqlite'):
            return False
        proof.update(saved['delivered_exec_uuids'])
        task_ids.update(ids)
    if not relevant:
        return False
    with _read_db(directory / 'tasks.sqlite') as db:
        tasks = list(db.execute('SELECT id,state,claim,attempt_id FROM tasks'))
    if (set(r[0] for r in tasks) != task_ids
            or any(state not in ('completed', 'cancelled') or claim is not None or attempt not in proof
                   for _, state, claim, attempt in tasks)):
        return False
    with _read_db(directory / 'results.sqlite') as db:
        attempts = {r[0] for r in db.execute('SELECT id FROM attempts')}
        if not attempts <= proof or not {r[3] for r in tasks} <= attempts:
            return False
        for (payload,) in db.execute('SELECT c.payload FROM attempts a JOIN contexts c ON c.id=a.execution_id'):
            diagnostics = json.loads(json.loads(payload).get('diagnostics') or '{}')
            refs = {diagnostics['baseline_exec_uuid']} if diagnostics.get('baseline_exec_uuid') else set()
            refs.update(c['reference_exec_uuid'] for c in diagnostics.get('accuracy_evidence', {}).get('comparisons', []) if c.get('reference_exec_uuid'))
            if not refs <= attempts:
                return False
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'stage_windows_v1' in tables:
            if not {'stage_window_aggregates_v1', 'window_aggregate_ack_v1'} <= tables:
                return False
            for window, payload in db.execute('SELECT window_id,payload FROM stage_windows_v1'):
                finished = json.loads(payload).get('finished')
                if not finished or not finished.get('wall_time'):
                    return False
                ended = datetime.fromisoformat(finished['wall_time'])
                if ended.tzinfo is None or ended.timestamp() >= cutoff:
                    return False
                if not db.execute('SELECT 1 FROM stage_window_aggregates_v1 a JOIN window_aggregate_ack_v1 k ON k.window_id=a.window_id AND k.payload=a.payload WHERE a.window_id=?', (window,)).fetchone():
                    return False
        for table in ('fact_outbox_v1', 'skipped_cases_v1'):
            if table in tables and db.execute('SELECT 1 FROM '+table+' LIMIT 1').fetchone():
                return False
    return True


def sweep_artifacts(store, days, now, report):
    from autofusex.client.cleanup import retest_access, _measure, _queue_idle, _read_db
    cutoff = now - days * 86400 if days else float('-inf')
    try:
        with retest_access(store.home, exclusive=True):
            root = store.home / 'retest'
            if root.exists():
                if root.is_symlink():
                    raise ValueError('symlink retest root')
                claims = root / 'claims.json'
                if claims.is_symlink():
                    raise ValueError('symlink retest claims')
                pending = json.loads(claims.read_text()).get('tasks', []) if claims.exists() else []
                protected = {str(t['task_id']) for t in pending}
                records = []
                for path in list(root.glob('task-*.json')) + list(root.glob('local-*.json')):
                    if path.is_symlink():
                        raise ValueError('symlink retest receipt')
                    saved = json.loads(path.read_text())
                    expired = ((saved.get('delivered') is True or saved.get('finished') is True) and path.stat().st_mtime < cutoff
                               and path.stem.removeprefix('task-') not in protected)
                    records.append((path, saved, expired))
                # Inspect every receipt first. An unreadable receipt must never
                # turn its queue into an apparently unreferenced directory.
                references = {}
                for path, saved, expired in records:
                    for key in ('queue', 'database'):
                        references.setdefault(Path(saved[key]).parent, []).append(expired)
                from autofusex.client.shared_retest_retention import sweep_shared
                try:
                    sweep_shared(root, records, report, cutoff=cutoff if days else None, now=now)
                except BlockingIOError:
                    report['lock_busy'] += 1
                    report['artifacts_skipped'] += 1
                except (OSError, ValueError, sqlite3.Error):
                    report['artifacts_skipped'] += 1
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
                            if not _independent_delivered(directory, records, cutoff):
                                report['retest_retention_blocked'] = report.get('retest_retention_blocked', 0) + 1
                                continue
                            shutil.rmtree(directory)
                        report['retest_queues_removed'] += 1
                        report['bytes_removed'] += size
                    except BlockingIOError:
                        report['lock_busy'] += 1
                        report['artifacts_skipped'] += 1
                    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
                        report['artifacts_skipped'] += 1
                for directory in references:
                    if (directory.parent == root and directory.name.startswith(('queue-', 'group-', 'shared-group-'))
                            and directory.exists()):
                        try:
                            sweep_shared(root, records, report, cutoff=None, now=now, directory=directory)
                        except BlockingIOError:
                            report['lock_busy'] += 1
                        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
                            report['artifacts_skipped'] += 1
                for path, saved, expired in records:
                    if not path.exists():
                        continue
                    # Keep receipts while their independent queue remains, so
                    # later sweeps can still prove that every reference is safe.
                    if Path(saved['queue']).resolve() == (root / 'shared' / 'tasks.sqlite').resolve():
                        continue
                    independent = Path(saved['queue']).parent
                    if expired and _upload_proof(saved) and not (independent.parent == root and independent.exists()):
                        size = path.stat().st_size
                        path.unlink()
                        report['retest_receipts_removed'] += 1
                        report['bytes_removed'] += size
    except BlockingIOError:
        report['artifacts_skipped'] += 1
        report['lock_busy'] += 1
    # Upgrade cleanup has no dependency on task/receipt readers. A short
    # metadata transaction fences the switch reference recheck and rename.
    if days:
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
