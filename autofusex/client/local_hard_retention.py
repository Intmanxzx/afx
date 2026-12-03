"""Seven-day local data expiry; fixed paths only, never shared/server/config data.

Batches bound rows inspected and files removed, not SQL query execution time.
Ownership contention defers deletion; it never authorizes killing a stored PID.
"""
from contextlib import closing, contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import sqlite3

DAYS = 7
ROW_LIMIT = 256
RUN_LIMIT = 16
FILE_LIMIT = 256


def _safe(path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('symlink retention path')
    for suffix in ('-wal', '-shm', '.owner.lock'):
        if Path(str(path) + suffix).is_symlink():
            raise ValueError('symlink database sidecar')


def _count(report, key, amount=1):
    report[key] = report.get(key, 0) + amount


@contextmanager
def _managed_idle(home):
    path = home / 'managed-task.lock'
    _safe(path)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _timestamp(value):
    try:
        date = datetime.fromisoformat(value)
        return date.timestamp() if date.tzinfo else None
    except (ValueError, TypeError):
        return None


def _prune_results(store, cutoff, report, directory=None):
    from autofusex.client.cleanup import access, _queue_idle
    from autofusex.execution.storage.repository import _check
    from autofusex.execution.storage.retention_cursor import preserve
    directory = directory or store.home / 'results'
    path = directory / 'results.sqlite'
    queue_directory = store.home / 'tasks' if directory == store.home / 'results' else directory
    _safe(path)
    _safe(queue_directory / 'tasks.sqlite')
    if not path.is_file():
        return
    with access(store.home, exclusive=True), _managed_idle(store.home), _queue_idle(queue_directory):
        with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=.1)) as db, db:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('BEGIN IMMEDIATE')
            _check(db)
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            # Unknown extensions may reference immutable data without foreign keys.
            children = {'shapes', 'report_search', 'attempt_provenance', 'stage_metrics',
                        'attempt_arrivals_v2', 'invalid_replays_v1', 'lifecycle_v1'}
            known = children | {'attempts','contexts','report_schema','case_facts','report_versions',
                'case_dimensions','report_devices','sqlite_sequence','stage_facts_v1',
                'stage_attempts_v1','stage_windows_v1','stage_window_aggregates_v1',
                'window_aggregate_ack_v1','skipped_cases_v1','fact_outbox_v1',
                'fact_published_v1','fact_ack_v1','retention_rowid_v1','local_expiry_scan_v1'}
            if tables - known:
                _count(report, 'hard_expiry_unsupported')
                return
            preserve(db)
            db.execute('CREATE TABLE IF NOT EXISTS local_expiry_scan_v1(id INTEGER PRIMARY KEY, cursor INTEGER NOT NULL)')
            db.execute('INSERT OR IGNORE INTO local_expiry_scan_v1 VALUES(1,0)')
            cursor = db.execute('SELECT cursor FROM local_expiry_scan_v1 WHERE id=1').fetchone()[0]
            rows = db.execute('SELECT rowid,id,created_at FROM attempts WHERE rowid>? ORDER BY rowid LIMIT ?', (cursor, ROW_LIMIT)).fetchall()
            expired = [(identity,) for _,identity,created in rows if (t := _timestamp(created)) is not None and t < cutoff]
            for table in children & tables:
                db.executemany('DELETE FROM ' + table + ' WHERE attempt_id=?', expired)
            for table in ('stage_facts_v1', 'stage_attempts_v1'):
                if table in tables:
                    db.executemany('DELETE FROM ' + table + ' WHERE attempt_id=?', expired)
            db.executemany('DELETE FROM attempts WHERE id=?', expired)
            # Reclaim only metadata with no surviving canonical references.
            db.execute('DELETE FROM contexts WHERE rowid IN (SELECT rowid FROM contexts WHERE id NOT IN '
                       '(SELECT execution_id FROM attempts UNION SELECT evaluation_id FROM attempts UNION SELECT environment_id FROM attempts) LIMIT ?)', (ROW_LIMIT,))
            for table in ('case_facts', 'case_dimensions'):
                if table in tables:
                    db.execute('DELETE FROM '+table+' WHERE rowid IN (SELECT rowid FROM '+table+' WHERE workload_id NOT IN (SELECT workload_id FROM attempts) LIMIT ?)', (ROW_LIMIT,))
            if 'report_versions' in tables:
                db.execute('DELETE FROM report_versions WHERE id IN (SELECT id FROM report_versions WHERE id NOT IN (SELECT version_id FROM attempt_provenance) LIMIT ?)', (ROW_LIMIT,))
            # Whole old windows can expire only after every member is gone.
            if {'stage_windows_v1', 'stage_attempts_v1'} <= tables:
                for window,payload in db.execute('SELECT window_id,payload FROM stage_windows_v1 WHERE window_id NOT IN (SELECT window_id FROM stage_attempts_v1) ORDER BY rowid LIMIT ?', (ROW_LIMIT,)).fetchall():
                    start = json.loads(payload).get('start', {}).get('wall_time')
                    if (t := _timestamp(start)) is None or t >= cutoff:
                        continue
                    for table in ('stage_facts_v1','stage_windows_v1','stage_window_aggregates_v1','window_aggregate_ack_v1','skipped_cases_v1'):
                        if table in tables:
                            db.execute('DELETE FROM '+table+' WHERE window_id=?', (window,))
            db.execute('UPDATE local_expiry_scan_v1 SET cursor=? WHERE id=1', (rows[-1][0] if len(rows) == ROW_LIMIT else 0,))
            _count(report, 'hard_expiry_results_removed', len(expired))
            if len(rows) == ROW_LIMIT or expired:
                report['migration_pending'] = True
        state_path = store.home / 'sync' / 'platform-sync.sqlite' if directory == store.home / 'results' else directory / 'upload.sqlite'
        _prune_upload_state(state_path, cutoff, report)


def _prune_upload_state(path, cutoff, report):
    """Timed history only; progress has no timestamps and its cursor must survive."""
    _safe(path)
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=.1)) as db, db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ('rejected', 'sent_windows', 'deferred_uploads'):
            if table in tables:
                n = db.execute('DELETE FROM '+table+' WHERE rowid IN (SELECT rowid FROM '+table+' WHERE at<? LIMIT ?)', (cutoff, ROW_LIMIT)).rowcount
                _count(report, 'hard_expiry_upload_rows_removed', n)
                if n == ROW_LIMIT:
                    report['migration_pending'] = True


def _remove_files(directory, budget):
    """Bound traversal and unlink work; no symlink following, no recursive rmtree."""
    removed = 0
    # A resumable depth-first walk stops after the same fixed entry budget.
    def visit(path, depth=0):
        nonlocal removed
        if depth > 32:
            raise ValueError('retained tree too deep')
        with os.scandir(path) as entries:
            for entry in entries:
                if budget[0] <= 0:
                    return False
                budget[0] -= 1
                child = Path(entry.path)
                if entry.is_symlink():
                    raise ValueError('symlink retained entry')
                if entry.is_dir(follow_symlinks=False):
                    if not visit(child, depth+1):
                        return False
                else:
                    child.unlink()
                    removed += 1
        path.rmdir()
        return True
    done = visit(directory)
    return done, removed


def _runs(store, cutoff, report):
    from autofusex.client.cleanup import access, _queue_idle, TERMINAL
    root = store.home / 'runs'
    _safe(root)
    cursor = store.get('local_hard_run_cursor', '')
    with store.connect() as db:
        rows = db.execute('SELECT * FROM runs WHERE id>? ORDER BY id LIMIT ?', (cursor, RUN_LIMIT)).fetchall()
    store.put('local_hard_run_cursor', rows[-1]['id'] if len(rows) == RUN_LIMIT else '')
    if len(rows) == RUN_LIMIT:
        report['migration_pending'] = True
    budget = [FILE_LIMIT]
    for row in rows:
        identity = row['id']
        if Path(identity).name != identity or identity in ('.','..'):
            continue
        directory = root / identity
        try:
            _safe(directory)
            if not directory.is_dir():
                continue
            # Age individual results, never a continuously generating campaign.
            _prune_results(store, cutoff, report, directory)
            if row['state'] not in TERMINAL:
                _count(report, 'hard_expiry_active_runs')
                continue
            with access(store.home, exclusive=True):
                _safe(directory / 'tasks.sqlite')
                with _managed_idle(store.home), _queue_idle(directory):
                    with store.connect() as db:
                        current = db.execute('SELECT state,result FROM runs WHERE id=?', (identity,)).fetchone()
                    summary = json.loads(current['result'] or '{}')
                    ended = summary.get('ended_at')
                    if current['state'] not in TERMINAL or not isinstance(ended, (int,float)) or ended >= cutoff:
                        continue
                    database = directory / 'results.sqlite'
                    _safe(database)
                    if database.exists():
                        from autofusex.execution.storage.repository import _check
                        with closing(sqlite3.connect(database.as_uri()+'?mode=ro', uri=True, timeout=.1)) as results:
                            _check(results)
                            if results.execute('SELECT 1 FROM attempts LIMIT 1').fetchone():
                                continue
                    # Preserve newer outputs even if the terminal journal is old.
                    # A bounded scan fails closed for unusually large trees.
                    from autofusex.client.cleanup import _tree
                    safe_tree = True
                    bookkeeping = {'results.sqlite','results.sqlite-wal','results.sqlite-shm',
                                   'upload.sqlite','upload.sqlite-wal','upload.sqlite-shm','tasks.sqlite.owner.lock'}
                    for index, (entry, info) in enumerate(_tree(directory)):
                        if index >= 4096 or (entry.is_file() and entry.name not in bookkeeping and info.st_mtime >= cutoff):
                            safe_tree = False
                            break
                    if not safe_tree:
                        _count(report, 'hard_expiry_tree_deferred')
                        continue
                    summary['hard_expiry'] = {'state':'deleting', 'ended_at':ended}
                    with store.connect() as db:
                        db.execute('UPDATE runs SET result=? WHERE id=?', (json.dumps(summary), identity))
                    # Keep stable ownership inodes until all other files are gone.
                    trash = root / ('.hard-expiry-' + identity)
                    _safe(trash)
                    if trash.exists():
                        raise ValueError('unfinished detached run')
                    directory.rename(trash)
            # Admission only knows the original path, now absent and terminal.
            done, count = _remove_files(trash, budget)
            _count(report, 'hard_expiry_files_removed', count)
            if not done:
                report['migration_pending'] = True
            else:
                _count(report, 'hard_expiry_runs_removed')
        except BlockingIOError:
            _count(report, 'lock_busy')
        except (OSError, ValueError, TypeError, sqlite3.Error):
            _count(report, 'hard_expiry_skipped')
    # Retry detached trees only with our journal, bounded by the same run/file cap.
    for row in rows:
        identity = row['id']
        if Path(identity).name != identity or identity in ('.','..'):
            continue
        with store.connect() as db:
            saved = db.execute('SELECT result FROM runs WHERE id=?', (identity,)).fetchone()
        summary = json.loads(saved[0] or '{}')
        if summary.get('hard_expiry', {}).get('state') != 'deleting':
            continue
        trash = root / ('.hard-expiry-' + identity)
        try:
            _safe(trash)
            if (root / identity).exists():
                continue
            if trash.exists():
                if budget[0] <= 0:
                    report['migration_pending'] = True
                    continue
                done, count = _remove_files(trash, budget)
                _count(report, 'hard_expiry_files_removed', count)
                if not done:
                    report['migration_pending'] = True
                    continue
            summary['hard_expiry']['state'] = 'cleaned'
            with store.connect() as db:
                db.execute('UPDATE runs SET result=? WHERE id=?', (json.dumps(summary), identity))
        except (OSError, ValueError):
            _count(report, 'hard_expiry_skipped')


def sweep(store, now, report):
    cutoff = now - DAYS * 86400
    _runs(store, cutoff, report)
    try:
        _prune_results(store, cutoff, report)
    except BlockingIOError:
        _count(report, 'lock_busy')
    except (OSError, ValueError, TypeError, sqlite3.Error):
        _count(report, 'hard_expiry_skipped')
