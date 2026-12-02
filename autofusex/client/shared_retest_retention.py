"""Bound shared queue history, under the caller's exclusive receipt fence.

At most 128 receipts and 512 tasks per sweep; requires idle queue ownership,
not an empty queue. No directory deletion or VACUUM. Canonical results, facts,
and aggregates within seven days are pruned only with every reference safe
and finalized windows with exact window_aggregate_ack_v1 payload matches.
Beyond seven days immutable timestamps authorize loss without proof or ACK.
Unknown schema extensions still block pruning.
Reference discovery scans canonical contexts and receipts; this is not a disk quota.
Retired raw outbox entries are NOT acknowledgement. SQLite reuses freed pages.
"""
from contextlib import closing
from pathlib import Path
import sqlite3
import json
from datetime import datetime

METADATA = ('task_priority', 'task_class', 'task_devices', 'task_admission', 'task_tries_v1')


def sweep_shared(root, records, report, *, receipt_limit=128, task_limit=512, cutoff=None, now=None, directory=None):
    """Commit rows before unlinking receipts, so interrupted cleanup is retryable."""
    from autofusex.client.cleanup import _queue_idle
    from autofusex.workloads.fuzz.scheduling.ledger import APPLICATION_ID, VERSION
    directory = directory or root / 'shared'
    queue = directory / 'tasks.sqlite'
    if not directory.exists():
        return
    if any(p.is_symlink() for p in (directory, queue, Path(str(queue) + '.owner.lock'),
                                   Path(str(queue) + '-wal'), Path(str(queue) + '-shm'))):
        raise ValueError('symlink shared queue')
    if not queue.is_file():
        return
    shared = []
    blocked = set()
    for path, saved, expired in records:
        if Path(saved['queue']).resolve() != queue.resolve():
            continue
        ids = saved.get('task_ids')
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids):
            return
        shared.append((path, saved, expired))
        if not expired:
            blocked.update(ids)
    removed = []
    count = budget = 0
    with _queue_idle(directory), closing(sqlite3.connect(queue.as_uri() + '?mode=rw', uri=True, timeout=.1)) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            if (db.execute('PRAGMA application_id').fetchone()[0] != APPLICATION_ID or
                    db.execute('PRAGMA user_version').fetchone()[0] != VERSION):
                raise ValueError('unsupported shared queue')
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in tables - {'tasks', *METADATA}:
                columns = {r[1] for r in db.execute('PRAGMA table_info("' + table.replace('"', '""') + '")')}
                if 'task_id' in columns:
                    return
            hard = prune_hard(directory, db, report, now, task_limit) if now is not None else set()
            pruned = prune_windows(directory, db, records, cutoff, report, task_limit)
            for path, saved, expired in shared:
                ids = set(saved['task_ids'])
                hard_expired = bool(ids) and ids <= hard
                if (not hard_expired and (not expired or ids & blocked)) or len(removed) >= receipt_limit or budget + len(ids) > task_limit:
                    continue
                rows = [db.execute('SELECT state,claim,attempt_id FROM tasks WHERE id=?', (i,)).fetchone() for i in ids]
                # Interrupted tasks remain resumable, even with a stale receipt.
                if any(row and (row[0] not in (('completed', 'cancelled', 'interrupted') if hard_expired else ('completed', 'cancelled')) or row[1] is not None) for row in rows):
                    continue
                if not hard_expired and (not saved.get('delivered_exec_uuids')
                        or not set(saved['delivered_exec_uuids']) <= pruned
                        or any(row and row[2] not in pruned for row in rows)):
                    report['retest_retention_blocked'] = report.get('retest_retention_blocked', 0) + 1
                    continue
                if hard_expired:
                    _expire_claim(root, path, saved)
                for table in METADATA:
                    if table in tables:
                        db.executemany('DELETE FROM ' + table + ' WHERE task_id=?', ((i,) for i in ids))
                db.executemany('DELETE FROM tasks WHERE id=?', ((i,) for i in ids))
                count += sum(row is not None for row in rows)
                budget += len(ids)
                removed.append(path)
        report['retest_tasks_removed'] = report.get('retest_tasks_removed', 0) + count
        for path in removed:
            size = path.stat().st_size
            path.unlink()
            report['retest_receipts_removed'] += 1
            report['bytes_removed'] += size
        if removed:
            report['migration_pending'] = True
        # Hard markers are a commit bridge, not an indefinitely growing journal.
        result_path = directory / 'results.sqlite'
        if result_path.is_file() and hard:
            remaining_ids = {i for p,s,e in shared if p.exists() for i in s['task_ids']}
            live_ids = {r[0] for r in db.execute('SELECT id FROM tasks')}
            with closing(sqlite3.connect(result_path, timeout=.1)) as results, results:
                results.executemany('DELETE FROM shared_hard_tasks_v1 WHERE task_id=?',
                                    [(i,) for i in list(hard - remaining_ids - live_ids)[:task_limit]])


ATTEMPT_TABLES = {'shapes', 'report_search', 'attempt_provenance', 'stage_metrics',
                  'attempt_arrivals_v2', 'invalid_replays_v1', 'lifecycle_v1'}
KNOWN_TABLES = ATTEMPT_TABLES | {'attempts', 'contexts', 'report_schema', 'case_facts',
    'report_versions', 'case_dimensions', 'report_devices', 'sqlite_sequence',
    'stage_facts_v1', 'stage_attempts_v1', 'stage_windows_v1', 'stage_window_aggregates_v1',
    'window_aggregate_ack_v1', 'skipped_cases_v1', 'fact_outbox_v1', 'fact_published_v1',
    'fact_ack_v1', 'shared_pruned_attempts_v1', 'shared_hard_tasks_v1', 'retention_rowid_v1', 'retention_expired_attempts_v1'}


def _references(payload):
    """Follow the same immutable diagnostics references as retest upload."""
    ex = json.loads(payload)
    diagnostics = json.loads(ex.get('diagnostics') or '{}')
    result = {diagnostics['baseline_exec_uuid']} if diagnostics.get('baseline_exec_uuid') else set()
    result.update(c['reference_exec_uuid'] for c in diagnostics.get('accuracy_evidence', {}).get('comparisons', [])
                  if c.get('reference_exec_uuid'))
    return result


def prune_windows(directory, queue, records, cutoff, report, limit):
    """Commit canonical deletion + retry markers before queue/receipt removal.

    Markers retain proof across a crash between separate SQLite transactions.
    They are reclaimed after neither queue nor receipts references their IDs.
    Unsupported reporting extensions defer the entire result sweep.
    """
    from autofusex.execution.storage.repository import _check
    database = directory / 'results.sqlite'
    if cutoff is None or not database.is_file():
        return set()
    if any(p.is_symlink() for p in (database, Path(str(database)+'-wal'), Path(str(database)+'-shm'))):
        raise ValueError('symlink results database')
    with closing(sqlite3.connect(database.as_uri()+'?mode=rw', uri=True, timeout=.1)) as db, db:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('BEGIN IMMEDIATE')
        _check(db)
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {'stage_attempts_v1', 'stage_windows_v1', 'stage_window_aggregates_v1', 'window_aggregate_ack_v1'}
        if tables - KNOWN_TABLES or not required <= tables:
            report['retest_retention_blocked'] = report.get('retest_retention_blocked', 0) + 1
            return set()
        db.execute('CREATE TABLE IF NOT EXISTS shared_pruned_attempts_v1(attempt_id TEXT PRIMARY KEY)')
        tasks = {r[0]: r[1:] for r in queue.execute('SELECT id,state,claim,attempt_id FROM tasks')}
        permitted, protected = set(), set()
        for path, saved, expired in records:
            if Path(saved['database']).resolve() != database.resolve():
                continue
            ids = saved.get('task_ids', [])
            proof = saved.get('delivered_exec_uuids')
            good = (expired and Path(saved['queue']).resolve() == (directory/'tasks.sqlite').resolve()
                    and isinstance(proof, list) and all(isinstance(i, str) for i in proof)
                    and ids and all(i in tasks and tasks[i][0] in ('completed', 'cancelled')
                                    and tasks[i][1] is None and tasks[i][2] in proof for i in ids))
            if good:
                permitted.update(proof)
            else:
                protected.update(proof or [])
                protected.update(tasks[i][2] for i in ids if i in tasks)
        # Unreceipted/live queue rows protect their attempts even if another
        # receipt happens to contain the same uploaded execution UUID.
        safe_tasks = {i for _, saved, expired in records if expired and saved.get('delivered_exec_uuids')
                      for i in saved.get('task_ids', [])}
        protected.update(t[2] for i,t in tasks.items() if i not in safe_tasks or t[0] not in ('completed','cancelled') or t[1])
        permitted -= protected
        attempts = {r[0]: _references(r[1]) for r in db.execute(
            'SELECT a.id,c.payload FROM attempts a JOIN contexts c ON c.id=a.execution_id')}
        mapping = dict(db.execute('SELECT attempt_id,window_id FROM stage_attempts_v1'))
        markers = {r[0] for r in db.execute('SELECT attempt_id FROM shared_pruned_attempts_v1')}
        removed = windows = 0
        for window, payload, aggregate in db.execute('''SELECT w.window_id,w.payload,a.payload
            FROM stage_windows_v1 w JOIN stage_window_aggregates_v1 a USING(window_id)
            JOIN window_aggregate_ack_v1 k ON k.window_id=a.window_id AND k.payload=a.payload
            ORDER BY w.rowid''').fetchall():
            if windows >= 16:
                break
            finished = json.loads(payload).get('finished')
            if not finished or not finished.get('wall_time'):
                continue
            try:
                ended = datetime.fromisoformat(finished['wall_time'])
                if ended.tzinfo is None or ended.timestamp() >= cutoff:
                    continue
            except (ValueError, TypeError):
                continue
            group = {i for i,w in mapping.items() if w == window}
            if not group:
                continue
            # Include diagnostic auxiliaries, even when they lack stage mapping.
            while True:
                expanded = group | {r for i in group for r in attempts.get(i, set())}
                if expanded == group:
                    break
                group = expanded
            if (len(group) + removed > limit or not group <= permitted or not group <= attempts.keys()
                    or any(mapping.get(i, window) != window for i in group)
                    or any(refs & group for i,refs in attempts.items() if i not in group)):
                report['retest_retention_blocked'] = report.get('retest_retention_blocked', 0) + 1
                continue
            if 'stage_facts_v1' in tables:
                # Case-shared stages and dependency edges can connect windows
                # without an attempt_id (CPU/reference stages in particular).
                stage_rows = db.execute('SELECT stage_id,window_id,case_id,payload FROM stage_facts_v1').fetchall()
                stage_ids = {s for s,w,c,p in stage_rows if w == window}
                cases = {c for s,w,c,p in stage_rows if w == window}
                if any(w != window and (c in cases or set(json.loads(p).get('dependencies', [])) & stage_ids)
                       or w == window and not set(json.loads(p).get('dependencies', [])) <= stage_ids
                       for s,w,c,p in stage_rows):
                    continue
                facts = db.execute('SELECT window_id,attempt_id,payload FROM stage_facts_v1').fetchall()
                if any((w != window and a in group) or (w == window and a and a not in group)
                       or (w == window and json.loads(p).get('state') not in ('succeeded','failed','cancelled'))
                       for w,a,p in facts):
                    continue
            # Raw delivery envelopes are retired separately. Never delete a
            # still-pending envelope or leave it pointing at missing facts.
            if 'fact_outbox_v1' in tables and db.execute('SELECT 1 FROM fact_outbox_v1 LIMIT 1').fetchone():
                continue
            if 'skipped_cases_v1' in tables and db.execute('SELECT 1 FROM skipped_cases_v1 WHERE window_id=?', (window,)).fetchone():
                continue
            if 'fact_published_v1' in tables:
                db.executemany("DELETE FROM fact_published_v1 WHERE identity=? AND kind IN ('attempt','lifecycle')", [(i,) for i in group])
                if 'stage_facts_v1' in tables:
                    db.execute("DELETE FROM fact_published_v1 WHERE kind='stage' AND identity IN (SELECT stage_id FROM stage_facts_v1 WHERE window_id=?)", (window,))
                db.execute("DELETE FROM fact_published_v1 WHERE kind='window' AND identity=?", (window,))
            params = [(i,) for i in group]
            for table in ATTEMPT_TABLES & tables:
                db.executemany('DELETE FROM '+table+' WHERE attempt_id=?', params)
            for table in ('stage_facts_v1','skipped_cases_v1'):
                if table in tables:
                    db.execute('DELETE FROM '+table+' WHERE window_id=?', (window,))
            db.executemany('DELETE FROM stage_attempts_v1 WHERE attempt_id=?', params)
            from autofusex.execution.storage.retention_cursor import preserve
            preserve(db)
            db.executemany('DELETE FROM attempts WHERE id=?', params)
            for table in ('window_aggregate_ack_v1','stage_window_aggregates_v1','stage_windows_v1'):
                db.execute('DELETE FROM '+table+' WHERE window_id=?', (window,))
            # Keep target markers until queue + receipts have been retired.
            targets = group
            db.executemany('INSERT OR IGNORE INTO shared_pruned_attempts_v1 VALUES (?)', [(i,) for i in targets])
            markers.update(targets)
            removed += len(group)
            windows += 1
            for i in group:
                attempts.pop(i)
            report['retest_windows_removed'] = report.get('retest_windows_removed', 0) + 1
        # Reclaim only orphan immutable metadata, bounded per sweep.
        for table, key, query in (
            ('contexts','id','SELECT execution_id FROM attempts UNION SELECT evaluation_id FROM attempts UNION SELECT environment_id FROM attempts'),
            ('case_dimensions','workload_id','SELECT workload_id FROM attempts'),
            ('case_facts','workload_id','SELECT workload_id FROM attempts'),
            ('report_versions','id','SELECT version_id FROM attempt_provenance')):
            if table in tables:
                db.execute('DELETE FROM '+table+' WHERE rowid IN (SELECT rowid FROM '+table+' WHERE '+key+' NOT IN ('+query+') LIMIT ?)', (limit,))
        live = {t[2] for t in tasks.values()}
        live.update(i for _,saved,_ in records for i in saved.get('delivered_exec_uuids', []))
        obsolete = list(markers - live)[:limit]
        db.executemany('DELETE FROM shared_pruned_attempts_v1 WHERE attempt_id=?', [(i,) for i in obsolete])
        report['retest_results_removed'] = report.get('retest_results_removed', 0) + removed
        return markers - set(obsolete)


def _timestamp(value):
    """Unknown/naive timestamps never authorize destructive age retention."""
    try:
        value = datetime.fromisoformat(value)
        return value.timestamp() if value.tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def prune_hard(directory, queue, report, now, limit=512):
    """Discard >7d canonical data without inventing delivery acknowledgements.

    Queue owner and receipt fence are held by caller. Durable task markers bridge
    the results/queue/file commits. Active references protect old results; recent
    diagnostics retain an expired-ID marker instead of the old payload. Oversized
    windows progress in attempt batches; unknown schemas defer cleanup.
    """
    from autofusex.execution.storage.repository import _check
    path = directory / 'results.sqlite'
    if not path.is_file():
        return set()
    if any(p.is_symlink() for p in (path, Path(str(path)+'-wal'), Path(str(path)+'-shm'))):
        raise ValueError('symlink result database')
    cutoff = now - 7*86400
    with closing(sqlite3.connect(path.as_uri()+'?mode=rw',uri=True,timeout=.1)) as db, db:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('BEGIN IMMEDIATE')
        _check(db)
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables - KNOWN_TABLES - {'shared_hard_tasks_v1'}:
            report['retest_retention_blocked'] = report.get('retest_retention_blocked',0)+1
            return set()
        db.execute('CREATE TABLE IF NOT EXISTS shared_hard_tasks_v1(task_id TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE IF NOT EXISTS retention_expired_attempts_v1(attempt_id TEXT PRIMARY KEY,reason TEXT NOT NULL)')
        taskrows = list(queue.execute('SELECT id,state,claim,attempt_id FROM tasks'))
        active = {a for _,s,c,a in taskrows if s in ('running','stop_requested','pending') or c is not None}
        attempts = {i: (_timestamp(t), _references(p)) for i,t,p in db.execute(
            'SELECT a.id,a.created_at,c.payload FROM attempts a JOIN contexts c ON c.id=a.execution_id')}
        mapping = dict(db.execute('SELECT attempt_id,window_id FROM stage_attempts_v1')) if 'stage_attempts_v1' in tables else {}
        windows = dict(db.execute('SELECT window_id,payload FROM stage_windows_v1')) if 'stage_windows_v1' in tables else {}
        groups = {}
        for i in attempts:
            groups.setdefault(mapping.get(i, ('attempt',i)), set()).add(i)
        for w in windows:
            groups.setdefault(w,set())
        removed = batches = 0
        old_windows = {w for w,p in windows.items()
                       if (t := _timestamp((json.loads(p).get('finished') or {}).get('wall_time'))) is not None and t < cutoff}
        for window, group in groups.items():
            if batches >= 16 or removed >= limit:
                report['migration_pending'] = True
                continue
            full_group = group
            group = {i for i in group if attempts[i][0] is not None and attempts[i][0] < cutoff and i not in active}
            group -= {r for i,(_,refs) in attempts.items() if i in active for r in refs}
            stages = list(db.execute('SELECT stage_id,window_id,case_id,attempt_id,payload FROM stage_facts_v1')) if 'stage_facts_v1' in tables else []
            group -= {a for s,w,c,a,p in stages if json.loads(p).get('state') not in ('succeeded','failed','cancelled')}
            if not group and (full_group or window not in old_windows):
                continue
            eligible = group
            group = set(sorted(group)[:limit-removed])
            partial = (group != full_group or window in windows and window not in old_windows
                       or any(i not in group for i,w in mapping.items() if w == window))
            if group != eligible:
                report['migration_pending'] = True
            # Preserve shared/dependency stages until the complete window can
            # retire. Only unreferenced per-attempt stages follow partial deletes.
            stage_ids = {s for s,w,c,a,p in stages if w == window and (not partial or a in group)}
            used_stages = {d for s,w,c,a,p in stages if s not in stage_ids for d in json.loads(p).get('dependencies', [])}
            stage_ids -= used_stages
            params = [(i,) for i in group]
            referenced = {r for i,(_,refs) in attempts.items() if i not in group for r in refs} & group
            db.executemany("INSERT OR IGNORE INTO retention_expired_attempts_v1 VALUES (?, 'local_retention_expired')",
                           [(i,) for i in referenced])
            for table in ATTEMPT_TABLES & tables:
                db.executemany('DELETE FROM '+table+' WHERE attempt_id=?',params)
            for table in ('fact_outbox_v1','fact_published_v1'):
                if table in tables:
                    for kind, identities in (('window',[window] if isinstance(window,str) and not partial else []),('attempt',group),('lifecycle',group),('stage',stage_ids)):
                        db.executemany('DELETE FROM '+table+' WHERE kind=? AND identity=?',[(kind,i) for i in identities])
            for table in ('stage_facts_v1','skipped_cases_v1','stage_windows_v1','stage_window_aggregates_v1','window_aggregate_ack_v1'):
                if not partial and table in tables and isinstance(window,str):
                    db.execute('DELETE FROM '+table+' WHERE window_id=?',(window,))
            if partial and 'stage_facts_v1' in tables:
                db.executemany('DELETE FROM stage_facts_v1 WHERE stage_id=?',[(i,) for i in stage_ids])
            if 'stage_attempts_v1' in tables:
                db.executemany('DELETE FROM stage_attempts_v1 WHERE attempt_id=?',params)
                for i in group:
                    mapping.pop(i, None)
            from autofusex.execution.storage.retention_cursor import preserve
            preserve(db)
            db.executemany('DELETE FROM attempts WHERE id=?',params)
            db.executemany('INSERT OR IGNORE INTO shared_hard_tasks_v1 VALUES (?)',[(i,) for i,s,c,a in taskrows if a in group])
            for i in group:
                attempts.pop(i)
            removed += len(group)
            batches += 1
        # Bounded orphan metadata reclamation, including large diagnostic JSON.
        for table,key,query in (
            ('contexts','id','SELECT execution_id FROM attempts UNION SELECT evaluation_id FROM attempts UNION SELECT environment_id FROM attempts'),
            ('case_dimensions','workload_id','SELECT workload_id FROM attempts'),
            ('case_facts','workload_id','SELECT workload_id FROM attempts'),
            ('report_versions','id','SELECT version_id FROM attempt_provenance')):
            if table in tables:
                n=db.execute('DELETE FROM '+table+' WHERE rowid IN (SELECT rowid FROM '+table+' WHERE '+key+' NOT IN ('+query+') LIMIT ?)',(limit,)).rowcount
                if n == limit:
                    report['migration_pending']=True
        markers = {r[0] for r in db.execute('SELECT task_id FROM shared_hard_tasks_v1')}
        referenced = {r for _,refs in attempts.values() for r in refs}
        stale = [r[0] for r in db.execute('SELECT attempt_id FROM retention_expired_attempts_v1') if r[0] not in referenced][:limit]
        db.executemany('DELETE FROM retention_expired_attempts_v1 WHERE attempt_id=?',[(i,) for i in stale])
        report['retest_hard_results_removed']=report.get('retest_hard_results_removed',0)+removed
        if batches:
            report['migration_pending']=True
        return markers


def _expire_claim(root, receipt, saved):
    from autofusex.client.platform_retests import JournalAPI
    claims = root / 'claims.json'
    if not claims.exists():
        return
    if claims.is_symlink():
        raise ValueError('symlink claims')
    task_id = int(receipt.stem.removeprefix('task-'))
    current = json.loads(claims.read_text()).get('tasks', [])
    for task in current:
        if task['task_id'] == task_id:
            # Do not retire a receipt belonging to a newly re-leased task.
            if task.get('lease_id') != saved.get('lease_id'):
                raise ValueError('newer claim still exists')
            JournalAPI(None, claims).expire(task_id, task['lease_id'],
                                           task.get('claimed_at', saved.get('created_at')))
