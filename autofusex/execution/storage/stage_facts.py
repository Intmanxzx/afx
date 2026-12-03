"""Versioned scheduling facts, separate from immutable execution records."""
from contextlib import closing
import json
import time
from autofusex.execution.storage.repository import _connect
from autofusex.execution.storage.lifecycle import stamp, read, elapsed

DDL = '''
CREATE TABLE IF NOT EXISTS skipped_cases_v1 (
 case_id TEXT PRIMARY KEY, window_id TEXT NOT NULL, seed TEXT NOT NULL,
 reason TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stage_facts_v1 (
 stage_id TEXT PRIMARY KEY, window_id TEXT NOT NULL, case_id TEXT NOT NULL,
 session_id TEXT, attempt_id TEXT, payload TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS stage_window_v1 ON stage_facts_v1(window_id);
CREATE INDEX IF NOT EXISTS stage_case_attempt_v1 ON stage_facts_v1(case_id,attempt_id);
CREATE TABLE IF NOT EXISTS stage_windows_v1 (window_id TEXT PRIMARY KEY,payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stage_attempts_v1 (attempt_id TEXT PRIMARY KEY,case_id TEXT NOT NULL,window_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fact_outbox_v1 (revision INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT NOT NULL,identity TEXT NOT NULL,payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stage_window_aggregates_v1(window_id TEXT PRIMARY KEY,payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fact_published_v1(kind TEXT,identity TEXT,PRIMARY KEY(kind,identity));
CREATE TABLE IF NOT EXISTS fact_ack_v1 (id INTEGER PRIMARY KEY,ack INTEGER NOT NULL);
'''


def initialize(conn):
    for sql in DDL.split(';'):
        if sql.strip():conn.execute(sql)
    conn.execute('INSERT OR IGNORE INTO fact_ack_v1 VALUES (1,0)')
    _retire_raw_fact_outbox(conn, 256)


def _retire_raw_fact_outbox(conn, batch_size):
    """Remove at most batch_size legacy rows, within the caller's transaction."""
    remaining = batch_size
    for table in ('fact_outbox_v1', 'fact_published_v1'):
        if not remaining:
            break
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            continue
        removed = conn.execute(
            f'DELETE FROM {table} WHERE rowid IN '
            f'(SELECT rowid FROM {table} ORDER BY rowid LIMIT ?)', (remaining,)).rowcount
        remaining -= removed
    return batch_size - remaining


def retire_raw_fact_outbox(database, batch_size=256):
    """Remove up to batch_size obsolete outbox/published rows, returning a count.

    Call periodically even on idle clients; repeat until zero for a full sweep.
    No canonical observations, results, aggregates or ACKs are changed. Empty
    legacy tables remain for compatibility with older cleanup callers. Missing
    databases are not created. The helper commits only its own bounded batch.
    """
    from pathlib import Path
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    path = Path(database)
    if not path.exists():
        return 0
    with closing(_connect(path, writable=True)) as conn, conn:
        return _retire_raw_fact_outbox(conn, batch_size)


def publish(conn,kind,identity,payload):
    """Compatibility no-op: canonical observations no longer need raw delivery."""


def skip_evidence(stage, sessions):
    from autofusex.execution.failure_details import redact
    result = stage.output['result']
    if result.get('coverage_evidence'):
        return result['coverage_evidence']
    diagnostics = json.loads(result.get('execution', {}).get('diagnostics') or '{}')
    return {'backend': result.get('backend'),
            'autofuse_coverage': diagnostics.get('autofuse_coverage', {}),
            'error': redact(str(diagnostics.get('coverage_log') or diagnostics.get('error') or result.get('error_summary') or ''))[-8000:],
            'environment': diagnostics.get('coverage_environment', {})}


def save_case(database,case,sessions,window_id,start,pool):
    # Auxiliary eager baselines are real records of this Case too. Publish
    # their timelines in the same transaction as the requested backends.
    tasks = {t['attempt_id']: t for t in case.tasks}
    session_ids = {s.session_id for s in case.stages.values()}
    tasks.update((s.task['attempt_id'], s.task) for s in sessions.values()
                 if s.identity in session_ids)
    saved=[t for t in tasks.values() if json.loads(t['execution'])['save_results']]
    if not saved:return
    with closing(_connect(database,writable=True)) as conn,conn:
        initialize(conn)
        committed={t['attempt_id'] for t in saved if conn.execute('SELECT 1 FROM attempts WHERE id=?',(t['attempt_id'],)).fetchone()}
        if case.skip_reason and case.skip_finalized:
            from autofusex.execution.failure_details import redact
            payload = {'version': 1, 'admitted': case.admitted,
                       'tasks': [{'task_id': t.get('id'), 'attempt_id': t['attempt_id'],
                                  'backend': json.loads(t['execution'])['backend']} for t in saved],
                       'evidence': [skip_evidence(s, sessions) for s in case.stages.values()
                                    if s.output and 'result' in s.output],
                       'stages': [{'kind': s.kind.value, 'state': s.state,
                                   'started': s.facts.get('started'), 'finished': s.facts.get('finished'),
                                   'error': redact(str(s.facts.get('error', '')))[-1600:]}
                                  for s in case.stages.values()]}
            conn.execute('INSERT OR IGNORE INTO skipped_cases_v1 VALUES (?,?,?,?,?)',
                         (case.identity, window_id, str(case.seed), case.skip_reason, json.dumps(payload)))
            # Local bounded audit only: no attempts, no upload denominator.
            conn.execute('DELETE FROM skipped_cases_v1 WHERE case_id IN (SELECT case_id FROM skipped_cases_v1 ORDER BY rowid DESC LIMIT -1 OFFSET 2048)')
        if not committed:return
        for t in saved:
            # Record failures without a committed result cannot be exported yet.
            if not conn.execute('SELECT 1 FROM attempts WHERE id=?',(t['attempt_id'],)).fetchone():continue
            conn.execute('INSERT OR IGNORE INTO stage_attempts_v1 VALUES (?,?,?)',(t['attempt_id'],case.identity,window_id))
        for s in case.stages.values():
            if s.attempt_id and s.attempt_id not in committed and s.kind.value != 'record':continue
            payload={'version':1,'kind':s.kind.value,'state':s.state,'dependencies':list(s.dependencies),
                     'admitted':case.admitted['monotonic_ns'],'domain':case.admitted['domain'],**s.facts}
            row=(s.identity,window_id,case.identity,s.session_id,s.attempt_id,json.dumps(payload))
            conn.execute('INSERT OR IGNORE INTO stage_facts_v1 VALUES (?,?,?,?,?,?)',row)
        # Provisional windows expose progress but are not finite throughput.
        value={'version':1,'start':start,'finished':None,'cpu_tokens':pool.cpu_capacity,'devices':[d.uuid for d in pool.devices]}
        conn.execute('INSERT OR IGNORE INTO stage_windows_v1 VALUES (?,?)',(window_id,json.dumps(value)))


def finish_window(database,identity,start,pool,summary=None):
    if not database.exists():return
    value={'version':1,'start':start,'finished':stamp(),'cpu_tokens':pool.cpu_capacity,'devices':[d.uuid for d in pool.devices],'interrupted_attempts':(summary or {}).get('interrupted',0),'cancelled_attempts':(summary or {}).get('cancelled',0),'record_failed_attempts':(summary or {}).get('record_failed',0)}
    with closing(_connect(database,writable=True)) as conn,conn:
        initialize(conn)
        # End at the last observed result commit, not at process teardown or upload.
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='lifecycle_v1'").fetchone():
            row=conn.execute("SELECT l.domain,l.monotonic_ns,l.wall_time FROM lifecycle_v1 l JOIN stage_attempts_v1 a ON a.attempt_id=l.attempt_id WHERE a.window_id=? AND l.event='persisted' AND l.domain=? ORDER BY l.monotonic_ns DESC LIMIT 1",(identity,start['domain'])).fetchone()
            if row:value['finished']={'domain':row[0],'monotonic_ns':row[1],'wall_time':row[2]}
        conn.execute('INSERT OR REPLACE INTO stage_windows_v1 VALUES (?,?)',(identity,json.dumps(value)))
        from autofusex.execution.reporting.efficiency import statistics
        # Window finalization runs on the executor thread; do not recompute history.
        aggregates=statistics(conn,window_id=identity)
        conn.execute('INSERT OR REPLACE INTO stage_window_aggregates_v1 VALUES (?,?)',(identity,json.dumps(aggregates)))
        retain(conn)


def timeline(conn,identity):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='stage_attempts_v1'").fetchone():return []
    row=conn.execute('SELECT case_id FROM stage_attempts_v1 WHERE attempt_id=?',(identity,)).fetchone()
    if not row:return []
    return [dict(stage_id=r[0],**json.loads(r[1])) for r in conn.execute('SELECT stage_id,payload FROM stage_facts_v1 WHERE case_id=? AND (attempt_id=? OR attempt_id IS NULL)',(row[0],identity))]


def copy_public(source,target):
    """Copy only bounded public observations; never replication cursors/receipts."""
    from autofusex.execution.storage.lifecycle import initialize as init_lifecycle
    if source.execute("SELECT 1 FROM sqlite_master WHERE name='lifecycle_v1'").fetchone():
        init_lifecycle(target)
        for row in source.execute('SELECT * FROM lifecycle_v1 WHERE attempt_id IN (SELECT id FROM attempts)'):
            old=target.execute('SELECT * FROM lifecycle_v1 WHERE attempt_id=? AND event=?',tuple(row)[:2]).fetchone()
            if old and tuple(old)!=tuple(row):raise ValueError('lifecycle import conflict')
            target.execute('INSERT OR IGNORE INTO lifecycle_v1 VALUES (?,?,?,?,?)',tuple(row))
    if not source.execute("SELECT 1 FROM sqlite_master WHERE name='stage_attempts_v1'").fetchone():return
    for sql in DDL.split(';'):
        if sql.strip() and 'fact_outbox_v1' not in sql and 'fact_ack_v1' not in sql and 'fact_published_v1' not in sql:target.execute(sql)
    for table,key in [('stage_attempts_v1','attempt_id'),('stage_facts_v1','stage_id'),('stage_windows_v1','window_id'),('stage_window_aggregates_v1','window_id')]:
        for row in source.execute('SELECT * FROM '+table):
            old=target.execute('SELECT * FROM '+table+' WHERE '+key+'=?',(row[0],)).fetchone()
            if old and tuple(old)!=tuple(row):raise ValueError('stage fact import conflict')
            target.execute('INSERT OR IGNORE INTO '+table+' VALUES ('+','.join('?' for _ in row)+')',tuple(row))


def retain(conn, max_windows=256):
    """Retire delivery copies only; defer canonical pruning to shared cleanup.

    Window age and aggregate acceptance do not prove execution.detail delivery.
    Without that proof, preserve raw observations and aggregates, including on
    legacy central copies. Keep max_windows for compatibility with old callers;
    it no longer authorizes deletion of canonical data.
    """
    initialize(conn)
