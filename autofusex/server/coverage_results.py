"""Materialize retest coverage receipts without rewriting historical executions."""
import hashlib
import json

from autofusex.server import aggregates, issues, db as read_db
from autofusex.server.ingest import ENV_FIELDS, Ingestor
from autofusex.server.store import canonical_json, now_ms, put_content


REASON = 'no_autofuse_coverage'


def record(conn, task, environment, evidence, *, update_stats=True):
    """A leased no-coverage result is unsupported, never a successful fix.

    Candidate executions normally stay out of current heads. A no-coverage
    receipt is an explicit observation that this target did not enter AF, so
    publish that observation as well as the round's skip verdict.
    """
    if task['required_backend'] not in {'af-mlir', 'af-legacy'} or task['case_revision'] is None or task['client_id'] is None:
        return None
    identity = 'coverage-task-' + str(task['task_id'])
    existing = read_db.fetch_one(conn, 'coverage_results.existing', 'SELECT exec_id FROM executions WHERE exec_uuid=?', (identity,))
    if existing:
        return existing[0]
    owner = read_db.fetch_one(conn, 'coverage_results.owner', 'SELECT user_id FROM clients WHERE client_id=?', (task['client_id'],))
    case = read_db.fetch_one(conn, 'coverage_results.case', 'SELECT case_revision FROM cases WHERE case_id=?', (task['case_id'],))
    if not owner or not case:
        return None
    observed = task['finished_at']
    detail = dict(terminal_reason=REASON, source_task_id=task['task_id'],
                  coverage_environment=environment, coverage_evidence=evidence)
    payload = canonical_json(detail)
    ingestor = Ingestor(None)
    env = {k: str(environment[k])[:64] if environment.get(k) is not None else None for k in ENV_FIELDS}
    kind = task['kind'] or 'retest'
    run_id = ingestor._run(conn, owner[0], task['client_id'],
                           dict(run_uuid=identity, kind=kind))
    exec_id = conn.execute(
        "INSERT INTO executions(exec_uuid,content_hash,case_id,case_revision,backend,npu_arch,user_id,"
        "client_id,run_id,run_kind,env_id,function_status,invalid_reason,e2e_ns,log_summary,"
        "detail_content_id,created_at,received_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,'unsupported',?,0,?,?,?,?)",
        (identity, hashlib.sha256(payload).digest(), task['case_id'], task['case_revision'],
         task['required_backend'], task['npu_arch'], owner[0], task['client_id'], run_id, kind,
         ingestor._env(conn, env), REASON, REASON, put_content(conn, payload), observed, now_ms())).lastrowid
    conn.execute('INSERT OR IGNORE INTO retest_task_execs VALUES(?,?)', (task['task_id'], exec_id))
    if case[0] != task['case_revision']:
        return exec_id
    item = dict(backend=task['required_backend'], npu_arch=task['npu_arch'], created_at=observed)
    if update_stats:
        changed = ingestor._advance_head(conn, task['case_id'], exec_id, item, issues._setting(conn, 'perf.tie_threshold'))
    else:
        head = read_db.fetch_one(conn, 'coverage_results.head', 'SELECT e.created_at,e.exec_id FROM execution_heads h JOIN executions e USING(exec_id) '
                            'WHERE h.case_id=? AND h.backend=? AND h.npu_arch=?',
                            (task['case_id'], item['backend'], item['npu_arch']))
        changed = head is None or tuple(head) <= (observed, exec_id)
        if changed:
            conn.execute('INSERT OR REPLACE INTO execution_heads VALUES(?,?,?,?)',
                         (task['case_id'], item['backend'], item['npu_arch'], exec_id))
    if changed:
        # Preserve frozen issue evidence while retiring the obsolete current failure.
        from autofusex.server import comparisons
        cfg = issues.config(conn)
        comparisons.refresh(conn, task['case_id'], item['npu_arch'], cfg)
        issues.reconcile(conn, issues._execution(conn, exec_id), cfg=cfg, preserve_evidence=True)
        if update_stats:
            aggregates.advance_seq(conn)
        else:
            conn.execute("UPDATE meta SET value=CAST(value AS INTEGER)+1 WHERE key='ingest_seq'")
    return exec_id


def backfill(conn):
    after = 0
    while True:
        rows = read_db.fetch_all(conn, 'coverage_results.backfill',
            "SELECT t.*,COALESCE(r.kind,t.task_kind,'retest') AS kind,o.environment,o.evidence "
            "FROM coverage_observations o CROSS JOIN retest_tasks t ON t.task_id=o.task_id "
            "LEFT JOIN issue_rounds r ON r.issue_id=t.issue_id AND r.round_no=t.round_no "
            "WHERE o.task_id>? ORDER BY o.task_id LIMIT 256", (after,))
        if not rows:
            break
        for task in rows:
            if task['status'] == 'done' and task['result'] == 'skip' and task['detail'] == REASON:
                record(conn, task, json.loads(task['environment']), json.loads(task['evidence']), update_stats=False)
        after = rows[-1]['task_id']
