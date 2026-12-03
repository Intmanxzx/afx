"""Read models for retests, using the shared DB execution policy.

Lifecycle mutations remain in the business module. Public wrappers preserve
existing callers, including reads within an active write transaction.
"""
from __future__ import annotations

from autofusex.server import db
from autofusex.server.auth import Principal
from autofusex.server.store import Store
from autofusex.server.issues import IssueError


def round_tasks(store: Store, issue_id: str, round_no: int) -> list:
    return [dict(row) for row in db.fetch_all(store.reader(), 'retests.round_tasks',
        "SELECT t.task_id, c.case_key, c.case_source, c.external_ref, t.npu_arch, t.required_backend AS backend, t.status, t.result, t.detail, t.attempts, t.finished_at, "
        "e.exec_uuid, e.function_status, e.fail_stage, e.accuracy_status, e.accuracy_ref, e.invalid_reason "
        "FROM retest_tasks t JOIN cases c ON c.case_id=t.case_id "
        "LEFT JOIN executions e ON e.exec_id=(SELECT x.exec_id FROM retest_task_execs x "
        "JOIN executions result ON result.exec_id=x.exec_id "
        "WHERE x.task_id=t.task_id AND result.backend=t.required_backend ORDER BY x.exec_id DESC LIMIT 1) "
        "WHERE t.issue_id=? AND t.round_no=? "
        "ORDER BY t.task_id", (issue_id, round_no))]


def failed_selection(store: Store) -> dict:
    """Select unique cases with a currently failing AF head on any chip."""
    rows = db.fetch_all(store.reader(), 'retests.failed_selection',
        "SELECT c.case_key, e.backend, e.function_status, e.accuracy_status "
        "FROM execution_heads h JOIN executions e ON e.exec_id=h.exec_id "
        "JOIN cases c ON c.case_id=h.case_id "
        "WHERE h.backend IN ('af-legacy','af-mlir') AND "
        "(e.function_status IN ('build_fail','gen_fail','ascgraph_fail','compile_fail','runtime_fail','timeout') "
        "OR e.accuracy_status='fail') ORDER BY c.case_id, e.backend, h.npu_arch")
    keys = {}
    counts = {b: {"function": 0, "accuracy": 0} for b in ('af-legacy', 'af-mlir')}
    for row in rows:
        keys[row['case_key']] = None
        if row['function_status'] not in ('pass', 'unsupported'):
            counts[row['backend']]['function'] += 1
        if row['accuracy_status'] == 'fail':
            counts[row['backend']]['accuracy'] += 1
    return {"case_keys": list(keys), "cases": len(keys), "counts": counts}


def manual_configuration(store: Store, principal: Principal, batch: str) -> dict:
    principal.require_write()
    conn = store.reader()
    with db.snapshot(conn):
        rows = db.fetch_all(conn, 'retests.configuration',
            "SELECT c.case_key,t.required_backend,t.force_coverage FROM retest_tasks t "
            "JOIN cases c ON c.case_id=t.case_id WHERE t.requested_by=? AND t.batch=? AND t.issue_id=''", (principal.user_id, batch))
        if not rows:
            raise IssueError('not_found', 'retest batch not found', 404)
        return dict(case_keys=list(dict.fromkeys(r['case_key'] for r in rows)),
                    backends=list(dict.fromkeys(r['required_backend'] for r in rows)),
                    force=any(r['force_coverage'] for r in rows),
                    user_ids=[r[0] for r in db.fetch_all(conn, 'retests.configuration_users',
                        'SELECT user_id FROM retest_batch_users WHERE requested_by=? AND batch=? ORDER BY user_id', (principal.user_id, batch))])


def _retest_executions(conn, tasks: list[dict]) -> None:
    """Attach execution links for a bounded page of tasks in one query."""
    if not tasks:
        return
    by_task = {task["task_id"]: task for task in tasks}
    marks = ",".join("?" for _ in by_task)
    for task in tasks:
        task["executions"] = []
    for row in db.fetch_all(conn, 'retests.executions',
        f"SELECT x.task_id, e.exec_uuid, e.backend FROM retest_task_execs x "
        f"JOIN executions e ON e.exec_id=x.exec_id WHERE x.task_id IN ({marks}) "
        "ORDER BY x.task_id, e.exec_id", tuple(by_task)):
        by_task[row["task_id"]]["executions"].append(
            {"exec_uuid": row["exec_uuid"], "backend": row["backend"]})


def list_manual(store: Store, principal: Principal, limit: int = 50) -> list:
    """Return compact batch summaries; task details are fetched per expanded batch."""
    conn = store.reader()
    with db.snapshot(conn):
        batches = [dict(r) for r in db.fetch_all(conn, 'retests.batches',
            "SELECT requested_by, batch, MIN(created_at) AS created_at, COUNT(*) AS tasks, "
            "SUM(status IN ('pending','leased')) AS running, SUM(result='pass') AS passed, "
            "SUM(result='fail') AS failed, SUM(result='unknown') AS unknown, SUM(result='skip') AS skipped, "
            "SUM(result='invalid' OR status='invalid') AS invalid "
            ", SUM(status='cancelled') AS cancelled FROM retest_tasks INDEXED BY retest_manual_summary WHERE issue_id='' AND batch IS NOT NULL GROUP BY requested_by,batch "
            "ORDER BY MIN(task_id) DESC LIMIT ?", (limit,))]
        assignments = {(b['requested_by'], b['batch']): [] for b in batches}
        participants = {(b['requested_by'], b['batch']): [] for b in batches}
        if batches:
            marks = ",".join("?" for _ in batches)
            for row in db.fetch_all(conn, 'retests.batch_assignments',
                "SELECT requested_by,batch, assigned_user AS user_id, COUNT(*) AS tasks FROM retest_tasks INDEXED BY retest_manual_summary "
                f"WHERE issue_id='' AND batch IS NOT NULL AND batch IN ({marks}) GROUP BY requested_by,batch, assigned_user "
                "ORDER BY assigned_user", tuple(b['batch'] for b in batches)):
                key = (row['requested_by'], row['batch'])
                if key in assignments:
                    assignments[key].append(dict(row))
            for row in db.fetch_all(conn, 'retests.batch_participants',
                f'SELECT requested_by,batch,user_id FROM retest_batch_users WHERE batch IN ({marks}) ORDER BY user_id', tuple(b['batch'] for b in batches)):
                key = (row['requested_by'], row['batch'])
                if key in participants:
                    participants[key].append(row['user_id'])
        for batch in batches:
            key = (batch['requested_by'], batch['batch'])
            batch['participants'] = participants[key]
            batch["assignments"] = assignments[key]
            batch["items"] = []
            batch["items_truncated"] = batch["tasks"] > 100
        return batches


def list_manual_batch(store: Store, principal: Principal, batch: str, page: int = 1, limit: int = 100, requested_by: str | None = None) -> dict:
    """Public batch details, identified by requester and batch key."""
    if not isinstance(batch, str) or not batch:
        raise IssueError("invalid", "batch is required")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1 \
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise IssueError("invalid", "page must be positive and limit must be 1..200")
    conn = store.reader()
    with db.snapshot(conn):
        if requested_by is None:
            owners = db.fetch_all(conn, 'retests.batch_owners',
                "SELECT DISTINCT requested_by FROM retest_tasks WHERE batch=? AND issue_id=''", (batch,))
            if len(owners) > 1:
                raise IssueError('invalid', 'requested_by is required for an ambiguous batch', 400)
            requested_by = owners[0][0] if owners else ''
        row = db.fetch_one(conn, 'retests.batch_summary',
            "SELECT requested_by,batch, MIN(created_at) AS created_at, COUNT(*) AS tasks, "
            "SUM(status IN ('pending','leased')) AS running, SUM(result='pass') AS passed, "
            "SUM(result='fail') AS failed, SUM(result='unknown') AS unknown, SUM(result='skip') AS skipped, "
            "SUM(result='invalid' OR status='invalid') AS invalid "
            ", SUM(status='cancelled') AS cancelled FROM retest_tasks WHERE requested_by=? AND batch=? GROUP BY batch", (requested_by, batch))
        if row is None:
            raise IssueError("not_found", "retest batch not found", 404)
        result = dict(row)
        pages = max(1, (result["tasks"] + limit - 1) // limit)
        page = min(page, pages)
        items = [dict(task) for task in db.fetch_all(conn, 'retests.batch_tasks',
            "SELECT t.task_id, c.case_key, c.case_source, c.external_ref, t.backends, t.npu_arch, t.status, t.result, t.detail, t.assigned_user "
            "FROM retest_tasks t JOIN cases c ON c.case_id=t.case_id "
            "WHERE t.requested_by=? AND t.batch=? ORDER BY t.task_id LIMIT ? OFFSET ?", (requested_by, batch, limit, (page - 1) * limit))]
        _retest_executions(conn, items)
        result.update(page=page, page_size=limit, pages=pages, items=items,
                      assignments=[dict(assignment) for assignment in db.fetch_all(conn, 'retests.task_assignments',
                          "SELECT assigned_user AS user_id, COUNT(*) AS tasks FROM retest_tasks "
                          "WHERE requested_by=? AND batch=? GROUP BY assigned_user ORDER BY assigned_user", (requested_by, batch))])
        return result
