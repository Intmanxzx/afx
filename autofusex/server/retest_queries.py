"""Read models for retests, using the shared DB execution policy.

Lifecycle mutations remain in the business module. Public wrappers preserve
existing callers, including reads within an active write transaction.
"""
from __future__ import annotations

from autofusex.server import db
from autofusex.server.auth import Principal
from autofusex.server.case_result_order import case_result_rank
from autofusex.server.store import Store
from autofusex.server.issues import IssueError


def _round_tasks(conn, issue_id: str, round_no: int, limit: int | None = None,
                 offset: int = 0) -> list:
    from autofusex.server import environment_wait
    sql = (
        "SELECT t.task_id, t.case_id, tr.target_issue_id, c.case_key, c.case_source, c.external_ref, t.npu_arch, t.required_backend AS backend, t.status, t.result, t.detail, t.attempts, t.finished_at, "
        "COALESCE(t.assigned_user,e.user_id) AS assigned_user, t.retry_environment_key, t.issue_id, t.round_no, "
        "e.exec_uuid, e.function_status, e.fail_stage, e.accuracy_status, e.accuracy_ref, e.invalid_reason "
        "FROM retest_tasks t JOIN cases c ON c.case_id=t.case_id LEFT JOIN round_transfers tr USING(task_id) "
        "LEFT JOIN executions e ON e.exec_id=(SELECT x.exec_id FROM retest_task_execs x "
        "JOIN executions result ON result.exec_id=x.exec_id "
        "WHERE x.task_id=t.task_id AND result.backend=t.required_backend ORDER BY x.exec_id DESC LIMIT 1) "
        "WHERE t.issue_id=? AND t.round_no=? "
        f"ORDER BY {case_result_rank('t.result', status='t.status')}, t.task_id")
    params = [issue_id, round_no]
    if limit is not None:
        sql += " LIMIT ? OFFSET ?"
        params.extend((limit, offset))
    tasks = [dict(row) for row in db.fetch_all(conn, 'retests.round_tasks', sql, tuple(params))]
    return environment_wait.annotate(conn, tasks)


def round_tasks(store: Store, issue_id: str, round_no: int) -> list:
    """Return the legacy unpaginated round-task list."""
    return _round_tasks(store.reader(), issue_id, round_no)


def round_task_page(store: Store, issue_id: str, round_no: int, page: int = 1,
                    limit: int = 20) -> dict:
    """Return one server-side page of round tasks for the issue detail drawer."""
    if isinstance(page, bool) or not isinstance(page, int) or page < 1 \
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise IssueError('invalid', 'page must be positive and limit must be 1..200')
    conn = store.reader()
    with db.snapshot(conn):
        total = db.fetch_one(conn, 'retests.round_tasks_count',
            "SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=?",
            (issue_id, round_no))[0]
        total_pages = (total + limit - 1) // limit
        page = min(page, total_pages) if total_pages else 1
        tasks = _round_tasks(conn, issue_id, round_no, limit=limit, offset=(page - 1) * limit)
    return dict(tasks=tasks, page=page, page_size=limit, total=total, total_pages=total_pages)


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
        f"SELECT x.task_id, e.exec_uuid, e.backend, e.function_status, e.fail_stage, "
        "e.accuracy_status, e.accuracy_ref, e.invalid_reason FROM retest_task_execs x "
        f"JOIN executions e ON e.exec_id=x.exec_id WHERE x.task_id IN ({marks}) "
        "ORDER BY x.task_id, e.exec_id", tuple(by_task)):
        task = by_task[row["task_id"]]
        task["executions"].append({"exec_uuid": row["exec_uuid"], "backend": row["backend"]})
        if row["backend"] == task["backend"]:
            task.update({key: row[key] for key in ('function_status', 'fail_stage', 'accuracy_status', 'accuracy_ref', 'invalid_reason')})


def list_manual(store: Store, principal: Principal, limit: int = 50) -> list:
    """Return compact batch summaries; task details are fetched per expanded batch."""
    conn = store.reader()
    with db.snapshot(conn):
        batches = [dict(r) for r in db.fetch_all(conn, 'retests.batches',
            "SELECT requested_by, batch, MIN(created_at) AS created_at, MIN(task_id) AS first_task, COUNT(*) AS tasks, "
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
            batch.update(waiting_environment=0, kind='manual', round_no=None, issue_id=None, round_kind=None, issue_status=None)
        rounds = issue_rounds(conn, limit)
        return sorted([*batches, *rounds], key=lambda row: -row.pop('first_task'))[:limit]


def issue_rounds(conn, limit: int) -> list:
    """Verify/regression rounds as retest records, one entry per issue round."""
    from autofusex.server import environment_wait
    rounds = [dict(r) for r in db.fetch_all(conn, 'retests.issue_rounds',
        "SELECT t.issue_id, t.round_no, r.kind AS round_kind, i.owner_user, i.status AS issue_status, i.title, "
        "MIN(t.created_at) AS created_at, MIN(t.task_id) AS first_task, COUNT(*) AS tasks, "
        "SUM(t.status IN ('pending','leased')) AS running, SUM(t.result='pass') AS passed, SUM(t.result='fail') AS failed, "
        "SUM(t.result='unknown') AS unknown, SUM(t.result='skip') AS skipped, "
        "SUM(t.result='invalid' OR t.status='invalid') AS invalid, SUM(t.status='cancelled') AS cancelled "
        "FROM retest_tasks t INDEXED BY retest_tasks_round JOIN issues i USING(issue_id) "
        "LEFT JOIN issue_rounds r ON r.issue_id=t.issue_id AND r.round_no=t.round_no "
        "WHERE t.issue_id<>'' GROUP BY t.issue_id, t.round_no ORDER BY MIN(t.task_id) DESC LIMIT ?", (limit,))]
    if not rounds:
        return rounds
    keys = [(r['issue_id'], r['round_no']) for r in rounds]
    flat = [v for key in keys for v in key]
    values = ','.join('(?,?)' for _ in keys)
    users = {key: [] for key in keys}
    assignments = {key: [] for key in keys}
    for row in db.fetch_all(conn, 'retests.issue_round_users',
        f"SELECT issue_id, round_no, user_id FROM issue_round_users WHERE (issue_id, round_no) IN (VALUES {values}) ORDER BY user_id", flat):
        users[(row['issue_id'], row['round_no'])].append(row['user_id'])
    for row in db.fetch_all(conn, 'retests.issue_round_assignments',
        f"SELECT issue_id, round_no, assigned_user AS user_id, COUNT(*) AS tasks FROM retest_tasks INDEXED BY retest_tasks_round "
        f"WHERE (issue_id, round_no) IN (VALUES {values}) GROUP BY issue_id, round_no, assigned_user ORDER BY assigned_user", flat):
        assignments[(row['issue_id'], row['round_no'])].append(dict(row))
    waiting = [dict(r) for r in db.fetch_all(conn, 'retests.issue_round_waiting',
        f"SELECT t.task_id, t.issue_id, t.round_no, t.status, t.assigned_user, t.retry_environment_key FROM retest_tasks t INDEXED BY retest_tasks_round "
        f"WHERE (t.issue_id, t.round_no) IN (VALUES {values}) "
        "AND t.status IN ('pending','leased') AND t.retry_environment_key IS NOT NULL", flat)]
    environment_wait.annotate(conn, waiting)
    for rnd in rounds:
        key = (rnd['issue_id'], rnd['round_no'])
        rnd.update(kind='issue', batch=None, requested_by=rnd['owner_user'], participants=users[key],
                   assignments=assignments[key], items=[], items_truncated=rnd['tasks'] > 100,
                   waiting_environment=sum(1 for t in waiting if (t['issue_id'], t['round_no']) == key and t['waiting_environment']))
    return rounds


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
            "SELECT t.task_id, c.case_key, c.case_source, c.external_ref, t.backends, t.required_backend AS backend, "
            "t.npu_arch, t.status, t.result, t.detail, t.assigned_user "
            "FROM retest_tasks t JOIN cases c ON c.case_id=t.case_id "
            f"WHERE t.requested_by=? AND t.batch=? ORDER BY {case_result_rank('t.result', status='t.status')}, "
            "t.task_id LIMIT ? OFFSET ?", (requested_by, batch, limit, (page - 1) * limit))]
        _retest_executions(conn, items)
        result.update(page=page, page_size=limit, pages=pages, items=items,
                      assignments=[dict(assignment) for assignment in db.fetch_all(conn, 'retests.task_assignments',
                          "SELECT assigned_user AS user_id, COUNT(*) AS tasks FROM retest_tasks "
                          "WHERE requested_by=? AND batch=? GROUP BY assigned_user ORDER BY assigned_user", (requested_by, batch))])
        return result
