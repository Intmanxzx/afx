"""Nightly/mainline regression runs for issue-associated test-dev cases."""
from __future__ import annotations

import json
import time

from autofusex.server import db as read_db
from autofusex.server.auth import Principal
from autofusex.server.issues import IssueError
from autofusex.server.store import Store, now_ms


def _client_by_machine(conn, machine_id):
    row = read_db.fetch_one(conn, 'mainline.client',
        "SELECT client_id, machine_id, display_name, user_id FROM clients WHERE machine_id=? AND deleted_at IS NULL ORDER BY client_id DESC LIMIT 1",
        (machine_id,))
    if row is None:
        raise IssueError('not_found', 'client not found', 404)
    return row


def _issue_ids(value):
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > 10000 or not all(isinstance(item, str) and item for item in value):
        raise IssueError('invalid', 'issue_ids must be a list of issue ids')
    return list(dict.fromkeys(value))


def create_run(store: Store, principal: Principal, body: dict):
    principal.require_write()
    machine_id = body.get('machine_id')
    if not isinstance(machine_id, str) or not 1 <= len(machine_id) <= 128:
        raise IssueError('invalid', 'machine_id is required')
    update_packages = bool(body.get('update_packages', True))
    issue_ids = _issue_ids(body.get('issue_ids'))
    label = body.get('label')
    if label is not None and (not isinstance(label, str) or len(label) > 80):
        raise IssueError('invalid', 'invalid label')
    stamp = now_ms()
    with store.write() as conn:
        client = _client_by_machine(conn, machine_id)
        cur = conn.execute(
            "INSERT INTO mainline_runs(machine_id,client_id,label,status,update_packages,issue_ids,started_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (machine_id, client['client_id'], (label or '').strip() or None,
             'pending_update' if update_packages else 'pending_dispatch', int(update_packages),
             json.dumps(issue_ids) if issue_ids is not None else None, stamp, stamp))
        run_id = cur.lastrowid
    if not update_packages:
        result = dispatch_run(store, principal, run_id, {'machine_id': machine_id})
        return dict(result, run_id=run_id)
    return {'run_id': run_id, 'status': 'pending_update'}


def create_for_clients(store: Store, principal: Principal, *, client_ids, issue_ids=None, label=None):
    principal.require_write()
    if not isinstance(client_ids, list) or not 1 <= len(client_ids) <= 200 \
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in client_ids):
        raise IssueError('invalid', 'client_ids must list 1..200 client ids')
    issue_ids = _issue_ids(issue_ids)
    runs = []
    with store.reader() as conn:
        for client_id in client_ids:
            row = conn.execute("SELECT client_id, machine_id FROM clients WHERE client_id=? AND deleted_at IS NULL",
                               (client_id,)).fetchone()
            if row is None:
                raise IssueError('not_found', f'unknown client: {client_id}', 404)
            runs.append((client_id, row['machine_id']))
    created = []
    for client_id, machine_id in runs:
        stamp = now_ms()
        with store.write() as conn:
            cur = conn.execute(
                "INSERT INTO mainline_runs(machine_id,client_id,label,status,update_packages,issue_ids,started_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (machine_id, client_id, (label or '').strip() or '全量回归',
                 'pending_update', 1, json.dumps(issue_ids) if issue_ids is not None else None, stamp, stamp))
            created.append(cur.lastrowid)
    return created


def pending_runs(store: Store, principal: Principal, *, machine_id: str):
    principal.require_write()
    if not isinstance(machine_id, str) or not 1 <= len(machine_id) <= 128:
        raise IssueError('invalid', 'machine_id is required')
    rows = read_db.fetch_all(store.reader(), 'mainline.pending',
        "SELECT run_id,machine_id,label,status,update_packages,issue_ids,started_at,updated_at "
        "FROM mainline_runs WHERE machine_id=? AND status='pending_update' ORDER BY run_id LIMIT 10",
        (machine_id,))
    runs = []
    for row in rows:
        item = dict(row)
        try:
            item['issue_ids'] = json.loads(item['issue_ids']) if item.get('issue_ids') else None
        except ValueError:
            item['issue_ids'] = None
        runs.append(item)
    return {'runs': runs}


def claim_run(store: Store, principal: Principal, run_id: int, body: dict):
    principal.require_write()
    machine_id = body.get('machine_id')
    stamp = now_ms()
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'mainline.claim',
            "SELECT run_id,machine_id,status,update_packages FROM mainline_runs WHERE run_id=?", (run_id,))
        if row is None:
            raise IssueError('not_found', 'mainline run not found', 404)
        if row['machine_id'] != machine_id:
            raise IssueError('forbidden', 'mainline run belongs to another client', 403)
        if row['status'] == 'pending_update':
            conn.execute("UPDATE mainline_runs SET status='updating', phase='updating', message='正在更新环境', updated_at=? WHERE run_id=?",
                         (stamp, run_id))
            row = dict(row, status='updating', phase='updating')
        return dict(row)


def update_progress(store: Store, principal: Principal, run_id: int, body: dict):
    principal.require_write()
    machine_id = body.get('machine_id')
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'mainline.progress',
            "SELECT run_id,machine_id,status FROM mainline_runs WHERE run_id=?", (run_id,))
        if row is None:
            raise IssueError('not_found', 'mainline run not found', 404)
        if row['machine_id'] != machine_id:
            raise IssueError('forbidden', 'mainline run belongs to another client', 403)
        phase = body.get('phase') or row['status']
        message = body.get('message')
        log_tail = body.get('log_tail')
        conn.execute("UPDATE mainline_runs SET phase=?, message=COALESCE(?,message), log_tail=COALESCE(?,log_tail), updated_at=? WHERE run_id=?",
                     (str(phase)[:64], str(message)[:2000] if message is not None else None,
                      str(log_tail)[-4000:] if log_tail is not None else None, now_ms(), run_id))
    return {'run_id': run_id}


def fail_run(store: Store, principal: Principal, run_id: int, body: dict):
    principal.require_write()
    machine_id = body.get('machine_id')
    error = body.get('error') or 'mainline regression failed'
    stamp = now_ms()
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'mainline.fail',
            "SELECT run_id,machine_id,status FROM mainline_runs WHERE run_id=?", (run_id,))
        if row is None:
            raise IssueError('not_found', 'mainline run not found', 404)
        if row['machine_id'] != machine_id:
            raise IssueError('forbidden', 'mainline run belongs to another client', 403)
        conn.execute("UPDATE mainline_runs SET status='failed', phase='failed', error=?, updated_at=?, finished_at=? WHERE run_id=?",
                     (str(error)[:2000], stamp, stamp, run_id))
    return {'run_id': run_id, 'status': 'failed'}


def dispatch_run(store: Store, principal: Principal, run_id: int, body: dict | None = None):
    principal.require_write()
    body = body or {}
    machine_id = body.get('machine_id')
    stamp = now_ms()
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'mainline.dispatch.run',
            "SELECT * FROM mainline_runs WHERE run_id=?", (run_id,))
        if row is None:
            raise IssueError('not_found', 'mainline run not found', 404)
        run = dict(row)
        if machine_id is not None and run['machine_id'] != machine_id:
            raise IssueError('forbidden', 'mainline run belongs to another client', 403)
        if run['status'] in ('running', 'done', 'failed'):
            return {'run_id': run_id, 'status': run['status'], 'task_count': 0}
        try:
            issue_ids = json.loads(run['issue_ids']) if run.get('issue_ids') else None
        except ValueError:
            issue_ids = None
        issue_where = ''
        args = []
        if issue_ids:
            issue_where = " AND i.issue_id IN (" + ','.join('?' for _ in issue_ids) + ")"
            args.extend(issue_ids)
        rows = read_db.fetch_all(conn, 'mainline.dispatch.cases',
            "SELECT DISTINCT i.issue_id, i.issue_no, i.title, c.case_key, tc.case_id AS testdev_case_id, "
            "tc.path, tc.source_commit, tc.framework "
            "FROM issues i JOIN issue_current ic ON ic.issue_id=i.issue_id "
            "JOIN cases c ON c.case_id=ic.case_id "
            "JOIN testdev_cases tc ON ('M:testdev:' || tc.case_id)=c.case_key "
            "WHERE COALESCE(i.membership_status,'active')<>'merged' AND tc.framework IN ('TF','PyTorch')"
            + issue_where + " ORDER BY i.issue_no, tc.case_id", args)
        cases = {}
        issue_cases = {}
        for row in rows:
            cases.setdefault(row['testdev_case_id'], row)
            issue_cases.setdefault(row['issue_id'], set()).add(row['testdev_case_id'])
        if not cases:
            conn.execute("UPDATE mainline_runs SET status='done', phase='done', message='无可执行的 testdev 用例', finished_at=?, updated_at=? WHERE run_id=?",
                         (stamp, stamp, run_id))
            return {'run_id': run_id, 'status': 'done', 'task_count': 0}
        label = run.get('label') or ('主线回归 ' + time.strftime('%Y-%m-%d', time.localtime(stamp / 1000)))
        cur = conn.execute(
            "INSERT INTO testdev_runs(status,created_by,created_at,label,environments,run_kind,source_run_ids) "
            "VALUES('pending','mainline',?,?,?,?,NULL)",
            (stamp, label[:80], json.dumps([run['machine_id']], ensure_ascii=False), 'mainline'))
        testdev_run_id = cur.lastrowid
        task_map = {}
        for case_id in sorted(cases):
            row = cases[case_id]
            cur = conn.execute(
                "INSERT INTO testdev_tasks(run_id,case_id,case_path,source_commit,framework,status,created_at) "
                "VALUES(?,?,?,?,?,'pending',?)",
                (testdev_run_id, case_id, row['path'], row['source_commit'], row['framework'], stamp))
            task_id = cur.lastrowid
            task_map[case_id] = task_id
            conn.execute("INSERT INTO mainline_tasks(mainline_run_id,testdev_task_id,testdev_case_id,case_key) VALUES(?,?,?,?)",
                         (run_id, task_id, case_id, row['case_key']))
        for issue_id, case_ids in issue_cases.items():
            for case_id in case_ids:
                conn.execute("INSERT OR IGNORE INTO mainline_issue_cases(mainline_run_id,issue_id,testdev_case_id) VALUES(?,?,?)",
                             (run_id, issue_id, case_id))
        conn.execute("UPDATE mainline_runs SET status='running', phase='running', testdev_run_id=?, total_issues=?, total_cases=?, updated_at=? WHERE run_id=?",
                     (testdev_run_id, len(issue_cases), len(cases), stamp, run_id))
        return {'run_id': run_id, 'status': 'running', 'task_count': len(cases), 'testdev_run_id': testdev_run_id}


def record_task_result(store: Store, task_id: int, result: str, failure_type: str | None, failure_reason: str | None):
    stamp = now_ms()
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'mainline.record_task',
            "SELECT mainline_run_id FROM mainline_tasks WHERE testdev_task_id=?", (task_id,))
        if row is None:
            return
        run_id = row['mainline_run_id']
        conn.execute("UPDATE mainline_tasks SET result=?, failure_type=?, failure_reason=?, finished_at=? WHERE testdev_task_id=?",
                     (result, failure_type, failure_reason, stamp, task_id))
        remaining = conn.execute(
            "SELECT COUNT(*) FROM mainline_tasks WHERE mainline_run_id=? AND result IS NULL", (run_id,)).fetchone()[0]
        if remaining == 0:
            _finalize(conn, run_id, stamp)


def _finalize(conn, run_id: int, stamp: int):
    issue_ids = [r[0] for r in conn.execute(
        "SELECT DISTINCT issue_id FROM mainline_issue_cases WHERE mainline_run_id=?", (run_id,)).fetchall()]
    for issue_id in issue_ids:
        rows = read_db.fetch_all(conn, 'mainline.finalize.issue',
            "SELECT mt.result, mt.failure_type, mt.failure_reason, mt.case_key "
            "FROM mainline_issue_cases mic JOIN mainline_tasks mt "
            "ON mt.mainline_run_id=mic.mainline_run_id AND mt.testdev_case_id=mic.testdev_case_id "
            "WHERE mic.mainline_run_id=? AND mic.issue_id=?", (run_id, issue_id))
        if not rows:
            continue
        passed = sum(1 for r in rows if r['result'] == 'pass')
        failed = sum(1 for r in rows if r['result'] is not None and r['result'] != 'pass')
        total = len(rows)
        status = 'pass' if total and failed == 0 and passed == total else 'fail'
        reasons = []
        for r in rows:
            if r['result'] is not None and r['result'] != 'pass':
                reason = (r['failure_reason'] or r['failure_type'] or '执行失败')
                reasons.append(f"{r['case_key']}: {reason}")
        reason_text = ' | '.join(dict.fromkeys(reasons))[:2000] or None
        conn.execute(
            "UPDATE issues SET mainline_status=?, mainline_run_id=?, mainline_at=?, mainline_passed_cases=?, "
            "mainline_failed_cases=?, mainline_failure_reason=? WHERE issue_id=?",
            (status, run_id, stamp, passed, failed, reason_text, issue_id))
    totals = read_db.fetch_one(conn, 'mainline.finalize.totals',
        "SELECT COUNT(*) AS total, "
        "COALESCE(SUM(CASE WHEN mainline_status='pass' THEN 1 ELSE 0 END),0) AS passed, "
        "COALESCE(SUM(CASE WHEN mainline_status='fail' THEN 1 ELSE 0 END),0) AS failed "
        "FROM issues WHERE mainline_run_id=?", (run_id,))
    cases = read_db.fetch_one(conn, 'mainline.finalize.cases',
        "SELECT COALESCE(SUM(CASE WHEN result='pass' THEN 1 ELSE 0 END),0) AS passed, "
        "COALESCE(SUM(CASE WHEN result IS NOT NULL AND result<>'pass' THEN 1 ELSE 0 END),0) AS failed "
        "FROM mainline_tasks WHERE mainline_run_id=?", (run_id,))
    conn.execute(
        "UPDATE mainline_runs SET status='done', phase='done', message='回归完成', total_issues=?, passed_issues=?, "
        "failed_issues=?, passed_cases=?, failed_cases=?, finished_at=?, updated_at=? WHERE run_id=?",
        (totals['total'], totals['passed'], totals['failed'], cases['passed'], cases['failed'], stamp, stamp, run_id))


def latest(store: Store, principal: Principal | None = None):
    conn = store.reader()
    row = read_db.fetch_one(conn, 'mainline.latest',
        "SELECT * FROM mainline_runs ORDER BY run_id DESC LIMIT 1")
    if row is None:
        return {'run': None, 'failures': []}
    run = dict(row)
    try:
        run['issue_ids'] = json.loads(run['issue_ids']) if run.get('issue_ids') else None
    except ValueError:
        run['issue_ids'] = None
    failures = [dict(r) for r in read_db.fetch_all(conn, 'mainline.latest.failures',
        "SELECT issue_id, title, dimension, mainline_status, mainline_at, mainline_passed_cases, "
        "mainline_failed_cases, mainline_failure_reason FROM issues "
        "WHERE mainline_run_id=? AND mainline_status='fail' ORDER BY issue_no", (run['run_id'],))]
    return {'run': run, 'failures': failures}
