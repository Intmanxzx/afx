"""Retry only abnormal tasks, retaining immutable candidate and runtime identity."""
from autofusex.server import db as read_db
import hashlib
import json
from autofusex.server.issues import IssueError, _set_status, event, idempotent
from autofusex.server.store import now_ms


def execution_key(environment):
    from autofusex.execution.environment import autofuse_mlir_sha256
    required = ('cann', 'autofuse_binary', 'torch_npu')
    if not all(environment.get(k) for k in required):
        return None
    fields = ('cann', 'autofuse_mlir_sha256', 'torch_npu', 'triton')
    values = {'cann': environment.get('cann'), 'autofuse_mlir_sha256': autofuse_mlir_sha256(environment),
              'torch_npu': environment.get('torch_npu'), 'triton': environment.get('triton')}
    if not values['autofuse_mlir_sha256']:
        return None
    return hashlib.sha256(json.dumps(values,
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def legacy_execution_key(environment):
    """Read pre-upgrade evidence; all newly recorded keys use execution_key."""
    required = ('torch', 'torch_npu', 'cann')
    if not all(environment.get(k) for k in required) or not execution_key(environment):
        return None
    fields = (*required, 'torch_npu_build', 'triton', 'autofuse_binary', 'codegen_binary',
              'compiler_flags', 'machine', 'python', 'device_model', 'installation_id')
    return hashlib.sha256(json.dumps({k: environment.get(k) for k in fields},
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def retry(store, principal, issue_id, body):
    ids, round_no = body.get('task_ids'), body.get('round_no')
    if not isinstance(ids, list) or not ids or len(ids) > 1000 or any(type(i) is not int or i <= 0 for i in ids) or type(round_no) is not int:
        raise IssueError('invalid', 'round_no and nonempty task_ids are required')
    ids = list(dict.fromkeys(ids))
    def action(conn):
        issue = read_db.fetch_one(conn, 'issue_retry.action.1', 'SELECT * FROM issues WHERE issue_id=?', (issue_id,))
        if issue is None:
            raise IssueError('not_found', 'issue not found', 404)
        users = body.get('user_ids')
        if users is not None:
            principal.require_admin()
            if not isinstance(users, list) or not users or any(not isinstance(u, str) for u in users):
                raise IssueError('invalid', 'user_ids must be a nonempty user list')
            users = list(dict.fromkeys(users))
        else:
            users = [principal.user_id]
        for user in users:
            if not read_db.fetch_one(conn, 'issue_retry.action.5', "SELECT 1 FROM users WHERE user_id=? AND status='active' AND role IN ('admin','developer')", (user,)):
                raise IssueError('invalid', 'inactive or unknown execution user: ' + user)
        if issue['round_no'] != round_no or issue['status'] in ('closed', 'resolved', 'summarizing'):
            raise IssueError('wrong_state', 'only the current unfinished issue round can be retried', 409)
        rnd = read_db.fetch_one(conn, 'issue_retry.action.2', 'SELECT * FROM issue_rounds WHERE issue_id=? AND round_no=?', (issue_id, round_no))
        if rnd is None or rnd['outcome'] == 'passed':
            raise IssueError('wrong_state', 'round cannot be retried', 409)
        for field in ('fix_version', 'fix_sha256'):
            if body.get(field) is not None and body[field] != rnd[field]:
                raise IssueError('candidate_changed', 'a changed candidate requires a new round', 409)
        rows = []
        for identity in ids:
            row = read_db.fetch_one(conn, 'issue_retry.action.3', 'SELECT * FROM retest_tasks WHERE task_id=? AND issue_id=? AND round_no=?', (identity, issue_id, round_no))
            if row is None or row['status'] not in ('done', 'invalid', 'cancelled') or row['result'] not in ('fail', 'invalid', 'unknown', None):
                raise IssueError('invalid', 'only abnormal terminal tasks from this round may be retried')
            if not row['execution_environment_key']:
                raise IssueError('environment_unknown', 'original execution environment is missing; start a new verification round', 409)
            saved = dict(row)
            saved['exec_ids'] = [r[0] for r in read_db.fetch_all(conn, 'issue_retry.action.4', 'SELECT exec_id FROM retest_task_execs WHERE task_id=?', (identity,))]
            rows.append(saved)
        for index, row in enumerate(rows):
            conn.execute("UPDATE retest_tasks SET status='pending',result=NULL,detail=NULL,client_id=NULL,lease_id=NULL,lease_expires_at=NULL,finished_at=NULL,attempts=0,retry_environment_key=execution_environment_key,assigned_user=? WHERE task_id=?", (users[index % len(users)], row['task_id']))
            conn.execute('DELETE FROM retest_task_execs WHERE task_id=?', (row['task_id'],))
        conn.execute("UPDATE issue_rounds SET outcome=NULL,finished_at=NULL,pass_count=(SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? AND result='pass'),fail_count=(SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? AND result='fail'),invalid_count=(SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? AND result IN ('invalid','unknown')) WHERE issue_id=? AND round_no=?", (issue_id, round_no)*4)
        _set_status(conn, issue, 'verifying' if rnd['kind'] == 'verify' else 'regressing', principal.user_id,
                    'retry_tasks', json.dumps({'round_no': round_no, 'previous_tasks': rows, 'user_ids': users}))
        return dict(issue_id=issue_id, round_no=round_no, task_ids=ids, user_ids=users, state='pending')
    return idempotent(store, principal, 'verify-retry:'+issue_id, body.pop('request_key', None), body, action)



def cancel(store, principal, issue_id, body):
    """Cancel queued round tasks; a retried task falls back to its previous verdict.

    Cancelled targets never let the round pass: a round that lost tasks is
    settled as invalid unless it already has failures.
    """
    principal.require_write()
    ids, round_no = body.get('task_ids'), body.get('round_no')
    if not isinstance(ids, list) or not ids or len(ids) > 1000 or any(type(i) is not int or i <= 0 for i in ids) or type(round_no) is not int:
        raise IssueError('invalid', 'round_no and nonempty task_ids are required')
    ids = list(dict.fromkeys(ids))

    def action(conn):
        issue = read_db.fetch_one(conn, 'issue_cancel.action.1', 'SELECT * FROM issues WHERE issue_id=?', (issue_id,))
        if issue is None:
            raise IssueError('not_found', 'issue not found', 404)
        if principal.role != 'admin' and issue['owner_user'] != principal.user_id:
            raise IssueError('forbidden', 'only the issue owner or an administrator can cancel round tasks', 403)
        rnd = read_db.fetch_one(conn, 'issue_cancel.action.2', 'SELECT * FROM issue_rounds WHERE issue_id=? AND round_no=?', (issue_id, round_no))
        if rnd is None or issue['round_no'] != round_no or issue['status'] in ('closed', 'resolved', 'summarizing') or rnd['outcome'] == 'passed':
            raise IssueError('wrong_state', 'only the current unfinished issue round can be cancelled', 409)
        rows = []
        for identity in ids:
            row = read_db.fetch_one(conn, 'issue_cancel.action.3', 'SELECT * FROM retest_tasks WHERE task_id=? AND issue_id=? AND round_no=?', (identity, issue_id, round_no))
            if row is None or row['status'] not in ('pending', 'leased'):
                raise IssueError('invalid', 'only queued tasks from this round may be cancelled')
            rows.append(dict(row))
        previous = {}
        for ev in read_db.fetch_all(conn, 'issue_cancel.action.4',
                "SELECT detail FROM issue_events WHERE issue_id=? AND kind='retry_tasks' ORDER BY event_id", (issue_id,)):
            try:
                for saved in json.loads(ev['detail'] or '{}').get('previous_tasks', []):
                    previous[saved['task_id']] = saved
            except (TypeError, ValueError, KeyError):
                continue
        role = 'affected' if rnd['kind'] == 'verify' else 'regression'
        reverted = cancelled = 0
        for row in rows:
            saved = previous.get(row['task_id']) if row['retry_environment_key'] else None
            if saved:
                conn.execute("UPDATE retest_tasks SET status=?,result=?,detail=?,finished_at=?,client_id=?,lease_id=?,lease_expires_at=?,"
                             "attempts=?,assigned_user=?,retry_environment_key=NULL,execution_environment_key=?,coverage_environment_key=? WHERE task_id=?",
                             (saved['status'], saved['result'], saved['detail'], saved['finished_at'], saved['client_id'], saved['lease_id'],
                              saved['lease_expires_at'], saved['attempts'], saved['assigned_user'], saved['execution_environment_key'],
                              saved['coverage_environment_key'], row['task_id']))
                conn.executemany('INSERT OR IGNORE INTO retest_task_execs VALUES(?,?)', [(row['task_id'], e) for e in saved.get('exec_ids', [])])
                conn.execute("UPDATE issue_cases SET result=? WHERE issue_id=? AND role=? AND case_id=? AND npu_arch=? AND backend=? AND round_no=?",
                             (saved['result'], issue_id, role, row['case_id'], row['npu_arch'], row['required_backend'], round_no))
                reverted += 1
            else:
                conn.execute("UPDATE retest_tasks SET status='cancelled',result=NULL,detail=?,finished_at=?,lease_id=NULL,lease_expires_at=NULL "
                             "WHERE task_id=?", (f'cancelled by {principal.user_id}', now_ms(), row['task_id']))
                cancelled += 1
        event(conn, issue_id, principal.user_id, 'cancel_tasks', None, None,
              json.dumps(dict(round_no=round_no, task_ids=ids, reverted=reverted, cancelled=cancelled)))
        from autofusex.server.retests import _maybe_finish
        _maybe_finish(conn, issue_id, round_no)
        return dict(issue_id=issue_id, round_no=round_no, task_ids=ids, reverted=reverted, cancelled=cancelled)
    return idempotent(store, principal, f'round-cancel:{issue_id}', body.pop('request_key', None), body, action)
