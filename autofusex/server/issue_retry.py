"""Retry only abnormal tasks, retaining immutable candidate and runtime identity."""
from autofusex.server import db as read_db
import hashlib
import json
from autofusex.server.issues import IssueError, _set_status, idempotent


def execution_key(environment):
    required = ('cann', 'autofuse_binary', 'torch_npu')
    if not all(environment.get(k) for k in required):
        return None
    fields = (*required, 'triton')
    return hashlib.sha256(json.dumps({k: environment.get(k) for k in fields},
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def legacy_execution_key(environment):
    """Read pre-upgrade evidence; all newly recorded keys use execution_key."""
    required = ('torch', 'torch_npu', 'cann')
    if not all(environment.get(k) for k in required) or not execution_key(environment):
        return None
    fields = (*required, 'torch_npu_build', 'triton', 'autofuse_binary',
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

