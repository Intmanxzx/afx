"""Explicit user-directed membership changes; automatic clustering stays separate."""
import uuid

from autofusex.server import db, issue_reports, issues
from autofusex.server.store import now_ms

TYPES = {'F', 'A', 'P', 'MF', 'MA', 'MP', 'HF', 'HA', 'HP'}
DIMENSIONS = {'F': 'function', 'A': 'accuracy', 'P': 'performance'}


def assign(store, principal, case_id, body):
    issue_reports.require_login(principal)
    body = dict(body)
    request_key = body.pop('request_key', None)

    def action(conn):
        case = db.fetch_one(conn, 'issue_assignment.case', 'SELECT * FROM cases WHERE case_id=?', (case_id,))
        if case is None:
            raise issues.IssueError('not_found', 'case not found', 404)
        members = db.fetch_all(conn, 'issue_assignment.members',
            'SELECT * FROM issue_current WHERE case_id=? ORDER BY backend,npu_arch', (case_id,))
        if not members:
            raise issues.IssueError('conflict', 'case has no current issue membership', 409)
        if body.get('expected_issue_ids') is not None and set(body['expected_issue_ids']) != {r['issue_id'] for r in members}:
            raise issues.IssueError('conflict', 'case membership changed; reload before moving', 409)
        target_id = body.get('target_issue_id')
        operation_id = uuid.uuid4().hex
        stamp = now_ms()
        if target_id:
            if body.get('issue_type') or body.get('report'):
                raise issues.IssueError('invalid', 'existing target determines type and report')
            target = db.fetch_one(conn, 'issue_assignment.target', 'SELECT * FROM issues WHERE issue_id=?', (target_id,))
            if target is None:
                raise issues.IssueError('not_found', 'target issue not found', 404)
            if target['duplicate_of']:
                raise issues.IssueError('conflict', 'target issue has been merged', 409)
        else:
            kind = body.get('issue_type')
            if kind not in TYPES:
                raise issues.IssueError('invalid', 'issue_type is required to create an issue')
            report = body.get('report')
            if kind.startswith('H') and (not isinstance(report, str) or not report.strip()):
                raise issues.IssueError('invalid', 'a difficult issue requires an analysis report')
            title = body.get('title')
            if not isinstance(title, str) or not title.strip() or len(title) > 300:
                raise issues.IssueError('invalid', 'new issue title must contain 1..300 characters')
            cursor = conn.execute("INSERT INTO issues(issue_id,dimension,backend,signature,category,title,log_summary,status,"
                "first_seen_at,last_seen_at,updated_at,issue_type,comparison_scope) VALUES(?,?,?,?,?,?,?,'open',?,?,?,?,?)",
                ('pending-' + operation_id, DIMENSIONS[kind[-1]], members[0]['backend'], uuid.uuid4().bytes,
                 'manual', title, title, stamp, stamp, stamp, kind, 'mlir' if kind.startswith('M') else 'general'))
            target_id = kind + str(cursor.lastrowid)
            conn.execute('UPDATE issues SET issue_id=?,pair_no=? WHERE issue_no=?', (target_id, cursor.lastrowid, cursor.lastrowid))
        conn.execute('INSERT INTO issue_operations(operation_id,actor,kind,target_issue_id,reason,at) VALUES(?,?,?,?,?,?)',
                     (operation_id, principal.user_id, 'case_move', target_id, body.get('reason', ''), stamp))
        if not body.get('target_issue_id') and body.get('report'):
            issue_reports.append_report(conn, target_id, body['report'], principal.user_id, operation_id)
        changed = 0
        for member in members:
            conn.execute('INSERT INTO issue_manual_assignments VALUES(?,?,?,?,?) '
                         'ON CONFLICT(case_id,backend,npu_arch) DO UPDATE SET exec_id=excluded.exec_id,issue_id=excluded.issue_id',
                         (case_id, member['backend'], member['npu_arch'], member['exec_id'], target_id))
            if member['issue_id'] == target_id:
                continue
            conn.execute("INSERT INTO issue_cases(issue_id,case_id,role,npu_arch,backend,case_revision,first_exec_id,last_exec_id,added_at) "
                "VALUES(?,?,'affected',?,?,?,?,?,?) ON CONFLICT(issue_id,role,case_id,npu_arch,backend) "
                "DO UPDATE SET case_revision=excluded.case_revision,last_exec_id=excluded.last_exec_id,stale=0", (target_id, case_id, member['npu_arch'], member['backend'],
                  case['case_revision'], member['exec_id'], member['exec_id'], stamp))
            conn.execute('UPDATE issue_current SET issue_id=? WHERE case_id=? AND backend=? AND npu_arch=?',
                         (target_id, case_id, member['backend'], member['npu_arch']))
            conn.execute('INSERT INTO issue_movements(operation_id,case_id,backend,npu_arch,from_issue_id,to_issue_id,exec_id,actor,source,at) '
                'VALUES(?,?,?,?,?,?,?,?,?,?)', (operation_id, case_id, member['backend'], member['npu_arch'], member['issue_id'],
                  target_id, member['exec_id'], principal.user_id, 'manual', stamp))
            changed += 1
        for identity in {m['issue_id'] for m in members} | {target_id}:
            conn.execute("UPDATE issues SET membership_status=CASE WHEN duplicate_of IS NOT NULL THEN 'merged' "
                "WHEN EXISTS(SELECT 1 FROM issue_current WHERE issue_id=?) THEN 'active' ELSE 'empty' END, "
                "case_count=(SELECT COUNT(DISTINCT case_id) FROM issue_cases WHERE issue_id=? AND role='affected'),updated_at=? WHERE issue_id=?",
                (identity, identity, stamp, identity))
        for identity in {m['issue_id'] for m in members} - {target_id}:
            issues.close_unclaimed_empty(conn, identity)
        return dict(case_id=case_id, issue_id=target_id, operation_id=operation_id, moved_memberships=changed)
    return issues.idempotent(store, principal, 'assign:' + str(case_id), request_key, body, action)


def history(store, *, case_id=None, issue_id=None, before=None, limit=20):
    if (case_id is None) == (issue_id is None) or not 1 <= limit <= 100:
        raise issues.IssueError('invalid', 'specify one case or issue and a valid limit')
    predicate, args = ('m.case_id=?', [case_id]) if case_id is not None else (
        '(m.from_issue_id=? OR m.to_issue_id=?)', [issue_id, issue_id])
    rows = db.fetch_all(store.reader(), 'issue_assignment.history',
        'SELECT m.*,o.reason FROM issue_movements m LEFT JOIN issue_operations o USING(operation_id) '
        f'WHERE {predicate} AND (? IS NULL OR m.movement_id<?) ORDER BY m.movement_id DESC LIMIT ?',
        [*args, before, before, limit + 1])
    return dict(movements=[dict(row) for row in rows[:limit]],
                next_cursor=rows[limit-1]['movement_id'] if len(rows) > limit else None)


def operations(store, issue_id, *, before=None, limit=20):
    if not 1 <= limit <= 100:
        raise issues.IssueError('invalid', 'invalid limit')
    rows = db.fetch_all(store.reader(), 'issue_assignment.operations',
        'SELECT rowid AS sequence,* FROM issue_operations WHERE (source_issue_id=? OR target_issue_id=?) '
        'AND (? IS NULL OR rowid<?) ORDER BY rowid DESC LIMIT ?',
        (issue_id, issue_id, before, before, limit + 1))
    return dict(operations=[dict(row) for row in rows[:limit]],
                next_cursor=rows[limit-1]['sequence'] if len(rows) > limit else None)
