"""Immutable issue analysis reports shared by manual edits and issue merges."""
import json
import uuid

from autofusex.server import db
from autofusex.server.auth import AuthError
from autofusex.server.issues import IssueError, idempotent
from autofusex.server.store import now_ms


def require_login(principal):
    if principal.anonymous:
        raise AuthError('login required')


def append_report(conn, issue_id, content, actor, operation_id, sources=()):
    if not isinstance(content, str) or not content.strip() or (not sources and len(content) > 1_000_000):
        raise IssueError('invalid', 'report must contain 1..1000000 characters')
    version = db.scalar(conn, 'issue_reports.next_version',
        'SELECT COALESCE(MAX(version),0)+1 FROM issue_report_versions WHERE issue_id=?', (issue_id,))
    cursor = conn.execute('INSERT INTO issue_report_versions(issue_id,version,content,source_report_ids,operation_id,actor,at) '
        'VALUES(?,?,?,?,?,?,?)', (issue_id, version, content, json.dumps(list(sources)), operation_id, actor, now_ms()))
    conn.execute('UPDATE issues SET current_report_id=?,updated_at=? WHERE issue_id=?',
                 (cursor.lastrowid, now_ms(), issue_id))
    return dict(report_id=cursor.lastrowid, version=version, issue_id=issue_id)


def edit(store, principal, issue_id, body):
    require_login(principal)
    body = dict(body)
    if not isinstance(body.get('content'), str) or len(body['content']) > 1_000_000:
        raise IssueError('invalid', 'report must contain 1..1000000 characters')
    request_key = body.pop('request_key', None)
    def action(conn):
        issue = db.fetch_one(conn, 'issue_reports.issue',
            'SELECT current_report_id,duplicate_of FROM issues WHERE issue_id=?', (issue_id,))
        if issue is None:
            raise IssueError('not_found', 'issue not found', 404)
        if issue['duplicate_of']:
            raise IssueError('conflict', 'edit the merge target report', 409)
        if 'expected_report_id' in body and body['expected_report_id'] != issue['current_report_id']:
            raise IssueError('conflict', 'report changed; reload before editing', 409)
        operation_id = uuid.uuid4().hex
        conn.execute('INSERT INTO issue_operations(operation_id,actor,kind,target_issue_id,at) VALUES(?,?,?,?,?)',
                     (operation_id, principal.user_id, 'report_edit', issue_id, now_ms()))
        result = append_report(conn, issue_id, body.get('content'), principal.user_id, operation_id,
                               [issue['current_report_id']] if issue['current_report_id'] else [])
        return dict(result, operation_id=operation_id)
    return idempotent(store, principal, 'report:' + issue_id, request_key, body, action)


def read(store, issue_id, *, before=None, limit=20):
    if not 1 <= limit <= 100:
        raise IssueError('invalid', 'invalid limit')
    conn = store.reader()
    with db.snapshot(conn):
        issue = db.fetch_one(conn, 'issue_reports.current',
            'SELECT current_report_id FROM issues WHERE issue_id=?', (issue_id,))
        if issue is None:
            raise IssueError('not_found', 'issue not found', 404)
        rows = db.fetch_all(conn, 'issue_reports.history',
            'SELECT * FROM issue_report_versions WHERE issue_id=? AND (? IS NULL OR version<?) '
            'ORDER BY version DESC LIMIT ?', (issue_id, before, before, limit + 1))
        reports = []
        for row in rows[:limit]:
            report = dict(row)
            report['source_report_ids'] = json.loads(report['source_report_ids'])
            reports.append(report)
        return dict(current_report_id=issue['current_report_id'], reports=reports,
                    next_cursor=reports[-1]['version'] if len(rows) > limit else None)
