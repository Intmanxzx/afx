"""Report retried tasks whose pinned ("original") environment no online client provides.

Retry pins retry_environment_key so the abnormal case is observed again in the
same environment. When every eligible client has moved on (a package upgrade
changes the key), the claim query can never match; these helpers make that state
visible instead of leaving the task looking like an ordinary pending one.
"""
import json

from autofusex.server import db
from autofusex.server.store import now_ms

ONLINE_MS = 5 * 60_000
DIFF_FIELDS = ('cann', 'autofuse_binary', 'codegen_binary', 'torch_npu', 'torch', 'triton', 'python', 'machine', 'device_name')


def client_matches(client, key):
    return key is not None and key in (client['execution_environment_key'], client['legacy_environment_key'])


def blocked_count(conn, user_id, client):
    """Pending pinned tasks this user's other clients may still run but this client cannot."""
    if not client['execution_environment_key'] and not client['legacy_environment_key']:
        return 0
    rows = db.fetch_all(conn, 'environment_wait.blocked',
        "SELECT t.retry_environment_key, COUNT(*) AS n FROM retest_tasks t WHERE t.status='pending' "
        "AND t.retry_environment_key IS NOT NULL AND (t.assigned_user=? OR (t.assigned_user IS NULL AND EXISTS("
        "SELECT 1 FROM issue_round_users u WHERE u.issue_id=t.issue_id AND u.round_no=t.round_no AND u.user_id=?))) "
        "GROUP BY t.retry_environment_key", (user_id, user_id))
    return sum(r['n'] for r in rows if not client_matches(client, r['retry_environment_key']))


def annotate(conn, tasks):
    """Add waiting_environment / environment_clients / environment_diff in place."""
    pending = [t for t in tasks if t['status'] in ('pending', 'leased') and t.get('retry_environment_key')]
    for task in tasks:
        task.setdefault('waiting_environment', False)
    if not pending:
        return tasks
    now, cache = now_ms(), {}

    def clients(user_id):
        if user_id not in cache:
            cache[user_id] = [dict(r) for r in db.fetch_all(conn, 'environment_wait.clients',
                "SELECT client_id, display_name, COALESCE(last_heartbeat_at, last_seen_at) AS last_heartbeat_at, execution_environment_key, "
                "legacy_environment_key, execution_environment FROM clients "
                "WHERE user_id=? AND deleted_at IS NULL ORDER BY client_id", (user_id,))]
        return cache[user_id]

    for task in pending:
        users = [task['assigned_user']] if task['assigned_user'] else [
            r[0] for r in db.fetch_all(conn, 'environment_wait.round_users',
                "SELECT user_id FROM issue_round_users WHERE issue_id=? AND round_no=? ORDER BY user_id",
                (task['issue_id'], task['round_no']))]
        online = [c for user in users for c in clients(user)
                  if c['last_heartbeat_at'] is not None and now - c['last_heartbeat_at'] <= ONLINE_MS]
        task['environment_clients'] = [dict(client_id=c['client_id'], name=c['display_name'],
            environment_key=(c['execution_environment_key'] or '')[:12]) for c in online[:4]]
        if not online or any(client_matches(c, task['retry_environment_key']) for c in online):
            continue
        task['waiting_environment'] = True
        original = db.fetch_one(conn, 'environment_wait.original',
            "SELECT environment FROM coverage_observations WHERE task_id=?", (task['task_id'],))
        current = next((c['execution_environment'] for c in online if c['execution_environment']), None)
        try:
            before = json.loads(original['environment']) if original and original['environment'] else {}
            after = json.loads(current) if current else {}
        except (TypeError, ValueError):
            before, after = {}, {}
        diff = [dict(field=k, original=str(before.get(k)), current=str(after.get(k)))
                for k in DIFF_FIELDS if before and after and before.get(k) != after.get(k)]
        if diff:
            task['environment_diff'] = diff
    return tasks
