"""Verify refresh on a private restored database, including repeatability."""
import argparse
import hashlib
import json

from autofusex.server.issue_comparison_refresh import refresh
from autofusex.server.store import Store

PROTECTED = ('users', 'tokens', 'executions', 'issue_rounds', 'retest_tasks',
             'retest_task_execs', 'issue_round_users', 'knowledge_links')


def digest_table(conn, table):
    digest = hashlib.sha256()
    count = 0
    for row in conn.execute('SELECT * FROM ' + table + ' ORDER BY 1,2'):
        digest.update(repr(tuple(row)).encode())
        count += 1
    return dict(count=count, sha256=digest.hexdigest())


def audit(path, *, repeat=True):
    store = Store(path)
    conn = store.reader()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    # issue_signature is derived; raw execution evidence is checked separately.
    protected = [name for name in PROTECTED if name in tables and name != 'executions']
    before = {name: digest_table(conn, name) for name in protected}
    raw_columns = [r[1] for r in conn.execute('PRAGMA table_info(executions)') if r[1] != 'issue_signature']
    def executions():
        digest = hashlib.sha256()
        count = 0
        for row in conn.execute('SELECT ' + ','.join(raw_columns) + ' FROM executions ORDER BY exec_id'):
            digest.update(repr(tuple(row)).encode()); count += 1
        return dict(count=count, sha256=digest.hexdigest())
    before['executions'] = executions()
    protected_issues = list(map(tuple, conn.execute(
        'SELECT issue_id,status,owner_user,agent_id,lease_id,lease_expires_at,fix_version,'
        'fix_sha256,fix_ref,knowledge_id,round_no,frozen_at FROM issues ORDER BY issue_id')))
    content_before = digest_table(conn, 'content.contents')
    first = refresh(store, apply=True, progress=lambda n, total: print(json.dumps(dict(scanned=n,total=total)), flush=True))
    after = {name: digest_table(conn, name) for name in protected}
    after['executions'] = executions()
    if before != after:
        raise AssertionError({name: (before[name], after[name]) for name in before if before[name] != after[name]})
    issue_ids = {r[0] for r in protected_issues}
    protected_after = [tuple(r) for r in conn.execute(
        'SELECT issue_id,status,owner_user,agent_id,lease_id,lease_expires_at,fix_version,'
        'fix_sha256,fix_ref,knowledge_id,round_no,frozen_at FROM issues ORDER BY issue_id') if r[0] in issue_ids]
    assert protected_after == protected_issues, 'existing issue lifecycle changed'
    assert digest_table(conn, 'content.contents') == content_before, 'content changed'
    second = refresh(store, apply=True) if repeat else None
    if repeat:
        assert not second['new_issues'] and second['moved'] == 0, second
    assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    return dict(first=first, second=second, preserved=before, content=content_before,
                protected_issues=len(protected_issues), integrity='ok')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir')
    parser.add_argument('--single-pass', action='store_true',
                        help='Skip repeatability replay after it has passed on a restored snapshot')
    args = parser.parse_args()
    print(json.dumps(audit(args.data_dir, repeat=not args.single_pass), ensure_ascii=False))
