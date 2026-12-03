"""Close untouched issues without current cases; default is rollback-only preview."""
import argparse
import json

from autofusex.server.issues import close_unclaimed_empty
from autofusex.server.store import Store, now_ms


def run(store, *, apply=False):
    with store.write() as conn:
        conn.execute('SAVEPOINT close_empty_issues')
        identities = close_unclaimed_empty(conn)
        report = dict(applied=apply, count=len(identities), issue_ids=identities)
        if apply:
            conn.execute('INSERT INTO audit_log(at,actor,action,detail) VALUES(?,?,?,?)',
                         (now_ms(), 'offline', 'issues.close_empty', json.dumps(report)))
        else:
            conn.execute('ROLLBACK TO close_empty_issues')
        conn.execute('RELEASE close_empty_issues')
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir')
    parser.add_argument('--offline', action='store_true', required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(Store(args.data_dir), apply=args.apply), ensure_ascii=False))
