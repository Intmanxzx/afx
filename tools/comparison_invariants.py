"""Read-only semantic checks for current comparison evidence and issue scopes."""
import argparse
import json

from autofusex.server import comparisons, issues
from autofusex.server.issue_pairs import scope_for
from autofusex.server.store import Store


def check(path):
    store = Store.open_readonly(path)
    conn = store.reader()
    cfg = issues.config(conn)
    errors = []
    count = 0
    for row in conn.execute('SELECT * FROM case_comparisons'):
        count += 1
        heads = comparisons.current_heads(conn, row['case_id'], row['npu_arch'])
        expected = comparisons.classify(heads.get('af-legacy'), heads.get('af-mlir'),
                                        heads.get(cfg['anchor']), cfg['slowdown'])
        actual = tuple(row[k] for k in ('function_tag', 'accuracy_tag', 'performance_tag'))
        evidence = tuple(heads[b]['exec_id'] if b in heads else None
                         for b in ('af-legacy', 'af-mlir', cfg['anchor']))
        saved = tuple(row[k] for k in ('legacy_exec_id', 'mlir_exec_id', 'anchor_exec_id'))
        if actual != expected or saved != evidence:
            errors.append(dict(case_id=row['case_id'], arch=row['npu_arch'], reason='comparison mismatch'))
    members = 0
    for row in conn.execute('SELECT e.*,i.issue_id,i.comparison_scope FROM issue_current ic '
                            'JOIN issues i USING(issue_id) JOIN executions e ON e.exec_id=ic.exec_id'):
        members += 1
        if scope_for(conn, row) != row['comparison_scope']:
            errors.append(dict(case_id=row['case_id'], issue_id=row['issue_id'], reason='scope mismatch'))
    missing = conn.execute('SELECT COUNT(*) FROM (SELECT DISTINCT case_id,npu_arch FROM execution_heads '
                           'EXCEPT SELECT case_id,npu_arch FROM case_comparisons)').fetchone()[0]
    report = dict(comparisons=count, current_members=members, missing_comparisons=missing,
                  errors=errors[:50], error_count=len(errors))
    if errors or missing:
        raise AssertionError(report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir')
    args = parser.parse_args()
    print(json.dumps(check(args.data_dir)))
