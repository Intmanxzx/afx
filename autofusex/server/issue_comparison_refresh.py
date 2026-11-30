"""Transactional offline refresh of derived comparisons and current issue scope.

Uses the live transition entry point. Historical memberships, tasks, rounds,
leases and submitted fix evidence are retained, including frozen rounds.
"""
import json

from autofusex.server import issues
from autofusex.server.store import now_ms


def refresh(store, *, apply=False, progress=None):
    with store.write() as conn:
        conn.execute('SAVEPOINT comparison_refresh')
        before = dict(conn.execute('SELECT issue_id,issue_id FROM issues'))
        memberships = {tuple(r[:3]): r[3] for r in conn.execute(
            'SELECT case_id,backend,npu_arch,issue_id FROM issue_current')}
        cfg = issues.config(conn)
        # One transition per graph/chip reconciles all configured backend heads.
        heads = conn.execute('SELECT case_id,npu_arch,MAX(exec_id) AS exec_id '
                             'FROM execution_heads GROUP BY case_id,npu_arch').fetchall()
        for index, head in enumerate(heads, 1):
            issues.refresh_case_state(conn, head['case_id'], head['npu_arch'], cfg,
                                      preserve_evidence=True)
            if progress and index % 1000 == 0:
                progress(index, len(heads))
        # Set defaults only once; explicit manual treatment history wins.
        conn.execute("UPDATE issues SET treatment='low' WHERE comparison_scope='general' "
                     "AND treatment='normal' AND similar_to IS NULL AND NOT EXISTS "
                     "(SELECT 1 FROM issue_events e WHERE e.issue_id=issues.issue_id "
                     "AND e.kind='treatment_changed')")
        after = {tuple(r[:3]): r[3] for r in conn.execute(
            'SELECT case_id,backend,npu_arch,issue_id FROM issue_current')}
        report = dict(applied=apply, cohorts=len(heads),
                      moved=sum(memberships.get(k) != v for k, v in after.items()),
                      new_issues=[r[0] for r in conn.execute('SELECT issue_id FROM issues') if r[0] not in before],
                      comparison_counts=[dict(r) for r in conn.execute(
                          'SELECT function_tag,accuracy_tag,performance_tag,COUNT(*) AS count '
                          'FROM case_comparisons GROUP BY 1,2,3')])
        if apply:
            conn.execute('INSERT INTO audit_log(at,actor,action,detail) VALUES(?,?,?,?)',
                         (now_ms(), 'offline', 'issues.comparison_refresh', json.dumps(report)))
        else:
            conn.execute('ROLLBACK TO comparison_refresh')
        conn.execute('RELEASE comparison_refresh')
        return report
