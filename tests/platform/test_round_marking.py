import pytest

from autofusex.server import issue_assignment, issues, retests
from tests.platform.test_issues import FIX, INSTALLED, World, item


@pytest.mark.parametrize('kind', ['verify', 'regress'])
def test_mark_unowned_no_af_keeps_evidence_and_advances_round(tmp_path, kind):
    w = World(tmp_path)
    w.upload([item('marked-case-one', 1, status='compile_fail', summary='Schedule failed'),
              item('marked-case-two', 2, status='compile_fail', summary='Schedule failed')])
    issue = issues.list_issues(w.store)['issues'][0]['issue_id']
    lease = issues.claim(w.store, w.agent, dict(request_key=w.key(), issue_id=issue, agent_id='mark'))
    issues.verify(w.store, w.agent, issue, dict(FIX, request_key=w.key(), lease_id=lease['lease_id']))
    if kind == 'regress':
        with w.store.write() as conn:
            conn.execute("UPDATE issue_rounds SET kind='regress'")
            conn.execute("UPDATE issue_cases SET role='regression'")
    good, bad = w.claim_tasks()
    w.run_tasks([good], lambda _: 'pass')
    retests.complete(w.store, w.client, bad['task_id'], dict(request_key=w.key(), lease_id=bad['lease_id'],
                    installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
    assert w.issue(issue)['rounds'][0]['outcome'] == 'failed'
    rows = retests.round_tasks(w.store, issue, 1)
    task = next(row for row in rows if row['task_id'] == bad['task_id'])
    assert task['invalid_reason'] == 'no_autofuse_coverage' and not task['target_issue_id']
    body = dict(request_key=w.key(), issue_type='HF', title='无AF融合', report='人工确认',
                task_id=task['task_id'], npu_arch=task['npu_arch'], expected_issue_ids=[])
    moved = issue_assignment.assign(w.store, w.client, task['case_id'], body)
    assert issue_assignment.assign(w.store, w.client, task['case_id'], body) == moved
    assert w.issue(moved['issue_id'])['current_case_count'] == 1
    marked = next(r for r in retests.round_tasks(w.store, issue, 1) if r['task_id'] == bad['task_id'])
    assert (marked['result'], marked['target_issue_id'], marked['invalid_reason']) == ('skip', moved['issue_id'], 'no_autofuse_coverage')
    assert w.issue(issue)['rounds'][0]['outcome'] == 'passed'
    assert w.issue(issue)['rounds'][0]['pass_count'] == 1


def test_transferred_case_not_rescheduled_when_original_issue_reverified(tmp_path):
    w = World(tmp_path)
    w.upload([item('original-problem', 1, status='compile_fail', summary='Schedule failed')]
             + [item(f'passing-{n}-{b}', n, backend=b) for n in (2, 3) for b in ('af-legacy', 'af-mlir')])
    source = issues.list_issues(w.store)['issues'][0]['issue_id']
    issues.claim(w.store, w.agent, dict(request_key=w.key(), issue_id=source, agent_id='mark'))
    issues.verify(w.store, w.admin, source, dict(FIX, request_key=w.key()))
    w.run_tasks(w.claim_tasks(), lambda _: 'pass')
    good, bad = w.claim_tasks()
    w.run_tasks([good], lambda _: 'pass')
    w.run_tasks([bad], lambda _: 'compile_fail')
    task = next(t for t in retests.round_tasks(w.store, source, 2) if t['task_id'] == bad['task_id'])
    moved = issue_assignment.assign(w.store, w.client, task['case_id'], dict(request_key=w.key(),
        task_id=task['task_id'], npu_arch=task['npu_arch'], issue_type='HF', title='marked', report='analysis'))
    # Even after fresh passing evidence releases the new owner, do not silently
    # re-enrol an explicitly retired member of this issue's saved scope.
    w.upload([item('passing-after-mark', int(task['case_key'][1:], 36), created=10000)], kind='retest')
    assert w.issue(moved['issue_id'])['current_case_count'] == 0
    issues.verify(w.store, w.admin, source, dict(FIX, request_key=w.key()))
    w.run_tasks(w.claim_tasks(), lambda _: 'pass')
    assert [t['case_key'] for t in retests.round_tasks(w.store, source, 4)] == [good['case_key']]
    assert {t['result'] for t in retests.round_tasks(w.store, source, 2)} == {'pass', 'skip'}
