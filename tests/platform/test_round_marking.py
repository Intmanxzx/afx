import pytest

from autofusex.server import issue_assignment, issues, retests
from tests.platform.test_issues import FIX, INSTALLED, World, item, seed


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
    assert [row['result'] for row in rows] == ['fail', 'pass']
    task = next(row for row in rows if row['task_id'] == bad['task_id'])
    assert task['invalid_reason'] == 'no_autofuse_coverage' and not task['target_issue_id']
    body = dict(request_key=w.key(), issue_type='HF', title='无AF融合', report='人工确认',
                task_id=task['task_id'], npu_arch=task['npu_arch'], expected_issue_ids=[issue])
    moved = issue_assignment.assign(w.store, w.client, task['case_id'], body)
    assert issue_assignment.assign(w.store, w.client, task['case_id'], body) == moved
    assert w.issue(moved['issue_id'])['current_case_count'] == 0
    issues.close(w.store, w.admin, issue, dict(request_key=w.key(), reason='closed'))
    assert w.issue(moved['issue_id'])['current_case_count'] == 1
    rows = retests.round_tasks(w.store, issue, 1)
    assert [row['result'] for row in rows] == ['skip', 'pass']
    marked = rows[0]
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
    first = issues.issue_cases(w.store, source, role='regression', limit=1)
    assert first['cases'][0]['result'] == 'skip'
    assert first['cases'][0]['target_issue_id'] == moved['issue_id']
    second = issues.issue_cases(w.store, source, role='regression', limit=1, after=first['next_cursor'])
    assert second['cases'][0]['case_key'] == good['case_key']
    assert second['cases'][0]['head_function_status'] == 'pass'


def test_skip_regression_case_already_assigned_by_new_accuracy_result(tmp_path):
    w = World(tmp_path)
    w.upload([item('original-problem', 1, status='compile_fail', summary='Schedule failed')]
             + [item(f'passing-{backend}', 2, backend=backend) for backend in ('af-legacy', 'af-mlir')])
    source = issues.list_issues(w.store)['issues'][0]['issue_id']
    issues.claim(w.store, w.agent, dict(request_key=w.key(), issue_id=source, agent_id='mark'))
    issues.verify(w.store, w.admin, source, dict(FIX, request_key=w.key()))
    w.run_tasks(w.claim_tasks(), lambda _: 'pass')
    w.run_tasks(w.claim_tasks(), lambda _: 'compile_fail')
    task, = retests.round_tasks(w.store, source, 2)
    assert task['case_key'] == seed(2) and task['result'] == 'fail'
    w.upload([item('new-accuracy-failure', 2, accuracy='fail', created=10000)], kind='retest')
    conn = w.store.reader()
    member, = issue_assignment.state(conn, task['case_id'], task['npu_arch'])['members']
    target = member['issue_id']
    assert w.issue(target)['dimension'] == 'accuracy'
    body = dict(request_key=w.key(), task_id=task['task_id'], npu_arch=task['npu_arch'],
                target_issue_id=target, expected_issue_ids=[target])
    with pytest.raises(issues.IssueError, match='already belongs'):
        issue_assignment.assign(w.store, w.client, task['case_id'], body)
    body.update(request_key=w.key(), skip_existing=True)
    with pytest.raises(issues.IssueError, match='membership changed'):
        issue_assignment.assign(w.store, w.client, task['case_id'], {**body, 'target_issue_id': 'A99999'})
    before = issue_assignment.history(w.store, case_id=task['case_id'])
    result = issue_assignment.assign(w.store, w.client, task['case_id'], body)
    assert result['issue_id'] == target and result['moved_memberships'] == 0
    assert issue_assignment.assign(w.store, w.client, task['case_id'], body) == result
    assert w.issue(source)['rounds'][1]['outcome'] == 'passed'
    skipped, = retests.round_tasks(w.store, source, 2)
    assert (skipped['result'], skipped['detail'], skipped['target_issue_id']) == ('skip', 'already_assigned', target)
    assert issues.issue_cases(w.store, source, role='regression')['cases'][0]['result'] == 'skip'
    issues.close(w.store, w.admin, source, dict(request_key=w.key(), reason='closed'))
    assert issue_assignment.state(conn, task['case_id'], task['npu_arch'])['members'] == [member]
    assert issue_assignment.history(w.store, case_id=task['case_id']) == before


@pytest.mark.parametrize('next_status,expected', [('runtime_fail', 'skip'), ('compile_fail', 'fail'), ('gen_fail', 'fail'), ('pass', 'pass')])
def test_verify_compares_original_across_rounds_and_finalizes_latest(tmp_path, next_status, expected):
    w = World(tmp_path)
    w.upload([item('original-stage', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed at 0x1f tile 32')])
    iid = issues.list_issues(w.store)['issues'][0]['issue_id']
    issues.claim(w.store, w.agent, dict(request_key=w.key(), issue_id=iid, agent_id='mark'))
    for status, verdict in [('runtime_fail', 'skip'), (next_status, expected)]:
        issues.verify(w.store, w.admin, iid, dict(FIX, request_key=w.key()))
        task, = w.claim_tasks()
        ref = f"round-evidence-{task['task_id']}"
        summary = {'compile_fail': 'Schedule failed at 0x1f tile 32', 'runtime_fail': 'kernel execution error',
                   'gen_fail': 'graph generation error', 'pass': None}[status]
        w.upload([item(ref, 1, status=status, summary=summary, created=5000 + task['task_id'])],
                 kind='verify', run=task['run_uuid'])
        result = retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(),
            lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[ref]))
        assert result['result'] == verdict
        assert w.issue(iid)['current_case_count'] == 1
        assert len(issues.list_issues(w.store)['issues']) == 1
    issues.close(w.store, w.admin, iid, dict(request_key=w.key(), reason='closed'))
    assert w.issue(iid)['current_case_count'] == (0 if expected == 'skip' else 1)
    if expected == 'skip':
        task, = retests.round_tasks(w.store, iid, 2)
        assert task['target_issue_id'] != iid and w.issue(task['target_issue_id'])['current_case_count'] == 1


def test_marked_regression_with_newer_passing_head_stays_unassigned_at_close(tmp_path):
    w = World(tmp_path)
    w.upload([item('original-problem', 1, status='compile_fail', summary='Schedule failed')]
             + [item(f'passing-{backend}', 2, backend=backend) for backend in ('af-legacy', 'af-mlir')])
    source = issues.list_issues(w.store)['issues'][0]['issue_id']
    issues.claim(w.store, w.agent, dict(request_key=w.key(), issue_id=source, agent_id='mark'))
    issues.verify(w.store, w.admin, source, dict(FIX, request_key=w.key()))
    w.run_tasks(w.claim_tasks(), lambda _: 'pass')
    w.run_tasks(w.claim_tasks(), lambda _: 'compile_fail')
    task, = retests.round_tasks(w.store, source, 2)
    marked = issue_assignment.assign(w.store, w.client, task['case_id'], dict(request_key=w.key(), task_id=task['task_id'],
        npu_arch=task['npu_arch'], issue_type='HF', title='Inspect error', report='analysis'))
    w.upload([item('new-passing-head', 2, created=10000)], kind='retest')
    issues.close(w.store, w.admin, source, dict(request_key=w.key(), reason='closed'))
    assert w.issue(marked['issue_id'])['current_case_count'] == 0
    task, = retests.round_tasks(w.store, source, 2)
    assert task['detail'] == 'close_assignment_pass'
