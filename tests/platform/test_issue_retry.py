import pytest
from test_issues import World, seed_failures, FIX, INSTALLED
from autofusex.server import issues, retests
from autofusex.server.issue_retry import execution_key
from autofusex.server.issues import IssueError

ENV = dict(torch='2.10', torch_npu='2.10', cann='9.3', triton='3.6', installation_id='host1')


def setup_round(tmp_path):
    w = World(tmp_path)
    iid = seed_failures(w)['schedule']['issue_id']
    issues.claim(w.store, w.client, dict(request_key=w.key(), agent_id='retry-agent', issue_id=iid))
    issues.verify(w.store, w.admin, iid, dict(FIX, request_key=w.key()))
    tasks = w.claim_tasks()
    w.run_tasks(tasks, lambda key: 'pass' if key == tasks[0]['case_key'] else 'runtime_fail')
    with w.store.write() as db:
        db.execute('UPDATE retest_tasks SET execution_environment_key=? WHERE issue_id=?', (execution_key(ENV), iid))
    return w, iid, tasks


def test_retry_preserves_pass_and_scope_and_checks_environment(tmp_path):
    w, iid, tasks = setup_round(tmp_path)
    body = dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']])
    result = issues.verify(w.store, w.admin, iid, dict(body))
    assert issues.verify(w.store, w.admin, iid, dict(body)) == result
    assert w.issue(iid)['status'] == 'verifying'
    rows = w.store.reader().execute('SELECT result,status FROM retest_tasks WHERE issue_id=? ORDER BY task_id', (iid,)).fetchall()
    assert tuple(rows[0]) == ('pass','done')
    assert tuple(rows[1]) == (None,'pending')
    def claim(env, who=None):
        return retests.claim(w.store, who or w.client, dict(request_key=w.key(), machine_id='m1', npu_arch='910b', installed=INSTALLED, coverage_environment=env))['tasks']
    assert claim(dict(ENV, triton='changed')) == []
    assert claim(ENV, w.admin) == []
    task = claim(ENV)[0]
    with pytest.raises(IssueError, match='environment'):
        retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(), lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='device busy', coverage_environment=dict(ENV, cann='changed')))
    with pytest.raises(IssueError, match='lease'):
        retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(), lease_id=tasks[1]['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='device busy', coverage_environment=ENV))


@pytest.mark.parametrize('change', ['pass', 'candidate', 'unknown', 'old_round'])
def test_retry_rejects_unsafe_reuse(tmp_path, change):
    w, iid, tasks = setup_round(tmp_path)
    body = dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']])
    if change == 'pass': body['task_ids'] = [tasks[0]['task_id']]
    if change == 'candidate': body['fix_sha256'] = 'f'*64
    if change == 'old_round': body['round_no'] = 2
    if change == 'unknown':
        with w.store.write() as db: db.execute('UPDATE retest_tasks SET execution_environment_key=NULL')
    with pytest.raises(IssueError): issues.verify(w.store, w.admin, iid, body)
    assert w.store.reader().execute('SELECT result FROM retest_tasks WHERE task_id=?', (tasks[0]['task_id'],)).fetchone()[0] == 'pass'

