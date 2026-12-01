import pytest
from test_issues import World, seed_failures, FIX, INSTALLED
from autofusex.server import issues, retests
from autofusex.server.issue_retry import execution_key
from autofusex.server.issues import IssueError

ENV = dict(torch='2.10', torch_npu='2.10', cann='9.3', autofuse_binary='a'*64, triton='3.6', installation_id='host1')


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
    body = dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']], user_ids=['dev'])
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



@pytest.mark.parametrize('field', ['torch', 'torch_npu_build', 'compiler_flags', 'machine', 'python', 'device_model', 'installation_id'])
def test_execution_identity_ignores_diagnostic_fields(field):
    assert execution_key(ENV) == execution_key(dict(ENV, **{field: 'changed'}))


@pytest.mark.parametrize('field', ['cann', 'autofuse_binary', 'torch_npu', 'triton'])
def test_execution_identity_tracks_package_changes(field):
    assert execution_key(ENV) != execution_key(dict(ENV, **{field: 'changed'}))


def test_execution_identity_allows_absent_triton_but_requires_af_sha():
    assert execution_key(dict(ENV, triton=None))
    assert execution_key(dict(ENV, autofuse_binary=None)) is None


@pytest.mark.parametrize('with_lease', [False, True])
def test_issue_owner_can_retry_without_browser_lease(tmp_path, with_lease):
    w, iid, tasks = setup_round(tmp_path)
    body = dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']])
    if with_lease:
        body['lease_id'] = w.store.reader().execute('SELECT lease_id FROM issues WHERE issue_id=?', (iid,)).fetchone()[0]
    result = issues.verify(w.store, w.client, iid, dict(body))
    assert result['task_ids'] == [tasks[1]['task_id']]
    assert issues.verify(w.store, w.client, iid, dict(body)) == result
    rows = w.store.reader().execute('SELECT result,status FROM retest_tasks WHERE issue_id=? ORDER BY task_id', (iid,)).fetchall()
    assert tuple(rows[0]) == ('pass', 'done')
    assert tuple(rows[1]) == (None, 'pending')




def test_non_owner_retries_run_only_on_clickers_client(tmp_path):
    from autofusex.server import auth
    w, iid, tasks = setup_round(tmp_path)
    auth.add_user(w.store, 'other', 'developer')
    other = w._principal('other')
    result = issues.verify(w.store, other, iid, dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']]))
    assert result['user_ids'] == ['other']
    assert w.issue(iid)['owner_user'] == 'dev'
    def claim(who):
        return retests.claim(w.store, who, dict(request_key=w.key(), machine_id='m1', npu_arch='910b', installed=INSTALLED, coverage_environment=ENV))['tasks']
    assert claim(w.client) == []
    assert claim(w.admin) == []
    assert [t['task_id'] for t in claim(other)] == [tasks[1]['task_id']]


def test_only_admin_can_assign_retry_execution_users(tmp_path):
    from autofusex.server import auth
    w, iid, tasks = setup_round(tmp_path)
    body = dict(round_no=1, task_ids=[tasks[1]['task_id']], user_ids=['root'])
    with pytest.raises(auth.AuthError, match='admin'):
        issues.verify(w.store, w.client, iid, dict(body, request_key=w.key()))
    result = issues.verify(w.store, w.admin, iid, dict(body, request_key=w.key()))
    assert result['user_ids'] == ['root']
    assert w.claim_tasks() == []
    claimed = retests.claim(w.store, w.admin, dict(request_key=w.key(), machine_id='admin-machine', npu_arch='910b', installed=INSTALLED, coverage_environment=ENV))['tasks']
    assert [t['task_id'] for t in claimed] == [tasks[1]['task_id']]


def test_retry_http_contract_allows_agent_and_admin_assignment(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server import auth
    from autofusex.server.server import create_app
    w, iid, tasks = setup_round(tmp_path)
    auth.add_user(w.store, 'other', 'developer')
    headers = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'other')}
    body = dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']])
    with TestClient(create_app(w.store)) as client:
        denied = client.post(f'/api/issues/{iid}/verify', headers=headers,
                             json=dict(body, user_ids=['dev']))
        assert denied.status_code == 403
        response = client.post(f'/api/issues/{iid}/verify', headers=headers, json=body)
        assert response.status_code == 200, response.text
        assert response.json()['data']['user_ids'] == ['other']
        assert client.post(f'/api/issues/{iid}/verify', headers=headers, json=body).json() == response.json()
        spec = client.get('/openapi.json').json()
        assert 'user_ids' in spec['components']['schemas']['VerifyRetry']['properties']
