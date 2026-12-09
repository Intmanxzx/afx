import json

import pytest
from test_issues import World, seed_failures, FIX, INSTALLED
from autofusex.server import auth, issue_retry, issues, retests
from autofusex.server.issue_retry import execution_key
from autofusex.server.issues import IssueError

ENV = dict(torch='2.10', torch_npu='2.10', cann='9.3', autofuse_binary='a'*64, codegen_binary='c'*64, triton='3.6', installation_id='host1')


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


def test_round_tasks_fall_back_to_execution_user(tmp_path):
    w, iid, tasks = setup_round(tmp_path)
    with w.store.write() as db:
        db.execute('UPDATE retest_tasks SET assigned_user=NULL WHERE issue_id=?', (iid,))
    rows = retests.round_tasks(w.store, iid, 1)
    assert rows
    assert {row['assigned_user'] for row in rows} == {'dev'}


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


@pytest.mark.parametrize('field', ['cann', 'autofuse_binary', 'codegen_binary', 'torch_npu', 'triton'])
def test_execution_identity_tracks_package_changes(field):
    assert execution_key(ENV) != execution_key(dict(ENV, **{field: 'changed'}))


def test_execution_identity_allows_absent_triton_but_requires_af_sha():
    assert execution_key(dict(ENV, triton=None))
    assert execution_key(dict(ENV, autofuse_binary=None)) is None
    assert execution_key(dict(ENV, codegen_binary=None)) is None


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


def retried_round(tmp_path):
    w, iid, tasks = setup_round(tmp_path)
    issues.verify(w.store, w.admin, iid, dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']], user_ids=['dev']))
    return w, iid, tasks


def claim_with(w, env):
    return retests.claim(w.store, w.client, dict(request_key=w.key(), machine_id='m1', npu_arch='910b',
                                                 installed=INSTALLED, coverage_environment=env))['tasks']


def test_moved_client_environment_is_reported_instead_of_pending(tmp_path):
    from autofusex.server import ops, retest_queries
    w, iid, tasks = retried_round(tmp_path)
    assert claim_with(w, dict(ENV, triton='3.7')) == []
    task = next(t for t in retests.round_tasks(w.store, iid, 1) if t['task_id'] == tasks[1]['task_id'])
    assert task['status'] == 'pending' and task['waiting_environment']
    assert task['environment_clients'][0]['environment_key'] == execution_key(dict(ENV, triton='3.7'))[:12]
    assert w.issue(iid)['rounds'][0]['waiting_environment'] == 1
    record = next(r for r in retests.list_manual(w.store, w.client) if r['kind'] == 'issue' and r['issue_id'] == iid)
    assert record['round_kind'] == 'verify' and record['running'] == 1 and record['waiting_environment'] == 1
    assert record['requested_by'] == 'dev' and 'dev' in record['participants']
    client = next(c for c in ops.summary(w.store, w.admin)['clients'] if c['user_id'] == 'dev')
    assert client['blocked_tasks'] == 1
    assert claim_with(w, ENV)[0]['task_id'] == tasks[1]['task_id']
    task = next(t for t in retests.round_tasks(w.store, iid, 1) if t['task_id'] == tasks[1]['task_id'])
    assert task['status'] == 'leased' and not task['waiting_environment']


def test_cancel_reverted_retry_restores_previous_verdict(tmp_path):
    w, iid, tasks = retried_round(tmp_path)
    body = dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']])
    result = issue_retry.cancel(w.store, w.client, iid, dict(body))
    assert result['reverted'] == 1 and result['cancelled'] == 0
    assert issue_retry.cancel(w.store, w.client, iid, dict(body)) == result
    row = w.store.reader().execute('SELECT status,result,detail,retry_environment_key FROM retest_tasks WHERE task_id=?', (tasks[1]['task_id'],)).fetchone()
    assert tuple(row[:2]) == ('done', 'fail') and row[3] is None
    detail = w.issue(iid)
    assert detail['rounds'][0]['outcome'] == 'failed' and detail['status'] == 'claimed'
    assert any(e['kind'] == 'cancel_tasks' and e['actor'] == 'dev' for e in detail['events'])
    members = issues.issue_cases(w.store, iid, role='affected')['cases']
    assert next(c for c in members if c['case_key'] == tasks[1]['case_key'])['result'] == 'fail'


def test_cancel_never_run_tasks_settles_round_as_invalid(tmp_path):
    w, iid, tasks = setup_round(tmp_path)
    issues.verify(w.store, w.admin, iid, dict(FIX, request_key=w.key()))
    ids = [r[0] for r in w.store.reader().execute('SELECT task_id FROM retest_tasks WHERE issue_id=? AND round_no=2', (iid,))]
    result = issue_retry.cancel(w.store, w.admin, iid, dict(request_key=w.key(), round_no=2, task_ids=ids))
    assert result['cancelled'] == len(ids) and result['reverted'] == 0
    detail = w.issue(iid)
    assert detail['rounds'][-1]['outcome'] == 'invalid' and detail['status'] == 'claimed'
    assert any(e['kind'] == 'cancel_tasks' for e in detail['events'])
    with pytest.raises(IssueError, match='queued tasks'):
        issue_retry.cancel(w.store, w.admin, iid, dict(request_key=w.key(), round_no=2, task_ids=ids[:1]))


def test_cancel_round_tasks_requires_owner_or_admin(tmp_path):
    w, iid, tasks = retried_round(tmp_path)
    auth.add_user(w.store, 'other', 'developer')
    other = auth.authenticate(w.store, 'Bearer ' + auth.issue_token(w.store, 'other'))
    with pytest.raises(IssueError, match='owner or an administrator'):
        issue_retry.cancel(w.store, other, iid, dict(request_key=w.key(), round_no=1, task_ids=[tasks[1]['task_id']]))
    with pytest.raises(IssueError, match='queued tasks'):
        issue_retry.cancel(w.store, w.admin, iid, dict(request_key=w.key(), round_no=1, task_ids=[tasks[0]['task_id']]))


def test_cancel_round_tasks_http_contract(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w, iid, tasks = retried_round(tmp_path)
    auth.add_user(w.store, 'other', 'developer')
    other = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'other')}
    owner = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'dev')}
    path = f'/api/issues/{iid}/rounds/1/cancel'
    body = dict(request_key='http-cancel', round_no=1, task_ids=[tasks[1]['task_id']])
    with TestClient(create_app(w.store)) as client:
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers=other).status_code == 403
        assert client.post(path, json=dict(body, round_no=2), headers=owner).status_code == 400
        response = client.post(path, json=body, headers=owner)
        assert response.status_code == 200 and response.json()['data']['reverted'] == 1
        assert client.post(path, json=body, headers=owner).json() == response.json()


def test_environment_diff_comes_from_the_original_observation(tmp_path):
    from autofusex.server import environment_wait
    w, iid, tasks = retried_round(tmp_path)
    claim_with(w, dict(ENV, torch_npu='2.11'))
    conn = w.store.reader()
    environment_wait.annotate(conn, [dict(task_id=tasks[1]['task_id'], issue_id=iid, round_no=1, status='pending',
        assigned_user='dev', retry_environment_key=execution_key(ENV))])
    task = environment_wait.annotate(conn, [dict(task_id=tasks[1]['task_id'], issue_id=iid, round_no=1, status='pending',
        assigned_user='dev', retry_environment_key=execution_key(ENV))])[0]
    assert task['waiting_environment'] and not task.get('environment_diff')
    with w.store.write() as write:
        write.execute('INSERT INTO coverage_observations VALUES(?,?,?,?,?,?,?,?,?,?)',
                      (tasks[1]['task_id'], 0, 1, 'af-mlir', '910b', None, json.dumps(ENV), '{}', '[]', 1))
    task = environment_wait.annotate(conn, [dict(task_id=tasks[1]['task_id'], issue_id=iid, round_no=1, status='pending',
        assigned_user='dev', retry_environment_key=execution_key(ENV))])[0]
    assert [d['field'] for d in task['environment_diff']] == ['torch_npu']
