"""Bulk discovery selection and durable per-user retest assignment."""
import hashlib

import pytest
from test_issues import World, item, seed, INSTALLED
from retest_plan_helpers import queue_cases
from autofusex.server import auth, queries, retests, regression
from autofusex.server.issues import IssueError


def test_search_batch_user_finds_historical_claims_and_freezes_bulk_selection(tmp_path):
    from autofusex.server import retest_plans
    w = World(tmp_path)
    w.upload([item('batch-seed-' + str(i), i) for i in range(1, 4)])
    queue_cases(w.store, w.admin, dict(request_key='original',
        case_keys=[seed(i) for i in range(1, 4)], backends=['af-mlir'], user_ids=['dev', 'root']))
    claimed = w.claim_tasks(limit=2)
    w.run_tasks(claimed[:1], lambda _: 'compile_fail')
    old_task, leased_task = claimed
    w.upload([item('newer-head', int(old_task['case_key'][1:], 36), created=9000)])
    with w.store.write() as conn:
        conn.execute("UPDATE retest_tasks SET assigned_user='root' WHERE task_id=?", (old_task['task_id'],))
    retests.claim(w.store, w.admin, dict(request_key='other-user', machine_id='root-machine',
        npu_arch='910b', installed=INSTALLED, limit=1))
    filters = dict(q='batch:orig user:dev backend:af-mlir')
    expected = {old_task['case_key'], leased_task['case_key']}
    assert set(queries.case_page(w.store, keys_only=True, **filters)['case_keys']) == expected
    assert queries.case_page(w.store, view='count', **filters)['total'] == 2
    assert queries.case_page(w.store, view='count', q='batch:original user:dev backend:af-legacy')['total'] == 0
    plan = retest_plans.prepare(w.store, w.admin, dict(filters=filters))
    assert plan['count'] == 2
    retests.create_manual(w.store, w.admin, dict(request_key='shared-rerun', plan_id=plan['plan_id'],
        backends=['af-mlir'], user_ids=['dev', 'root']))
    assert {r[0] for r in w.store.reader().execute(
        "SELECT case_key FROM retest_tasks JOIN cases USING(case_id) WHERE batch='shared-rerun'")} == expected


def test_add_participants_preserves_tasks_and_enables_claims(tmp_path):
    w = World(tmp_path)
    w.upload([item('extend-'+str(i), i) for i in range(1, 4)])
    queue_cases(w.store, w.admin, dict(request_key='extend',
        case_keys=[seed(i) for i in range(1, 4)], backends=['af-mlir'], user_ids=['root']))
    assert w.claim_tasks() == []
    tasks = retests.claim(w.store, w.admin, dict(request_key='extend-claim', machine_id='root-machine',
        npu_arch='910b', installed=INSTALLED, limit=2))['tasks']
    retests.complete(w.store, w.admin, tasks[0]['task_id'], dict(request_key='extend-done',
        lease_id=tasks[0]['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
    before = [tuple(r) for r in w.store.reader().execute('SELECT * FROM retest_tasks ORDER BY task_id')]
    body = dict(request_key='add-dev', user_ids=['dev', 'dev'])
    result = retests.add_manual_participants(w.store, w.admin, 'extend', dict(body))
    assert result == dict(batch='extend', added=1, participants=['dev', 'root'])
    assert retests.add_manual_participants(w.store, w.admin, 'extend', dict(body)) == result
    assert retests.add_manual_participants(w.store, w.admin, 'extend',
        dict(request_key='add-dev-again', user_ids=['dev']))['added'] == 0
    assert [tuple(r) for r in w.store.reader().execute('SELECT * FROM retest_tasks ORDER BY task_id')] == before
    assert retests.list_manual(w.store, w.admin)[0]['participants'] == ['dev', 'root']
    claimed = w.claim_tasks()
    assert len(claimed) == 1
    assert claimed[0]['task_id'] not in {t['task_id'] for t in tasks}


def test_http_add_participants_permissions_and_validation(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    w.upload([item('extend-http', 1)])
    queue_cases(w.store, w.admin, dict(request_key='batch/with/slashes',
        case_keys=[seed(1)], backends=['af-mlir'], user_ids=['root']))
    client = TestClient(create_app(w.store), base_url='http://127.0.0.1')
    headers = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'root')}
    dev_headers = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'dev')}
    path = '/api/retests/batch/batch/with/slashes/participants'
    body = dict(request_key='http-add', user_ids=['dev'])
    assert client.post(path, headers=dev_headers, json=body).status_code == 404
    assert client.post('/api/retests/batch/missing/participants', headers=headers, json=body).status_code == 404
    for users in ([], ['dev', 'missing']):
        assert client.post(path, headers=headers, json=dict(body, user_ids=users)).status_code in (400, 422)
    auth.set_user_status(w.store, 'dev', 'disabled')
    assert client.post(path, headers=headers, json=body).status_code == 400
    assert [r[0] for r in w.store.reader().execute('SELECT user_id FROM retest_batch_users')] == ['root']
    auth.set_user_status(w.store, 'dev', 'active')
    result = client.post(path, headers=headers, json=body)
    assert result.status_code == 200, result.text
    assert result.json()['data']['participants'] == ['dev', 'root']
    assert client.get('/api/retests/batch/batch/with/slashes', params={'page': 1}, headers=headers).status_code == 200
    assert len(w.claim_tasks()) == 1
    queue_cases(w.store, w.client, dict(request_key='dev-owned', case_keys=[seed(1)],
        backends=['af-mlir'], user_ids=['dev']))
    response = client.post('/api/retests/batch/dev-owned/participants', headers=dev_headers,
                           json=dict(request_key='dev-add', user_ids=['root']))
    assert response.status_code == 200, response.text
    assert response.json()['data']['participants'] == ['dev', 'root']


def test_cancel_batch_preserves_results_rejects_receipts_and_can_reset(tmp_path):
    w = World(tmp_path)
    w.upload([item('cancel-'+str(i), i) for i in range(1, 4)])
    queue_cases(w.store, w.client, dict(request_key='cancel',
        case_keys=[seed(i) for i in range(1, 4)], backends=['af-mlir']))
    tasks = retests.claim(w.store, w.client, dict(request_key='cancel-claim', machine_id='cancel-machine',
        npu_arch='910b', installed=INSTALLED, limit=2))['tasks']
    w.run_tasks(tasks[:1], lambda _: 'compile_fail')
    with pytest.raises(IssueError):
        retests.cancel_manual(w.store, w.admin, 'cancel', dict(request_key='wrong-owner'))
    body = dict(request_key='cancel-request')
    assert retests.cancel_manual(w.store, w.client, 'cancel', dict(body))['cancelled'] == 2
    assert retests.cancel_manual(w.store, w.client, 'cancel', dict(body))['cancelled'] == 2
    assert retests.cancel_manual(w.store, w.client, 'cancel', dict(request_key='cancel-again'))['cancelled'] == 0
    assert w.claim_tasks() == []
    with pytest.raises(IssueError, match='lease'):
        retests.complete(w.store, w.client, tasks[1]['task_id'], dict(request_key='late-receipt',
            lease_id=tasks[1]['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='backend_unavailable'))
    batch = retests.list_manual(w.store, w.client)[0]
    assert (batch['running'], batch['failed'], batch['cancelled']) == (0, 1, 2)
    assert retests.list_manual_batch(w.store, w.client, 'cancel')['cancelled'] == 2
    config = retests.manual_configuration(w.store, w.client, 'cancel')
    assert config == dict(previous_batch="cancel", backends=['af-mlir'], force=False, user_ids=['dev'])
    config.pop('user_ids')
    assert queue_cases(w.store, w.client, dict(config, request_key='reset', repetitions=2))['tasks'] == 6
    assert len(w.claim_tasks()) == 6


def test_cancel_and_configuration_http(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    w.upload([item('cancel-http', 1)])
    queue_cases(w.store, w.client, dict(request_key='cancel/path', case_keys=[seed(1)], backends=['af-mlir']))
    client = TestClient(create_app(w.store), base_url='http://127.0.0.1')
    headers = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'dev')}
    path = '/api/retests/batch/cancel/path'
    assert client.get(path+'/configuration', headers=headers).json()['data']['previous_batch'] == 'cancel/path'
    assert client.post(path+'/cancel', headers=headers, json=dict(request_key='http-cancel')).json()['data']['cancelled'] == 1
    assert client.post('/api/retests/batch/missing/cancel', headers=headers, json=dict(request_key='missing')).status_code == 404
    assert client.post(path+'/cancel', json=dict(request_key='anon')).status_code == 401


def test_public_retests_isolate_same_batch_keys_by_requester(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    w.upload([item('public-'+str(i), i) for i in (1, 2)])
    for principal, number in ((w.admin, 1), (w.client, 2)):
        queue_cases(w.store, principal, dict(request_key='shared',
            case_keys=[seed(number)], backends=['af-mlir']))
    client = TestClient(create_app(w.store), base_url='http://127.0.0.1')
    rows = client.get('/api/retests').json()['data']
    assert {(r['requested_by'], r['tasks'], tuple(r['participants'])) for r in rows} == {
        ('root', 1, ('root',)), ('dev', 1, ('dev',))}
    assert client.get('/api/retests/batch/shared').status_code == 400
    for owner, number in (('root', 1), ('dev', 2)):
        response = client.get('/api/retests/batch/shared', params={'requested_by': owner})
        assert response.status_code == 200
        detail = response.json()['data']
        assert detail['requested_by'] == owner
        assert [t['case_key'] for t in detail['items']] == [seed(number)]
    assert client.get('/api/retests/batch/shared', params={'requested_by': 'missing'}).status_code == 404


def test_selection_spans_pages_and_uses_same_filters(tmp_path):
    w = World(tmp_path)
    w.upload([item('bulk-exec-'+str(i), i) for i in range(1, 42)])
    assert len(queries.case_page(w.store, limit=30)['groups']) == 30
    assert len(queries.case_page(w.store, keys_only=True)['case_keys']) == 41
    assert queries.case_page(w.store, keys_only=True, results='none')['case_keys'] == []
    assert queries.case_page(w.store, keys_only=True, chips='a5')['case_keys'] == []
    filtered = dict(q='backend:af-mlir', results='pass', chips='a2a3')
    selected = queries.case_page(w.store, keys_only=True, **filtered)['case_keys']
    paged = queries.case_page(w.store, limit=200, **filtered)['groups']
    assert selected == [g['case']['case_key'] for g in paged]


def test_even_assignment_survives_client_replacement_and_failure(tmp_path):
    w = World(tmp_path)
    w.upload([item('assign-'+str(i), i) for i in range(1, 6)])
    body = dict(request_key='bulk', case_keys=[seed(i) for i in range(1, 6)],
                backends=['af-mlir'], user_ids=['dev', 'root'])
    assert queue_cases(w.store, w.admin, dict(body))['tasks'] == 5
    assert queue_cases(w.store, w.admin, dict(body))['tasks'] == 5
    conn = w.store.reader()
    counts = dict(conn.execute('SELECT assigned_user,COUNT(*) FROM retest_tasks GROUP BY assigned_user'))
    assert counts == {None: 5}
    tasks = w.claim_tasks()
    assert len(tasks) == 5
    w.run_tasks(tasks[:1], lambda _: 'compile_fail')
    with w.store.write() as db:
        db.execute("UPDATE retest_tasks SET lease_expires_at=0 WHERE status='leased'")
    replacement = retests.claim(w.store, w.client, dict(request_key='new-client',
        machine_id='replacement-id', npu_arch='910b', installed=INSTALLED, limit=20))['tasks']
    assert {t['task_id'] for t in replacement} == {t['task_id'] for t in tasks[1:]}
    assert conn.execute('SELECT status,result FROM retest_tasks WHERE task_id=?',
                        (tasks[0]['task_id'],)).fetchone()[:] == ('done', 'fail')
    assert dict(conn.execute('SELECT assigned_user,COUNT(*) FROM retest_tasks GROUP BY assigned_user')) == {'dev': 5}
    batches = retests.list_manual(w.store, w.admin)
    assert batches[0]['tasks'] == 5
    assert {a['user_id']: a['tasks'] for a in batches[0]['assignments']} == {'dev': 5}
    assert retests.list_manual(w.store, w.client)[0]["requested_by"] == "root"


def test_any_writer_can_assign_and_invalid_users_rollback(tmp_path):
    w = World(tmp_path)
    w.upload([item('permissions', 1)])
    body = dict(request_key='p', case_keys=[seed(1)], backends=['af-mlir'], user_ids=['dev', 'root'])
    assert queue_cases(w.store, w.client, dict(body))['tasks'] == 1
    assert {r[0] for r in w.store.reader().execute(
        "SELECT user_id FROM retest_batch_users WHERE requested_by='dev' AND batch='p'")} == {'dev', 'root'}
    for users in ([], ['missing'], ['dev', 'missing']):
        with pytest.raises(IssueError):
            queue_cases(w.store, w.client, dict(body, request_key='bad-'+str(users), user_ids=users))
    assert w.store.reader().execute('SELECT COUNT(*) FROM retest_tasks').fetchone()[0] == 1


def test_retest_user_directory_is_available_to_writers(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    auth.add_user(w.store, 'other', 'developer')
    client = TestClient(create_app(w.store), base_url='http://127.0.0.1')
    assert client.get('/api/retest-users').status_code == 401
    token = auth.issue_token(w.store, 'dev')
    headers = {'Authorization': 'Bearer ' + token}
    response = client.get('/api/retest-users', headers=headers)
    assert response.status_code == 200, response.text
    assert {u['user_id'] for u in response.json()['data']['users']} == {'dev', 'other', 'root'}
    assert {u['status'] for u in response.json()['data']['users']} == {'active'}
    auth.set_user_status(w.store, 'other', 'disabled')
    response = client.get('/api/retest-users', headers=headers)
    assert 'other' not in {u['user_id'] for u in response.json()['data']['users']}
    spec = client.get('/openapi.json').json()
    assert spec['paths']['/api/retest-users']['get']['x-required-role'] == 'developer'


def test_bulk_over_old_limits_and_bounded_listing(tmp_path):
    w = World(tmp_path)
    for start in range(1, 602, 100):
        w.upload([item('many-exec-'+str(i), i) for i in range(start, min(start+100, 602))])
    keys = queries.case_page(w.store, keys_only=True)['case_keys']
    result = queue_cases(w.store, w.admin, dict(request_key='large', case_keys=keys,
        backends=['af-mlir'], user_ids=['dev']))
    assert 0 < result['tasks'] < 601
    from autofusex.server import retest_plans
    with w.store.write() as conn:
        while retest_plans.produce(conn, 'root', 'large')[0]:
            pass
    batch = retests.list_manual(w.store, w.admin)[0]
    assert batch['items_truncated'] and batch['items'] == []
    first = retests.list_manual_batch(w.store, w.admin, 'large')
    second = retests.list_manual_batch(w.store, w.admin, 'large', page=2)
    last = retests.list_manual_batch(w.store, w.admin, 'large', page=7)
    assert (first['page'], first['pages'], len(first['items'])) == (1, 7, 100)
    assert (second['page'], len(second['items'])) == (2, 100)
    assert second['items'][0]['task_id'] == first['items'][-1]['task_id'] + 1
    assert (last['page'], len(last['items'])) == (7, 1)
    assert retests.list_manual_batch(w.store, w.admin, 'large', page=999)['page'] == 7
    assert regression.add_pins(w.store, w.admin, dict(request_key='pins', scope='global', case_keys=keys))['pinned'] == 601


def test_batch_result_order_is_applied_before_pagination(tmp_path):
    w = World(tmp_path)
    w.upload([item(f'ordered-{i}', i) for i in range(1, 6)])
    queue_cases(w.store, w.admin, dict(request_key='ordered', case_keys=[seed(i) for i in range(1, 6)],
        backends=['af-mlir'], user_ids=['dev']))
    with w.store.write() as conn:
        task_ids = [row[0] for row in conn.execute('SELECT task_id FROM retest_tasks ORDER BY task_id')]
        conn.executemany("UPDATE retest_tasks SET status='done',result=? WHERE task_id=?",
                         zip(['pass', 'skip', 'pass', 'fail'], task_ids))
    batches = [retests.list_manual_batch(w.store, w.admin, 'ordered', page=page, limit=2) for page in (1, 2, 3)]
    assert [[t['result'] for t in batch['items']] for batch in batches] == [['fail', 'skip'], [None, 'pass'], ['pass']]
    assert [t['task_id'] for batch in batches for t in batch['items']] == [task_ids[i] for i in (3, 1, 4, 0, 2)]


def test_http_bulk_selection_and_assignment(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    w.upload([item('http-bulk', 1)])
    token = auth.issue_token(w.store, 'root')
    client = TestClient(create_app(w.store), base_url='http://127.0.0.1')
    headers = {'Authorization': 'Bearer ' + token}
    response = client.post('/api/retest-plans', json={'filters':{'results':'pass','chips':'a2a3'}}, headers=headers)
    assert response.status_code == 200, response.text
    plan = response.json()['data']
    assert plan['count'] == 1
    assert client.post('/api/retests', headers=headers, json=dict(request_key='old',case_keys=[seed(1)],backends=['af-mlir'])).status_code == 400
    response = client.post('/api/retests', headers=headers, json=dict(request_key='http-large',
        plan_id=plan['plan_id'], backends=['af-mlir'], user_ids=['dev']))
    assert response.status_code == 200, response.text
    assert response.json()['data']['tasks'] == 1
    response = client.get('/api/retests/batch/http-large', params={'page': 1, 'limit': 100}, headers=headers)
    assert response.status_code == 200, response.text
    detail = response.json()['data']
    assert (detail['page'], detail['pages'], detail['tasks'], len(detail['items'])) == (1, 1, 1, 1)
    dev_headers = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'dev')}
    response = client.get('/api/retests/batch/http-large', params={'page': 1, 'limit': 100}, headers=dev_headers)
    assert response.status_code == 200


def test_existing_tasks_migrate_to_requesting_user(tmp_path):
    import sqlite3
    from autofusex.server import schema
    conn = sqlite3.connect(tmp_path / 'old.sqlite', isolation_level=None)
    schema.apply(conn, 'main', [(v, sql) for v, sql in schema.CORE if v < 21])
    conn.execute("INSERT INTO retest_tasks(issue_id,round_no,case_id,npu_arch,backends,required_backend,required_version,required_sha256,status,created_at,requested_by) VALUES('',0,1,'910b','af-mlir','af-mlir','*','*','pending',1,'dev')")
    schema.apply(conn, 'main', schema.CORE)
    assert conn.execute('SELECT assigned_user FROM retest_tasks').fetchone()[0] == 'dev'
    conn.close()


def test_no_coverage_receipt_persists_unsupported_execution_idempotently(tmp_path):
    w = World(tmp_path)
    w.upload([item('coverage-retest', 1)])
    queue_cases(w.store, w.client, dict(request_key='no-coverage', case_keys=[seed(1)], backends=['af-mlir']))
    task = w.claim_tasks()[0]
    body = dict(request_key='no-coverage-done', lease_id=task['lease_id'], installed=INSTALLED,
                exec_uuids=[], terminal_reason='no_autofuse_coverage')
    with pytest.raises(IssueError):
        retests.complete(w.store, w.admin, task['task_id'], dict(body))
    assert retests.complete(w.store, w.client, task['task_id'], dict(body))['result'] == 'fail'
    assert retests.complete(w.store, w.client, task['task_id'], dict(body))['result'] == 'fail'
    assert w.claim_tasks() == []
    row = w.store.reader().execute('SELECT status,result,detail,lease_id,lease_expires_at FROM retest_tasks').fetchone()
    assert tuple(row) == ('done', 'fail', 'no_autofuse_coverage', None, None)
    for batch in (retests.list_manual(w.store, w.client)[0],
                  retests.list_manual_batch(w.store, w.client, 'no-coverage')):
        assert (batch['skipped'], batch['invalid'], batch['failed'], batch['running']) == (0, 0, 1, 0)
    assert w.store.reader().execute('SELECT COUNT(*) FROM executions').fetchone()[0] == 2
    result = queries.case_history(w.store, seed(1))['executions'][0]
    assert result['function_status'] == 'unsupported'
    assert result['invalid_reason'] == 'no_autofuse_coverage'
    assert result['accuracy_status'] is None


def test_migrate_no_coverage_tasks_to_skip(tmp_path):
    from autofusex.server import schema
    w = World(tmp_path)
    w.upload([item('migrate-coverage', 1)])
    for key in ('receipt', 'cached', 'unrelated'):
        queue_cases(w.store, w.client, dict(request_key=key,
            case_keys=[seed(1)], backends=['af-mlir']))
    reasons = ('no_autofuse_coverage',
               'no_autofuse_coverage: same environment, observation task 1',
               'user_stop')
    with w.store.write() as db:
        for task_id, reason in enumerate(reasons, 1):
            db.execute("UPDATE retest_tasks SET status='invalid',result='invalid',detail=?,finished_at=100 WHERE task_id=?",
                       (reason, task_id))
        db.execute('DELETE FROM schema_migrations WHERE version=45')
    with w.store.connect(readonly=False) as db:
        schema.apply(db, 'main', schema.CORE)
        schema.apply(db, 'main', schema.CORE)
    rows = w.store.reader().execute('SELECT status,result,detail,finished_at FROM retest_tasks ORDER BY task_id').fetchall()
    assert [tuple(row) for row in rows] == [
        ('done', 'skip', reasons[0], 100),
        ('done', 'skip', reasons[1], 100),
        ('invalid', 'invalid', reasons[2], 100),
    ]
    assert w.store.reader().execute('SELECT COUNT(*) FROM executions').fetchone()[0] == 1


def test_new_retest_backends_inherit_case_chip(tmp_path):
    w = World(tmp_path)
    w.upload([item('only-mlir-original', 1)])
    result = queue_cases(w.store, w.client, dict(request_key='all-backends',
        case_keys=[seed(1)], backends=['af-mlir', 'af-legacy', 'triton-npu', 'eager-npu']))
    assert result['tasks'] == 4 and result['skipped_without_arch'] == 0
    rows = w.store.reader().execute('SELECT required_backend,npu_arch FROM retest_tasks').fetchall()
    assert {(r[0], r[1]) for r in rows} == {(b, '910b') for b in ('af-mlir', 'af-legacy', 'triton-npu', 'eager-npu')}
    installed = {b: {'version':'1', 'sha256':'a'*64} for b in ('af-legacy','triton-npu','eager-npu')}
    tasks = w.claim_tasks(installed=installed)
    assert {t['required']['backend'] for t in tasks} == set(installed)


def test_new_backend_explicit_chip_overrides_history(tmp_path):
    w = World(tmp_path)
    w.upload([item('original-chip', 1)])
    queue_cases(w.store, w.client, dict(request_key='explicit-chip',
        case_keys=[seed(1)], backends=['triton-npu'], npu_arch='950'))
    assert w.store.reader().execute('SELECT npu_arch FROM retest_tasks').fetchone()[0] == '950'


ENV = dict(torch='2.10', torch_npu='post7', torch_npu_build='b'*64, cann='9.2', autofuse_binary='a'*64)


@pytest.mark.parametrize('backend', ['af-legacy', 'af-mlir'])
def test_no_coverage_skips_only_proven_matching_environment(tmp_path, backend):
    w = World(tmp_path)
    w.upload([item('coverage-observation', 1, backend=backend, status='unsupported')])
    environment = dict(ENV, codegen_binary='c'*64)
    sha = hashlib.sha256((environment['autofuse_binary'] + environment['codegen_binary']).encode('ascii')).hexdigest()
    installed = {backend: {'version': environment['cann'], 'sha256': sha}}
    def create(key, **extra):
        return queue_cases(w.store, w.client, dict(request_key=key,
            case_keys=[seed(1)], backends=[backend], **extra))
    def claim(key, environment):
        return retests.claim(w.store, w.client, dict(request_key=key, machine_id='one',
            npu_arch='910b', installed=installed, coverage_environment=environment))['tasks']
    create('first')
    task = claim('claim-first', environment)[0]
    evidence = [dict(backend=backend, environment=environment,
        autofuse_coverage=dict(installed=True, no_coverage=True, candidates=0, scheduler_codegen_succeeded=1))]
    retests.complete(w.store, w.client, task['task_id'], dict(request_key='noaf',
        lease_id=task['lease_id'], installed=installed, exec_uuids=[], terminal_reason='no_autofuse_coverage',
        coverage_environment=environment, coverage_evidence=evidence))
    observations = queries.case_history(w.store, seed(1))['case']['coverage_exclusions']
    assert observations[0]['evidence'] == evidence
    assert observations[0]['environment_key']
    assert create('same')['tasks'] == 1
    assert claim('claim-same', environment) == []
    assert create('changed')['tasks'] == 1
    changed = claim('claim-changed', dict(environment, codegen_binary='d'*64))
    assert len(changed) == 1
    assert create('force', force=True)['tasks'] == 1
    assert len(claim('claim-force', environment)) == 1
    assert create('unknown')['tasks'] == 1
    assert len(claim('claim-unknown', {})) == 1


def test_no_coverage_is_revision_scoped(tmp_path):
    w = World(tmp_path)
    w.upload([item('queued-coverage', 1, status='unsupported')])
    for key in ('queued-one',):
        queue_cases(w.store, w.client, dict(request_key=key,
            case_keys=[seed(1)], backends=['af-mlir']))
    task = w.claim_tasks(limit=1)[0]
    retests.complete(w.store, w.client, task['task_id'], dict(request_key='queued-finish',
        lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
    assert w.claim_tasks() == []
    assert w.store.reader().execute("SELECT COUNT(*) FROM retest_tasks WHERE status='done' AND result='skip'").fetchone()[0] == 1
    with w.store.write() as db:
        db.execute('UPDATE cases SET case_revision=case_revision+1')
    assert queue_cases(w.store, w.client, dict(request_key='new-revision',
        case_keys=[seed(1)], backends=['af-mlir']))['tasks'] == 1


def test_environment_terminal_does_not_exclude_case(tmp_path):
    w = World(tmp_path)
    w.upload([item('environment-coverage', 1)])
    queue_cases(w.store, w.client, dict(request_key='env-first',
        case_keys=[seed(1)], backends=['af-mlir']))
    task = w.claim_tasks()[0]
    retests.complete(w.store, w.client, task['task_id'], dict(request_key='env-finish',
        lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='user_stop'))
    assert not queries.case_history(w.store, seed(1))['case']['coverage_exclusions']
    assert queue_cases(w.store, w.client, dict(request_key='env-retry',
        case_keys=[seed(1)], backends=['af-mlir']))['tasks'] == 1


def test_no_coverage_preserves_original_execution_and_updates_statistics(tmp_path):
    w = World(tmp_path)
    w.upload([item('original-pass', 1)])
    before = queries.case_history(w.store, seed(1))['executions'][0]
    queue_cases(w.store, w.client, dict(request_key='observe', case_keys=[seed(1)],
        backends=['af-mlir'], update_latest_result=True))
    task = w.claim_tasks()[0]
    retests.complete(w.store, w.client, task['task_id'], dict(request_key='observed',
        lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
    history = queries.case_history(w.store, seed(1))['executions']
    assert history[1] == dict(before, is_head=False)
    assert history[0]['function_status'] == 'unsupported'
    stats = queries.backend_stats(w.store, 'af-mlir')['groups'][0]
    assert stats['unsupported'] == 1 and stats['pass'] == stats['valid_total'] == 0
    assert queue_cases(w.store, w.client, dict(request_key='retry', case_keys=[seed(1)], backends=['af-mlir']))['tasks'] == 1



def test_existing_coverage_marks_heads_and_rebuilds_statistics(tmp_path):
    from autofusex.server import schema
    from autofusex.server.ingest import check_stats
    w = World(tmp_path)
    w.upload([item('historical-invalid-head', 1)])
    with w.store.write() as db:
        db.execute("INSERT INTO case_coverage VALUES(1,1,'af-mlir','910b','no_autofuse_coverage',1,'{}',1)")
        db.execute('DROP INDEX executions_issue_classification')
        db.execute('ALTER TABLE executions DROP COLUMN invalid_reason')
        db.execute('ALTER TABLE executions DROP COLUMN pre_invalid_status')
        db.execute('DELETE FROM schema_migrations WHERE version IN (23,24,33,55)')
        db.execute('DROP TABLE coverage_observations')
        db.execute('ALTER TABLE retest_tasks DROP COLUMN force_coverage')
        db.execute('ALTER TABLE retest_tasks DROP COLUMN coverage_environment_key')
    with w.store.connect(readonly=False) as db:
        schema.apply(db, 'main', schema.CORE)
    assert check_stats(w.store)
    group = queries.backend_stats(w.store, 'af-mlir')['groups'][0]
    assert group['valid_total'] == 1 and group['pass'] == 1
    assert w.store.reader().execute('SELECT pre_invalid_status FROM executions').fetchone()[0] is None
    assert w.store.reader().execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='executions_issue_classification'").fetchone()


def test_migrate_deployed_invalid_coverage_to_unsupported(tmp_path):
    from autofusex.server import schema
    from autofusex.server.ingest import check_stats
    w = World(tmp_path)
    w.upload([item('deployed-invalid-head', 1)])
    with w.store.write() as db:
        db.execute("UPDATE executions SET function_status='invalid', invalid_reason='no_autofuse_coverage', pre_invalid_status='pass'")
        db.execute('DELETE FROM schema_migrations WHERE version IN (24,33)')
        db.execute('DROP TABLE coverage_observations')
        db.execute('ALTER TABLE retest_tasks DROP COLUMN force_coverage')
        db.execute('ALTER TABLE retest_tasks DROP COLUMN coverage_environment_key')
    with w.store.connect(readonly=False) as db:
        schema.apply(db, 'main', schema.CORE)
    assert check_stats(w.store)
    row = queries.case_history(w.store, seed(1))['executions'][0]
    assert row['function_status'] == 'pass'
    assert row['invalid_reason'] is None
    group = queries.backend_stats(w.store, 'af-mlir')['groups'][0]
    assert group['results'] == {'pass': 1}
    assert group['valid_total'] == 1
    assert w.store.reader().execute('SELECT pre_invalid_status FROM executions').fetchone()[0] is None
    assert w.store.reader().execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='executions_issue_classification'").fetchone()


@pytest.mark.parametrize('repetitions', [1, 3])
def test_case_backends_stay_with_one_user(tmp_path, repetitions):
    w = World(tmp_path)
    w.upload([item('grouped-'+str(i), i) for i in range(1, 6)])
    body = dict(request_key='grouped', case_keys=[seed(i) for i in range(1, 6)],
                backends=['af-mlir', 'af-legacy'], user_ids=['dev', 'root'],
                repetitions=repetitions)
    assert queue_cases(w.store, w.admin, dict(body))['tasks'] == 10 * repetitions
    assert queue_cases(w.store, w.admin, dict(body))['tasks'] == 10 * repetitions
    conn = w.store.reader()
    rows = conn.execute('SELECT case_id,COUNT(DISTINCT assigned_user),COUNT(*) FROM retest_tasks GROUP BY case_id').fetchall()
    assert len(rows) == 5
    assert all(r[1:] == (0, 2 * repetitions) for r in rows)
    assert dict(conn.execute('SELECT assigned_user,COUNT(*) FROM retest_tasks GROUP BY assigned_user')) == {
        None: 10 * repetitions}


def test_case_assignment_balances_tasks_and_ignores_skipped_cases(tmp_path):
    w = World(tmp_path)
    w.upload([item('varying-'+str(i), i) for i in range(1, 5)])
    with w.store.write() as conn:
        conn.execute('DELETE FROM execution_heads WHERE case_id=(SELECT case_id FROM cases WHERE case_key=?)', (seed(1),))
        conn.execute("UPDATE execution_heads SET backend='af-legacy' WHERE case_id=(SELECT case_id FROM cases WHERE case_key=?)", (seed(2),))
    # Case 2 has two architectures across its requested backends; subsequent
    # single-architecture cases should both go to the other user to catch up.
    w.upload([dict(item('extra-chip', 2), npu_arch='950')])
    queue_cases(w.store, w.admin, dict(request_key='varying',
        case_keys=[seed(i) for i in range(1, 5)], backends=['af-mlir', 'triton-npu'],
        user_ids=['dev', 'root']))
    conn = w.store.reader()
    owners = {r[0]: r[1] for r in conn.execute('SELECT c.case_key,t.assigned_user FROM retest_tasks t JOIN cases c USING(case_id)')}
    assert owners == {seed(2): None, seed(3): None, seed(4): None}


def test_reference_worker_failure_blocks_previously_passing_target(tmp_path):
    w = World(tmp_path)
    w.upload([item('reference-original', 1)])
    queue_cases(w.store, w.client, dict(request_key='reference-retest',
        case_keys=[seed(1)], backends=['af-mlir']))
    task = w.claim_tasks()[0]
    receipt = dict(request_key='reference-receipt', lease_id=task['lease_id'],
                   installed=INSTALLED, exec_uuids=[], terminal_reason='reference_worker_failed')
    result = retests.complete(w.store, w.client, task['task_id'], dict(receipt))
    assert result['result'] == 'fail'
    assert retests.complete(w.store, w.client, task['task_id'], dict(receipt)) == result
    row = w.store.reader().execute('SELECT status,result,detail,lease_id FROM retest_tasks WHERE task_id=?', (task['task_id'],)).fetchone()
    assert tuple(row) == ('done', 'fail', 'reference_worker_failed', None)
    batch = retests.list_manual(w.store, w.client)[0]
    assert batch['unknown'] == 0 and batch['running'] == 0 and batch['failed'] == 1


def test_claim_priorities_apply_across_backends_and_admin_updates(tmp_path):
    from autofusex.server.ingest import update_settings
    w = World(tmp_path)
    w.upload([item('priority-case', 1)])
    for i, kind in enumerate(['retest', 'regress', 'verify']):
        queue_cases(w.store, w.client, dict(request_key='priority-'+kind,
            case_keys=[seed(1)], backends=['af-mlir']))
        with w.store.write() as db:
            db.execute('UPDATE retest_tasks SET task_kind=? WHERE batch=?', (kind, 'priority-'+kind))
    tasks = w.claim_tasks()
    assert [t['run_kind'] for t in tasks] == ['verify', 'regress', 'retest']
    assert [t['priority'] for t in tasks] == [100, 80, 50]
    with w.store.write() as db:
        db.execute("UPDATE retest_tasks SET lease_expires_at=0 WHERE status='leased'")
    settings = w.store.settings()
    update_settings(w.store, 'root', {'scheduling.priority.retest': 200},
                    {'scheduling.priority.retest': settings['scheduling.priority.retest']['revision']})
    result = retests.claim(w.store, w.client, dict(request_key='priority-updated',
        machine_id='priority-client', npu_arch='910b', installed=INSTALLED, limit=20))
    assert [t['run_kind'] for t in result['tasks']] == ['retest', 'verify', 'regress']


def test_unavailable_backend_requeues_and_another_user_can_claim(tmp_path):
    w = World(tmp_path)
    w.upload([item('unavailable', 1)])
    queue_cases(w.store, w.admin, dict(request_key='unavailable', case_keys=[seed(1)], backends=['af-mlir'], user_ids=['dev','root']))
    task = w.claim_tasks()[0]
    body = dict(request_key='release-unavailable', lease_id=task['lease_id'], installed=INSTALLED,
                exec_uuids=[], terminal_reason='backend_unavailable')
    assert retests.complete(w.store, w.client, task['task_id'], dict(body))['result'] == 'requeued'
    assert w.claim_tasks() == []
    row = w.store.reader().execute('SELECT status,attempts,assigned_user FROM retest_tasks').fetchone()
    assert tuple(row) == ('pending', 0, None)
    tasks = retests.claim(w.store, w.admin, dict(request_key='takeover', machine_id='other',
        npu_arch='910b', installed=INSTALLED))['tasks']
    assert [t['task_id'] for t in tasks] == [task['task_id']]
    with pytest.raises(IssueError, match='lease'):
        retests.complete(w.store, w.client, task['task_id'], dict(body, request_key='stale-release'))


def test_legacy_assignment_does_not_block_capable_client(tmp_path):
    w = World(tmp_path)
    w.upload([item('old-assignment', 1)])
    queue_cases(w.store, w.admin, dict(request_key='old-assignment', case_keys=[seed(1)], backends=['af-mlir'], user_ids=['dev','root']))
    def claim(key):
        return retests.claim(w.store, w.admin, dict(request_key=key, machine_id='capable',
            npu_arch='910b', installed=INSTALLED))['tasks']
    with w.store.write() as db:
        db.execute("UPDATE retest_tasks SET assigned_user='dev'")
    assert len(claim('old-assignment-claim')) == 1
    assert w.store.reader().execute("SELECT COUNT(*) FROM audit_log WHERE action='retest.reassign'").fetchone()[0] == 1


def test_user_scope_survives_unavailable_receipt_and_expiry(tmp_path):
    w = World(tmp_path)
    w.upload([item('scope-execution', 1)])
    queue_cases(w.store, w.admin, dict(request_key='scope', case_keys=[seed(1)], backends=['af-mlir'], user_ids=['dev']))
    def outside(key):
        return retests.claim(w.store, w.admin, dict(request_key=key, machine_id='outside', npu_arch='910b', installed=INSTALLED))['tasks']
    assert outside('before') == []
    task = w.claim_tasks()[0]
    with w.store.write() as db:
        db.execute("UPDATE retest_tasks SET lease_expires_at=0 WHERE task_id=?", (task['task_id'],))
    assert outside('expired') == []
    task = w.claim_tasks()[0]
    retests.complete(w.store, w.client, task['task_id'], dict(request_key='scope-return', lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='backend_unavailable'))
    assert outside('returned') == []
    assert w.store.reader().execute('SELECT user_id FROM retest_batch_users').fetchone()[0] == 'dev'

@pytest.mark.parametrize('reason', ['device_busy: device busy', 'upload_failed: environment: device busy: another managed test owns this physical NPU'])
def test_device_busy_requeues_without_consuming_attempt(tmp_path, monkeypatch, reason):
    w = World(tmp_path)
    w.upload([item('busy-case', 1)])
    queue_cases(w.store, w.admin, dict(request_key='busy', case_keys=[seed(1)], backends=['af-mlir'], user_ids=['dev']))
    task = w.claim_tasks()[0]
    result = retests.complete(w.store, w.client, task['task_id'], dict(request_key='busy-return', lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason=reason))
    assert result['result'] == 'requeued'
    row = w.store.reader().execute('SELECT status,attempts,lease_expires_at FROM retest_tasks').fetchone()
    assert tuple(row)[:2] == ('pending', 0)
    assert w.claim_tasks() == []
    monkeypatch.setattr(retests, 'now_ms', lambda: row[2] + 1)
    assert w.claim_tasks()[0]['task_id'] == task['task_id']


def test_cursor_refill_freezes_membership_and_survives_restart(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from autofusex.server import retest_plans
    from autofusex.server.store import Store
    w = World(tmp_path)
    for start in (1, 101, 201):
        w.upload([item(f'cursor-{i}', i) for i in range(start, start+100)])
    plan = retest_plans.prepare(w.store, w.client, {'filters': {'results':'pass'}})
    assert plan['count'] == 300
    w.upload([item('cursor-later', 301)])
    body = dict(plan_id=plan['plan_id'], exclude=[seed(2)], backends=['af-mlir'], request_key='cursor')
    with pytest.raises(IssueError):
        retests.create_manual(w.store, w.admin, dict(body))
    first = retests.create_manual(w.store, w.client, dict(body))
    assert 0 < first['tasks'] < 300
    assert retests.create_manual(w.store, w.client, dict(body)) == first
    w.store = Store(w.store.dir)
    def claim(i):
        return retests.claim(w.store, w.client, dict(request_key=f'lease-{i}', machine_id=f'm{i}',
            npu_arch='910b', installed=INSTALLED, limit=20))['tasks']
    with ThreadPoolExecutor(2) as workers:
        leases = [t for group in workers.map(claim, range(6)) for t in group]
    assert len({t['task_id'] for t in leases}) == 120
    record = retests.list_manual(w.store,w.client)[0]
    assert first['tasks'] < record['tasks'] < 300
    conn = w.store.reader()
    assert not conn.execute('SELECT 1 FROM retest_tasks JOIN cases USING(case_id) WHERE case_key IN (?,?)', (seed(2), seed(301))).fetchone()
    assert retests.cancel_manual(w.store,w.client,'cursor',dict(request_key='cancel'))['cancelled'] == record['tasks']
    assert claim(10) == []
    assert retest_plans.prepare(w.store,w.client,dict(previous_batch='cursor'))['count'] == 299


def test_queue_watermark_matches_recent_eligible_clients(tmp_path):
    from autofusex.server import retest_plans
    w = World(tmp_path)
    for start in (1,101,201):
        w.upload([item(f'demand-{i}',i) for i in range(start,start+100)])
    def poll(user, machine, arch='910b', backends=INSTALLED, limit=20, sources=None):
        return retests.claim(w.store,user,dict(request_key=w.key(),machine_id=machine,npu_arch=arch,
            installed=backends,limit=limit,case_sources=sources or ['nnsmith']))
    poll(w.client,'a',limit=5)
    poll(w.client,'a',limit=10)
    poll(w.client,'b',limit=20)
    poll(w.client,'wrong-arch',arch='950')
    poll(w.client,'wrong-backend',backends={'triton-npu':next(iter(INSTALLED.values()))})
    poll(w.admin,'wrong-user')
    poll(w.client,'expired')
    with w.store.write() as conn:
        conn.execute("UPDATE retest_claim_demand SET claimed_at=0 WHERE client_id IN (SELECT client_id FROM clients WHERE machine_id='expired')")
    p=retest_plans.prepare(w.store,w.client,dict(filters={'results':'pass'}))
    batch=retests.create_manual(w.store,w.client,dict(request_key='demand',plan_id=p['plan_id'],backends=['af-mlir'],npu_arch='910b'))
    assert batch['tasks'] == 4*(10+20)
    poll(w.client,'baize-only',sources=['baize_torch'])
    with w.store.write() as conn:
        assert retest_plans.demand(conn,'dev','demand',['af-mlir'],'910b',['nnsmith']) == 30
