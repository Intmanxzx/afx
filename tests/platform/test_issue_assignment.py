import pytest

from autofusex.server import issue_assignment, issue_reports, issues, db
from tests.platform.test_issues import World, item


def test_difficult_assignment_moves_one_owner_per_chip_across_types(tmp_path):
    w = World(tmp_path)
    w.upload([item('fail-mlir', 1, status='compile_fail', fail_stage='mlir', summary='error'),
              item('fail-legacy', 1, backend='af-legacy', status='compile_fail', fail_stage='schedule', summary='error')])
    conn = w.store.reader()
    case_id = db.scalar(conn, 'test.case', 'SELECT case_id FROM cases')
    previous = [r[0] for r in db.fetch_all(conn, 'test.members', 'SELECT DISTINCT issue_id FROM issue_current')]
    body = dict(request_key=w.key(), issue_type='HA', title='difficult precision', report='Analysis', expected_issue_ids=previous)
    result = issue_assignment.assign(w.store, w.client, case_id, body)
    assert result['issue_id'].startswith('HA')
    assert issue_assignment.assign(w.store, w.client, case_id, body) == result
    assert db.scalar(conn, 'test.current', 'SELECT COUNT(DISTINCT issue_id) FROM issue_current') == 1
    assert db.scalar(conn, 'test.moves', "SELECT COUNT(*) FROM issue_movements WHERE source='manual'") == 1
    assert issue_reports.read(w.store, result['issue_id'])['reports'][0]['content'] == 'Analysis'
    with pytest.raises(issues.IssueError, match='membership changed'):
        issue_assignment.assign(w.store, w.client, case_id, dict(body, request_key=w.key()))
    moved = issue_assignment.assign(w.store, w.client, case_id,
        dict(request_key=w.key(), target_issue_id=previous[0], expected_issue_ids=[result['issue_id']]))
    assert moved['moved_memberships'] == 1
    assert issues.issue_detail(w.store, result['issue_id'])['membership_status'] == 'empty'
    assert db.scalar(conn, 'test.moves', "SELECT COUNT(*) FROM issue_movements WHERE source='manual'") == 2


def test_merge_reports_keeps_originals_and_audits(tmp_path):
    w = World(tmp_path)
    w.upload([item('merge-one', 1, status='compile_fail', fail_stage='mlir', summary='one'),
              item('merge-two', 2, status='compile_fail', fail_stage='mlir', summary='two')])
    ids = [i['issue_id'] for i in issues.list_issues(w.store)['issues']]
    original = []
    for identity, content in zip(ids, ['first analysis', 'second analysis']):
        original.append(issue_reports.edit(w.store, w.client, identity,
            dict(request_key=w.key(), content=content)))
    body = dict(request_key=w.key(), into=ids[1])
    merged = issues.merge(w.store, w.client, ids[0], body)
    assert issues.merge(w.store, w.client, ids[0], body) == merged
    report = issue_reports.read(w.store, ids[1])['reports'][0]
    assert 'first analysis' in report['content'] and 'second analysis' in report['content']
    assert set(report['source_report_ids']) == {r['report_id'] for r in original}
    assert issue_reports.read(w.store, ids[0])['reports'][0]['content'] == 'first analysis'
    assert issues.issue_detail(w.store, ids[0])['membership_status'] == 'merged'
    assert db.scalar(w.store.reader(), 'test.audit', 'SELECT COUNT(*) FROM issue_movements WHERE operation_id=?',
                     (merged['operation_id'],)) == 1


def test_manual_assignment_survives_same_execution_refresh_but_new_results_recluster(tmp_path):
    w = World(tmp_path)
    w.upload([item('manual-first', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    conn = w.store.reader()
    case_id = db.scalar(conn, 'test.case', 'SELECT case_id FROM cases')
    moved = issue_assignment.assign(w.store, w.client, case_id,
        dict(request_key=w.key(), issue_type='HF', title='hard', report='analysis'))
    with w.store.write() as write:
        execution = db.fetch_one(write, 'test.execution', 'SELECT * FROM executions LIMIT 1')
        issues.reconcile(write, execution)
    assert db.scalar(conn, 'test.current', 'SELECT issue_id FROM issue_current') == moved['issue_id']
    w.upload([item('manual-second', 1, status='compile_fail', fail_stage='mlir', summary='two', created=2000)])
    assert db.scalar(conn, 'test.current', 'SELECT issue_id FROM issue_current') != moved['issue_id']
    history = issue_assignment.history(w.store, case_id=case_id)
    assert history['movements'][0]['from_issue_id'] == moved['issue_id']
    assert history['movements'][0]['source'] == 'automatic'


def test_issue_actions_share_http_api_and_enforce_login(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    from autofusex.server import auth
    w = World(tmp_path)
    w.upload([item('http-hard-case', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    cid = db.scalar(w.store.reader(), 'test.case', 'SELECT case_id FROM cases')
    token = auth.issue_token(w.store, 'dev')
    headers = {'Authorization': 'Bearer ' + token}
    with TestClient(create_app(w.store)) as client:
        body = dict(request_key='http-new', issue_type='HF', title='Hard issue', report='Full analysis')
        path = f'/api/cases/{cid}/issue-assignment'
        assert client.post(path, json=body).status_code == 401
        response = client.post(path, json=body, headers=headers)
        assert response.status_code == 200, response.text
        issue_id = response.json()['data']['issue_id']
        assert client.get('/api/issues/' + issue_id).status_code == 200
        assert client.post(path, json=body, headers=headers).json() == response.json()
        report = client.get('/api/issues/' + issue_id + '/report').json()['data']
        edit = dict(request_key='http-report', content='Revised', expected_report_id=report['current_report_id'])
        assert client.put('/api/issues/' + issue_id + '/report', json=edit).status_code == 401
        assert client.put('/api/issues/' + issue_id + '/report', json=edit, headers=headers).status_code == 200
        ops = client.get('/api/issues/' + issue_id + '/operations').json()['data']['operations']
        assert [op['kind'] for op in ops] == ['report_edit', 'case_move']
        assert all(op['actor'] == 'dev' for op in ops)
        for endpoint in ['/api/issues', '/api/cases']:
            rows = client.get(endpoint, params={'page':1, 'limit':20, 'view':'rows'}).json()['data']
            count = client.get(endpoint, params={'page':1, 'limit':20, 'view':'count'}).json()['data']
            assert rows['data_version'] == count['data_version']


def test_graph_replacement_clears_manual_assignment_and_records_history(tmp_path):
    w = World(tmp_path)
    w.upload([item('replace-original', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    conn = w.store.reader()
    cid = db.scalar(conn, 'test.id', 'SELECT case_id FROM cases')
    moved = issue_assignment.assign(w.store, w.client, cid,
        dict(request_key=w.key(), issue_type='HF', title='hard', report='analysis'))
    with w.store.write() as write:
        issues.mark_stale(write, cid, 2)
    assert db.scalar(conn, 'test.manual', 'SELECT COUNT(*) FROM issue_manual_assignments') == 0
    assert issues.issue_detail(w.store, moved['issue_id'])['membership_status'] == 'empty'
    movement = issue_assignment.history(w.store, case_id=cid)['movements'][0]
    assert movement['source'] == 'graph_replaced' and movement['to_issue_id'] is None


def test_move_back_refreshes_existing_historical_evidence(tmp_path):
    w = World(tmp_path)
    w.upload([item('old-evidence', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    conn = w.store.reader()
    cid = db.scalar(conn, 'test.case', 'SELECT case_id FROM cases')
    original = db.scalar(conn, 'test.issue', 'SELECT issue_id FROM issue_current')
    issue_assignment.assign(w.store, w.client, cid,
        dict(request_key=w.key(), issue_type='HF', title='hard', report='analysis'))
    w.upload([item('new-evidence', 1, status='compile_fail', fail_stage='mlir', summary='two', created=2000)])
    current_exec = db.scalar(conn, 'test.exec', 'SELECT exec_id FROM issue_current')
    with w.store.write() as write:
        write.execute('UPDATE issue_cases SET stale=1 WHERE issue_id=?', (original,))
    issue_assignment.assign(w.store, w.client, cid, dict(request_key=w.key(), target_issue_id=original))
    evidence = db.fetch_one(conn, 'test.evidence',
        "SELECT last_exec_id,stale FROM issue_cases WHERE issue_id=? AND role='affected'", (original,))
    assert tuple(evidence) == (current_exec, 0)


@pytest.mark.parametrize('target_status', ['open', 'claimed', 'resolved', 'closed'])
def test_same_type_merge_releases_source_lease_and_preserves_target_state(tmp_path, target_status):
    w = World(tmp_path)
    w.upload([item('active-source', 1, status='compile_fail', fail_stage='mlir', summary='one'),
              item('frozen-target', 2, status='compile_fail', fail_stage='mlir', summary='two')])
    source, target = [row['issue_id'] for row in issues.list_issues(w.store)['issues']]
    lease = issues.claim(w.store, w.client,
        dict(request_key=w.key(), issue_id=source, agent_id='merge-test'))
    with w.store.write() as conn:
        conn.execute('UPDATE issues SET status=?,frozen_at=? WHERE issue_id=?', (target_status, 123, target))
        conn.execute('UPDATE issues SET frozen_at=123 WHERE issue_id=?', (source,))
    result = issues.merge(w.store, w.client, source, dict(request_key=w.key(), into=target))
    assert result['merged_into'] == target
    conn = w.store.reader()
    row = db.fetch_one(conn, 'test.source', 'SELECT status,lease_id,lease_expires_at FROM issues WHERE issue_id=?', (source,))
    assert tuple(row) == ('closed', None, None)
    target_row = db.fetch_one(conn, 'test.target', 'SELECT status,frozen_at FROM issues WHERE issue_id=?', (target,))
    assert tuple(target_row) == (target_status, 123)
    with pytest.raises(issues.IssueError, match='lease'):
        issues.renew(w.store, w.client, source, dict(request_key=w.key(), lease_id=lease['lease_id']))


def test_merge_cancels_source_verification_without_cancelling_target(tmp_path):
    from tests.platform.test_issues import FIX
    w = World(tmp_path)
    w.upload([item('verify-source', 1, status='compile_fail', fail_stage='mlir', summary='one'),
              item('verify-target', 2, status='compile_fail', fail_stage='mlir', summary='two')])
    source, target = [row['issue_id'] for row in issues.list_issues(w.store)['issues']]
    claim = issues.claim(w.store, w.client, dict(request_key=w.key(), issue_id=source, agent_id='source-agent'))
    issues.verify(w.store, w.client, source, dict(FIX, request_key=w.key(), lease_id=claim['lease_id']))
    claim_target = issues.claim(w.store, w.client, dict(request_key=w.key(), issue_id=target, agent_id='target-agent'))
    issues.verify(w.store, w.client, target, dict(FIX, request_key=w.key(), lease_id=claim_target['lease_id']))
    conn = w.store.reader()
    assert db.scalar(conn, 'test.pending', "SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND status='pending'", (source,)) > 0
    issues.merge(w.store, w.client, source, dict(request_key=w.key(), into=target))
    assert db.scalar(conn, 'test.source_tasks', "SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND status<>'cancelled'", (source,)) == 0
    assert db.scalar(conn, 'test.target_tasks', "SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND status='pending'", (target,)) > 0
    assert issues.issue_detail(w.store, target)['status'] == 'verifying'


def test_concurrent_case_moves_reject_stale_membership(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    w = World(tmp_path)
    w.upload([item('concurrent-move', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    conn = w.store.reader()
    cid = db.scalar(conn, 'test.case', 'SELECT case_id FROM cases')
    source = db.scalar(conn, 'test.source', 'SELECT issue_id FROM issue_current')
    barrier = Barrier(2)
    def move(n):
        barrier.wait()
        try:
            return issue_assignment.assign(w.store, w.client, cid, dict(request_key='race-'+str(n),
                issue_type='HF', title='Race '+str(n), report='analysis', expected_issue_ids=[source]))
        except issues.IssueError as error:
            return error
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(move, [1,2]))
    winners = [result for result in results if isinstance(result, dict)]
    assert len(winners) == 1
    assert sum(isinstance(result, issues.IssueError) and result.status == 409 for result in results) == 1
    assert db.scalar(conn, 'test.hard_count', "SELECT COUNT(*) FROM issues WHERE issue_type='HF'") == 1
    assert db.scalar(conn, 'test.current', 'SELECT issue_id FROM issue_current') == winners[0]['issue_id']
    assert len(issue_assignment.history(w.store, case_id=cid)['movements']) == 2  # initial attach + manual move


def test_all_types_can_move_but_only_exact_types_merge(tmp_path):
    w = World(tmp_path)
    w.upload([item('type-matrix', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    conn = w.store.reader()
    cid = db.scalar(conn, 'test.case', 'SELECT case_id FROM cases')
    ids = {}
    for kind in sorted(issue_assignment.TYPES):
        moved = issue_assignment.assign(w.store, w.client, cid,
            dict(request_key=w.key(), issue_type=kind, title=kind, report='analysis '+kind))
        identity = moved['issue_id']
        ids[kind] = identity
        assert identity.startswith(kind)
        assert issues.issue_detail(w.store, identity)['issue_type'] == kind
        assert db.scalar(conn, 'test.current', 'SELECT COUNT(DISTINCT issue_id) FROM issue_current WHERE case_id=?', (cid,)) == 1
    for source_kind, source in ids.items():
        for target_kind, target in ids.items():
            if source_kind == target_kind:
                continue
            with pytest.raises(issues.IssueError, match='identical issue types'):
                issues.merge(w.store, w.client, source, dict(request_key=w.key(), into=target))
    for kind, target in ids.items():
        source = issue_assignment.assign(w.store, w.client, cid,
            dict(request_key=w.key(), issue_type=kind, title=kind+' duplicate', report='duplicate analysis'))['issue_id']
        result = issues.merge(w.store, w.client, source, dict(request_key=w.key(), into=target))
        assert result['merged_into'] == target
        assert db.scalar(conn, 'test.target', 'SELECT issue_id FROM issue_current WHERE case_id=? LIMIT 1', (cid,)) == target


def test_passing_case_without_issue_cannot_be_assigned(tmp_path):
    w = World(tmp_path)
    w.upload([item('passing-only', 1)])
    cid = db.scalar(w.store.reader(), 'test.case', 'SELECT case_id FROM cases')
    assert issue_assignment.state(w.store.reader(), cid) == dict(members=[], dimensions=[])
    with pytest.raises(issues.IssueError, match='no failing result'):
        issue_assignment.assign(w.store, w.client, cid, dict(request_key=w.key(), issue_type='F', title='nothing'))
    assert db.scalar(w.store.reader(), 'test.current', 'SELECT COUNT(*) FROM issue_current') == 0


def test_regression_failure_without_membership_can_be_marked(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    from autofusex.server import auth
    w = World(tmp_path)
    w.upload([item('regression-target', 1),
              item('other-failure', 2, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    conn = w.store.reader()
    cid = db.scalar(conn, 'test.target', "SELECT case_id FROM cases WHERE case_id NOT IN (SELECT case_id FROM issue_current)")
    source = db.scalar(conn, 'test.source', 'SELECT issue_id FROM issues')
    revision = db.scalar(conn, 'test.revision', 'SELECT case_revision FROM cases WHERE case_id=?', (cid,))
    head = db.scalar(conn, 'test.head', 'SELECT exec_id FROM execution_heads WHERE case_id=?', (cid,))
    # The candidate round failed without AF coverage; the ordinary head still passes.
    with w.store.write() as write:
        write.execute("INSERT INTO issue_cases(issue_id,case_id,role,npu_arch,backend,case_revision,round_no,result,added_at) "
                      "VALUES(?,?,'regression','910b','af-mlir',?,1,'fail',1)", (source, cid, revision))
    state = issue_assignment.state(conn, cid)
    assert state['dimensions'] == ['F']
    assert [(m['backend'], m['npu_arch'], m['exec_id'], m['issue_id']) for m in state['members']] == [('af-mlir', '910b', head, None)]
    with TestClient(create_app(w.store)) as client:
        headers = {'Authorization': 'Bearer ' + auth.issue_token(w.store, 'dev')}
        current = client.get(f'/api/cases/{cid}/issue-assignment').json()['data']
        assert current['issue_ids'] == [] and current['assignable'] and current['dimensions'] == ['F']
        body = dict(request_key='http-regression', issue_type='MF', title='Lost AF coverage', expected_issue_ids=[])
        response = client.post(f'/api/cases/{cid}/issue-assignment', json=body, headers=headers)
        assert response.status_code == 200, response.text
    target = response.json()['data']['issue_id']
    assert target.startswith('MF') and response.json()['data']['moved_memberships'] == 1
    assert db.scalar(conn, 'test.current', 'SELECT issue_id FROM issue_current WHERE case_id=?', (cid,)) == target
    assert db.scalar(conn, 'test.manual', 'SELECT exec_id FROM issue_manual_assignments WHERE case_id=?', (cid,)) == head
    assert tuple(db.fetch_one(conn, 'test.evidence', "SELECT last_exec_id,stale FROM issue_cases WHERE issue_id=? AND role='affected'", (target,))) == (head, 0)
    movement = issue_assignment.history(w.store, case_id=cid)['movements'][0]
    assert movement['from_issue_id'] is None and movement['to_issue_id'] == target and movement['source'] == 'manual'
    assert issues.issue_detail(w.store, target)['membership_status'] == 'active'
    # Refreshing the unchanged head keeps the manual decision.
    with w.store.write() as write:
        issues.reconcile(write, db.fetch_one(write, 'test.execution', 'SELECT * FROM executions WHERE exec_id=?', (head,)))
    assert db.scalar(conn, 'test.current', 'SELECT issue_id FROM issue_current WHERE case_id=?', (cid,)) == target


def test_unsupported_head_without_membership_can_be_marked(tmp_path):
    w = World(tmp_path)
    w.upload([item('no-coverage', 1, status='unsupported')])
    conn = w.store.reader()
    cid = db.scalar(conn, 'test.case', 'SELECT case_id FROM cases')
    assert not db.scalar(conn, 'test.current', 'SELECT COUNT(*) FROM issue_current WHERE case_id=?', (cid,))
    assert issue_assignment.state(conn, cid)['dimensions'] == ['F']
    moved = issue_assignment.assign(w.store, w.client, cid, dict(request_key=w.key(), issue_type='F', title='unsupported head'))
    assert db.scalar(conn, 'test.current', 'SELECT COUNT(*) FROM issue_current WHERE case_id=? AND issue_id=?', (cid, moved['issue_id'])) == 1


def test_manual_membership_survives_new_unclassified_heads(tmp_path):
    w = World(tmp_path)
    w.upload([item('no-coverage', 1, status='unsupported')])
    conn = w.store.reader()
    cid = db.scalar(conn, 'test.case', 'SELECT case_id FROM cases')
    moved = issue_assignment.assign(w.store, w.client, cid, dict(request_key=w.key(), issue_type='HF', title='no coverage', report='analysis'))
    # A later retest/regression head with the same unsupported result keeps the decision.
    w.upload([item('no-coverage-again', 1, status='unsupported', created=2000)], kind='retest')
    assert db.scalar(conn, 'test.current', 'SELECT issue_id,exec_id FROM issue_current WHERE case_id=?', (cid,)) == moved['issue_id']
    assert db.scalar(conn, 'test.manual', 'SELECT exec_id FROM issue_manual_assignments WHERE case_id=?', (cid,)) == db.scalar(
        conn, 'test.head', 'SELECT exec_id FROM execution_heads WHERE case_id=?', (cid,))
    assert issues.issue_detail(w.store, moved['issue_id'])['membership_status'] == 'active'
    # A genuinely failing head clusters on its own; a passing head releases the case.
    w.upload([item('real-failure', 1, status='compile_fail', fail_stage='mlir', summary='error', created=3000)], kind='retest')
    assert db.scalar(conn, 'test.current', 'SELECT issue_id FROM issue_current WHERE case_id=?', (cid,)) != moved['issue_id']
    other = db.scalar(conn, 'test.current', 'SELECT issue_id FROM issue_current WHERE case_id=?', (cid,))
    issue_assignment.assign(w.store, w.client, cid, dict(request_key=w.key(), target_issue_id=moved['issue_id']))
    w.upload([item('passing-later', 1, created=4000)], kind='retest')
    assert db.scalar(conn, 'test.current', 'SELECT COUNT(*) FROM issue_current WHERE case_id=?', (cid,)) == 0
    assert issues.issue_detail(w.store, moved['issue_id'])['membership_status'] == 'empty'
    assert db.scalar(conn, 'test.other', 'SELECT COUNT(*) FROM issue_current WHERE issue_id=?', (other,)) == 0


@pytest.mark.parametrize('rerun_result', ['compile_fail', 'pass'])
def test_previous_round_transfer_inherits_after_execution_and_moves_only_on_close(tmp_path, rerun_result):
    from autofusex.server import retests
    from tests.platform.test_issues import FIX, INSTALLED, seed

    w = World(tmp_path)
    w.upload([item('affected', 1, status='compile_fail', fail_stage='schedule',
                   summary='Schedule failed at 0x1f tile 32'),
              item('regression-mlir', 2), item('regression-legacy', 2, backend='af-legacy')])
    conn = w.store.reader()
    source, cid = conn.execute('SELECT issue_id,case_id FROM issue_current').fetchone()
    issues.claim(w.store, w.client, dict(request_key=w.key(), agent_id='dev', issue_id=source))
    issues.verify(w.store, w.admin, source, dict(FIX, request_key=w.key()))
    task = w.claim_tasks()[0]
    assert w.run_tasks([task], lambda _: 'compile_fail')[0]['result'] == 'fail'
    mark = dict(task_id=task['task_id'], npu_arch=task['npu_arch'], issue_type='F')
    first = issue_assignment.assign(w.store, w.client, cid,
        dict(mark, request_key=w.key(), title='original destination'))['issue_id']
    assert w.issue(source)['status'] == 'regressing'
    assert issues.issue_cases(w.store, source, scope='current')['cases'][0]['pending_target_issue_id'] == first
    second = issue_assignment.assign(w.store, w.client, cid,
        dict(mark, request_key=w.key(), title='updated destination'))['issue_id']
    assert w.issue(source)['round_no'] == 2
    regression = w.claim_tasks()
    assert [row['case_key'] for row in regression] == [seed(2)]
    w.run_tasks(regression, lambda _: 'compile_fail')
    assert w.issue(source)['status'] == 'claimed'

    candidate = dict(fix_version='9.3.1', fix_sha256='d'*64)
    installed = dict(INSTALLED, **{'af-mlir': {'version': candidate['fix_version'], 'sha256': candidate['fix_sha256']}})
    issues.verify(w.store, w.admin, source, dict(candidate, request_key=w.key()))
    rerun = w.claim_tasks(installed)
    assert [row['case_key'] for row in rerun] == [seed(1)]
    result = w.run_tasks(rerun, lambda _: rerun_result, installed)[0]
    assert result['result'] == ('pass' if rerun_result == 'pass' else 'skip')
    row = retests.round_tasks(w.store, source, 3)[0]
    assert row['exec_uuid']
    assert row['target_issue_id'] == (None if rerun_result == 'pass' else second)
    assert conn.execute('SELECT issue_id FROM issue_current WHERE case_id=?', (cid,)).fetchone()[0] == source
    issues.close(w.store, w.admin, source, dict(request_key=w.key(), reason='done'))
    assert conn.execute('SELECT issue_id FROM issue_current WHERE case_id=?', (cid,)).fetchone()[0] == (
        source if rerun_result == 'pass' else second)


@pytest.mark.parametrize('peer_state', ['pending', 'leased', 'expired', 'passed'])
def test_pending_mark_refreshes_other_frozen_regression(tmp_path, peer_state):
    from tests.platform.test_issues import FIX, seed
    from autofusex.server import regression

    w = World(tmp_path)
    w.upload([item('source-failure', 1, status='runtime_fail', summary='source'),
              item('peer-failure', 2, status='compile_fail', fail_stage='mlir', summary='peer'),
              item('shared-mlir', 3), item('shared-legacy', 3, backend='af-legacy')])
    conn = w.store.reader()
    source, peer = [r[0] for r in conn.execute('SELECT issue_id FROM issue_current ORDER BY case_id')]
    for identity, principal in ((source, w.client), (peer, w.admin)):
        issues.claim(w.store, principal, dict(issue_id=identity, agent_id=identity, request_key=w.key()))
        issues.verify(w.store, w.admin, identity, dict(FIX, request_key=w.key(), user_ids=['dev']))
    w.run_tasks(w.claim_tasks(), lambda _: 'pass')
    source_task, = w.claim_tasks(limit=1)
    peer_tasks = [] if peer_state == 'pending' else w.claim_tasks()
    if peer_state == 'passed':
        w.run_tasks(peer_tasks, lambda _: 'pass')
    assert source_task['issue_id'] == source and source_task['case_key'] == seed(3)
    w.run_tasks([source_task], lambda _: 'compile_fail')
    cid = conn.execute('SELECT case_id FROM cases WHERE case_key=?', (seed(3),)).fetchone()[0]
    issue_assignment.assign(w.store, w.client, cid, dict(task_id=source_task['task_id'], npu_arch='910b',
        issue_type='F', title='pending target', request_key=w.key()))
    assert conn.execute('SELECT 1 FROM issue_current WHERE case_id=?', (cid,)).fetchone() is None
    if peer_state == 'expired':
        with w.store.write() as writer:
            writer.execute('UPDATE retest_tasks SET lease_expires_at=0 WHERE task_id=?', (peer_tasks[0]['task_id'],))
        assert w.claim_tasks() == []
    if peer_state == 'leased':
        assert w.run_tasks(peer_tasks, lambda _: 'compile_fail')[0]['result'] == 'skip'
    row, = issues.issue_cases(w.store, peer, role='regression')['cases']
    assert row['result'] == ('pass' if peer_state == 'passed' else 'skip')
    assert row['regression_exclusion'] == 'case_assignment_pending'
    assert regression.preview(w.store, peer)['cases'] == []
    assert w.issue(peer)['status'] == 'summarizing'


def test_unfrozen_sentinel_replaced_in_same_category_on_head_change(tmp_path):
    from autofusex.server import regression
    from autofusex.server.ingest import update_settings
    from tests.platform.test_issues import case, seed

    w = World(tmp_path)
    w.upload([item('origin-failure', 1, status='compile_fail', fail_stage='mlir', summary='origin')])
    iid = w.store.reader().execute('SELECT issue_id FROM issue_current').fetchone()[0]
    for n in (2, 3):
        for backend in ('af-mlir', 'af-legacy'):
            w.upload([item(f'{backend}-{n}', n, backend=backend, c=case(n, category='reduce'))])
    update_settings(w.store, 'root', {'regression.shares': dict(neighbor=0, sentinel=100, history=0, random=0),
                                      'regression.budget': 1}, {'regression.shares': 1, 'regression.budget': 1})

    def pick():
        selected, = regression.preview(w.store, iid)['cases']
        return selected['case_key'], selected['reason']

    assert pick() == (seed(3), 'sentinel')
    w.upload([item('changed-legacy', 3, backend='af-legacy', status='runtime_fail', created=2000,
                   summary='environment failure', c=case(3, category='reduce'))])
    assert pick() == (seed(2), 'sentinel')
