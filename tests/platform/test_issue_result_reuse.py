import pytest

from autofusex.server import issues, retests
from autofusex.server.issue_retry import execution_key
from test_issues import FIX, INSTALLED, World, item


ENV = dict(torch='2.10', torch_npu='2.10', cann='9.3', autofuse_binary='a'*64, installation_id='host1')


def two_rounds(tmp_path, count=30):
    w = World(tmp_path)
    w.upload([item(f'reuse-{n:04d}', n, status='compile_fail', fail_stage='schedule',
                   summary='Schedule failed at 0x1f tile 32') for n in range(1, count + 1)])
    iid = issues.list_issues(w.store)['issues'][0]['issue_id']
    issues.claim(w.store, w.client, dict(request_key=w.key(), agent_id='reuse-agent', issue_id=iid))
    issues.verify(w.store, w.admin, iid, dict(FIX, request_key=w.key()))
    # A completed round with passes, transferred cases and two infrastructure errors.
    with w.store.write() as conn:
        conn.execute("UPDATE retest_tasks SET status='done',result='pass',execution_environment_key=?,finished_at=1",
                     (execution_key(ENV),))
        tasks = conn.execute('SELECT * FROM retest_tasks ORDER BY task_id').fetchall()
        conn.execute("UPDATE retest_tasks SET result='skip',detail='→ MF123' WHERE task_id=?", (tasks[1]['task_id'],))
        conn.execute("UPDATE retest_tasks SET result='unknown',detail='reference_worker_failed' WHERE task_id=?", (tasks[-2]['task_id'],))
        conn.execute("UPDATE retest_tasks SET status='invalid',result='invalid',detail='record_failed' WHERE task_id=?", (tasks[-1]['task_id'],))
        retests._maybe_finish(conn, iid, 1)
    assert w.issue(iid)['rounds'][0]['outcome'] == 'invalid'
    issues.verify(w.store, w.admin, iid, dict(FIX, request_key=w.key()))
    return w, iid, tasks


def claim(w, env=ENV, limit=1, who=None, installed=INSTALLED):
    return retests.claim(w.store, who or w.client, dict(request_key=w.key(), machine_id='m1',
        npu_arch='910b', installed=installed, coverage_environment=env, limit=limit))['tasks']


def test_one_claim_reuses_entire_round_before_limit_and_returns_abnormal_case(tmp_path):
    w, iid, old = two_rounds(tmp_path)
    tasks = claim(w)
    assert len(tasks) == 1
    assert tasks[0]['case_key'] == w.store.reader().execute(
        'SELECT case_key FROM cases WHERE case_id=?', (old[-2]['case_id'],)).fetchone()[0]
    rows = w.store.reader().execute(
        'SELECT status,result,detail FROM retest_tasks WHERE issue_id=? AND round_no=2 ORDER BY task_id', (iid,)).fetchall()
    assert sum(r['result'] == 'pass' for r in rows) == 27
    assert rows[1]['result'] == 'skip' and '→ MF123' in rows[1]['detail']
    assert rows[-2]['status'] == 'leased' and rows[-1]['status'] == 'pending'
    assert w.issue(iid)['status'] == 'verifying'
    # Reused transfers remain reusable in a later round, with their original meaning.
    with w.store.write() as conn:
        conn.execute("UPDATE retest_tasks SET status='invalid',result='invalid' WHERE issue_id=? AND round_no=2 AND result IS NULL", (iid,))
        retests._maybe_finish(conn, iid, 2)
    issues.verify(w.store, w.admin, iid, dict(FIX, request_key=w.key()))
    claim(w)
    assert w.store.reader().execute(
        "SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=3 AND result='skip'", (iid,)).fetchone()[0] == 1


@pytest.mark.parametrize('change', ['environment', 'missing_environment', 'sha', 'version', 'revision',
                                         'backend', 'arch', 'newer_failure', 'no_coverage', 'user', 'retry'])
def test_reuse_requires_exact_evidence_and_preserves_execution_requests(tmp_path, change):
    w, iid, old = two_rounds(tmp_path, 4)
    env, installed = dict(ENV), INSTALLED
    with w.store.write() as conn:
        if change == 'revision':
            conn.execute('UPDATE cases SET case_revision=case_revision+1 WHERE case_id=?', (old[0]['case_id'],))
        if change in ('backend', 'arch'):
            field = 'required_backend' if change == 'backend' else 'npu_arch'
            conn.execute(f'UPDATE retest_tasks SET {field}=? WHERE task_id=?', ('other', old[0]['task_id']))
        if change == 'newer_failure':
            issue = conn.execute('SELECT * FROM issues WHERE issue_id=?', (iid,)).fetchone()
            retests.create_tasks(conn, issue, 1, [(old[0]['case_id'], '910b', 'af-mlir')], FIX['fix_version'], FIX['fix_sha256'])
            # Order the newer failure before the pending target.
            pending = conn.execute('SELECT task_id FROM retest_tasks WHERE issue_id=? AND round_no=2 AND case_id=?', (iid, old[0]['case_id'])).fetchone()[0]
            conn.execute("UPDATE retest_tasks SET status='done',result='fail',execution_environment_key=? WHERE task_id=?", (execution_key(ENV), pending))
            conn.execute('UPDATE retest_tasks SET round_no=2 WHERE task_id=(SELECT MAX(task_id) FROM retest_tasks)')
        if change == 'no_coverage':
            conn.execute("UPDATE retest_tasks SET result='skip',detail='no_autofuse_coverage' WHERE task_id=?", (old[0]['task_id'],))
        if change == 'retry':
            conn.execute('UPDATE retest_tasks SET retry_environment_key=? WHERE round_no=2 AND case_id=?', (execution_key(ENV), old[0]['case_id']))
        if change in ('sha', 'version'):
            field, value = ('required_sha256', 'b'*64) if change == 'sha' else ('required_version', 'different')
            conn.execute(f'UPDATE retest_tasks SET {field}=? WHERE round_no=2', (value,))
            installed = {'af-mlir': dict(version='different' if change == 'version' else FIX['fix_version'],
                                       sha256='b'*64 if change == 'sha' else FIX['fix_sha256'])}
    if change == 'environment':
        env['cann'] = 'changed'
    if change == 'missing_environment':
        env = {}
    tasks = claim(w, env, limit=20 if change == 'newer_failure' else 1,
                  who=w.admin if change == 'user' else None, installed=installed)
    if change == 'user':
        assert tasks == []
        assert not w.store.reader().execute('SELECT 1 FROM retest_tasks WHERE round_no=2 AND result IS NOT NULL').fetchone()
    elif change == 'newer_failure':
        assert old[0]['case_id'] in {w.store.reader().execute(
            'SELECT case_id FROM retest_tasks WHERE task_id=?', (t['task_id'],)).fetchone()[0] for t in tasks}
    else:
        assert len(tasks) == 1
        assert w.store.reader().execute('SELECT case_id FROM retest_tasks WHERE task_id=?',
            (tasks[0]['task_id'],)).fetchone()[0] == old[0]['case_id']


def test_pre_upgrade_evidence_is_reused_and_keeps_execution_links(tmp_path):
    from autofusex.server.issue_retry import legacy_execution_key
    w, iid, old = two_rounds(tmp_path, 4)
    with w.store.write() as conn:
        conn.execute('UPDATE retest_tasks SET execution_environment_key=? WHERE round_no=1',
                     (legacy_execution_key(ENV),))
        execution = conn.execute('SELECT exec_id FROM executions WHERE case_id=?',
                                 (old[0]['case_id'],)).fetchone()[0]
        conn.execute('INSERT INTO retest_task_execs VALUES(?,?)', (old[0]['task_id'], execution))
    claim(w)
    row = w.store.reader().execute(
        "SELECT task_id,result,execution_environment_key FROM retest_tasks WHERE issue_id=? AND round_no=2 AND case_id=?",
        (iid, old[0]['case_id'])).fetchone()
    assert row['result'] == 'pass' and row['execution_environment_key'] == execution_key(ENV)
    assert w.store.reader().execute('SELECT exec_id FROM retest_task_execs WHERE task_id=?',
                                    (row['task_id'],)).fetchone()[0] == execution


@pytest.mark.parametrize('source_kind', ['verify', 'regress'])
@pytest.mark.parametrize('target_kind', ['verify', 'regress'])
@pytest.mark.parametrize('evidence', ['pass', 'fail', 'invalid', 'transfer', 'environment', 'retry'])
def test_cross_issue_reuse_for_verification_and_regression(tmp_path, source_kind, target_kind, evidence):
    w, iid, old = two_rounds(tmp_path, 4)
    w.upload([item('other-issue', 100, status='runtime_fail', fail_stage='runtime',
                   summary='different runtime error')])
    other = next(i['issue_id'] for i in issues.list_issues(w.store)['issues'] if i['issue_id'] != iid)
    from autofusex.server.issue_result_reuse import reuse_pending
    with w.store.write() as conn:
        conn.execute("INSERT INTO issue_rounds(issue_id,round_no,kind,fix_version,fix_sha256,started_at) VALUES(?,1,?,?,?,1)",
                     (other, source_kind, FIX['fix_version'], FIX['fix_sha256']))
        conn.execute('UPDATE retest_tasks SET issue_id=? WHERE task_id=?', (other, old[0]['task_id']))
        conn.execute('UPDATE issue_rounds SET kind=? WHERE issue_id=? AND round_no=2', (target_kind, iid))
        conn.execute('UPDATE issue_cases SET role=? WHERE issue_id=? AND round_no=2',
                     ('affected' if target_kind == 'verify' else 'regression', iid))
        execution = conn.execute('SELECT exec_id FROM executions WHERE case_id=?', (old[0]['case_id'],)).fetchone()[0]
        conn.execute('INSERT INTO retest_task_execs VALUES(?,?)', (old[0]['task_id'], execution))
        if evidence in ('fail', 'invalid', 'transfer'):
            conn.execute('UPDATE retest_tasks SET status=?,result=?,detail=? WHERE task_id=?',
                         ('invalid' if evidence == 'invalid' else 'done', 'skip' if evidence == 'transfer' else evidence,
                          '→ MF123' if evidence == 'transfer' else evidence, old[0]['task_id']))
        if evidence == 'environment':
            conn.execute("UPDATE retest_tasks SET execution_environment_key='different' WHERE task_id=?", (old[0]['task_id'],))
        if evidence == 'retry':
            conn.execute('UPDATE retest_tasks SET retry_environment_key=? WHERE issue_id=? AND round_no=2 AND case_id=?',
                         (execution_key(ENV), iid, old[0]['case_id']))
        reuse_pending(conn, iid, 2, 'af-mlir', '910b', FIX['fix_version'], FIX['fix_sha256'], execution_key(ENV))
        saved = conn.execute('SELECT task_id,status,result FROM retest_tasks WHERE issue_id=? AND round_no=2 AND case_id=?',
                             (iid, old[0]['case_id'])).fetchone()
        if evidence == 'pass':
            assert (saved['status'], saved['result']) == ('done', 'pass')
            assert conn.execute('SELECT exec_id FROM retest_task_execs WHERE task_id=?', (saved['task_id'],)).fetchone()[0] == execution
            assert conn.execute('SELECT result FROM issue_cases WHERE issue_id=? AND round_no=2 AND case_id=?',
                                (iid, old[0]['case_id'])).fetchone()[0] == 'pass'
        else:
            assert saved['status'] == 'pending' and saved['result'] is None


def test_cross_issue_newer_failure_blocks_older_pass(tmp_path):
    w, iid, old = two_rounds(tmp_path, 4)
    w.upload([item('another-failure', 100, status='runtime_fail', fail_stage='runtime', summary='different error')])
    other = next(i['issue_id'] for i in issues.list_issues(w.store)['issues'] if i['issue_id'] != iid)
    with w.store.write() as conn:
        # Both old records precede the new round; a foreign failure supersedes its pass.
        conn.execute("UPDATE retest_tasks SET case_id=?,result='fail',issue_id=? WHERE task_id=?",
                     (old[0]['case_id'], other, old[1]['task_id']))
    tasks = claim(w)
    assert len(tasks) == 1
    assert w.store.reader().execute('SELECT case_id FROM retest_tasks WHERE task_id=?',
                                    (tasks[0]['task_id'],)).fetchone()[0] == old[0]['case_id']


def test_performance_verification_keeps_its_own_comparison(tmp_path):
    w, iid, old = two_rounds(tmp_path, 4)
    w.upload([item('performance-source', 100, status='runtime_fail', fail_stage='runtime', summary='different error')])
    other = next(i['issue_id'] for i in issues.list_issues(w.store)['issues'] if i['issue_id'] != iid)
    with w.store.write() as conn:
        conn.execute("UPDATE issues SET dimension='performance' WHERE issue_id=?", (iid,))
        conn.execute('UPDATE retest_tasks SET issue_id=? WHERE task_id=?', (other, old[0]['task_id']))
    tasks = claim(w)
    assert len(tasks) == 1
    assert w.store.reader().execute('SELECT case_id FROM retest_tasks WHERE task_id=?',
                                    (tasks[0]['task_id'],)).fetchone()[0] == old[0]['case_id']
