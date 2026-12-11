import sqlite3

import pytest

from retest_plan_helpers import queue_cases
from autofusex.server import issues, retests, schema
from test_issues import FIX, INSTALLED, World, item, seed



def prepare(tmp_path, kind, passing=True):
    w = World(tmp_path)
    w.upload([item('original-error', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    iid = issues.list_issues(w.store)['issues'][0]['issue_id']
    issues.claim(w.store, w.client, dict(request_key=w.key(), issue_id=iid, agent_id='baseline'))
    if passing:
        w.upload([item('passing-baseline', 1, created=2000)], kind='retest')
        w.upload([item('later-error', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed', created=3000)])
    if kind == 'retest':
        queue_cases(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=['af-mlir']))
    else:
        issues.verify(w.store, w.admin, iid, dict(FIX, request_key=w.key()))
        if kind == 'regress':
            with w.store.write() as conn:
                conn.execute("UPDATE issue_rounds SET kind='regress' WHERE issue_id=?", (iid,))
                conn.execute("UPDATE issue_cases SET role='regression' WHERE issue_id=?", (iid,))
    return w, iid, w.claim_tasks()[0]


@pytest.mark.parametrize('kind', ['verify', 'regress', 'retest'])
@pytest.mark.parametrize('outcome', ['pass', 'other_error', 'accuracy', 'no_autofuse_coverage',
                                    'reference_worker_failed', 'record_failed', 'wrong_package'])
def test_historically_passing_target_requires_pass(tmp_path, kind, outcome):
    w, iid, task = prepare(tmp_path, kind)
    baseline = w.store.reader().execute('SELECT baseline_exec_id,baseline_pass FROM retest_tasks WHERE task_id=?', (task['task_id'],)).fetchone()
    assert baseline['baseline_pass'] == 1
    assert w.store.reader().execute('SELECT exec_uuid FROM executions WHERE exec_id=?', (baseline[0],)).fetchone()[0] == 'passing-baseline'
    payload = dict(request_key=w.key(), lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[])
    if outcome in {'no_autofuse_coverage', 'reference_worker_failed', 'record_failed'}:
        payload['terminal_reason'] = outcome
    else:
        extra = dict(status='runtime_fail', summary='different operator error', fail_stage='runtime') if outcome == 'other_error' else {}
        if outcome == 'accuracy':
            extra['accuracy'] = 'fail'
        w.upload([item('candidate-result', 1, created=5000, **extra)], kind=kind, run=task['run_uuid'])
        payload['exec_uuids'] = ['candidate-result']
        if outcome == 'wrong_package':
            payload['installed'] = {'af-mlir': dict(version='wrong', sha256='b'*64)}
    result = retests.complete(w.store, w.client, task['task_id'], payload)
    expected = 'pass' if outcome == 'pass' or outcome == 'wrong_package' and kind == 'retest' else 'fail'
    if kind == 'verify' and outcome in {'other_error', 'accuracy'}:
        expected = 'skip'
    assert result['result'] == expected
    row = w.store.reader().execute('SELECT * FROM retest_tasks WHERE task_id=?', (task['task_id'],)).fetchone()
    assert row['status'] == 'done' and row['baseline_exec_id'] == baseline[0]
    if kind != 'retest':
        rnd = w.issue(iid)['rounds'][0]
        assert rnd['outcome'] == ('passed' if expected in {'pass', 'skip'} else 'failed')
        if expected == 'fail':
            assert rnd['fail_count'] == 1 and w.issue(iid)['status'] != 'summarizing'
            role = 'affected' if kind == 'verify' else 'regression'
            assert issues.issue_cases(w.store, iid, role=role)['cases'][0]['result'] == 'fail'
    if expected == 'skip':
        assert result['detail'] == 'verification_error_changed'


@pytest.mark.parametrize('kind', ['verify', 'regress'])
def test_previously_failing_target_can_transfer(tmp_path, kind):
    w, iid, task = prepare(tmp_path, kind, passing=False)
    w.upload([item('new-error', 1, status='runtime_fail', fail_stage='runtime', summary='different operator error', created=5000)],
             kind=kind, run=task['run_uuid'])
    result = retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(),
        lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=['new-error']))
    if kind == 'verify':
        assert result['result'] == 'skip' and result['detail'] == 'verification_error_changed'
        assert w.issue(iid)['rounds'][0]['outcome'] == 'passed'
    else:
        assert result['result'] == 'fail' and not result['detail'].startswith('→ ')
        assert w.issue(iid)['rounds'][0]['outcome'] == 'failed'
        assert w.issue(iid)['current_case_count'] == 1


@pytest.mark.parametrize('kind', ['verify', 'regress', 'retest'])
def test_migration_corrects_false_success_and_is_idempotent(tmp_path, kind):
    w, iid, task = prepare(tmp_path, kind)
    with w.store.write() as conn:
        conn.execute("UPDATE retest_tasks SET status='done',result='skip',detail='→ MF999',finished_at=1234 WHERE task_id=?", (task['task_id'],))
        if kind != 'retest':
            conn.execute("UPDATE issue_cases SET result='skip' WHERE issue_id=?", (iid,))
            conn.execute("UPDATE issue_rounds SET outcome='passed',finished_at=1234 WHERE issue_id=?", (iid,))
            conn.execute("UPDATE issues SET status='summarizing' WHERE issue_id=?", (iid,))
            issues.event(conn, iid, 'system', kind + '_passed', 'regressing', 'summarizing', 'old false success')
        conn.execute('DELETE FROM schema_migrations WHERE version=58')
    with sqlite3.connect(w.store.core_path, isolation_level=None) as conn:
        schema.apply(conn, 'main', schema.CORE)
    row = w.store.reader().execute('SELECT result,detail FROM retest_tasks WHERE task_id=?', (task['task_id'],)).fetchone()
    assert tuple(row) == ('fail', '→ MF999')
    if kind != 'retest':
        detail = w.issue(iid)
        assert detail['rounds'][0]['outcome'] == 'failed'
        assert detail['rounds'][0]['fail_count'] == 1
        assert detail['status'] == 'claimed'
        before = detail['events']
        with w.store.write() as conn:
            retests.repair_baseline_regressions(conn)
        assert w.issue(iid)['events'] == before


def test_baseline_is_scoped_to_revision_backend_and_chip(tmp_path):
    w = World(tmp_path)
    w.upload([item('only-pass', 1)])
    for backend, arch in [('af-legacy', '910b'), ('af-mlir', '950')]:
        queue_cases(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=[backend], npu_arch=arch))
    with w.store.write() as conn:
        conn.execute('UPDATE cases SET case_revision=case_revision+1')
    queue_cases(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=['af-mlir'], npu_arch='910b'))
    assert not any(r[0] for r in w.store.reader().execute('SELECT baseline_pass FROM retest_tasks'))


def test_upgrade_uses_only_preexisting_passes(tmp_path):
    w, iid, task = prepare(tmp_path, 'retest')
    w.upload([item('after-task-pass', 1, created=9000)], kind='retest')
    with w.store.write() as conn:
        cutoff = conn.execute('SELECT created_at FROM retest_tasks').fetchone()[0]
        conn.execute("UPDATE executions SET received_at=? WHERE exec_uuid='passing-baseline'", (cutoff-1,))
        conn.execute("UPDATE executions SET received_at=? WHERE exec_uuid='after-task-pass'", (cutoff+1,))
        conn.execute('DROP TRIGGER retest_baseline_insert')
        conn.execute('DROP TRIGGER retest_baseline_revision')
        conn.execute('DROP INDEX executions_passing_baseline')
        conn.execute('ALTER TABLE retest_tasks DROP COLUMN baseline_exec_id')
        conn.execute('ALTER TABLE retest_tasks DROP COLUMN baseline_pass')
        conn.execute('DELETE FROM schema_migrations WHERE version IN (57,58)')
    with sqlite3.connect(w.store.core_path, isolation_level=None) as conn:
        schema.apply(conn, 'main', schema.CORE)
    baseline = w.store.reader().execute('SELECT baseline_exec_id,baseline_pass FROM retest_tasks').fetchone()
    assert baseline['baseline_pass'] == 1
    assert w.store.reader().execute('SELECT exec_uuid FROM executions WHERE exec_id=?', (baseline[0],)).fetchone()[0] == 'passing-baseline'


def test_passing_baseline_does_not_reuse_transferred_result(tmp_path):
    from test_issue_result_reuse import ENV, claim, two_rounds
    w, iid, old = two_rounds(tmp_path, 4)
    with w.store.write() as conn:
        conn.execute('UPDATE retest_tasks SET baseline_pass=1 WHERE round_no=2')
    tasks = claim(w, ENV, limit=20)
    transferred_case = old[1]['case_id']
    leased = w.store.reader().execute('SELECT status,result FROM retest_tasks WHERE issue_id=? AND round_no=2 AND case_id=?', (iid, transferred_case)).fetchone()
    assert tuple(leased) == ('leased', None)
    assert tasks
