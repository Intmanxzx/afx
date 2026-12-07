import json

import pytest

from test_issues import FIX, INSTALLED, World, item, seed
from autofusex.server import issues, queries, retests, schema
from autofusex.server.issues import IssueError
from autofusex.server.ingest import check_stats


@pytest.mark.parametrize('kind', ['retest', 'verify', 'regress'])
def test_coverage_receipt_retires_current_failure_and_preserves_history(tmp_path, kind):
    w = World(tmp_path)
    w.upload([item('original-failure', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    issue_id = issues.list_issues(w.store)['issues'][0]['issue_id']
    if kind == 'retest':
        retests.create_manual(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=['af-mlir'],
        update_latest_result=True))
    else:
        lease = issues.claim(w.store, w.agent, dict(request_key=w.key(), issue_id=issue_id, agent_id='coverage'))
        issues.verify(w.store, w.agent, issue_id, dict(FIX, request_key=w.key(), lease_id=lease['lease_id']))
        if kind == 'regress':
            with w.store.write() as conn:
                conn.execute("UPDATE issue_rounds SET kind='regress' WHERE issue_id=?", (issue_id,))
                conn.execute("UPDATE issue_cases SET role='regression' WHERE issue_id=?", (issue_id,))
    task = w.claim_tasks()[0]
    body = dict(request_key=w.key(), lease_id=task['lease_id'], installed=INSTALLED,
                exec_uuids=[], terminal_reason='no_autofuse_coverage',
                coverage_environment={'cann': '9.2', 'torch_npu': 'post8'},
                coverage_evidence=[dict(backend='af-mlir', autofuse_coverage=dict(no_coverage=True, candidates=0))])
    retests.complete(w.store, w.client, task['task_id'], dict(body))
    retests.complete(w.store, w.client, task['task_id'], dict(body))
    history = queries.case_history(w.store, seed(1))['executions']
    assert len(history) == 2
    assert history[0]['function_status'] == 'unsupported'
    assert history[0]['invalid_reason'] == 'no_autofuse_coverage'
    assert history[0]['run_kind'] == kind
    assert history[1]['function_status'] == 'compile_fail'
    assert w.issue(issue_id)['current_case_count'] == (0 if kind == 'retest' else 1)
    stats = queries.backend_stats(w.store, 'af-mlir')['groups'][0]
    assert stats['unsupported'] == int(kind == 'retest') and stats['function_fail'] == int(kind != 'retest')
    assert not check_stats(w.store)
    if kind != 'retest':
        assert w.issue(issue_id)['rounds'][0]['outcome'] == 'failed'


@pytest.mark.parametrize('changed', ['newer_result', 'revision'])
def test_late_coverage_cannot_replace_newer_or_changed_case(tmp_path, changed):
    w = World(tmp_path)
    w.upload([item('initial-failure', 1, status='compile_fail', summary='Schedule failed')])
    retests.create_manual(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=['af-mlir']))
    task = w.claim_tasks()[0]
    if changed == 'newer_result':
        w.upload([item('future-result', 1, created=10**13)], kind='retest')
    else:
        with w.store.write() as conn:
            conn.execute('UPDATE cases SET case_revision=2')
    head = tuple(w.store.reader().execute('SELECT * FROM execution_heads').fetchone())
    retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(),
        lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
    assert tuple(w.store.reader().execute('SELECT * FROM execution_heads').fetchone()) == head


def test_upgrade_backfills_all_coverage_receipts_once(tmp_path):
    from unittest.mock import patch
    w = World(tmp_path)
    w.upload([item('backfill-failure', 1, status='compile_fail', summary='Schedule failed')])
    issue_id = issues.list_issues(w.store)['issues'][0]['issue_id']
    retests.create_manual(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=['af-mlir'],
    update_latest_result=True))
    task = w.claim_tasks()[0]
    with patch('autofusex.server.coverage_results.record'):
        retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(),
            lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
    with w.store.write() as conn:
        conn.execute('DELETE FROM schema_migrations WHERE version=56')
    with w.store.connect(readonly=False) as conn:
        schema.apply(conn, 'main', schema.CORE)
        schema.apply(conn, 'main', schema.CORE)
    assert check_stats(w.store)
    assert not check_stats(w.store)
    assert w.issue(issue_id)['current_case_count'] == 0
    history = queries.case_history(w.store, seed(1))['executions']
    assert len(history) == 2 and history[0]['function_status'] == 'unsupported'
    assert history[1]['exec_uuid'] == 'backfill-failure'


@pytest.mark.parametrize('coverage_receipt', [False, True])
def test_manual_retest_updates_current_result_only_when_requested(tmp_path, coverage_receipt):
    from autofusex.server.ingest import check_stats
    w = World(tmp_path)
    w.upload([item('original-failure', 1, status='compile_fail', summary='Schedule failed')])
    issue_id = issues.list_issues(w.store)['issues'][0]['issue_id']
    head = tuple(w.store.reader().execute('SELECT * FROM execution_heads').fetchone())

    def retest(request_key, **options):
        retests.create_manual(w.store, w.client, dict(request_key=request_key, case_keys=[seed(1)],
            backends=['af-mlir'], **options))
        return w.claim_tasks()[0]

    def stats():
        group = queries.backend_stats(w.store, 'af-mlir')['groups'][0]
        return group['function_fail'], group['unsupported'], group['pass']

    # The default keeps the uploaded retest as history only.
    task = retest('default')
    if coverage_receipt:
        retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(), lease_id=task['lease_id'],
            installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
    else:
        w.upload([item('history-only', 1, created=2000)], kind='retest', run=task['run_uuid'])
        retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(), lease_id=task['lease_id'],
            installed=INSTALLED, exec_uuids=['history-only']))
    history = queries.case_history(w.store, seed(1))['executions']
    assert len(history) == 2 and history[0]['run_kind'] == 'retest'
    assert [e['is_head'] for e in history] == [False, True]
    assert history[1]['function_status'] == 'compile_fail'
    assert tuple(w.store.reader().execute('SELECT * FROM execution_heads').fetchone()) == head
    assert stats() == (1, 0, 0) and w.issue(issue_id)['current_case_count'] == 1
    assert not check_stats(w.store)

    # Opting in lets the newer retest result replace the current result.
    task = retest('opt-in', update_latest_result=True)
    if coverage_receipt:
        retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(), lease_id=task['lease_id'],
            installed=INSTALLED, exec_uuids=[], terminal_reason='no_autofuse_coverage'))
        expected = (0, 1, 0)
    else:
        w.upload([item('new-current', 1, created=3000)], kind='retest', run=task['run_uuid'])
        retests.complete(w.store, w.client, task['task_id'], dict(request_key=w.key(), lease_id=task['lease_id'],
            installed=INSTALLED, exec_uuids=['new-current']))
        expected = (0, 0, 1)
    history = queries.case_history(w.store, seed(1))['executions']
    assert history[0]['is_head'] and history[0]['function_status'] == ('unsupported' if coverage_receipt else 'pass')
    assert not history[1]['is_head'] and history[2]['exec_uuid'] == 'original-failure'
    assert stats() == expected and w.issue(issue_id)['current_case_count'] == 0
    assert not check_stats(w.store)


def test_manual_retest_rejects_non_boolean_update_option(tmp_path):
    w = World(tmp_path)
    w.upload([item('invalid-option', 1)])
    with pytest.raises(IssueError, match='update_latest_result'):
        retests.create_manual(w.store, w.client, dict(request_key='invalid', case_keys=[seed(1)],
            backends=['af-mlir'], update_latest_result='yes'))
