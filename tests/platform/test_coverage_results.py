import json

import pytest

from test_issues import FIX, INSTALLED, World, item, seed
from autofusex.server import issues, queries, retests, schema
from autofusex.server.ingest import check_stats


@pytest.mark.parametrize('kind', ['retest', 'verify', 'regress'])
def test_coverage_receipt_retires_current_failure_and_preserves_history(tmp_path, kind):
    w = World(tmp_path)
    w.upload([item('original-failure', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    issue_id = issues.list_issues(w.store)['issues'][0]['issue_id']
    if kind == 'retest':
        retests.create_manual(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=['af-mlir']))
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
    retests.create_manual(w.store, w.client, dict(request_key=w.key(), case_keys=[seed(1)], backends=['af-mlir']))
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
