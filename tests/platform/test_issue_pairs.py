import pytest

from test_platform import env, upload, body, item, case, SEED_B


@pytest.mark.parametrize('dimension,prefix,status,accuracy,kernel', [
    ('function', 'F', 'compile_fail', None, None),
    ('accuracy', 'A', 'pass', 'fail', None),
    ('performance', 'P', 'pass', 'pass', 200),
])
def test_scopes_share_number_and_have_independent_priority(env, dimension, prefix, status, accuracy, kernel):
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('pair-anchor-001', backend='triton-npu', kernel=100),
        item('pair-target-001', status=status, accuracy=accuracy, kernel=kernel),
    ]))
    general = store.reader().execute('SELECT * FROM issues WHERE dimension=?', (dimension,)).fetchone()
    assert general['issue_id'].startswith(prefix)
    assert general['treatment'] == 'low'
    upload(ingestor, principal, body([
        item('pair-legacy-001', backend='af-legacy', kernel=100),
    ], key='legacy-pass'))
    scoped = store.reader().execute("SELECT * FROM issues WHERE dimension=? AND comparison_scope='mlir'", (dimension,)).fetchone()
    assert scoped['issue_id'] == 'M' + general['issue_id']
    assert scoped['treatment'] == 'normal'
    from autofusex.server import issues
    assert [r['issue_id'] for r in issues.list_issues(store, comparison_scope='mlir')['issues']] == [scoped['issue_id']]
    assert store.reader().execute("SELECT issue_id FROM issue_current WHERE backend='af-mlir'").fetchone()[0] == scoped['issue_id']
    upload(ingestor, principal, body([
        item('pair-legacy-fail', backend='af-legacy', status='timeout', created=2000),
    ], key='legacy-fail'))
    # The old general issue closed when its last member moved to the M scope.
    # A later failure in that scope follows the existing closed-issue successor flow.
    assert issues.issue_detail(store, general['issue_id'])['status'] == 'closed'
    assert issues.issue_detail(store, scoped['issue_id'])['status'] == 'closed'
    current = store.reader().execute("SELECT i.* FROM issue_current c JOIN issues i USING(issue_id) "
                                     "WHERE c.backend='af-mlir'").fetchone()
    assert current['similar_to'] == general['issue_id']
    assert current['status'] == 'open'
    assert current['comparison_scope'] == 'general'


@pytest.mark.parametrize('phase', ['verifying', 'regressing'])
def test_new_case_during_verification_creates_high_priority_successor(env, phase):
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('frozen-legacy-001', backend='af-legacy'),
        item('frozen-mlir-001', status='compile_fail'),
    ]))
    original = store.reader().execute("SELECT * FROM issues WHERE comparison_scope='mlir'").fetchone()
    with store.write() as conn:
        conn.execute("UPDATE issues SET status=? WHERE issue_id=?", (phase, original['issue_id']))
    upload(ingestor, principal, body([
        item('frozen-legacy-002', backend='af-legacy', c=case(SEED_B)),
        item('frozen-mlir-002', status='compile_fail', c=case(SEED_B)),
    ], key='new-case'))
    successor = store.reader().execute('SELECT * FROM issues WHERE similar_to=?', (original['issue_id'],)).fetchone()
    assert successor['issue_id'].startswith('MF')
    assert successor['treatment'] == 'high'
    assert successor['pair_no'] != original['pair_no']
    from autofusex.server.issue_comparison_refresh import refresh
    before = list(map(tuple, store.reader().execute('SELECT * FROM issue_current ORDER BY case_id,backend,npu_arch')))
    report = refresh(store, apply=True)
    assert report['new_issues'] == []
    assert report['moved'] == 0
    assert list(map(tuple, store.reader().execute('SELECT * FROM issue_current ORDER BY case_id,backend,npu_arch'))) == before


def test_refresh_preview_rollback_and_idempotent_apply(env):
    from autofusex.server.issue_comparison_refresh import refresh
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('migrate-target-001', status='compile_fail'),
        item('migrate-legacy-001', backend='af-legacy', accuracy='fail'),
    ]))
    original = store.reader().execute("SELECT issue_id FROM issue_current WHERE backend='af-mlir'").fetchone()[0]
    # Simulate a pre-upgrade database whose head facts have not been reclassified.
    with store.write() as conn:
        conn.execute("UPDATE executions SET accuracy_status='pass' WHERE backend='af-legacy'")
        conn.execute('DELETE FROM case_comparisons')
    preview = refresh(store)
    assert 'M' + original in preview['new_issues']
    assert store.reader().execute('SELECT COUNT(*) FROM case_comparisons').fetchone()[0] == 0
    report = refresh(store, apply=True)
    assert 'M' + original in report['new_issues']
    assert refresh(store, apply=True)['new_issues'] == []
    assert refresh(store, apply=True)['moved'] == 0


@pytest.mark.parametrize('status,accuracy', [('compile_fail', None), ('pass', 'fail')])
def test_receipt_keeps_submitted_scope_after_legacy_changes(env, status, accuracy):
    from autofusex.server import issues
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('receipt-legacy-001', backend='af-legacy'),
        item('receipt-mlir-001', status=status, accuracy=accuracy),
    ]))
    original = store.reader().execute("SELECT issue_id FROM issue_current WHERE backend='af-mlir'").fetchone()[0]
    with store.write() as conn:
        conn.execute("UPDATE issues SET status='verifying' WHERE issue_id=?", (original,))
    upload(ingestor, principal, body([
        item('receipt-legacy-002', backend='af-legacy', status='timeout', created=2000),
    ], key='changed-legacy'))
    upload(ingestor, principal, body([
        item('receipt-mlir-002', status=status, accuracy=accuracy, created=3000),
    ], key='verify-upload', run='verify-run', kind='verify'))
    with store.write() as conn:
        execution = conn.execute("SELECT * FROM executions WHERE exec_uuid='receipt-mlir-002'").fetchone()
        assert issues.reconcile(conn, execution, source_id=original) == original
        assert conn.execute("SELECT result FROM issue_cases WHERE issue_id=?", (original,)).fetchone()[0] == 'fail'


def test_refresh_audit_preserves_raw_data_and_lifecycle(env):
    import runpy
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('audit-target-001', status='compile_fail'),
        item('audit-legacy-001', backend='af-legacy'),
    ]))
    audit = runpy.run_path('tools/comparison_refresh_audit.py')['audit']
    result = audit(store.dir)
    assert result['integrity'] == 'ok'
    assert result['second']['moved'] == 0
    assert result['preserved']['executions']['count'] == 2
    invariants = runpy.run_path('tools/comparison_invariants.py')['check'](store.dir)
    assert invariants['error_count'] == 0


def test_private_snapshot_restores_for_refresh_audit(env, tmp_path):
    import runpy
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('snapshot-legacy-001', backend='af-legacy'),
        item('snapshot-mlir-001', status='compile_fail'),
    ]))
    destination = tmp_path / 'snapshot'
    runpy.run_path('tools/comparison_snapshot.py')['snapshot'](store.dir, destination)
    result = runpy.run_path('tools/comparison_refresh_audit.py')['audit'](destination)
    assert result['preserved']['executions']['count'] == 2
    assert result['integrity'] == 'ok'


def test_mf_verification_runs_independently_of_general_pair(tmp_path):
    from test_issues import World, item as execution, FIX
    from autofusex.server import issues
    world = World(tmp_path)
    world.upload([
        execution('lifecycle-legacy', 1, backend='af-legacy'),
        execution('lifecycle-mf', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed at 0x1f tile 32'),
        execution('lifecycle-f', 2, status='compile_fail', fail_stage='schedule', summary='Schedule failed at 0x1f tile 32'),
        execution('lifecycle-pass', 10),
    ])
    rows = issues.list_issues(world.store)['issues']
    mf = next(r for r in rows if r['comparison_scope'] == 'mlir')['issue_id']
    general = next(r for r in rows if r['comparison_scope'] == 'general')['issue_id']
    assert mf == 'M' + general
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(),issue_id=mf,agent_id='mf-lifecycle'))
    issues.verify(world.store,world.agent,mf,dict(FIX,request_key=world.key(),lease_id=lease['lease_id']))
    tasks = world.claim_tasks()
    assert len(tasks) == 1 and tasks[0]['issue_id'] == mf
    world.run_tasks(tasks, lambda key: 'pass')
    assert world.issue(mf)['rounds'][0]['outcome'] == 'passed'
    assert world.issue(general)['status'] == 'open'
    assert world.issue(general)['rounds'] == []
