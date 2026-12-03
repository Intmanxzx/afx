import pytest

from autofusex.server import issues, regression
from test_issues import World, item, seed


@pytest.mark.parametrize('pinned', [False, True])
@pytest.mark.parametrize('other', ['missing', 'compile_fail', 'accuracy_fail', 'unchecked', 'unsupported',
                                   'old_revision', 'other_chip', 'old_pass', 'pass'])
def test_regression_requires_both_af_heads_on_same_revision_and_chip(tmp_path, pinned, other):
    w = World(tmp_path)
    w.upload([item('issue-failure', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed'),
              item('candidate-mlir', 2)])
    iid = issues.list_issues(w.store)['issues'][0]['issue_id']
    if other != 'missing':
        extra = {}
        if other in {'compile_fail', 'unsupported'}:
            extra['status'] = other
        elif other == 'accuracy_fail':
            extra['accuracy'] = 'fail'
        elif other == 'unchecked':
            extra['accuracy'] = None
        elif other == 'other_chip':
            extra['npu_arch'] = '950'
        w.upload([item('candidate-legacy', 2, backend='af-legacy', **extra)])
        if other == 'old_revision':
            with w.store.write() as conn:
                conn.execute("UPDATE executions SET case_revision=0 WHERE exec_uuid='candidate-legacy'")
        if other == 'old_pass':
            w.upload([item('latest-legacy-fail', 2, backend='af-legacy', status='runtime_fail', created=2000)])
    if pinned:
        regression.add_pins(w.store, w.admin, dict(request_key=w.key(), scope='global', case_keys=[seed(2)]))
    selected = regression.preview(w.store, iid)['cases']
    assert bool(selected) == (other == 'pass')
    if selected:
        assert selected[0]['case_key'] == seed(2)
        assert selected[0]['npu_arch'] == '910b'
        if pinned:
            assert selected[0]['reason'] == 'pinned'


def test_af_pair_pass_does_not_require_triton_or_eager(tmp_path):
    w = World(tmp_path)
    w.upload([item('issue-failure', 1, status='compile_fail', fail_stage='schedule', summary='Schedule failed'),
              item('candidate-mlir', 2), item('candidate-legacy', 2, backend='af-legacy'),
              item('candidate-triton', 2, backend='triton-npu', status='runtime_fail'),
              item('candidate-eager', 2, backend='eager-npu', status='unsupported')])
    iid = next(r['issue_id'] for r in issues.list_issues(w.store)['issues'] if r['backend'] == 'af-mlir')
    assert [c['case_key'] for c in regression.preview(w.store, iid)['cases']] == [seed(2)]


def test_original_issue_backend_requirement_is_retained(tmp_path):
    w = World(tmp_path)
    w.upload([item('issue-triton-fail', 1, status='runtime_fail', summary='issue failed'),
              item('candidate-mlir', 2), item('candidate-legacy', 2, backend='af-legacy'),
              item('candidate-triton', 2, backend='triton-npu', status='runtime_fail')])
    iid = next(r['issue_id'] for r in issues.list_issues(w.store)['issues'] if r['backend'] == 'af-mlir')
    with w.store.write() as conn:
        conn.execute("UPDATE issue_cases SET backend='triton-npu' WHERE issue_id=?", (iid,))
    assert regression.preview(w.store, iid)['cases'] == []
    w.upload([item('candidate-triton-pass', 2, backend='triton-npu', created=2000)])
    assert [c['case_key'] for c in regression.preview(w.store, iid)['cases']] == [seed(2)]
