import itertools

import pytest

from autofusex.server import comparisons
from test_platform import env, upload, body, item, case


@pytest.mark.parametrize('legacy_ok,mlir_ok', list(itertools.product((False, True), repeat=2)))
def test_all_comparison_groups(legacy_ok, mlir_ok):
    def row(ok):
        return dict(function_status='pass' if ok else 'timeout', accuracy_status='pass' if ok else None,
                    kernel_ns=100 if ok else None)
    legacy, mlir, anchor = row(legacy_ok), row(mlir_ok), row(True)
    tags = comparisons.classify(legacy, mlir, anchor, 1.2)
    assert tags == tuple(comparisons.tag(p, legacy_ok, mlir_ok) for p in 'FAP')
    assert set(tags) <= comparisons.TAGS


def test_unknown_means_absent_record_only():
    row = dict(function_status='unsupported', accuracy_status=None, kernel_ns=None)
    assert comparisons.classify(None, row, None, 1.2) == ('Unknown',) * 3
    assert comparisons.classify(row, row, None, 1.2) == ('FBothFail', 'ABothFail', 'PBothFail')
    assert len(comparisons.TAGS) == 13


def test_accuracy_and_performance_are_independent_dimensions():
    good = dict(function_status='pass', accuracy_status='pass', kernel_ns=100)
    slow = dict(good, kernel_ns=200)
    assert comparisons.classify(good, slow, good, 1.2) == (
        'FBothPass', 'ABothPass', 'PLegacyPassMlirFail')
    inaccurate = dict(good, accuracy_status='fail')
    assert comparisons.classify(good, inaccurate, good, 1.2) == (
        'FBothPass', 'ALegacyPassMlirFail', 'PLegacyPassMlirFail')
    assert comparisons.classify(good, good, None, 1.2)[2] == 'PBothFail'


def test_upload_refreshes_evidence_without_late_upload_regression(env):
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('mlir-first', status='compile_fail')]))
    def current():
        return dict(store.reader().execute("SELECT * FROM case_comparisons WHERE npu_arch='910b'").fetchone())
    assert current()['accuracy_tag'] == 'Unknown'
    upload(ingestor, principal, body([item('legacy-later', backend='af-legacy', created=2000)], key='second'))
    paired = current()
    assert paired['accuracy_tag'] == 'ALegacyPassMlirFail'
    upload(ingestor, principal, body([item('legacy-old', backend='af-legacy', status='timeout', created=500)], key='third'))
    assert current() == paired
    upload(ingestor, principal, body([item('mlir-fixed', created=3000)], key='fourth'))
    assert current()['accuracy_tag'] == 'ABothPass'


def test_chip_results_do_not_cross_pair(env):
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('legacy-a2-0001', backend='af-legacy'), item('mlir-a5-0001', npu_arch='950'),
    ]))
    rows = store.reader().execute('SELECT accuracy_tag FROM case_comparisons').fetchall()
    assert [r[0] for r in rows] == ['Unknown', 'Unknown']


def test_graph_replacement_retires_comparison_evidence(env):
    store, ingestor, principal = env
    first = case(key='B:torch/comparison', source='baize_torch', fingerprint='1' * 64)
    second = dict(first, graph_fingerprint='2' * 64)
    upload(ingestor, principal, body([
        item('graph-legacy', backend='af-legacy', c=first), item('graph-mlir', c=first),
    ]))
    upload(ingestor, principal, body([
        item('graph-replaced', c=second, created=2000),
    ], key='replacement', run='replacement-run', kind='import'))
    row = store.reader().execute('SELECT * FROM case_comparisons').fetchone()
    assert row['case_revision'] == 2
    assert row['legacy_exec_id'] is None
    assert row['accuracy_tag'] == 'Unknown'


def test_tag_search_uses_same_chip_and_exposes_evidence(env):
    from autofusex.server import queries, search
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('search-legacy-001', backend='af-legacy'),
        item('search-mlir-001', status='timeout'),
    ]))
    page = queries.case_page(store, q='tag:ALegacyPassMlirFail', page=1)
    assert page['total'] == 1
    assert page['groups'][0]['comparisons'][0]['legacy_exec_id'] is not None
    assert not queries.case_page(store, q='tag:Unknown')['groups']
    assert not queries.case_page(store, q='tag:ALegacyPassMlirFail', chips='a5')['groups']
    assert queries.backend_stats(store, 'af-mlir', q='tag:ALegacyPassMlirFail')['groups'][0]['total'] == 1
    with pytest.raises(search.SearchError):
        search.parse('tag:unrecognised')


def test_comparison_page_clamps_and_empty_total(env):
    from autofusex.server import queries
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('page-legacy-001', backend='af-legacy'),
        item('page-mlir-001', status='timeout'),
    ]))
    page = queries.case_page(store, q='tag:ALegacyPassMlirFail', results='timeout', page=99, limit=1)
    assert (page['total'], page['page'], len(page['groups'])) == (1, 1, 1)
    empty = queries.case_page(store, q='tag:ABothPass', results='pass', page=99)
    assert (empty['total'], empty['page'], empty['groups']) == (0, 1, [])


def test_result_filter_uses_covering_index():
    from autofusex.server import search
    predicate, _ = search.visual_query(results='pass,environment').head_sql()
    assert search.execution_source(predicate) == 'executions e INDEXED BY executions_filter'
    assert search.execution_source("e.log_summary LIKE 'error%'") == 'executions e'


@pytest.mark.parametrize('tag', [
    'Unknown', *[p+s for p in 'FAP' for s in
    ['LegacyPassMlirFail', 'LegacyFailMlirPass', 'BothFail', 'BothPass']]])
def test_compare_search_matches_tag_search(tag):
    from autofusex.server import search
    for prefix in ['', '-']:
        compare = search.parse(prefix + 'compare:' + tag)
        tagged = search.parse(prefix + 'tag:' + tag)
        assert compare.head == tagged.head
        assert compare.case == tagged.case
