"""Compare current results only when Legacy supplies matching accuracy evidence."""
import pytest

from autofusex.server import queries, search
from test_platform import env, upload, body, item, case, _short

QUERY = 'compare:legacy-pass-mlir-fail'


@pytest.mark.parametrize('status,accuracy', [
    ('gen_fail', None), ('ascgraph_fail', None), ('compile_fail', None),
    ('runtime_fail', None), ('timeout', None), ('pass', 'fail'),
])
def test_comparison_matches_all_failures_and_overview(env, status, accuracy):
    store, ingestor, principal = env
    result = upload(ingestor, principal, body([
        item('compare-legacy', backend='af-legacy'),
        item('compare-mlir', status=status, accuracy=accuracy),
    ]))
    assert result['accepted'] == 2
    assert queries.case_page(store, q=QUERY, page=1)['total'] == 1
    assert queries.case_page(store, q=QUERY, keys_only=True)['case_keys'] == [_short(1)]
    assert queries.backend_stats(store, 'af-mlir', q=QUERY)['groups'][0]['total'] == 1
    assert not queries.backend_stats(store, 'af-legacy', q=QUERY)['groups']
    assert search.filtered_case_count(store.reader(), search.parse(QUERY)) == 1
    assert not queries.case_page(store, q=QUERY, chips='a5')['groups']
    assert not queries.case_page(store, q=QUERY, results='pass')['groups']


@pytest.mark.parametrize('legacy_status,legacy_accuracy,mlir_status,mlir_accuracy,arch', [
    ('pass', None, 'compile_fail', None, '910b'),
    ('pass', 'fail', 'compile_fail', None, '910b'),
    ('compile_fail', None, 'compile_fail', None, '910b'),
    ('pass', 'pass', 'pass', 'pass', '910b'),
    ('pass', 'pass', 'pass', None, '910b'),
    ('pass', 'pass', 'unsupported', None, '910b'),
    ('pass', 'pass', 'invalid', None, '910b'),
    ('pass', 'pass', 'compile_fail', None, '950'),
])
def test_comparison_excludes_unproven_pairs(env, legacy_status, legacy_accuracy,
                                           mlir_status, mlir_accuracy, arch):
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('compare-legacy', backend='af-legacy', status=legacy_status,
             accuracy=legacy_accuracy, npu_arch=arch),
        item('compare-mlir', status=mlir_status, accuracy=mlir_accuracy),
    ]))
    assert not queries.case_page(store, q=QUERY)['groups']


def test_comparison_uses_current_heads_and_graph_revision(env):
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('old-legacy-pass', backend='af-legacy', c=case(fingerprint='1' * 64)),
        item('mlir-fail', status='compile_fail', c=case(fingerprint='1' * 64)),
    ]))
    assert queries.case_page(store, q=QUERY)['groups']
    upload(ingestor, principal, body([
        item('new-legacy-fail', backend='af-legacy', status='runtime_fail', created=2000,
             c=case(fingerprint='1' * 64)),
    ], key='new-legacy', run='run-0002'))
    assert not queries.case_page(store, q=QUERY)['groups']
    upload(ingestor, principal, body([
        item('new-graph-mlir', status='compile_fail', created=3000,
             c=case(fingerprint='2' * 64)),
    ], key='new-graph', run='run-0003'))
    assert not queries.case_page(store, q=QUERY)['groups']


def test_comparison_http_and_validation(env):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    store, ingestor, principal = env
    upload(ingestor, principal, body([
        item('http-legacy', backend='af-legacy'), item('http-mlir', status='compile_fail'),
    ]))
    client = TestClient(create_app(store), base_url='http://127.0.0.1')
    response = client.get('/api/cases', params={'q': QUERY, 'page': 1})
    assert response.status_code == 200, response.text
    assert response.json()['data']['total'] == 1
    response = client.get('/api/overview/pipeline', params={'q': QUERY})
    assert response.status_code == 200, response.text
    assert response.json()['data']['total_cases'] == 1
    with pytest.raises(search.SearchError):
        search.parse('compare:unknown')
