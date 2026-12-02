from autofusex.server import issues, queries
from tests.platform.test_issues import World, item


def test_rows_and_count_match_full_response(tmp_path):
    w = World(tmp_path)
    w.upload([item('async-%04d' % n, n, status='compile_fail', fail_stage='mlir', summary='failure %d' % n)
              for n in range(1, 8)])
    for function, field in [(issues.list_issues, 'issues'), (queries.case_page, 'groups')]:
        for page in [1, 2, 3]:
            kwargs = dict(page=page, limit=3, selected_backends='af-mlir', results='mlir')
            full = function(w.store, **kwargs)
            rows = function(w.store, **kwargs, view='rows')
            count = function(w.store, **kwargs, view='count')
            assert rows[field] == full[field]
            assert rows['total'] is None and rows['total_pages'] is None
            assert rows['has_next'] == (page < full['total_pages'])
            assert count == dict(total=full['total'], total_pages=full['total_pages'])


def test_discovery_page_batches_metadata_and_summary_reads(tmp_path, monkeypatch):
    from autofusex.server import db
    w = World(tmp_path)
    w.upload([item('batch-%04d' % n, n, status='compile_fail', fail_stage='mlir', summary='failure')
              for n in range(1, 21)])
    calls = []
    original = db.fetch_all

    def read(conn, name, *args, **kwargs):
        calls.append(name)
        return original(conn, name, *args, **kwargs)

    monkeypatch.setattr(db, 'fetch_all', read)
    rows = queries.case_page(w.store, page=1, limit=20, view='rows')['groups']
    assert len(rows) == 20
    for name in ['cases.details', 'cases.heads', 'cases.comparisons', 'cases.executions', 'plog_summary.page']:
        assert calls.count(name) == 1, calls
    for group in rows:
        individual = queries.case_page(w.store, case_id=group['case']['case_id'])['groups'][0]
        assert group == individual


def test_history_rows_preserve_identity_without_loading_environment_blobs(tmp_path, monkeypatch):
    w = World(tmp_path)
    w.upload([item('history-light', 1, status='compile_fail', fail_stage='mlir', summary='failure')])
    key = queries.case_page(w.store)['groups'][0]['case']['case_key']
    full = queries.case_history(w.store, key)

    def no_blob(*args, **kwargs):
        raise AssertionError('history rows must not decompress execution environments')

    monkeypatch.setattr(queries, 'get_content', no_blob)
    light = queries.case_history(w.store, key, view='rows')
    assert light['case'] == full['case']
    assert light['total'] == full['total']
    assert light['executions'] == [{k: v for k, v in row.items() if k != 'env'}
                                   for row in full['executions']]


def test_issue_associations_are_optional_and_batch_api_matches(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    from autofusex.server import issue_queries
    w = World(tmp_path)
    w.upload([item('association-one', 1, status='compile_fail', fail_stage='mlir', summary='failure')])
    full = issues.list_issues(w.store, view='rows', page=1)
    enrich = issue_queries.enrich_issues
    def forbidden(*args):
        raise AssertionError('initial rows must not wait for associations')
    monkeypatch.setattr(issue_queries, 'enrich_issues', forbidden)
    light = issues.list_issues(w.store, view='rows', page=1, associations=False)
    assert light['issues'] == [{k:v for k,v in row.items()
        if k not in {'backends','classifications','current_case_count'}} for row in full['issues']]
    monkeypatch.setattr(issue_queries, 'enrich_issues', enrich)
    with TestClient(create_app(w.store)) as client:
        ids = ','.join(row['issue_id'] for row in full['issues'])
        response = client.get('/api/issues/associations', params={'ids':ids})
        assert response.status_code == 200, response.text
        data = response.json()['data']
        assert data['issues'] == [{k:v for k,v in row.items()
            if k in {'issue_id','backends','classifications','current_case_count'}} for row in full['issues']]
        assert client.get('/api/issues/associations', params={'ids':'bad'}).status_code == 400


def test_association_cache_invalidates_after_move(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    from autofusex.server import issue_assignment, db
    w = World(tmp_path)
    w.upload([item('cache-membership', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    conn = w.store.reader()
    source = db.scalar(conn, 'test.source', 'SELECT issue_id FROM issue_current')
    cid = db.scalar(conn, 'test.cid', 'SELECT case_id FROM cases')
    with TestClient(create_app(w.store)) as client:
        def read():
            return client.get('/api/issues/associations', params={'ids':source}).json()['data']
        initial = read()
        assert read() == initial
        assert initial['issues'][0]['current_case_count'] == 1
        issue_assignment.assign(w.store, w.client, cid,
            dict(request_key=w.key(), issue_type='HF', title='hard', report='analysis'))
        changed = read()
        assert changed['data_version'] != initial['data_version']
        assert changed['issues'][0]['current_case_count'] == 0
        assert changed['issues'][0]['classifications'] == []
