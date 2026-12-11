"""Domain reads keep transaction ownership and a consistent batch snapshot."""
import pytest
from test_issues import World, item, seed
from retest_plan_helpers import queue_cases
from autofusex.server import auth, db, issues, retests



def test_issue_detail_reuses_write_transaction(tmp_path):
    w = World(tmp_path)
    w.upload([item('query-fail', 1, status='compile_fail', summary='Schedule failed', fail_stage='schedule')])
    issue_id = issues.list_issues(w.store)['issues'][0]['issue_id']
    before = issues.issue_detail(w.store, issue_id)['title']
    with pytest.raises(RuntimeError):
        with w.store.write() as conn:
            conn.execute('UPDATE issues SET title=? WHERE issue_id=?', ('pending title', issue_id))
            assert issues.detail(conn, issue_id)['title'] == 'pending title'
            assert conn.in_transaction
            raise RuntimeError('rollback')
    assert issues.issue_detail(w.store, issue_id)['title'] == before
    assert not w.store.reader().in_transaction


def test_retest_batch_summary_and_items_share_snapshot(tmp_path, monkeypatch):
    w = World(tmp_path)
    w.upload([item('query-pass', 1)])
    queue_cases(w.store, w.client, dict(request_key='snapshot-batch',
        case_keys=[seed(1)], backends=['af-mlir']))
    original = db.fetch_one
    changed = False
    def fetch(conn, name, sql, parameters=(), **kwargs):
        nonlocal changed
        row = original(conn, name, sql, parameters, **kwargs)
        if name == 'retests.batch_summary' and not changed:
            changed = True
            with w.store.write() as writer:
                writer.execute("UPDATE retest_tasks SET status='cancelled' WHERE batch='snapshot-batch'")
        return row
    monkeypatch.setattr(db, 'fetch_one', fetch)
    result = retests.list_manual_batch(w.store, w.client, 'snapshot-batch')
    assert changed and result['running'] == 1
    assert result['items'][0]['status'] == 'pending'
    current = retests.list_manual_batch(w.store, w.client, 'snapshot-batch')
    assert current['running'] == 0 and current['cancelled'] == 1
    assert current['items'][0]['status'] == 'cancelled'
    assert not w.store.reader().in_transaction


@pytest.mark.parametrize('kind', ['issues', 'retests'])
def test_domain_timeouts_use_common_http_contract(tmp_path, monkeypatch, kind):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    original = db._fetch
    def fetch(conn, name, *args, **kwargs):
        if name.startswith(kind + '.'):
            raise db.QueryTimeout()
        return original(conn, name, *args, **kwargs)
    monkeypatch.setattr(db, '_fetch', fetch)
    token = auth.issue_token(w.store, 'dev')
    response = TestClient(create_app(w.store)).get('/api/' + kind,
        headers={'Authorization': 'Bearer ' + token})
    assert response.status_code == 408, response.text
    assert response.json()['error']['code'] == 'query_timeout'


@pytest.mark.parametrize('prefix,path', [
    ('profile.', '/api/profile/axes'),
    ('knowledge.', '/api/knowledge/search'),
    ('server.', '/api/overview/totals'),
    ('task_config.', '/api/config/me'),
])
def test_remaining_api_timeouts_use_common_contract(tmp_path, monkeypatch, prefix, path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    token = auth.issue_token(w.store, 'dev')
    original = db._fetch

    def fetch(conn, name, *args, **kwargs):
        if name.startswith(prefix):
            raise db.QueryTimeout()
        return original(conn, name, *args, **kwargs)

    monkeypatch.setattr(db, '_fetch', fetch)
    response = TestClient(create_app(w.store)).get(path,
        headers={'Authorization': 'Bearer ' + token})
    assert response.status_code == 408, response.text
    assert response.json()['error']['code'] == 'query_timeout'
