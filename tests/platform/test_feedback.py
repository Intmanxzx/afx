import pytest

from autofusex.server import auth, feedback
from autofusex.server.store import Store


@pytest.fixture
def world(tmp_path):
    store = Store(tmp_path)
    auth.add_user(store, 'root', 'admin')
    auth.add_user(store, 'alice', 'developer')
    auth.add_user(store, 'bob', 'developer')
    return store, auth.Principal('root', 'admin', 1), auth.Principal('alice', 'developer', 2), auth.Principal('bob', 'developer', 3)


def test_submit_and_listing_with_submitter(world):
    store, admin, alice, bob = world
    first = feedback.submit(store, alice, dict(kind='suggestion', content='  增加夜间模式  '))
    second = feedback.submit(store, bob, dict(kind='issue', content='页面刷新后筛选丢失'))
    assert first['user_id'] == 'alice' and first['content'] == '增加夜间模式' and first['status'] == 'open'
    assert [item['id'] for item in feedback.mine(store, alice)['items']] == [first['id']]
    assert [item['id'] for item in feedback.mine(store, bob)['items']] == [second['id']]
    all_items = feedback.listing(store, admin)['items']
    assert [(item['id'], item['user_id'], item['kind']) for item in all_items] == [
        (second['id'], 'bob', 'issue'), (first['id'], 'alice', 'suggestion')]
    with pytest.raises(auth.AuthError):
        feedback.listing(store, alice)
    with pytest.raises(auth.AuthError):
        feedback.mine(store, auth.ANONYMOUS)


def test_validation_and_status(world):
    store, admin, alice, _ = world
    for body in (dict(content='   '), dict(content='x' * 4001), dict(kind='other', content='x')):
        with pytest.raises(ValueError):
            feedback.submit(store, alice, body)
    item = feedback.submit(store, alice, dict(content='建议'))
    with pytest.raises(auth.AuthError):
        feedback.set_status(store, alice, item['id'], dict(status='resolved'))
    resolved = feedback.set_status(store, admin, item['id'], dict(status='resolved'))
    assert resolved['status'] == 'resolved' and resolved['handled_by'] == 'root'
    assert feedback.listing(store, admin)['items'][0]['status'] == 'resolved'
    with pytest.raises(LookupError):
        feedback.set_status(store, admin, 9999, dict(status='resolved'))
    with pytest.raises(ValueError):
        feedback.set_status(store, admin, item['id'], dict(status='bad'))


def test_http_feedback_boundaries(world):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    store, _, _, _ = world
    alice_token = auth.issue_token(store, 'alice')
    admin_token = auth.issue_token(store, 'root')
    with TestClient(create_app(store)) as client:
        assert client.get('/api/feedback').status_code == 401
        headers = {'Authorization': 'Bearer ' + alice_token}
        response = client.post('/api/feedback', json={'kind': 'suggestion', 'content': '希望支持导出'}, headers=headers)
        assert response.status_code == 200
        item = response.json()['data']
        assert client.get('/api/feedback', headers=headers).json()['data']['items'][0]['id'] == item['id']
        assert client.get('/api/admin/feedback', headers=headers).status_code == 403
        assert client.post(f"/api/admin/feedback/{item['id']}/status", json={'status': 'resolved'}, headers=headers).status_code == 403
        admin_headers = {'Authorization': 'Bearer ' + admin_token}
        all_items = client.get('/api/admin/feedback', headers=admin_headers).json()['data']['items']
        assert all_items[0]['user_id'] == 'alice'
        response = client.post(f"/api/admin/feedback/{item['id']}/status", json={'status': 'resolved'}, headers=admin_headers)
        assert response.status_code == 200 and response.json()['data']['status'] == 'resolved'
        assert client.post('/api/feedback', json={'content': ''}, headers=headers).status_code == 400
