import pytest
from fastapi.testclient import TestClient
from autofusex.server.server import create_app
from test_platform import env


@pytest.mark.parametrize('prefix', ['F', 'A', 'P', 'MF', 'MA', 'MP', 'HF', 'HA', 'HP'])
def test_issue_detail_accepts_all_issue_prefixes(env, monkeypatch, prefix):
    store, _, _ = env
    issue_id = prefix + '1234'
    monkeypatch.setattr('autofusex.server.issues.issue_detail', lambda store, key, **kwargs: {'issue_id': key})
    client = TestClient(create_app(store), base_url='http://127.0.0.1')
    response = client.get('/api/issues/' + issue_id)
    assert response.status_code == 200
    assert response.json()['data']['issue_id'] == issue_id
