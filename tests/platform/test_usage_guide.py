from fastapi.testclient import TestClient

from autofusex.server.server import create_app
from autofusex.server.store import Store


def test_usage_guide_is_linked_and_served(tmp_path):
    with TestClient(create_app(Store(tmp_path))) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert 'href="static/usage-guide.html"' in index.text
        guide = client.get("/static/usage-guide.html")
        assert guide.status_code == 200
        assert "AutofuseX 平台与 NPU 使用指南" in guide.text
        assert "afxx" in guide.text
        assert "afx init" in guide.text
        assert guide.headers["Content-Type"].startswith("text/html")
