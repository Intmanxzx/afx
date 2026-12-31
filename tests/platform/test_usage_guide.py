from fastapi.testclient import TestClient

from autofusex.server.server import create_app
from autofusex.server.store import Store


def test_usage_guide_is_linked_and_served(tmp_path):
    with TestClient(create_app(Store(tmp_path))) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert 'href="static/usage-guide.html"' in index.text
        assert 'href="usage-guide.css"' in index.text
        guide = client.get("/static/usage-guide.html")
        assert guide.status_code == 200
        assert "AutofuseX 平台与 NPU 使用指南" in guide.text
        assert 'class="usage-guide"' in guide.text
        assert "afxx" in guide.text
        assert "afx init" in guide.text
        assert 'href="/skills/afx-install/SKILL.md"' in guide.text
        assert 'href="/skills/afx-install/SKILL.md?download=1"' in guide.text
        assert "<style" not in guide.text
        assert guide.headers["Content-Type"].startswith("text/html")
        css = client.get("/static/usage-guide.css")
        assert css.status_code == 200
        assert css.headers["Content-Type"].startswith("text/css")
        app_css = client.get("/static/app.css")
        assert ".drawer:has(.usage-guide)" in app_css.text
        assert "width: min(1200px, calc(100vw - 24px))" in app_css.text
        assert ".usage-guide .usage-diagram svg" in css.text
        app = client.get("/static/app.js")
        assert 'import { setupUsageGuide } from "./usage-guide.js"' in app.text
        assert "setupUsageGuide();" in app.text
