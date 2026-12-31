import json
import sys
from pathlib import Path

from autofusex.client import component_listener


class FakeAPI:
    def __init__(self, targets):
        self.targets = targets
        self.calls = []

    def call(self, method, path, body=None, *, attempts=5):
        self.calls.append((method, path, body))
        if method == "GET":
            return {"component_targets": self.targets}
        return {"ok": True}


def test_listener_reports_claimed_running_success(tmp_path):
    home = tmp_path
    (home / "testdev.json").write_text(json.dumps({"cann_home": "/mnt/workspace/afxx-workspace/Ascend", "frameworks": {"PyTorch": {"python": "/opt/inductor/venv/bin/python"}}}))
    hook = home / "afxx-client" / "component-update.sh"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text("#!/usr/bin/env bash\nset -e\nprintf 'installing %s\\n' \"$1\"\nprintf '%s' \"${AFX_COMPONENT_UPDATE_PYTHON:-none}\" > \"$(dirname \"$0\")/hook-python.txt\"\nprintf '%s' \"${ASCEND_INSTALL_ROOT:-none}\" > \"$(dirname \"$0\")/hook-root.txt\"\nprintf '%s' \"${AFX_CLIENT_PYTHON:-none}\" > \"$(dirname \"$0\")/hook-client-python.txt\"\n")
    hook.chmod(0o755)
    target = {"request_id": "req-1", "component": "torch_npu", "mode": "latest", "status": "pending",
              "requested_at": 1}
    api = FakeAPI({"torch_npu": target})
    component_listener._execute(api, home, "machine-a", target)
    statuses = [body["status"] for method, path, body in api.calls if method == "POST"]
    assert statuses[0] == "claimed"
    assert "running" in statuses
    assert statuses[-1] == "success"
    assert api.calls[-1][2]["log_tail"].strip() == "installing torch_npu"
    assert (home / "afxx-client" / "hook-python.txt").read_text() == "/opt/inductor/venv/bin/python"
    assert (home / "afxx-client" / "hook-root.txt").read_text() == "/mnt/workspace/afxx-workspace/Ascend"
    assert (home / "afxx-client" / "hook-client-python.txt").read_text() == sys.executable


def test_listener_marks_missing_executor_failed(tmp_path, monkeypatch):
    monkeypatch.delenv("AFXX_BIN", raising=False)
    monkeypatch.setattr(component_listener.shutil, "which", lambda _: None)
    target = {"request_id": "req-2", "component": "af", "mode": "latest", "status": "pending"}
    api = FakeAPI({"af": target})
    component_listener._execute(api, tmp_path, "machine-a", target)
    assert api.calls[-1][2]["status"] == "failed"
    assert "更新执行器" in api.calls[-1][2]["message"]


def test_listener_tick_claims_only_pending(tmp_path):
    target = {"request_id": "req-3", "component": "af", "mode": "latest", "status": "success"}
    api = FakeAPI({"af": target})
    assert component_listener.tick(api, tmp_path, "machine-a") is False
    assert all(method == "GET" for method, path, body in api.calls)


def test_framework_version_cache_merges_into_heartbeat(tmp_path):
    from autofusex.client.platform_sync import merge_framework_versions
    (tmp_path / "backend-versions.json").write_text(json.dumps({
        "versions": {"torch-npu": "2.10.0.post8.dev20261222", "triton-ascend": "3.6.0.post3", "tensorflow": "1.15.0"}
    }))
    merged = merge_framework_versions(tmp_path, {"autofuse": "9.3.0+a", "torch-npu": "old", "triton-ascend": "old"})
    assert merged == {
        "autofuse": "9.3.0+a",
        "torch-npu": "2.10.0.post8.dev20261222",
        "triton-ascend": "3.6.0.post3",
        "tensorflow": "1.15.0",
    }
    assert merge_framework_versions(tmp_path / "missing", {"torch-npu": "old"}) == {"torch-npu": "old"}


def test_listener_targets_testdev_paths_for_framework_updates(tmp_path):
    import yaml
    home = tmp_path
    (home / "testdev.json").write_text(json.dumps({
        "cann_home": "/mnt/workspace/testdev/Ascend",
        "frameworks": {"PyTorch": {"python": "/mnt/workspace/testdev/venv/bin/python"}},
    }))
    (home / "afxx-config.yaml").write_text(yaml.safe_dump({
        "afxx_root": "/old/afxx-root", "cann": {"install_root": "/old/Ascend"},
    }))
    hook = home / "afxx-client" / "component-update.sh"
    hook.parent.mkdir(parents=True)
    hook.write_text("#!/usr/bin/env bash\nset -e\n")
    hook.chmod(0o755)
    target = {"request_id": "req-4", "component": "torch_npu", "mode": "latest", "status": "pending"}
    api = FakeAPI({"torch_npu": target})
    component_listener._execute(api, home, "machine-a", target)
    cfg = yaml.safe_load((home / "afxx-client" / "afxx-config-update.yaml").read_text())
    assert cfg["afxx_root"] == "/mnt/workspace/testdev"
    assert cfg["cann"]["install_root"] == "/mnt/workspace/testdev/Ascend"
