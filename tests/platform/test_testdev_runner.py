import json
from types import SimpleNamespace

from autofusex.client import testdev_runner
from autofusex.client.store import Store


def test_testdev_runner_launches_worker_script(tmp_path, monkeypatch):
    home = tmp_path / "client"
    store = Store(home)
    (home / "client.json").write_text(json.dumps({"mode": "managed"}), encoding="utf-8")
    store.put("execution_control", {"request_id": "request-1", "state": "running"})
    captured = {}

    class FakeProcess:
        def poll(self):
            return None

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(testdev_runner.subprocess, "Popen", fake_popen)
    manager = SimpleNamespace(store=store, _testdev_process=None)
    testdev_runner.tick(manager)
    assert captured["command"][-2].endswith("/client/testdev_worker.py")
    assert captured["command"][-1] == str(home)
    assert manager._testdev_process is not None
