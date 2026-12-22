from types import SimpleNamespace

from autofusex.client import component_listener, source_jobs
from autofusex.client.store import Store
from autofusex.client.testdev_worker import _claim_run_kinds


def test_execution_and_issue_regression_control_different_run_kinds(tmp_path):
    store = Store(tmp_path / "client")
    store.put("execution_control", {"state": "running", "request_id": "exec-run"})
    store.put("retest_control", {"state": "stopped", "request_id": "reg-run"})
    assert _claim_run_kinds(store) == ["batch", "retest"]

    store.put("execution_control", {"state": "stopped", "request_id": "exec-stop"})
    store.put("retest_control", {"state": "running", "request_id": "reg-stop"})
    assert _claim_run_kinds(store) == ["mainline"]

    store.put("execution_control", {"state": "running", "request_id": "exec-run-2"})
    store.put("retest_control", {"state": "running", "request_id": "reg-run-2"})
    assert _claim_run_kinds(store) == ["batch", "retest", "mainline"]

    store.put("execution_control", {"state": "stopped", "request_id": "exec-stop-2"})
    store.put("retest_control", {"state": "stopped", "request_id": "reg-stop-2"})
    assert _claim_run_kinds(store) == []


def test_stopping_issue_regression_blocks_scheduled_mainline_dispatch(tmp_path):
    class API:
        def __init__(self):
            self.calls = []

        def call(self, method, path, body=None, *, attempts=5):
            self.calls.append((method, path, body))
            return {"runs": []}

    store = Store(tmp_path)
    store.put("retest_control", {"state": "stopped", "request_id": "reg-stop"})
    api = API()
    assert component_listener.tick_mainline(api, tmp_path, "machine-a") is False
    assert api.calls == []

    store.put("retest_control", {"state": "running", "request_id": "reg-run"})
    api = API()
    assert component_listener.tick_mainline(api, tmp_path, "machine-a") is False
    assert api.calls and api.calls[0][1].startswith("/api/client/mainline/pending")


def test_case_execution_control_gates_source_jobs_not_issue_regression(tmp_path):
    class API:
        def __init__(self):
            self.calls = []

        def call(self, method, path, body=None):
            self.calls.append((method, path, body))
            return {"job": None}

    home = tmp_path / "client"
    store = Store(home)
    (home / "client.json").write_text('{"mode": "managed"}', encoding="utf-8")
    store.put("execution_control", {"state": "stopped", "request_id": "exec-stop"})
    store.put("retest_control", {"state": "running", "request_id": "reg-run"})
    api = API()
    manager = SimpleNamespace(store=store, active=None)
    source_jobs.synchronize(manager, api, "machine-a")
    assert api.calls == []

    store.put("execution_control", {"state": "running", "request_id": "exec-run"})
    store.put("retest_control", {"state": "stopped", "request_id": "reg-stop"})
    api = API()
    source_jobs.synchronize(manager, api, "machine-a")
    assert api.calls == [("POST", "/api/source-jobs/claim", {"machine_id": "machine-a"})]


def test_mainline_scheduler_waits_for_issue_regression_control(tmp_path, monkeypatch):
    from autofusex.client import mainline_scheduler, platform_transport

    home = tmp_path / "client"
    store = Store(home)
    (home / "client.json").write_text('{"mode": "managed"}', encoding="utf-8")
    store.put("retest_control", {"state": "stopped", "request_id": "reg-stop"})
    calls = []

    class API:
        def __init__(self, *args, **kwargs):
            pass

        def call(self, method, path, body=None, attempts=1):
            calls.append((method, path, body))
            return {}

    monkeypatch.setattr(platform_transport, "API", API)
    manager = SimpleNamespace(store=store, _mainline_scheduling=False)
    mainline_scheduler.tick(manager)
    assert calls == []
