import re
import subprocess
import time

from fastapi.testclient import TestClient

from autofusex.server import auth, ops, testdev
from autofusex.server.server import create_app
from autofusex.server.store import Store


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)



def register_runnable(store, machine_id="npu-1"):
    principal = auth.Principal("alice", "admin", 1)
    ops.heartbeat(store, principal, {"machine_id": machine_id,
        "workload_states": {"execution": {"state": "running"}, "retest": {"state": "running"}}})


def wait_classified(client, headers):
    for _ in range(200):
        status = client.get("/api/testdev/classify/status", headers=headers).json()["data"]
        if status["pending"] == 0:
            return status
        time.sleep(0.05)
    raise AssertionError("classification did not finish")


def make_repo(tmp_path):
    repo = tmp_path / "test-dev"
    base = repo / "smoke-testing" / "cann-ge"
    (base / "config").mkdir(parents=True)
    (base / "libs").mkdir(parents=True)
    (base / "config" / "xman.ini").write_text("[COMMON]\nservice_under_test = AutoFuse\n", encoding="utf-8")
    (base / "libs" / "__init__.py").write_text("", encoding="utf-8")
    (base / "xfusion_fmk.py").write_text("print('fake')\n", encoding="utf-8")
    cases = {
        "feat_tf/tc_af_tf_0001.py": "import tensorflow as tf\n",
        "feat_torch/tc_af_torch_0001.py": "import torch\n",
        "feat_unknown/tc_af_unknown_0001.py": "print('unknown')\n",
    }
    for relative, source in cases.items():
        path = base / "feature" / "AutoFuse" / "iter1" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    _git(repo, "branch", "-M", "main")
    return repo


def test_classify_source():
    assert testdev.classify_source("import tensorflow as tf\n")[0] == "TF"
    assert testdev.classify_source("from tensorflow import ops\n")[0] == "TF"
    assert testdev.classify_source("import torch\n")[0] == "PyTorch"
    assert testdev.classify_source("import torch_npu\n")[0] == "PyTorch"
    assert testdev.classify_source("import tensorflow\nimport torch\n")[0] == "UNKNOWN"
    assert testdev.classify_source("print(1)\n")[0] == "UNKNOWN"


def test_sync_classify_manual_framework_and_dispatch(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        response = client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["synced"] == 3 and data["total"] == 3
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        by_name = {c["case_name"]: c for c in cases}
        assert by_name["tc_af_tf_0001"]["framework"] == "TF"
        assert by_name["tc_af_torch_0001"]["framework"] == "PyTorch"
        unknown = by_name["tc_af_unknown_0001"]
        assert unknown["framework"] == "TF"
        with store.write() as db:
            db.execute("UPDATE testdev_cases SET framework='UNKNOWN' WHERE case_name='tc_af_unknown_0001'")
        unknown["framework"] = "UNKNOWN"

        # Unknown framework must be selected before creating a run.
        response = client.post("/api/testdev/runs", json={"case_ids": [unknown["case_id"]], "environments": ["npu-1"]}, headers=headers)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "framework_required"
        # Manual selection persists and allows dispatch.
        response = client.post(f"/api/testdev/cases/{unknown['case_id']}/framework", json={"framework": "tf"}, headers=headers)
        assert response.status_code == 200
        assert response.json()["data"]["framework"] == "TF"
        response = client.post("/api/testdev/runs", json={"case_ids": [unknown["case_id"], by_name["tc_af_torch_0001"]["case_id"]], "environments": ["npu-1"]}, headers=headers)
        assert response.status_code == 200, response.text
        run = response.json()["data"]
        assert run["run"]["run_id"] == 1 and len(run["tasks"]) == 2
        assert {t["framework"] for t in run["tasks"]} == {"TF", "PyTorch"}

        # Execution side claims the framework and reports completion.
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == 2
        assert {t["framework"] for t in claimed} == {"TF", "PyTorch"}
        for task in claimed:
            done = client.post(f"/api/testdev/tasks/{task['task_id']}/complete", json={"result": "pass", "log": "ok"}, headers=headers)
            assert done.status_code == 200
        final = client.get("/api/testdev/runs/1", headers=headers).json()["data"]
        assert final["run"]["status"] == "done"
        assert all(t["status"] == "done" for t in final["tasks"])


def test_edit_history_reset_and_import(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        tf = next(c for c in cases if c["case_name"] == "tc_af_tf_0001")
        detail = client.get(f"/api/testdev/cases/{tf['case_id']}", headers=headers).json()["data"]
        assert "tensorflow" in detail["source"]
        # edit changes content + framework, increments revision, records history
        edited = client.post(f"/api/testdev/cases/{tf['case_id']}/edit", json={"source": "import torch\n"}, headers=headers).json()["data"]
        assert edited["framework"] == "TF" and edited["revision"] == 2 and edited["baseline_status"] == "modified"
        history = client.get(f"/api/testdev/cases/{tf['case_id']}/history", headers=headers).json()["data"]["history"]
        assert history[0]["action"] == "页面修改"
        # reset restores baseline content/framework, keeps history
        reset = client.post("/api/testdev/reset", json={"case_ids": [tf["case_id"]]}, headers=headers).json()["data"]
        assert reset["applied"] == 1
        detail = client.get(f"/api/testdev/cases/{tf['case_id']}", headers=headers).json()["data"]
        assert detail["framework"] == "TF" and detail["revision"] == 3 and detail["baseline_status"] == "same"
        # import creates a fixed imported case and is excluded from reset all
        imported = client.post("/api/testdev/import", json={"name": "local_case.py", "source": "import tensorflow as tf\n"}, headers=headers).json()["data"]
        assert imported["source_type"] == "imported" and imported["framework"] == "TF"
        reset_all = client.post("/api/testdev/reset", json={"all": True}, headers=headers).json()["data"]
        assert reset_all["skipped"] == 1
        still = client.get(f"/api/testdev/cases/{imported['case_id']}", headers=headers).json()["data"]
        assert still["revision"] == 1
        run = client.post("/api/testdev/runs", json={"case_ids": [tf["case_id"]], "label": "回归批跑", "environments": ["npu-1"]}, headers=headers).json()["data"]
        assert run["run"]["label"] == "回归批跑"


def test_classify_ignores_unused_import():
    source = "import tensorflow as tf\nimport torch\nprint(tf.add)\n"
    framework, evidence = testdev.classify_source(source, "tc_af_tf1_tmpbuf_reuse_0001.py")
    assert framework == "TF" and evidence["reason"] == "torch imported but unused"


def test_filter_unknown_framework(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        # 先加载第一页完成识别，再筛选未知框架
        assert client.get("/api/testdev/cases?limit=100", headers=headers).status_code == 200
        with store.write() as db:
            db.execute("UPDATE testdev_cases SET framework='UNKNOWN' WHERE case_name='tc_af_unknown_0001'")
        response = client.get("/api/testdev/cases?framework=UNKNOWN", headers=headers)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["total"] == 1 and len(data["cases"]) == 1
        assert data["cases"][0]["framework"] == "UNKNOWN"


def test_run_requires_environment(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_id = next(c["case_id"] for c in cases if c["framework"] == "TF")
        response = client.post("/api/testdev/runs", json={"case_ids": [case_id]}, headers=headers)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "environment_required"
        # A task for npu-1 is not claimable by npu-2
        ok = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers)
        assert ok.status_code == 200
        assert client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-2"}, headers=headers).json()["data"]["tasks"] == []
        assert len(client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"]) == 1


def test_full_batch_run_skips_unknown(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        with store.write() as db:
            db.execute("UPDATE testdev_cases SET framework='UNKNOWN' WHERE case_name='tc_af_unknown_0001'")
        response = client.post("/api/testdev/runs", json={"all_cases": True, "label": "全量批跑", "environments": ["npu-1"]}, headers=headers)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["task_count"] == 2 and data["skipped_unknown"] == 1 and data["skipped_pending"] == 0
        assert {t["framework"] for t in data["tasks"]} == {"TF", "PyTorch"}
        runs = client.get("/api/testdev/runs", headers=headers).json()["data"]["runs"]
        assert runs[0]["task_total"] == 2 and runs[0]["pending"] == 2
        page = client.get("/api/testdev/runs/1?page=1&limit=1", headers=headers).json()["data"]
        assert page["task_total"] == 2 and len(page["tasks"]) == 1
        assert page["run"]["task_total"] == 2 and page["run"]["passed"] == 0 and page["run"]["failed"] == 0


def test_run_detail_search_filters_tasks_and_keeps_run_totals(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        ids = [c["case_id"] for c in cases if c["framework"] in ("TF", "PyTorch")]
        run = client.post("/api/testdev/runs", json={"case_ids": ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        run_id = run["run"]["run_id"]
        found = client.get(f"/api/testdev/runs/{run_id}?q=tc_af_torch_0001", headers=headers).json()["data"]
        assert found["task_total"] == 1 and len(found["tasks"]) == 1
        assert found["tasks"][0]["case_path"].endswith("tc_af_torch_0001.py")
        assert found["run"]["task_total"] == len(ids)
        none = client.get(f"/api/testdev/runs/{run_id}?q=not-a-case", headers=headers).json()["data"]
        assert none["task_total"] == 0 and none["tasks"] == []
        by_framework = client.get(f"/api/testdev/runs/{run_id}?q=PyTorch", headers=headers).json()["data"]
        assert by_framework["task_total"] == 1 and by_framework["tasks"][0]["framework"] == "PyTorch"
        waiting = client.get(f"/api/testdev/runs/{run_id}?q=待执行", headers=headers).json()["data"]
        assert waiting["task_total"] == len(ids)
        with store.write() as db:
            first = db.execute("SELECT task_id FROM testdev_tasks WHERE run_id=? ORDER BY task_id LIMIT 1", (run_id,)).fetchone()[0]
            db.execute("UPDATE testdev_tasks SET status='done', result='fail', failure_type='performance', failure_reason='缺少性能数据文件' WHERE task_id=?", (first,))
        failed = client.get(f"/api/testdev/runs/{run_id}?q=性能失败", headers=headers).json()["data"]
        assert failed["task_total"] == 1 and failed["tasks"][0]["task_id"] == first
        issue = client.get(f"/api/testdev/runs/{run_id}?q=缺少性能数据", headers=headers).json()["data"]
        assert issue["task_total"] == 1 and issue["tasks"][0]["task_id"] == first
        by_outcome = client.get(f"/api/testdev/runs/{run_id}?outcome=fail", headers=headers).json()["data"]
        assert by_outcome["task_total"] == 1 and by_outcome["tasks"][0]["task_id"] == first
        by_failure_type = client.get(f"/api/testdev/runs/{run_id}?failure_type=performance", headers=headers).json()["data"]
        assert by_failure_type["task_total"] == 1
        by_reason = client.get(f"/api/testdev/runs/{run_id}?reason=缺少性能数据", headers=headers).json()["data"]
        assert by_reason["task_total"] == 1
        by_issue = client.get(f"/api/testdev/runs/{run_id}?issue=ISS-1", headers=headers).json()["data"]
        assert by_issue["task_total"] == 0


def test_task_bundle_contains_case_and_libs(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_id = next(c["case_id"] for c in cases if c["framework"] == "TF")
        run = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers).json()["data"]
        task_id = run["tasks"][0]["task_id"]
        bundle = client.get(f"/api/testdev/tasks/{task_id}/bundle", headers=headers).json()["data"]
        assert bundle["files"]["smoke-testing/cann-ge/xfusion_fmk.py"]
        assert any(path.endswith("tc_af_tf_0001.py") for path in bundle["files"])


def test_completed_testdev_failure_waits_for_agent_clustering(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_id = next(c["case_id"] for c in cases if c["framework"] == "TF")
        run = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers).json()["data"]
        task = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: testdev compile failed"}, headers=headers)
        detail = client.get(f"/api/testdev/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert detail["run"]["agent_analysis"]["state"] == "analyzing"
        assert detail["run"]["agent_analysis"]["analysis_pending"] == 1
        issues = client.get("/api/issues?view=rows&limit=20", headers=headers).json()["data"]["issues"]
        assert issues == []


def test_retest_accepts_filter_criteria(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_ids = [c["case_id"] for c in cases if c["framework"] in ("TF", "PyTorch")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        run_id = run["run"]["run_id"]
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == len(case_ids)
        for index, task in enumerate(claimed):
            if index == 0:
                client.post(f"/api/testdev/tasks/{task['task_id']}/complete", json={"result": "fill", "log": "RuntimeError: boom"}, headers=headers)
            elif index == 1:
                client.post(f"/api/testdev/tasks/{task['task_id']}/complete", json={"result": "fail", "log": "write result : case_name=[x], result=[Failed], err_percent=[FileNotExist], max_threshold=[0.0], err_msg=[missing]"}, headers=headers)
            else:
                client.post(f"/api/testdev/tasks/{task['task_id']}/complete", json={"result": "pass", "log": "ok"}, headers=headers)
        failed = client.post("/api/testdev/runs/retest", json={"request_key": "retest-filtered", "run_ids": [run_id], "environments": ["npu-1"], "outcome": "fail"}, headers=headers)
        assert failed.status_code == 200, failed.text
        data = failed.json()["data"]
        assert data["run"]["task_total"] == 2
        # failure_type filter selects only the performance failure.
        perf = client.post("/api/testdev/runs/retest", json={"request_key": "retest-perf", "run_ids": [run_id], "environments": ["npu-1"], "failure_type": "performance"}, headers=headers)
        assert perf.status_code == 200, perf.text
        assert perf.json()["data"]["run"]["task_total"] == 1
        # No matching tasks yields a clear error instead of an empty run.
        none = client.post("/api/testdev/runs/retest", json={"request_key": "retest-none", "run_ids": [run_id], "environments": ["npu-1"], "outcome": "pending"}, headers=headers)
        assert none.status_code == 400


def test_batch_retry_selected_and_filtered_overwrites_results(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_ids = [c["case_id"] for c in cases if c["framework"] in ("TF", "PyTorch")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        run_id = run["run"]["run_id"]
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == len(case_ids)
        for index, task in enumerate(claimed):
            if index == 0:
                body = {"result": "pass", "log": "ok"}
            elif index == 1:
                body = {"result": "fail", "log": "RuntimeError: boom"}
            else:
                body = {"result": "fail", "log": "write result : case_name=[x], result=[Failed], err_percent=[FileNotExist], max_threshold=[0.0], err_msg=[missing]"}
            client.post(f"/api/testdev/tasks/{task['task_id']}/complete", json=body, headers=headers)
        assert store.reader().execute("SELECT status FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()[0] == "done"
        assert store.reader().execute("SELECT COUNT(*) FROM agent_analysis_tasks WHERE run_id=?", (run_id,)).fetchone()[0] == 2
        selected = client.post(f"/api/testdev/runs/{run_id}/retry",
                               json={"request_key": "retry-selected", "task_ids": [claimed[1]["task_id"]]}, headers=headers)
        assert selected.status_code == 200, selected.text
        assert selected.json()["data"]["retried"] == 1
        detail = client.get(f"/api/testdev/runs/{run_id}", headers=headers).json()["data"]
        first = next(t for t in detail["tasks"] if t["task_id"] == claimed[1]["task_id"])
        assert first["status"] == "pending" and first["result"] is None and first["failure_type"] is None
        assert detail["run"]["status"] == "pending"
        assert store.reader().execute("SELECT COUNT(*) FROM agent_analysis_tasks WHERE testdev_task_id=?",
                                      (claimed[1]["task_id"],)).fetchone()[0] == 0
        # Filtered retry selects only matching completed tasks (performance failure).
        filtered = client.post(f"/api/testdev/runs/{run_id}/retry",
                               json={"request_key": "retry-filtered", "outcome": "fail", "failure_type": "performance"}, headers=headers)
        assert filtered.status_code == 200, filtered.text
        assert filtered.json()["data"]["retried"] == 1
        detail = client.get(f"/api/testdev/runs/{run_id}", headers=headers).json()["data"]
        perf = next(t for t in detail["tasks"] if t["task_id"] == claimed[2]["task_id"])
        assert perf["status"] == "pending" and perf["result"] is None
        assert next(t for t in detail["tasks"] if t["task_id"] == claimed[0]["task_id"])["status"] == "done"
        # Retrying a pending task is skipped/rejected.
        none = client.post(f"/api/testdev/runs/{run_id}/retry",
                           json={"request_key": "retry-pending", "task_ids": [claimed[2]["task_id"]]}, headers=headers)
        assert none.status_code == 400


def test_plog_request_claim_upload_and_download(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_id = next(c["case_id"] for c in cases if c["framework"] == "TF")
        run = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers).json()["data"]
        task = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: boom"}, headers=headers)
        req = client.post(f"/api/testdev/tasks/{task['task_id']}/plog-request",
                          json={"request_key": "plog-1"}, headers=headers)
        assert req.status_code == 200, req.text
        request_id = req.json()["data"]["request_id"]
        claimed = client.post("/api/client/testdev/plog-requests/claim",
                              json={"machine_id": "npu-1"}, headers=headers)
        assert claimed.status_code == 200, claimed.text
        claimed_request = claimed.json()["data"]["request"]
        assert claimed_request["request_id"] == request_id and claimed_request["task_id"] == task["task_id"]
        uploaded = client.post(
            f"/api/client/testdev/plog-requests/{request_id}/upload?machine_id=npu-1",
            content=b"fake-plog-archive", headers={**headers, "Content-Type": "application/octet-stream"})
        assert uploaded.status_code == 200, uploaded.text
        status = client.get(f"/api/testdev/plog-requests/{request_id}", headers=headers).json()["data"]
        assert status["status"] == "ready" and status["size"] == len(b"fake-plog-archive")
        downloaded = client.get(f"/api/testdev/plog-requests/{request_id}/download", headers=headers)
        assert downloaded.status_code == 200 and downloaded.content == b"fake-plog-archive"
        assert "attachment" in downloaded.headers.get("content-disposition", "")


def test_oom_requeues_exclusive_once_then_analyzes(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store, "npu-1")
    register_runnable(store, "npu-2")
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_ids = [c["case_id"] for c in cases if c["framework"] in ("TF", "PyTorch")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1", "npu-2"]}, headers=headers).json()["data"]
        run_id = run["run"]["run_id"]
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == len(case_ids)
        first = claimed[0]
        others = claimed[1:]
        # First OOM: requeue exclusive on the same machine, no Agent analysis yet.
        client.post(f"/api/testdev/tasks/{first['task_id']}/complete",
                    json={"result": "oom", "log": "[testdev] 宿主内存不足(OOM): returncode=-9, peak=69.0GB"}, headers=headers)
        detail = client.get(f"/api/testdev/runs/{run_id}", headers=headers).json()["data"]
        requeued = next(t for t in detail["tasks"] if t["task_id"] == first["task_id"])
        assert requeued["status"] == "pending"
        assert requeued["exclusive_run"] == 1
        assert requeued["exclusive_machine"] == "npu-1"
        assert requeued["oom_retry_count"] == 1
        assert requeued["failure_type"] == "oom"
        assert detail["run"]["agent_analysis"]["analysis_pending"] == 0
        # While another task is still claimed on the machine, it must drain first.
        assert client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"] == []
        # Another machine must not steal the exclusive task.
        assert client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-2", "limit": 10}, headers=headers).json()["data"]["tasks"] == []
        for task in others:
            client.post(f"/api/testdev/tasks/{task['task_id']}/complete", json={"result": "pass", "log": "ok"}, headers=headers)
        exclusive = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        assert len(exclusive) == 1 and exclusive[0]["task_id"] == first["task_id"]
        assert exclusive[0]["exclusive_run"] == 1 and exclusive[0]["oom_retry_count"] == 1
        # Second OOM: final failure with Agent analysis enqueued.
        client.post(f"/api/testdev/tasks/{exclusive[0]['task_id']}/complete",
                    json={"result": "oom", "log": "[testdev] 宿主内存不足(OOM): returncode=-9, peak=70.0GB"}, headers=headers)
        detail = client.get(f"/api/testdev/runs/{run_id}", headers=headers).json()["data"]
        failed = next(t for t in detail["tasks"] if t["task_id"] == first["task_id"])
        assert failed["status"] == "done" and failed["result"] == "fail"
        assert failed["failure_type"] == "oom"
        assert "独占重试后仍失败" in (failed["failure_reason"] or "")
        assert detail["oom_failed"] == 1
        assert detail["run"]["agent_analysis"]["analysis_pending"] == 1
        by_type = client.get(f"/api/testdev/runs/{run_id}?failure_type=oom", headers=headers).json()["data"]
        assert by_type["task_total"] == 1
        assert by_type["tasks"][0]["task_id"] == first["task_id"]


def test_stop_run_cancels_pending_and_claimed_tasks(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_ids = [c["case_id"] for c in cases if c["framework"] in ("TF", "PyTorch")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        run_id = run["run"]["run_id"]
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 1}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == 1
        stopped = client.post(f"/api/testdev/runs/{run_id}/stop", json={"request_key": "stop-run"}, headers=headers)
        assert stopped.status_code == 200, stopped.text
        data = stopped.json()["data"]
        assert data["run"]["status"] == "cancelled"
        assert data["cancelled"] == len(case_ids)
        detail = client.get(f"/api/testdev/runs/{run_id}", headers=headers).json()["data"]
        assert detail["pending"] == 0
        assert all(t["status"] == "cancelled" for t in detail["tasks"])
        register_runnable(store, "npu-2")
        resumed = client.post(f"/api/testdev/runs/{run_id}/resume",
                              json={"request_key": "resume-run", "environments": ["npu-2"]}, headers=headers)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["data"]["run"]["status"] == "pending"
        assert resumed.json()["data"]["run"]["environments"] == ["npu-2"]
        assert all(t["status"] == "pending" for t in resumed.json()["data"]["tasks"])
        assert client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"] == []
        claimed_new = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-2", "limit": 10}, headers=headers).json()["data"]["tasks"]
        assert len(claimed_new) == len(case_ids)


def test_retest_run_without_case_ids_replays_all_batch_cases(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_ids = [c["case_id"] for c in cases if c["framework"] in ("TF", "PyTorch")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        source_run_id = run["run"]["run_id"]
        response = client.post("/api/testdev/runs/retest", json={
            "request_key": "retest-all-cases", "run_ids": [source_run_id],
            "environments": ["npu-1"], "label": "复跑全部用例",
        }, headers=headers)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["run"]["run_kind"] == "retest"
        assert data["run"]["source_run_ids"] == [source_run_id]
        assert data["task_count"] == len(case_ids)
        assert {task["case_id"] for task in data["tasks"]} == set(case_ids)


def test_retest_allows_a2_a3_family_and_rejects_a5(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store, "npu-a")
    register_runnable(store, "npu-b")
    with store.write() as db:
        db.execute("UPDATE clients SET npu_arch='Ascend910_9362' WHERE machine_id='npu-a'")
        db.execute("UPDATE clients SET npu_arch='Ascend910B3' WHERE machine_id='npu-b'")
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_id = next(c["case_id"] for c in cases if c["framework"] == "TF")
        run = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-a"]}, headers=headers).json()["data"]
        run_id = run["run"]["run_id"]
        result = client.post("/api/testdev/runs/retest", json={
            "request_key": "a2-a3-family", "run_ids": [run_id], "environments": ["npu-b"],
        }, headers=headers)
        assert result.status_code == 200, result.text
        assert result.json()["data"]["task_count"] == 1
        with store.write() as db:
            db.execute("UPDATE clients SET npu_arch='Ascend950PR_9589' WHERE machine_id='npu-b'")
        rejected = client.post("/api/testdev/runs/retest", json={
            "request_key": "a5-family", "run_ids": [run_id], "environments": ["npu-b"],
        }, headers=headers)
        assert rejected.status_code == 400
        assert rejected.json()["error"]["code"] == "invalid"


def test_deep_suite_paths_preserve_full_path_and_bundle(tmp_path):
    repo = tmp_path / "deep-test-dev"
    base = repo / "smoke-testing" / "cann-ge"
    for sub in ("config", "libs"):
        (base / sub).mkdir(parents=True)
    (base / "config" / "xman.ini").write_text("[COMMON]\nservice_under_test = AutoFuse\n", encoding="utf-8")
    (base / "libs" / "__init__.py").write_text("", encoding="utf-8")
    (base / "xfusion_fmk.py").write_text("print('fake')\n", encoding="utf-8")
    relative = "smoke-testing/cann-ge/feature/AutoFuse/AutoFuseGE/requirement/tf/AFGroup/7ATT/TorinoC10_deep/tc_af_tf1_deep_0001.py"
    path = repo / relative
    path.parent.mkdir(parents=True)
    source = "import tensorflow as tf\n"
    path.write_text(source, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "deep")
    _git(repo, "branch", "-M", "main")
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store, "npu-1")
    with TestClient(create_app(store)) as client:
        response = client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["data"]["total"] == 1
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        assert len(cases) == 1
        deep = cases[0]
        assert deep["path"] == relative
        assert deep["iter_name"] == "AutoFuseGE/requirement/tf/AFGroup/7ATT"
        assert deep["feature_name"] == "TorinoC10_deep"
        assert deep["case_name"] == "tc_af_tf1_deep_0001"
        assert deep["framework"] == "TF"
        run = client.post("/api/testdev/runs", json={"case_ids": [deep["case_id"]], "environments": ["npu-1"]}, headers=headers).json()["data"]
        assert run["tasks"][0]["case_path"] == relative
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"]
        bundle = client.get(f"/api/testdev/tasks/{claimed[0]['task_id']}/bundle", headers=headers).json()["data"]
        assert bundle["files"][relative] == source


def test_sync_removes_unreferenced_stale_paths_without_repointing_commit(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        old_cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        first_commit = old_cases[0]["source_commit"]
        referenced = next(c for c in old_cases if c["case_name"] == "tc_af_tf_0001")
        removed = next(c for c in old_cases if c["case_name"] == "tc_af_torch_0001")
        client.post("/api/testdev/runs", json={"case_ids": [referenced["case_id"]], "environments": ["npu-1"]}, headers=headers)
        # Simulate the upstream layout move: old shallow paths disappear, deep path appears.
        import shutil
        shutil.rmtree(repo / "smoke-testing" / "cann-ge" / "feature" / "AutoFuse" / "iter1")
        deep = repo / "smoke-testing" / "cann-ge" / "feature" / "AutoFuse" / "AutoFuseGE" / "requirement" / "tf" / "TorinoC10_deep" / "tc_af_tf_0001.py"
        deep.parent.mkdir(parents=True)
        deep.write_text("import tensorflow as tf\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "move layout")
        second_commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        response = client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        assert response.status_code == 200, response.text
        wait_classified(client, headers)
        with store.write() as conn:
            rows = {row["path"]: row for row in conn.execute("SELECT path,case_id,source_commit,source_type FROM testdev_cases")}
            assert referenced["path"] in rows
            assert rows[referenced["path"]]["source_commit"] == first_commit
            assert rows[referenced["path"]]["source_type"] == "archived"
            assert removed["path"] not in rows
            deep_path = "smoke-testing/cann-ge/feature/AutoFuse/AutoFuseGE/requirement/tf/TorinoC10_deep/tc_af_tf_0001.py"
            assert deep_path in rows and rows[deep_path]["source_commit"] == second_commit
            assert not any(row["source_commit"] == second_commit and row["path"] == referenced["path"] for row in rows.values())
        listed = client.get("/api/testdev/cases", headers=headers).json()["data"]
        assert listed["total"] == 1 and listed["cases"][0]["path"].endswith("tc_af_tf_0001.py")
        old_run_id = client.get("/api/testdev/runs?limit=10&scope=mine", headers=headers).json()["data"]["runs"][-1]["run_id"]
        retried = client.post("/api/testdev/runs/retest", json={
            "request_key": "retest-old-run-after-layout-change", "run_ids": [old_run_id],
            "environments": ["npu-1"], "label": "复跑旧批次",
        }, headers=headers)
        assert retried.status_code == 200, retried.text
        retried_data = retried.json()["data"]
        assert retried_data["task_count"] == 1
        assert retried_data["tasks"][0]["case_path"] == deep_path
        assert retried_data["tasks"][0]["source_commit"] == second_commit


def test_testdev_runs_and_task_records_paginate_with_total(tmp_path):
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        with store.write() as db:
            for index in range(5):
                db.execute("INSERT INTO testdev_runs(status,created_by,created_at,label,run_kind) VALUES('done','alice',?,?,'batch')",
                           (1000 + index, f"run-{index}"))
        first = client.get("/api/testdev/runs?page=1&limit=2", headers=headers).json()["data"]
        second = client.get("/api/testdev/runs?page=2&limit=2", headers=headers).json()["data"]
        assert first["total"] == 5 and first["page"] == 1 and first["limit"] == 2 and len(first["runs"]) == 2
        assert second["total"] == 5 and second["page"] == 2 and len(second["runs"]) == 2
        assert {row["run_id"] for row in first["runs"]}.isdisjoint({row["run_id"] for row in second["runs"]})
        with store.write() as db:
            db.execute("INSERT INTO testdev_cases(path,suite,iter_name,feature_name,case_name,source_commit,content_sha256,framework,evidence,classified_by,updated_at) "
                       "VALUES('smoke-testing/cann-ge/feature/AutoFuse/i/f/tc_demo.py','AutoFuse','i','f','tc_demo','c','h','TF','{}','auto',1)")
            case_id = db.execute("SELECT case_id FROM testdev_cases").fetchone()[0]
            for index in range(3):
                db.execute("INSERT INTO testdev_tasks(run_id,case_id,case_path,source_commit,framework,status,result,created_at) "
                           "VALUES(1,?,'smoke-testing/cann-ge/feature/AutoFuse/i/f/tc_demo.py','c','TF','done','pass',?)",
                           (case_id, 2000 + index))
        records = client.get("/api/testdev/task-records?page=1&limit=2", headers=headers).json()["data"]
        assert records["total"] == 3 and records["page"] == 1 and records["limit"] == 2 and len(records["cases"]) == 2


def test_testdev_task_lease_renews_and_expired_claimed_task_is_requeued(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store, "npu-1")
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_id = next(c["case_id"] for c in cases if c["framework"] == "TF")
        client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers)
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 1}, headers=headers).json()["data"]["tasks"]
        task_id = claimed[0]["task_id"]
        with store.write() as db:
            db.execute("UPDATE testdev_tasks SET lease_expires_at=1 WHERE task_id=?", (task_id,))
        status = client.get(f"/api/testdev/tasks/{task_id}/status?machine_id=npu-1", headers=headers).json()["data"]
        assert status["status"] == "claimed"
        lease = store.reader().execute("SELECT lease_expires_at FROM testdev_tasks WHERE task_id=?", (task_id,)).fetchone()[0]
        assert lease > 1
        with store.write() as db:
            db.execute("UPDATE testdev_tasks SET lease_expires_at=1 WHERE task_id=?", (task_id,))
        reclaimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 1}, headers=headers).json()["data"]["tasks"]
        assert [task["task_id"] for task in reclaimed] == [task_id]


def test_create_run_generates_distinct_default_labels(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        case_id = next(c["case_id"] for c in cases if c["framework"] == "TF")
        first = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers).json()["data"]
        second = client.post("/api/testdev/runs", json={"all_cases": True, "environments": ["npu-1"]}, headers=headers).json()["data"]
        assert re.fullmatch(r"批跑-\d{8}-\d{6}-1例", first["run"]["label"])
        assert re.fullmatch(r"全量批跑-\d{8}-\d{6}-\d+例", second["run"]["label"])
        assert first["run"]["label"] != second["run"]["label"]


def test_create_run_by_case_names(tmp_path):
    repo = make_repo(tmp_path)
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    register_runnable(store)
    with TestClient(create_app(store)) as client:
        client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        wait_classified(client, headers)
        response = client.post("/api/testdev/runs", json={
            "case_names": ["tc_af_tf_0001", "tc_af_torch_0001.py", "tc_af_tf_0001"],
            "environments": ["npu-1"],
        }, headers=headers)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["task_count"] == 2
        assert {task["case_path"].rsplit("/", 1)[-1] for task in data["tasks"]} == {
            "tc_af_tf_0001.py", "tc_af_torch_0001.py"}
        missing = client.post("/api/testdev/runs", json={"case_names": ["missing_case"], "environments": ["npu-1"]}, headers=headers)
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
        with store.write() as db:
            db.execute("UPDATE testdev_cases SET framework='UNKNOWN' WHERE case_name='tc_af_unknown_0001'")
        unknown = client.post("/api/testdev/runs", json={"case_names": ["tc_af_unknown_0001"], "environments": ["npu-1"]}, headers=headers)
        assert unknown.status_code == 409 and unknown.json()["error"]["code"] == "framework_required"


def test_classify_task_failure_marks_environment_errors():
    failure_type, reason = testdev.classify_task_failure(
        "fail", "OSError: libstdc++.so.6: version `GLIBCXX_3.4.32' not found")
    assert failure_type == "environment"
    assert "GLIBCXX_3.4.32" in reason
