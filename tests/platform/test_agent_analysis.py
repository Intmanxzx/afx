from __future__ import annotations

import hashlib
import json

from fastapi.testclient import TestClient

from autofusex.server import auth, ops, testdev
from autofusex.server.agent_analysis import ANALYSIS_SKILL, PERFORMANCE_SKILL, CLUSTER_SKILL, skill_descriptor
from autofusex.server.server import create_app
from autofusex.server.store import Store, put_content


def _capability():
    analysis = skill_descriptor(ANALYSIS_SKILL)
    analysis["dimensions"] = ["function", "accuracy", "performance", "case_issue"]
    performance = skill_descriptor(PERFORMANCE_SKILL)
    performance["dimensions"] = ["performance"]
    cluster = skill_descriptor(CLUSTER_SKILL)
    cluster["dimensions"] = []
    return {"agent": {"provider": "cannbot", "installed": True, "ready": True, "version": "test"},
            "model": {"name": "test-model", "available": True, "checked_at": 1},
            "skills": [analysis, performance, cluster], "max_inflight": 1}


def _world(tmp_path, cases=2):
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "admin")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    ops.heartbeat(store, auth.Principal("alice", "admin", 1), {
        "machine_id": "npu-1", "workload_states": {"execution": {"state": "running"}},
        "agent_capability": _capability(),
    })
    with store.write() as conn:
        for index in range(cases):
            path = f"smoke-testing/cann-ge/feature/AutoFuse/iter/feat/case_{index}.py"
            conn.execute("INSERT INTO testdev_cases(path,suite,iter_name,feature_name,case_name,source_commit,"
                         "content_sha256,framework,evidence,classified_by,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                         (path, "AutoFuse", "iter", "feat", f"case_{index}", "a" * 40,
                          hashlib.sha256(path.encode()).hexdigest(), "TF", "{}", "auto", 1))
    return store, headers


def _claim_analysis(client, headers):
    response = client.post("/api/client/agent-analysis/tasks/claim",
                           json={"machine_id": "npu-1", "capability": _capability(), "limit": 1}, headers=headers)
    assert response.status_code == 200, response.text
    tasks = response.json()["data"]["tasks"]
    assert len(tasks) == 1
    return tasks[0]


def _succeed_analysis(client, headers, task, cause="same_root", dimension=None, family=""):
    body = {"machine_id": "npu-1", "lease_id": task["lease_id"], "attempt": task["attempt"],
            "request_key": f"analysis-{task['task_id']}-{task['attempt']}", "status": "success",
            "agent": {"provider": "cannbot", "model": "test-model"},
            "finding": {"case_key": task["case"]["case_key"], "exec_uuid": task["exec_uuid"],
                        "dimension": dimension or task["dimension"], "root_cause_family": family,
                        "failure_stage": "runtime", "cause_code": cause,
                        "summary": "相同模块的相同错误机制", "confidence": 0.9,
                        "evidence_refs": ["execution", "log"]}}
    response = client.post(f"/api/client/agent-analysis/tasks/{task['task_id']}/complete", json=body, headers=headers)
    assert response.status_code == 200, response.text
    return body, response.json()["data"]


def test_failed_batch_agent_analysis_cluster_and_issue_generation(tmp_path):
    store, headers = _world(tmp_path, cases=2)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        execution_tasks = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"]
        assert len(execution_tasks) == 2
        for task in execution_tasks:
            response = client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                                   json={"result": "fail", "log": "RuntimeError: same compiler defect"}, headers=headers)
            assert response.status_code == 200, response.text
        # Execution facts are saved, but no legacy issue is created before Agent clustering.
        assert store.reader().execute("SELECT COUNT(*) FROM issues").fetchone()[0] == 0
        assert store.reader().execute("SELECT COUNT(*) FROM agent_analysis_tasks").fetchone()[0] == 2

        pending_detail = client.get(f"/api/agent-analysis/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert {item["status"] for item in pending_detail["analyses"]} == {"pending"}
        assert len(pending_detail["analyses"]) == 2
        first = _claim_analysis(client, headers)
        claimed_detail = client.get(f"/api/agent-analysis/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert {item["status"] for item in claimed_detail["analyses"]} == {"claimed", "pending"}
        first_body, first_result = _succeed_analysis(client, headers, first)
        assert first_result["status"] == "success"
        assert store.reader().execute("SELECT COUNT(*) FROM agent_cluster_tasks").fetchone()[0] == 0
        # Replaying the identical complete response does not create another finding.
        replay = client.post(f"/api/client/agent-analysis/tasks/{first['task_id']}/complete", json=first_body, headers=headers)
        assert replay.status_code == 200 and replay.json()["data"] == first_result

        second = _claim_analysis(client, headers)
        _succeed_analysis(client, headers, second)
        assert store.reader().execute("SELECT COUNT(*) FROM agent_cluster_tasks").fetchone()[0] == 1
        detail = client.get(f"/api/agent-analysis/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert detail["summary"]["state"] == "clustering"
        assert len(detail["findings"]) == 2

        claimed = client.post("/api/client/agent-cluster/tasks/claim",
                              json={"machine_id": "npu-1", "capability": _capability()}, headers=headers)
        assert claimed.status_code == 200, claimed.text
        cluster_task = claimed.json()["data"]["tasks"][0]
        assert len(cluster_task["findings"]) == 2 and cluster_task["base_cluster_revision"] == 0
        operations = [{"operation": "create_new", "title": "相同编译根因", "summary": "两个用例共享同一错误机制",
                       "analysis_task_ids": sorted([first["task_id"], second["task_id"]]),
                       "reason": "日志和失败阶段证明根因一致", "confidence": 0.95, "evidence_refs": ["log"]}]
        complete_body = {"machine_id": "npu-1", "lease_id": cluster_task["lease_id"], "attempt": cluster_task["attempt"],
                         "request_key": "cluster-1", "status": "success", "base_cluster_revision": 0,
                         "operations": operations}
        completed = client.post(f"/api/client/agent-cluster/tasks/{cluster_task['task_id']}/complete",
                                json=complete_body, headers=headers)
        assert completed.status_code == 200, completed.text
        result = completed.json()["data"]
        assert len(result["cluster_ids"]) == 1 and len(result["issue_ids"]) == 1
        issue_id = result["issue_ids"][0]
        assert store.reader().execute("SELECT COUNT(*) FROM issue_cases WHERE issue_id=?", (issue_id,)).fetchone()[0] == 2
        assert store.reader().execute("SELECT COUNT(*) FROM agent_clusters WHERE status='active'").fetchone()[0] == 1
        # Cluster completion is idempotent too.
        replay = client.post(f"/api/client/agent-cluster/tasks/{cluster_task['task_id']}/complete",
                             json=complete_body, headers=headers)
        assert replay.status_code == 200 and replay.json()["data"] == result
        assert store.reader().execute("SELECT COUNT(*) FROM issues").fetchone()[0] == 1

        final = client.get(f"/api/agent-analysis/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert final["summary"]["state"] == "clustered"
        assert final["summary"]["issue_ids"] == [issue_id]
        assert len(final["clusters"][0]["members"]) == 2
        issues = client.get("/api/issues?view=rows", headers=headers).json()["data"]["issues"]
        assert [issue["issue_id"] for issue in issues] == [issue_id]
        records = client.get("/api/testdev/task-records?scope=all", headers=headers).json()["data"]["cases"]
        assert {row["issue_id"] for row in records} == {issue_id}


def test_cluster_create_new_splits_multiple_dimensions(tmp_path):
    store, headers = _world(tmp_path, cases=2)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        execution_tasks = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"]
        for task in execution_tasks:
            client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                        json={"result": "fail", "log": "RuntimeError: shared failure"}, headers=headers)
        first = _claim_analysis(client, headers)
        _succeed_analysis(client, headers, first, dimension="performance")
        second = _claim_analysis(client, headers)
        _succeed_analysis(client, headers, second, dimension="case_issue")
        cluster_task = client.post("/api/client/agent-cluster/tasks/claim",
                                   json={"machine_id": "npu-1", "capability": _capability()}, headers=headers).json()["data"]["tasks"][0]
        operations = [{"operation": "create_new", "title": "跨维度聚类结果",
                       "summary": "同一操作包含多个 problem dimension",
                       "analysis_task_ids": [first["task_id"], second["task_id"]],
                       "reason": "允许一个操作按维度拆成多个聚类结果", "confidence": 0.9,
                       "evidence_refs": ["log"]}]
        completed = client.post(f"/api/client/agent-cluster/tasks/{cluster_task['task_id']}/complete", headers=headers, json={
            "machine_id": "npu-1", "lease_id": cluster_task["lease_id"], "attempt": cluster_task["attempt"],
            "request_key": "cluster-multi-dimension", "status": "success", "base_cluster_revision": 0,
            "operations": operations})
        assert completed.status_code == 200, completed.text
        result = completed.json()["data"]
        assert len(result["cluster_ids"]) == 2 and len(result["issue_ids"]) == 2
        clusters = client.get(f"/api/agent-analysis/runs/{run['run']['run_id']}", headers=headers).json()["data"]["clusters"]
        assert {cluster["dimension"] for cluster in clusters} == {"performance", "case_issue"}
        assert all(len(cluster["members"]) == 1 for cluster in clusters)
        issues = client.get("/api/issues?view=rows", headers=headers).json()["data"]["issues"]
        assert len(issues) == 2
        assert {issue["dimension"] for issue in issues} == {"performance", "case_issue"}


def test_analysis_payload_includes_local_workspace_and_accepts_workspace_evidence(tmp_path):
    store, headers = _world(tmp_path, cases=1)
    with TestClient(create_app(store)) as client:
        case_id = store.reader().execute("SELECT case_id FROM testdev_cases").fetchone()[0]
        run = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers).json()["data"]
        execution = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{execution['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: workspace test"}, headers=headers)
        task = _claim_analysis(client, headers)
        assert task["workspace"]["execution_client"] == "npu-1"
        assert task["workspace"]["relative_path"] == f"testdev/runs/{execution['task_id']}/smoke-testing/cann-ge"
        assert task["workspace"]["available"] is True
        body = {"machine_id": "npu-1", "lease_id": task["lease_id"], "attempt": task["attempt"],
                "request_key": "analysis-workspace-evidence", "status": "success",
                "agent": {"provider": "cannbot", "model": "test-model"},
                "finding": {"case_key": task["case"]["case_key"], "exec_uuid": task["exec_uuid"],
                            "dimension": task["dimension"], "failure_stage": "runtime", "cause_code": "workspace_root",
                            "summary": "从工作目录日志和融合 kernel 发现根因", "confidence": 0.9,
                            "evidence_refs": ["workspace", "fused_kernel"]}}
        response = client.post(f"/api/client/agent-analysis/tasks/{task['task_id']}/complete", json=body, headers=headers)
        assert response.status_code == 200, response.text
        finding = store.reader().execute("SELECT finding_json FROM agent_findings").fetchone()[0]
        assert "fused_kernel" in finding


def test_analysis_claim_requires_same_execution_machine(tmp_path):
    store, headers = _world(tmp_path, cases=1)
    with TestClient(create_app(store)) as client:
        principal = auth.Principal("alice", "admin", 1)
        ops.heartbeat(store, principal, {
            "machine_id": "npu-2", "workload_states": {"execution": {"state": "running"}},
            "agent_capability": _capability(),
        })
        case_id = store.reader().execute("SELECT case_id FROM testdev_cases").fetchone()[0]
        client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers)
        execution = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{execution['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: same machine only"}, headers=headers)
        other = client.post("/api/client/agent-analysis/tasks/claim",
                            json={"machine_id": "npu-2", "capability": _capability(), "limit": 1}, headers=headers)
        assert other.status_code == 200
        assert other.json()["data"]["tasks"] == []
        task = _claim_analysis(client, headers)
        assert task["workspace"]["execution_client"] == "npu-1"
        assert task["workspace"]["available"] is True


def test_analysis_payload_does_not_truncate_log_or_source(tmp_path):
    store, headers = _world(tmp_path, cases=1)
    log = "x" * 20000
    source = "y" * 20000
    with store.write() as conn:
        content_id = put_content(conn, source.encode("utf-8"))
        conn.execute("UPDATE testdev_cases SET content_id=? WHERE case_id=1", (content_id,))
    with TestClient(create_app(store)) as client:
        case_id = store.reader().execute("SELECT case_id FROM testdev_cases").fetchone()[0]
        client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers)
        execution = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{execution['task_id']}/complete",
                    json={"result": "fail", "log": log}, headers=headers)
        task = _claim_analysis(client, headers)
        assert len(task["evidence"]["log_excerpt"]) == 20000
        assert len(task["evidence"]["source_excerpt"]) == 20000


def test_analysis_failure_retries_with_new_attempt(tmp_path):
    store, headers = _world(tmp_path, cases=1)
    with TestClient(create_app(store)) as client:
        case_id = store.reader().execute("SELECT case_id FROM testdev_cases").fetchone()[0]
        client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers)
        execution = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{execution['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: transient test"}, headers=headers)
        task = _claim_analysis(client, headers)
        failed = client.post(f"/api/client/agent-analysis/tasks/{task['task_id']}/complete", json={
            "machine_id": "npu-1", "lease_id": task["lease_id"], "attempt": task["attempt"],
            "request_key": "transient-failure", "status": "failed", "retryable": True, "error": "network timeout",
        }, headers=headers)
        assert failed.json()["data"]["retry"] is True
        retry = _claim_analysis(client, headers)
        assert retry["task_id"] == task["task_id"] and retry["attempt"] == 2
        assert retry["lease_id"] != task["lease_id"]
        # The old lease cannot write a result after the retry is claimed.
        stale = client.post(f"/api/client/agent-analysis/tasks/{task['task_id']}/complete", json={
            "machine_id": "npu-1", "lease_id": task["lease_id"], "attempt": task["attempt"],
            "request_key": "stale-write", "status": "failed",
        }, headers=headers)
        assert stale.status_code == 409
        _succeed_analysis(client, headers, retry)
        assert store.reader().execute("SELECT status FROM agent_cluster_tasks").fetchone()[0] == "pending"


def test_agent_claim_requires_usable_model_not_skill_version(tmp_path):
    store, headers = _world(tmp_path, cases=1)
    with TestClient(create_app(store)) as client:
        case_id = store.reader().execute("SELECT case_id FROM testdev_cases").fetchone()[0]
        client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers)
        execution = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{execution['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: old client skill"}, headers=headers)
        capability = _capability()
        capability["model"]["available"] = False
        claimed = client.post("/api/client/agent-analysis/tasks/claim",
                              json={"machine_id": "npu-1", "capability": capability}, headers=headers)
        assert claimed.status_code == 200
        assert claimed.json()["data"] == {"tasks": [], "reason": "agent_or_model_unavailable"}
        capability = _capability()
        capability["model"].update(probe_interval_seconds=300, checked_at=1)
        claimed = client.post("/api/client/agent-analysis/tasks/claim",
                              json={"machine_id": "npu-1", "capability": capability}, headers=headers)
        assert claimed.json()["data"]["reason"] == "agent_probe_stale"
        capability = _capability()
        capability["agent"]["version"] = "0.0.1"
        capability["skills"] = [{"name": ANALYSIS_SKILL, "version": "0.0.1", "sha256": "0" * 64,
                                 "dimensions": []}]
        claimed = client.post("/api/client/agent-analysis/tasks/claim",
                              json={"machine_id": "npu-1", "capability": capability}, headers=headers)
        assert claimed.status_code == 200, claimed.text
        tasks = claimed.json()["data"]["tasks"]
        assert len(tasks) == 1 and tasks[0]["skill"]["name"] == ANALYSIS_SKILL


def test_agent_reclassifies_failure_as_case_issue(tmp_path):
    store, headers = _world(tmp_path, cases=1)
    with TestClient(create_app(store)) as client:
        case_id = store.reader().execute("SELECT case_id FROM testdev_cases").fetchone()[0]
        run = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers).json()["data"]
        execution = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{execution['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: test case problem"}, headers=headers)
        task = _claim_analysis(client, headers)
        assert task["dimension"] == "function"
        body = {
            "machine_id": "npu-1", "lease_id": task["lease_id"], "attempt": task["attempt"],
            "request_key": "case-issue", "status": "success",
            "agent": {"provider": "cannbot", "model": "test-model"},
            "finding": {
                "case_key": task["case"]["case_key"], "exec_uuid": task["exec_uuid"],
                "dimension": "case_issue", "failure_stage": "runtime", "cause_code": "case_input_mismatch",
                "summary": "用例脚本声明的输入与校验条件不一致", "confidence": 0.92,
                "evidence_refs": ["log", "source"],
            },
        }
        response = client.post(f"/api/client/agent-analysis/tasks/{task['task_id']}/complete", json=body, headers=headers)
        assert response.status_code == 200, response.text
        detail = client.get(f"/api/testdev/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert detail["tasks"][0]["failure_type"] == "case_issue"
        assert detail["case_issue_failed"] == 1
        assert detail["run"]["environment_stats"][0]["case_issue_fail_count"] == 1
        analysis = client.get(f"/api/agent-analysis/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert analysis["summary"]["state"] == "clustering"
        assert analysis["findings"][0]["dimension"] == "case_issue"
        assert store.reader().execute("SELECT COUNT(*) FROM agent_cluster_tasks").fetchone()[0] == 1
        assert store.reader().execute("SELECT COUNT(*) FROM issues").fetchone()[0] == 0
        claimed = client.post("/api/client/agent-cluster/tasks/claim",
                              json={"machine_id": "npu-1", "capability": _capability()}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == 1
        cluster_task = claimed[0]
        assert cluster_task["findings"][0]["dimension"] == "case_issue"
        completed = client.post(f"/api/client/agent-cluster/tasks/{cluster_task['task_id']}/complete", headers=headers, json={
            "machine_id": "npu-1", "lease_id": cluster_task["lease_id"], "attempt": cluster_task["attempt"],
            "request_key": "cluster-case-issue", "status": "success", "base_cluster_revision": 0,
            "operations": [{"operation": "create_new", "title": "用例输入配置错误", "summary": "用例脚本输入与校验条件不一致",
                            "analysis_task_ids": [task["task_id"]], "reason": "finding 明确指向用例自身",
                            "confidence": 0.9, "evidence_refs": ["source"]}],
        })
        assert completed.status_code == 200, completed.text
        issue_id = completed.json()["data"]["issue_ids"][0]
        assert issue_id.startswith("C")
        issue = client.get(f"/api/issues/{issue_id}?view=basic", headers=headers).json()["data"]
        assert issue["dimension"] == "case_issue" and issue["issue_type"] == "C"
        listed = client.get("/api/issues?view=rows&dimension=case_issue", headers=headers).json()["data"]["issues"]
        assert [item["issue_id"] for item in listed] == [issue_id]
        assert store.reader().execute("SELECT COUNT(*) FROM issue_cases WHERE issue_id=?", (issue_id,)).fetchone()[0] == 1


def test_clients_include_agent_capability_for_environment_selection(tmp_path):
    store, headers = _world(tmp_path, cases=0)
    with TestClient(create_app(store)) as client:
        clients = client.get("/api/clients", headers=headers).json()["data"]
        assert clients[0]["agent_capability"]["agent"]["provider"] == "cannbot"
        assert clients[0]["agent_capability_at"]


def test_incremental_cluster_batches_and_existing_cluster_summary(tmp_path, monkeypatch):
    from autofusex.server import agent_analysis
    monkeypatch.setattr(agent_analysis, "CLUSTER_BATCH_SIZE", 2)
    store, headers = _world(tmp_path, cases=3)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers)
        execution_tasks = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        assert len(execution_tasks) == 3
        for task in execution_tasks:
            client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                        json={"result": "fail", "log": "RuntimeError: shared failure"}, headers=headers)
        analyzed = []
        for _ in range(3):
            task = _claim_analysis(client, headers)
            analyzed.append(task["task_id"])
            _succeed_analysis(client, headers, task)
        first_cluster = client.post("/api/client/agent-cluster/tasks/claim",
                                    json={"machine_id": "npu-1", "capability": _capability()}, headers=headers).json()["data"]["tasks"][0]
        assert len(first_cluster["findings"]) == 2
        assert set(first_cluster["batch_finding_ids"]) == set(first_cluster["findings"][0].get("analysis_task_id") for _ in [0]) | {
            item["analysis_task_id"] for item in first_cluster["findings"]}
        assert first_cluster["existing_clusters"] == []
        first_ids = sorted(first_cluster["batch_finding_ids"])
        body = {"machine_id": "npu-1", "lease_id": first_cluster["lease_id"], "attempt": first_cluster["attempt"],
                "request_key": "cluster-batch-1", "status": "success",
                "base_cluster_revision": first_cluster["base_cluster_revision"],
                "operations": [{"operation": "create_new", "title": "共享根因", "summary": "相同错误机制",
                                "analysis_task_ids": first_ids, "reason": "日志一致", "confidence": 0.9,
                                "evidence_refs": ["log"]}]}
        completed = client.post(f"/api/client/agent-cluster/tasks/{first_cluster['task_id']}/complete", json=body, headers=headers)
        assert completed.status_code == 200, completed.text
        cluster_id = completed.json()["data"]["cluster_ids"][0]
        second_cluster = client.post("/api/client/agent-cluster/tasks/claim",
                                     json={"machine_id": "npu-1", "capability": _capability()}, headers=headers).json()["data"]["tasks"][0]
        assert second_cluster["analysis_revision"] == 2
        assert len(second_cluster["findings"]) == 1
        remaining = second_cluster["batch_finding_ids"][0]
        assert remaining not in first_ids
        assert len(second_cluster["existing_clusters"]) == 1
        summary = second_cluster["existing_clusters"][0]
        assert summary["cluster_id"] == cluster_id and summary["case_count"] == 2
        assert "members" not in summary
        body = {"machine_id": "npu-1", "lease_id": second_cluster["lease_id"], "attempt": second_cluster["attempt"],
                "request_key": "cluster-batch-2", "status": "success",
                "base_cluster_revision": second_cluster["base_cluster_revision"],
                "operations": [{"operation": "assign_existing", "cluster_id": cluster_id,
                                "analysis_task_ids": [remaining], "reason": "同根因", "confidence": 0.9,
                                "evidence_refs": ["log"]}]}
        completed = client.post(f"/api/client/agent-cluster/tasks/{second_cluster['task_id']}/complete", json=body, headers=headers)
        assert completed.status_code == 200, completed.text
        issue_id = completed.json()["data"]["issue_ids"][0]
        issue = client.get(f"/api/issues/{issue_id}?view=basic", headers=headers).json()["data"]
        assert issue["case_count"] == 3


def test_incremental_cluster_triggers_on_max_wait_while_running(tmp_path, monkeypatch):
    from autofusex.server import agent_analysis
    monkeypatch.setattr(agent_analysis, "CLUSTER_MAX_WAIT_MS", 0)
    store, headers = _world(tmp_path, cases=2)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers)
        execution_tasks = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        client.post(f"/api/testdev/tasks/{execution_tasks[0]['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: one failure"}, headers=headers)
        task = _claim_analysis(client, headers)
        _succeed_analysis(client, headers, task)
        assert store.reader().execute("SELECT status FROM testdev_runs WHERE run_id=1").fetchone()[0] == "running"
        assert store.reader().execute("SELECT COUNT(*) FROM agent_cluster_tasks WHERE run_id=1").fetchone()[0] == 1


def test_cancel_run_analysis_cancels_pending_and_claimed(tmp_path):
    store, headers = _world(tmp_path, cases=2)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        execution_tasks = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        for task in execution_tasks:
            client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                        json={"result": "fail", "log": "RuntimeError: cancel analysis"}, headers=headers)
        claimed = _claim_analysis(client, headers)
        response = client.post(f"/api/agent-analysis/runs/{run['run']['run_id']}/cancel",
                               json={"request_key": "cancel-analysis-1"}, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["data"]["cancelled"] == 2
        detail = client.get(f"/api/agent-analysis/runs/{run['run']['run_id']}", headers=headers).json()["data"]
        assert detail["summary"]["analysis_pending"] == 0
        assert detail["summary"]["analysis_cancelled"] == 2
        assert detail["summary"]["state"] == "cancelled"
        assert {item["status"] for item in detail["analyses"]} == {"cancelled"}
        assert store.reader().execute("SELECT COUNT(*) FROM agent_analysis_tasks WHERE run_id=? AND cancelled_at IS NOT NULL",
                                      (run["run"]["run_id"],)).fetchone()[0] == 2
        other = client.post("/api/client/agent-analysis/tasks/claim",
                            json={"machine_id": "npu-1", "capability": _capability(), "limit": 1}, headers=headers)
        assert other.json()["data"]["tasks"] == []
        stale = client.post(f"/api/client/agent-analysis/tasks/{claimed['task_id']}/complete", headers=headers, json={
            "machine_id": "npu-1", "lease_id": claimed["lease_id"], "attempt": claimed["attempt"],
            "request_key": "cancel-stale", "status": "success",
            "finding": {"case_key": claimed["case"]["case_key"], "exec_uuid": claimed["exec_uuid"],
                        "dimension": claimed["dimension"], "failure_stage": "runtime", "cause_code": "late",
                        "summary": "late", "confidence": 0.5, "evidence_refs": ["log"]}})
        assert stale.status_code == 409


def test_retry_testdev_task_requeues_and_recreates_analysis(tmp_path):
    store, headers = _world(tmp_path, cases=1)
    with TestClient(create_app(store)) as client:
        case_id = store.reader().execute("SELECT case_id FROM testdev_cases").fetchone()[0]
        run = client.post("/api/testdev/runs", json={"case_ids": [case_id], "environments": ["npu-1"]}, headers=headers).json()["data"]
        task = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: retry analysis"}, headers=headers)
        assert store.reader().execute("SELECT COUNT(*) FROM agent_analysis_tasks WHERE testdev_task_id=?",
                                      (task["task_id"],)).fetchone()[0] == 1
        response = client.post(f"/api/testdev/tasks/{task['task_id']}/retry",
                               json={"request_key": "retry-task-1"}, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["data"]["status"] == "pending"
        row = store.reader().execute("SELECT status,result,failure_type,failure_reason FROM testdev_tasks WHERE task_id=?",
                                     (task["task_id"],)).fetchone()
        assert tuple(row) == ("pending", None, None, None)
        assert store.reader().execute("SELECT status FROM testdev_runs WHERE run_id=?",
                                      (run["run"]["run_id"],)).fetchone()[0] == "pending"
        assert store.reader().execute("SELECT COUNT(*) FROM agent_analysis_tasks WHERE testdev_task_id=?",
                                      (task["task_id"],)).fetchone()[0] == 0
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == 1 and claimed[0]["task_id"] == task["task_id"]
        client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                    json={"result": "fail", "log": "RuntimeError: retry analysis second"}, headers=headers)
        assert store.reader().execute("SELECT status FROM agent_analysis_tasks WHERE testdev_task_id=?",
                                      (task["task_id"],)).fetchone()[0] == "pending"


def test_run_tasks_sort_by_execution_time(tmp_path):
    store, headers = _world(tmp_path, cases=2)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        run = client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers).json()["data"]
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        assert len(claimed) == 2 and all(item["started_at"] for item in claimed)
        with store.write() as conn:
            first, second = sorted(item["task_id"] for item in claimed)
            conn.execute("UPDATE testdev_tasks SET started_at=1000, finished_at=3000, status='done', result='pass' WHERE task_id=?", (first,))
            conn.execute("UPDATE testdev_tasks SET started_at=1000, finished_at=7000, status='done', result='pass' WHERE task_id=?", (second,))
        asc = client.get(f"/api/testdev/runs/{run['run']['run_id']}?sort=time_asc", headers=headers).json()["data"]["tasks"]
        desc = client.get(f"/api/testdev/runs/{run['run']['run_id']}?sort=time_desc", headers=headers).json()["data"]["tasks"]
        assert [row["task_id"] for row in asc] == [first, second]
        assert [row["task_id"] for row in desc] == [second, first]


def test_task_records_sort_by_execution_time(tmp_path):
    store, headers = _world(tmp_path, cases=2)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        client.post("/api/testdev/runs", json={"case_ids": case_ids, "environments": ["npu-1"]}, headers=headers)
        claimed = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1", "limit": 10}, headers=headers).json()["data"]["tasks"]
        first, second = sorted(item["task_id"] for item in claimed)
        with store.write() as conn:
            conn.execute("UPDATE testdev_tasks SET started_at=1000, finished_at=3000, status='done', result='pass' WHERE task_id=?", (first,))
            conn.execute("UPDATE testdev_tasks SET started_at=1000, finished_at=7000, status='done', result='pass' WHERE task_id=?", (second,))
        asc = client.get("/api/testdev/task-records?scope=all&sort=time_asc", headers=headers).json()["data"]["cases"]
        desc = client.get("/api/testdev/task-records?scope=all&sort=time_desc", headers=headers).json()["data"]["cases"]
        assert [row["task_id"] for row in asc] == [first, second]
        assert [row["task_id"] for row in desc] == [second, first]


def test_cluster_create_new_reuses_existing_root_cause_family(tmp_path):
    store, headers = _world(tmp_path, cases=3)
    with TestClient(create_app(store)) as client:
        case_ids = [row[0] for row in store.reader().execute("SELECT case_id FROM testdev_cases ORDER BY case_id")]
        first_run = client.post("/api/testdev/runs", json={"case_ids": case_ids[:2], "environments": ["npu-1"]}, headers=headers).json()["data"]
        execution_tasks = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"]
        for task in execution_tasks:
            client.post(f"/api/testdev/tasks/{task['task_id']}/complete",
                        json={"result": "fail", "log": "profiling channel conflict"}, headers=headers)
        tasks = [_claim_analysis(client, headers), _claim_analysis(client, headers)]
        for task in tasks:
            _succeed_analysis(client, headers, task, cause="profiling_channel_conflict",
                              family="profiling_conflict")
        cluster_task = client.post("/api/client/agent-cluster/tasks/claim",
                                   json={"machine_id": "npu-1", "capability": _capability()}, headers=headers).json()["data"]["tasks"][0]
        assert cluster_task["findings"][0]["root_cause_family"] == "profiling_conflict"
        completed = client.post(f"/api/client/agent-cluster/tasks/{cluster_task['task_id']}/complete", headers=headers, json={
            "machine_id": "npu-1", "lease_id": cluster_task["lease_id"], "attempt": cluster_task["attempt"],
            "request_key": "cluster-family-1", "status": "success",
            "base_cluster_revision": cluster_task["base_cluster_revision"],
            "operations": [{"operation": "create_new", "title": "Profiling 冲突", "summary": "同一 profiling 冲突根因",
                            "analysis_task_ids": cluster_task["batch_finding_ids"],
                            "reason": "同一根因家族", "confidence": 0.9, "evidence_refs": ["log"]}]})
        assert completed.status_code == 200, completed.text
        first_result = completed.json()["data"]
        first_cluster = first_result["cluster_ids"][0]

        second_run = client.post("/api/testdev/runs", json={"case_ids": case_ids[2:], "environments": ["npu-1"]}, headers=headers).json()["data"]
        execution = client.post("/api/testdev/tasks/claim", json={"machine_id": "npu-1"}, headers=headers).json()["data"]["tasks"][0]
        client.post(f"/api/testdev/tasks/{execution['task_id']}/complete",
                    json={"result": "fail", "log": "profiling channel occupied"}, headers=headers)
        task = _claim_analysis(client, headers)
        _succeed_analysis(client, headers, task, cause="profiling_channel_occupied",
                          family="profiling_conflict")
        second_cluster_task = client.post("/api/client/agent-cluster/tasks/claim",
                                          json={"machine_id": "npu-1", "capability": _capability()}, headers=headers).json()["data"]["tasks"][0]
        card = next(item for item in second_cluster_task["existing_clusters"] if item["cluster_id"] == first_cluster)
        assert card["root_cause_family"] == "profiling_conflict"
        completed = client.post(f"/api/client/agent-cluster/tasks/{second_cluster_task['task_id']}/complete", headers=headers, json={
            "machine_id": "npu-1", "lease_id": second_cluster_task["lease_id"], "attempt": second_cluster_task["attempt"],
            "request_key": "cluster-family-2", "status": "success",
            "base_cluster_revision": second_cluster_task["base_cluster_revision"],
            "operations": [{"operation": "create_new", "title": "Profiling 冲突变体", "summary": "同家族不同措辞",
                            "analysis_task_ids": second_cluster_task["batch_finding_ids"],
                            "reason": "同家族应复用", "confidence": 0.8, "evidence_refs": ["log"]}]})
        assert completed.status_code == 200, completed.text
        result = completed.json()["data"]
        assert result["cluster_ids"] == [first_cluster]
        assert result["issue_ids"] == first_result["issue_ids"]
        assert store.reader().execute("SELECT COUNT(*) FROM agent_clusters WHERE status='active'").fetchone()[0] == 1
        issue_id = first_result["issue_ids"][0]
        assert store.reader().execute("SELECT COUNT(*) FROM issue_cases WHERE issue_id=?", (issue_id,)).fetchone()[0] == 3
