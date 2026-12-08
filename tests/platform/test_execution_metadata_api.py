from fastapi.testclient import TestClient

from autofusex.server import issues, retests
from autofusex.server.server import create_app
from test_issues import FIX, INSTALLED, World, item as issue_item, seed_failures
from test_platform import SEED_A, body, env, item, upload


def test_history_environment_matches_detail_across_pages(env):
    store, ingestor, principal = env
    context = dict(cann="fallback-cann", torch="fallback-torch", torch_npu="2.10-npu",
                   python="3.11", package_version="0.11.1", machine="aarch64",
                   autofuse_commit="abc123", autofuse_binary="a" * 64,
                   triton="3.2", device_model="Ascend910B", unrelated="not a summary field")
    result = upload(ingestor, principal, body([
        item("metadata-old", env={"cann": "8.2"}),
        item("metadata-new", env={"cann": "9.0", "backend_version": "fix1"},
             detail={"contexts": {"environment": context}}),
    ]))
    assert [row["status"] for row in result["results"]] == ["accepted", "accepted"]
    with TestClient(create_app(store)) as client:
        path = f"/api/cases/{SEED_A}/history"
        first = client.get(path, params={"limit": 1})
        assert first.status_code == 200, first.text
        first = first.json()["data"]
        row = first["executions"][0]
        summary = row["env"]
        assert row["exec_uuid"] == "metadata-new" and first["total"] == 2
        assert summary == client.get("/api/executions/metadata-new").json()["data"]["env"]
        assert summary == dict(cann="9.0", backend_version="fix1", torch="fallback-torch",
                               torch_npu="2.10-npu", python="3.11", afx="0.11.1", cpu_arch="aarch64",
                               nnsmith=None, os=None, gcc=None, autofuse_commit="abc123",
                               autofuse_binary="a" * 64, triton="3.2", device_model="Ascend910B")
        assert not {"env_id", "env_hash", "detail_content_id", "detail"} & row.keys()
        second = client.get(path, params={"limit": 1, "after": first["next_cursor"]}).json()["data"]
        older = second["executions"][0]
        assert older["exec_uuid"] == "metadata-old"
        assert older["env"]["cann"] == "8.2" and older["env"]["autofuse_commit"] is None
        assert older["env"] == client.get("/api/executions/metadata-old").json()["data"]["env"]
        assert client.get(path, params={"after": second["next_cursor"]}).json()["data"]["executions"] == []


def test_history_environment_survives_missing_restored_detail(env):
    store, ingestor, principal = env
    upload(ingestor, principal, body([item("metadata-missing", env={"torch": "2.10"})]))
    with store.write() as conn:
        conn.execute("UPDATE executions SET detail_content_id=99999 WHERE exec_uuid='metadata-missing'")
    with TestClient(create_app(store)) as client:
        row = client.get(f"/api/cases/{SEED_A}/history").json()["data"]["executions"][0]
        assert row["env"]["torch"] == "2.10"
        assert row["env"]["autofuse_commit"] is None


def test_round_tasks_uuid_tracks_target_execution_and_empty_tasks(tmp_path):
    w = World(tmp_path)
    iid = seed_failures(w)["schedule"]["issue_id"]
    lease = issues.claim(w.store, w.agent, dict(request_key=w.key(), issue_id=iid, agent_id="metadata"))
    issues.verify(w.store, w.agent, iid, dict(FIX, request_key=w.key(), lease_id=lease["lease_id"]))
    with TestClient(create_app(w.store)) as client:
        path = f"/api/issues/{iid}/rounds/1/tasks"
        pending = client.get(path)
        assert pending.status_code == 200
        assert {row["status"] for row in pending.json()["data"]} == {"pending"}
        assert all(row["exec_uuid"] is None for row in pending.json()["data"])
        all_rows = pending.json()["data"]
        first_page = client.get(path, params={"page": 1, "limit": 1}).json()["data"]
        second_page = client.get(path, params={"page": 2, "limit": 1}).json()["data"]
        assert first_page["page"] == 1 and first_page["page_size"] == 1
        assert first_page["total"] == second_page["total"] == len(all_rows) == 2
        assert first_page["total_pages"] == second_page["total_pages"] == 2
        assert first_page["tasks"][0]["task_id"] == all_rows[0]["task_id"]
        assert second_page["tasks"][0]["task_id"] == all_rows[1]["task_id"]
        assert client.get(f"/api/issues/{iid}").json()["data"]["rounds"][0]["task_count"] == 2
        assert client.get(path, params={"page": 0, "limit": 1}).status_code == 400
        assert client.get(path, params={"limit": 0}).status_code == 400
        tasks = w.claim_tasks()
        assert all(row["exec_uuid"] is None for row in client.get(path).json()["data"])
        task = tasks[0]
        n = int(task["case_key"][1:], 36)
        w.upload([issue_item("metadata-target-old", n), issue_item("metadata-target-new", n),
                  issue_item("metadata-cpu-latest", n, backend="cpu")],
                 kind=task["run_kind"], run=task["run_uuid"])
        retests.complete(w.store, w.client, task["task_id"], dict(
            request_key=w.key(), lease_id=task["lease_id"], installed=INSTALLED,
            exec_uuids=["metadata-target-old", "metadata-target-new", "metadata-cpu-latest"]))
        rows = {row["task_id"]: row for row in client.get(path).json()["data"]}
        assert rows[task["task_id"]]["exec_uuid"] == "metadata-target-new"
        assert rows[task["task_id"]]["function_status"] == "pass"
        assert rows[task["task_id"]]["result"] == "pass"
        assert all(rows[t["task_id"]]["exec_uuid"] is None for t in tasks[1:])
        assert client.get(f"/api/issues/{iid}/rounds/999/tasks").json()["data"] == []
