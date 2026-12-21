import subprocess

from fastapi.testclient import TestClient

from autofusex.server import auth, testdev
from autofusex.server.server import create_app
from autofusex.server.store import Store


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_repo(tmp_path):
    repo = tmp_path / "test-dev"
    base = repo / "smoke-testing" / "cann-ge"
    (base / "config").mkdir(parents=True)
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
    auth.add_user(store, "alice", "developer")
    headers = {"Authorization": "Bearer " + auth.issue_token(store, "alice")}
    with TestClient(create_app(store)) as client:
        response = client.post("/api/testdev/sync", json={"repo": str(repo), "ref": "main", "suite": "AutoFuse", "limit": 0}, headers=headers)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["synced"] == 3 and data["total"] == 3
        cases = client.get("/api/testdev/cases", headers=headers).json()["data"]["cases"]
        by_name = {c["case_name"]: c for c in cases}
        assert by_name["tc_af_tf_0001"]["framework"] == "TF"
        assert by_name["tc_af_torch_0001"]["framework"] == "PyTorch"
        unknown = by_name["tc_af_unknown_0001"]
        assert unknown["framework"] == "UNKNOWN"

        # Unknown framework must be selected before creating a run.
        response = client.post("/api/testdev/runs", json={"case_ids": [unknown["case_id"]]}, headers=headers)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "framework_required"
        # Manual selection persists and allows dispatch.
        response = client.post(f"/api/testdev/cases/{unknown['case_id']}/framework", json={"framework": "tf"}, headers=headers)
        assert response.status_code == 200
        assert response.json()["data"]["framework"] == "TF"
        response = client.post("/api/testdev/runs", json={"case_ids": [unknown["case_id"], by_name["tc_af_torch_0001"]["case_id"]]}, headers=headers)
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
