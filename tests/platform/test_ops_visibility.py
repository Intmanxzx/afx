from fastapi.testclient import TestClient

from autofusex.server import auth, ops
from autofusex.server.server import create_app
from autofusex.server.store import Store


def test_public_fleet_and_command_permissions(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(ops, "latest_pypi_version", lambda store: "0.8.2")
    tokens = {}
    for user, role in (("alice", "developer"), ("bob", "developer"), ("root", "admin")):
        auth.add_user(store, user, role)
        tokens[user] = auth.issue_token(store, user)
    runtime = [{"state": "running", "devices": ["npu:0"]}]
    ids = {}
    for user in ("alice", "bob"):
        principal = auth.authenticate(store, "Bearer " + tokens[user])
        ids[user] = ops.heartbeat(store, principal, {"machine_id": user, "devices": ["npu:0"],
            "runtime": runtime, "counters": {"uploads": 3}})["client_id"]
    with TestClient(create_app(store)) as http:
        baseline = None
        for user in (None, "alice", "bob", "root"):
            headers = {"Authorization": "Bearer " + tokens[user]} if user else {}
            for suffix in ("", "?scope=all"):
                response = http.get("/api/ops/summary" + suffix, headers=headers)
                assert response.status_code == 200
                data = response.json()["data"]
                assert {row["user_id"] for row in data["users"]} == {"alice", "bob"}
                assert all(row["runtime"] == runtime and row["card_count"] == 1 for row in data["clients"])
                assert all(row["mine"] == (row["user_id"] == user) for row in data["clients"])
                public = (data["users"], data["hourly"])
                if baseline is None:
                    baseline = public
                assert public == baseline
            assert http.get("/api/ops/efficiency", headers=headers).status_code == 200
            command = {"request_key": "visibility-" + str(user), "client_id": ids["alice"], "state": "stopped"}
            response = http.post("/api/clients/daemon", json=command, headers=headers)
            assert response.status_code == {None: 401, "alice": 200, "bob": 403, "root": 200}[user]
            response = http.post("/api/admin/clients/update", json={
                "request_key": "upgrade-" + str(user), "client_ids": [ids["alice"]], "version": "0.8.3"}, headers=headers)
            assert response.status_code == (401 if user is None else 200 if user == "root" else 403)
