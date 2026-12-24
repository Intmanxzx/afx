from fastapi.testclient import TestClient

from autofusex.server import auth, issues
from autofusex.server.server import create_app
from tests.platform.test_issues import World, item


def _headers(store, user):
    return {"Authorization": "Bearer " + auth.issue_token(store, user)}


def test_issue_bulk_assign_transfer_and_previous_owner(tmp_path):
    world = World(tmp_path)
    auth.add_user(world.store, "bob", "developer")
    auth.add_user(world.store, "carol", "developer")
    world.upload([
        item("owner-fail-1", 701, status="compile_fail", fail_stage="schedule", summary="Schedule failed 1"),
        item("owner-fail-2", 702, status="compile_fail", fail_stage="schedule", summary="Schedule failed 2"),
    ])
    issue_ids = [row["issue_id"] for row in issues.list_issues(world.store, results="schedule")["issues"]]
    assert len(issue_ids) == 2
    with TestClient(create_app(world.store)) as client:
        admin = _headers(world.store, "root")
        bob = _headers(world.store, "bob")
        carol = _headers(world.store, "carol")
        dev = _headers(world.store, "dev")
        assigned = client.post("/api/issues/assign", headers=admin,
                               json={"request_key": "assign-1", "issue_ids": issue_ids, "user_id": "bob"})
        assert assigned.status_code == 200, assigned.text
        assert assigned.json()["data"]["count"] == 2
        for issue_id in issue_ids:
            detail = client.get(f"/api/issues/{issue_id}?view=basic", headers=admin).json()["data"]
            assert detail["owner_user"] == "bob" and detail["status"] == "claimed"
        # Non-admin cannot use the all-issues assignment endpoint.
        forbidden = client.post("/api/issues/assign", headers=bob,
                                json={"request_key": "assign-forbidden", "issue_ids": issue_ids, "user_id": "carol"})
        assert forbidden.status_code == 403
        # Owner can bulk transfer issues; previous handler is retained.
        bulk = client.post("/api/issues/transfer", headers=bob,
                           json={"request_key": "transfer-2", "issue_ids": issue_ids, "user_id": "carol"})
        assert bulk.status_code == 200, bulk.text
        assert bulk.json()["data"]["count"] == 2
        for issue_id in issue_ids:
            detail = client.get(f"/api/issues/{issue_id}?view=basic", headers=carol).json()["data"]
            assert detail["owner_user"] == "carol" and detail["previous_owner"] == "bob"
        mine = client.get("/api/issues?view=rows&owner=carol", headers=carol).json()["data"]["issues"]
        assert {row["issue_id"] for row in mine} == set(issue_ids)
        assert all(row["previous_owner"] == "bob" for row in mine)
        # New owner can transfer a single issue back; previous handler updates.
        single = client.post("/api/issues/transfer", headers=carol,
                             json={"request_key": "transfer-3", "issue_ids": [issue_ids[0]], "user_id": "bob"})
        assert single.status_code == 200, single.text
        assert single.json()["data"]["count"] == 1
        bob_mine = client.get("/api/issues?view=rows&owner=bob", headers=bob).json()["data"]["issues"]
        assert [(row["issue_id"], row["previous_owner"]) for row in bob_mine] == [(issue_ids[0], "carol")]
        # Non-owner cannot transfer someone else's issue.
        denied = client.post("/api/issues/transfer", headers=dev,
                             json={"request_key": "transfer-denied", "issue_ids": [issue_ids[0]], "user_id": "dev"})
        assert denied.status_code == 403
        # Admin reassignment updates previous handler.
        reassigned = client.post("/api/issues/assign", headers=admin,
                                 json={"request_key": "assign-2", "issue_ids": [issue_ids[0]], "user_id": "dev"})
        assert reassigned.status_code == 200, reassigned.text
        detail = client.get(f"/api/issues/{issue_ids[0]}?view=basic", headers=dev).json()["data"]
        assert detail["owner_user"] == "dev" and detail["previous_owner"] == "bob"


def test_issue_assignment_rejects_invalid_target_and_terminal_issue(tmp_path):
    world = World(tmp_path)
    world.upload([item("owner-invalid", 703, status="compile_fail", fail_stage="schedule", summary="Schedule failed")])
    issue_id = issues.list_issues(world.store, results="schedule")["issues"][0]["issue_id"]
    with TestClient(create_app(world.store)) as client:
        admin = _headers(world.store, "root")
        bad = client.post("/api/issues/assign", headers=admin,
                          json={"request_key": "assign-bad", "issue_ids": [issue_id], "user_id": "missing"})
        assert bad.status_code == 400
        with world.store.write() as conn:
            conn.execute("UPDATE issues SET status='resolved' WHERE issue_id=?", (issue_id,))
        closed = client.post("/api/issues/assign", headers=admin,
                             json={"request_key": "assign-closed", "issue_ids": [issue_id], "user_id": "dev"})
        assert closed.status_code == 409


def test_issue_bulk_claim_skips_unavailable(tmp_path):
    world = World(tmp_path)
    world.upload([
        item("claim-many-1", 711, status="compile_fail", fail_stage="schedule", summary="Schedule failed 1"),
        item("claim-many-2", 712, status="compile_fail", fail_stage="schedule", summary="Schedule failed 2"),
    ])
    issue_ids = [row["issue_id"] for row in issues.list_issues(world.store, results="schedule")["issues"]]
    with TestClient(create_app(world.store)) as client:
        dev = _headers(world.store, "dev")
        result = client.post("/api/issues/claim-many", headers=dev,
                             json={"request_key": "claim-many", "issue_ids": issue_ids})
        assert result.status_code == 200, result.text
        assert result.json()["data"]["count"] == 2 and result.json()["data"]["skipped_issue_ids"] == []
        for issue_id in issue_ids:
            detail = client.get(f"/api/issues/{issue_id}?view=basic", headers=dev).json()["data"]
            assert detail["owner_user"] == "dev" and detail["status"] == "claimed"
        replay = client.post("/api/issues/claim-many", headers=dev,
                             json={"request_key": "claim-many-2", "issue_ids": issue_ids})
        assert replay.json()["data"]["count"] == 0
        assert set(replay.json()["data"]["skipped_issue_ids"]) == set(issue_ids)
