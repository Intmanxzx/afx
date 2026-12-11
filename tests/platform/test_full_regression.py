from test_issues import World, item, seed
from retest_plan_helpers import queue_cases
from autofusex.server import retests, auth



def test_failed_selection_latest_heads_and_case_assignment(tmp_path):
    w = World(tmp_path)
    w.upload([item("regression-compile", 1, status="compile_fail"),
              item("regression-accuracy", 1, backend="af-legacy", accuracy="fail"),
              item("regression-old", 2, status="runtime_fail"),
              item("regression-other", 3, backend="triton-npu", status="compile_fail"),
              item("regression-unsupported", 4, status="unsupported"),
              item("regression-timeout", 5, status="timeout"),
              item("regression-other-chip", 6, npu_arch="950", accuracy="fail")])
    w.upload([item("regression-fixed", 2, created=2000), item("regression-passing-chip", 6, created=2000)])
    selected = retests.failed_selection(w.store)
    assert selected["case_keys"] == [seed(1), seed(5), seed(6)]
    assert selected["cases"] == 3
    assert selected["counts"] == {"af-legacy": {"function": 0, "accuracy": 1},
                                   "af-mlir": {"function": 2, "accuracy": 1}}
    result = queue_cases(w.store, w.admin, dict(request_key="full",
        case_keys=selected["case_keys"], backends=["af-legacy", "af-mlir"], user_ids=["dev", "root"]))
    assert result["tasks"] == 8
    rows = w.store.reader().execute("SELECT case_id,COUNT(DISTINCT assigned_user) FROM retest_tasks GROUP BY case_id").fetchall()
    assert len(rows) == 3 and all(row[1] == 0 for row in rows)
    # Selected users are an eligibility scope, not eager per-case assignments.
    assert {r[0] for r in w.store.reader().execute("SELECT user_id FROM retest_batch_users WHERE batch='full'")} == {'dev', 'root'}
    assert w.claim_tasks()


def test_failed_selection_http_permissions_and_empty(tmp_path):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    w = World(tmp_path)
    client = TestClient(create_app(w.store), base_url="http://127.0.0.1")
    url = "/api/retests/failed-selection"
    assert client.get(url).status_code in (401, 403)
    token = auth.issue_token(w.store, "dev")
    response = client.get(url, headers={"Authorization": "Bearer " + token})
    assert response.status_code == 200
    assert response.json()["data"]["case_keys"] == []
