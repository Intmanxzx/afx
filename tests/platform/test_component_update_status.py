from pathlib import Path
import json

import pytest

from autofusex.server import auth, ops
from autofusex.server.issues import IssueError
from autofusex.server.store import Store


def _principals(tmp_path):
    store = Store(tmp_path / "data")
    auth.add_user(store, "dev", "developer")
    auth.add_user(store, "root", "admin")
    dev = auth.authenticate(store, "Bearer " + auth.issue_token(store, "dev"))
    admin = auth.authenticate(store, "Bearer " + auth.issue_token(store, "root"))
    return store, dev, admin


def test_component_update_status_lifecycle(tmp_path):
    store, dev, admin = _principals(tmp_path)
    ops.heartbeat(store, dev, {"machine_id": "machine-1", "hostname": "npu", "afx_version": "0.14.3"})
    row = store.reader().execute("SELECT client_id FROM clients WHERE machine_id='machine-1'").fetchone()
    assert row is not None
    result = ops.request_component_update(store, admin, row["client_id"],
                                          {"component": "af", "mode": "latest"})
    target = result["component_targets"]["af"]
    assert target["status"] == "pending"
    assert target["request_id"]

    listed = ops.list_component_updates(store, dev, machine_id="machine-1")
    assert listed["component_targets"]["af"]["request_id"] == target["request_id"]

    claimed = ops.update_component_update_status(store, dev, target["request_id"], {
        "machine_id": "machine-1", "status": "claimed", "phase": "claimed", "message": "已领取"})
    assert claimed["component_target"]["status"] == "claimed"
    assert claimed["component_target"]["started_at"]

    running = ops.update_component_update_status(store, dev, target["request_id"], {
        "machine_id": "machine-1", "status": "running", "phase": "installing",
        "message": "下载中", "log_tail": "line1\nline2"})
    assert running["component_target"]["status"] == "running"
    assert running["component_target"]["phase"] == "installing"
    assert running["component_target"]["log_tail"] == "line1\nline2"

    done = ops.update_component_update_status(store, dev, target["request_id"], {
        "machine_id": "machine-1", "status": "success", "phase": "done", "progress": 100})
    assert done["component_target"]["status"] == "success"
    assert done["component_target"]["progress"] == 100
    assert done["component_target"]["finished_at"]

    with pytest.raises(IssueError) as conflict:
        ops.update_component_update_status(store, dev, "stale-request", {
            "machine_id": "machine-1", "status": "running"})
    assert conflict.value.status == 409


def test_component_update_js_shows_status_labels():
    source = Path('autofusex/server/static/page-ops.js').read_text()
    for text in ("待更新", "更新中", "更新失败", "已更新", "componentTargetChip", "autoRefreshMs = 5000",
                 "cann-toolkit", "cann-ops", "cann_toolkit", "cann_ops", "复制失败原因", "openComponentUpdateDetail"):
        assert text in source
    assert "componentTargetChip(target)" in source
