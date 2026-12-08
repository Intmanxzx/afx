import json
import re
import tarfile

def _short(n):
    digits, alphabet = "", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    while n:
        n, d = divmod(n, 36)
        digits = alphabet[d] + digits
    return "E" + (digits or "0").zfill(26)


import pytest

from autofusex.server import auth
from autofusex.server import backup
from autofusex.server import queries
from autofusex.server.cli import main as cli_main
from autofusex.server.ingest import Ingestor, check_stats
from autofusex.server.store import Store

ENV = {"cann": "8.2", "torch": "2.6"}


def _item(i, log=None):
    seed = _short(i)
    out = {"exec_uuid": f"exec-{i:06d}", "backend": "af-mlir", "npu_arch": "910b", "env": ENV,
           "function_status": "pass", "accuracy_status": "pass", "e2e_ns": 1, "kernel_ns": 5, "created_at": 1 + i,
           "case": {"case_key": seed, "case_source": "nnsmith", "is_dynamic": False, "shape_count": 1,
                    "dtypes": ["float16"], "op_types": ["add"]}}
    if log:
        out["log"] = log
    return out


def _upload(store, items, key):
    principal = auth.authenticate(store, "Bearer " + auth.issue_token(store, "alice"))
    payload = {"request_key": key, "client": {"machine_id": "m1"}, "run": {"run_uuid": key, "kind": "fuzz"},
               "items": items}
    return Ingestor(store).upload(principal, payload, json.dumps(payload).encode())


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "data")
    auth.add_user(store, "alice", "developer")
    _upload(store, [_item(i, log=f"log {i}") for i in range(20)], "run-00000001")
    return store


def test_full_backup_restore_roundtrip(store, tmp_path):
    token = auth.issue_token(store, "alice")
    archive = backup.create(store.dir, tmp_path / "out")
    assert re.fullmatch(r"afx-platform-\d{8}T\d{6}\+0800\.tar", archive.name)
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {"manifest.json", "content.db.gz", "core.db.gz", "secret.key"}
    target = tmp_path / "restored"
    result = backup.restore(archive, target)
    assert result["created_at"] == archive.stem.removeprefix("afx-platform-")
    restored = Store(target)
    assert check_stats(restored) is True  # stats.db is never in the archive
    assert queries.pipeline(restored) == queries.pipeline(store)
    assert queries.execution_detail(restored, "exec-000003")["log"] == "log 3"
    assert auth.authenticate(restored, "Bearer " + token).user_id == "alice"  # same secret.key


def test_core_only_restore_reports_missing_logs(store, tmp_path):
    full = backup.create(store.dir, tmp_path / "full")
    _upload(store, [_item(100, log="newer log")], "run-00000002")
    core = backup.create(store.dir, tmp_path / "core", include_content=False)
    assert re.fullmatch(r"afx-platform-\d{8}T\d{6}\+0800-core\.tar", core.name)
    target = tmp_path / "restored"
    backup.restore(core, target, content_archive=full)
    restored = Store(target)
    assert queries.execution_detail(restored, "exec-000003")["log"] == "log 3"
    assert queries.execution_detail(restored, "exec-000100")["log_missing"] is True


def test_restore_rejects_tampered_archive(store, tmp_path):
    archive = backup.create(store.dir, tmp_path / "out")
    bad = tmp_path / "bad.tar"
    with tarfile.open(archive) as src, tarfile.open(bad, "w") as dst:
        for info in src.getmembers():
            data = src.extractfile(info).read()
            if info.name == "secret.key":
                data = b"x" * len(data)
            info.size = len(data)
            dst.addfile(info, __import__("io").BytesIO(data))
    with pytest.raises(ValueError, match="SHA-256"):
        backup.restore(bad, tmp_path / "restored")


def test_restore_refuses_non_empty_directory(store, tmp_path):
    archive = backup.create(store.dir, tmp_path / "out")
    with pytest.raises(ValueError, match="not empty"):
        backup.restore(archive, store.dir)


def test_cli_backup_does_not_create_data_dir(tmp_path, capsys):
    assert cli_main(["--data", str(tmp_path / "missing"), "backup", "--out", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "missing").exists()


def test_backup_consistent_while_writing(store, tmp_path):
    import threading
    stop = threading.Event()

    def writer():
        n = 1000
        while not stop.is_set():
            _upload(store, [_item(n)], f"run-w{n:08d}")
            n += 1

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        archives = [backup.create(store.dir, tmp_path / f"o{i}") for i in range(3)]
    finally:
        stop.set()
        thread.join()
    for i, archive in enumerate(archives):
        target = tmp_path / f"r{i}"
        backup.restore(archive, target)
        restored = Store(target)
        check_stats(restored)
        conn = restored.reader()
        executions = conn.execute("SELECT COUNT(*) FROM executions").fetchone()[0]
        lane = queries.pipeline(restored)["lanes"][0]
        assert lane["executed"] == executions  # heads/stats agree with facts
        missing = conn.execute("SELECT COUNT(*) FROM executions e LEFT JOIN content.contents c "
                               "ON c.content_id=e.log_content_id WHERE e.log_content_id IS NOT NULL "
                               "AND c.content_id IS NULL").fetchone()[0]
        assert missing == 0


def test_backup_includes_configuration_only(store, tmp_path):
    policy = '{"enabled": true, "clients": []}'
    (store.dir / "client-access.json").write_text(policy)
    (store.dir / "rebuildable.cache").write_text("discard")
    config = tmp_path / "afx-platform.service"
    config.write_text("[Service]\nUser=root\n")
    archive = backup.create(store.dir, tmp_path / "out", config_files=[config])
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {
            "manifest.json", "core.db.gz", "content.db.gz", "secret.key",
            "client-access.json", "afx-platform.service"}
    target = tmp_path / "restore"
    backup.restore(archive, target)
    assert (target / "client-access.json").read_text() == policy
    assert (target / "afx-platform.service").read_text() == config.read_text()


def test_backup_rejects_duplicate_config(store, tmp_path):
    config = tmp_path / "secret.key"
    config.write_text("do not overwrite")
    with pytest.raises(ValueError, match="duplicate configuration"):
        backup.create(store.dir, tmp_path / "out", config_files=[config])
