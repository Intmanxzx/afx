"""Historical reads coalesce while client controls remain live."""
import threading
from concurrent.futures import ThreadPoolExecutor
from autofusex.server import ops
from autofusex.server.store import Store


def test_statistics_coalesce_expire_and_isolate_stores(tmp_path, monkeypatch):
    store = Store(tmp_path / 'a')
    other = Store(tmp_path / 'b')
    clock = [60000]
    monkeypatch.setattr(ops, 'now_ms', lambda: clock[0])
    started, release = threading.Event(), threading.Event()
    calls = []
    def fetch(conn, name, sql, parameters):
        calls.append(parameters)
        started.set()
        assert release.wait(5)
        return [(len(calls),)]
    monkeypatch.setattr(ops.read_db, 'fetch_all', fetch)
    def read(target=store):
        return ops._statistics(target, 'ops.test', 'SELECT 1')
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(read)
        assert started.wait(5)
        second = pool.submit(read)
        release.set()
        assert first.result() == second.result() == [(1,)]
    assert len(calls) == 1
    clock[0] += 1000
    assert read() == [(1,)]
    assert read(other) == [(2,)]
    clock[0] = 90000
    assert read() == [(3,)]


def test_cached_summary_keeps_client_state_live(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(ops, 'latest_pypi_version', lambda store: '0.11.0')
    monkeypatch.setattr(ops, 'now_ms', lambda: 60000)
    with store.write() as conn:
        conn.execute("INSERT INTO users(user_id,role,created_at) VALUES('test','developer',0)")
        conn.execute("INSERT INTO clients(user_id,machine_id,first_seen_at,last_seen_at,last_heartbeat_at) VALUES('test','machine',0,0,60000)")
    assert ops.summary(store)['online_clients'] == 1
    with store.write() as conn:
        conn.execute("UPDATE clients SET last_heartbeat_at=NULL,daemon_state='stopped'")
    result = ops.summary(store)
    assert result['online_clients'] == 0
    assert result['clients'][0]['daemon_state'] == 'stopped'
