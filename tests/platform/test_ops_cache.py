"""Historical reads coalesce while client controls remain live."""
import json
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


def test_latest_pypi_version_refresh_bypasses_memory_and_cdn_cache(monkeypatch):
    monkeypatch.setattr(ops, '_PYPI_CACHE', {})
    clock = [1_000_000]
    monkeypatch.setattr(ops, 'now_ms', lambda: clock[0])
    versions = ['0.14.9', '0.14.10']
    calls = []

    class Response:
        def __init__(self, version):
            self.version = version

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return (f'<a href="../../p/autofusex-{self.version}-py3-none-any.whl">'
                    f'autofusex-{self.version}-py3-none-any.whl</a>').encode()

    def fake_urlopen(url, timeout=10):
        calls.append(url)
        return Response(versions.pop(0))

    monkeypatch.setattr(ops.urllib.request, 'urlopen', fake_urlopen)

    assert ops.latest_pypi_version(None) is None
    assert calls == []
    assert ops.latest_pypi_version(None, refresh=True) == '0.14.9'
    assert calls[-1] == 'https://pypi.tuna.tsinghua.edu.cn/simple/autofusex/?ts=1000000'
    assert ops.latest_pypi_version(None) == '0.14.9'
    assert len(calls) == 1

    clock[0] += 1_000
    assert ops.latest_pypi_version(None, refresh=True) == '0.14.10'
    assert len(calls) == 2
    assert calls[-1].endswith('?ts=1001000')
    assert ops.latest_pypi_version(None) == '0.14.10'


def test_latest_pypi_version_sorts_simple_index_versions(monkeypatch):
    monkeypatch.setattr(ops, '_PYPI_CACHE', {})
    body = ''.join(f'<a href="../../p/autofusex-{v}-py3-none-any.whl">autofusex-{v}-py3-none-any.whl</a>'
                   for v in ['0.14.9', '0.14.13', '0.14.10', '0.9.1'])
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return body.encode()
    monkeypatch.setattr(ops.urllib.request, 'urlopen', lambda url, timeout=10: Response())
    assert ops.latest_pypi_version(None, refresh=True) == '0.14.13'
