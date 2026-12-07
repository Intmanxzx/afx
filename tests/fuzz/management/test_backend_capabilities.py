from autofusex.client import backend_capabilities as capabilities
from autofusex.client.platform_transport import installed_packages
import hashlib


def test_backends_keep_separate_fingerprints(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: True)
    env = dict(torch_npu='2.10', torch_npu_build='a'*64,
        triton='3.2', triton_build='b'*64, cann='9.2', autofuse_binary='c'*64, codegen_binary='d'*64)
    packages = installed_packages(env)
    assert packages['af-mlir']['sha256'] == hashlib.sha256(('c'*64 + 'd'*64).encode('ascii')).hexdigest()
    assert packages['af-legacy']['sha256'] == 'c'*64
    assert packages['eager-npu']['sha256'] == 'a'*64
    assert packages['triton-npu']['sha256'] not in {'a'*64, 'b'*64, 'c'*64}


def test_mlir_is_not_advertised_without_live_codegen_sha(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: True)
    packages = installed_packages(dict(torch_npu='2.10', torch_npu_build='a'*64,
        cann='9.2', autofuse_binary='c'*64))
    assert 'af-mlir' not in packages
    assert packages['af-legacy']['sha256'] == 'c'*64


def test_missing_triton_and_autofuse_still_support_eager(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: True)
    assert set(installed_packages(dict(torch_npu='2.10', torch_npu_build='a'*64))) == {'eager-npu'}


def test_failed_runtime_probe_does_not_advertise_optional_backends(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: False)
    assert installed_packages(dict(torch_npu='2.10', torch_npu_build='a'*64,
        triton='3.2', triton_build='b'*64)) == {}


def test_idle_activity_is_reported_only_when_retest_enabled(tmp_path):
    from autofusex.client.store import Store
    from autofusex.client.workload_control import states
    store = Store(tmp_path)
    store.put('retest_control', dict(state='running', request_id='test'))
    activity = dict(phase='no_matching_tasks', supported=['eager-npu'], unavailable=['triton-npu'], at=1)
    store.put('retest_activity', activity)
    assert states(store)['retest']['activity'] == activity
    store.put('retest_control', dict(state='stopped', request_id='stop'))
    assert 'activity' not in states(store)['retest']
