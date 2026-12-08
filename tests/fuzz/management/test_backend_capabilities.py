from autofusex.client import backend_capabilities as capabilities
from autofusex.client.platform_transport import installed_packages
import hashlib
import json


def test_autofuse_backends_share_the_two_library_fingerprint(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: True)
    env = dict(torch_npu='2.10', torch_npu_build='a'*64,
        triton='3.2', triton_build='b'*64, cann='9.2', autofuse_binary='c'*64, codegen_binary='d'*64)
    packages = installed_packages(env)
    sha = hashlib.sha256(('c'*64 + 'd'*64).encode('ascii')).hexdigest()
    assert packages['af-mlir'] == packages['af-legacy'] == {'version': '9.2', 'sha256': sha}
    assert packages['eager-npu']['sha256'] == 'a'*64
    assert packages['triton-npu']['sha256'] not in {'a'*64, 'b'*64, 'c'*64}


def test_autofuse_backends_require_both_library_fingerprints(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: True)
    packages = installed_packages(dict(torch_npu='2.10', torch_npu_build='a'*64,
        cann='9.2', autofuse_binary='c'*64))
    assert set(packages) == {'eager-npu'}


def test_missing_triton_and_autofuse_still_support_eager(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: True)
    assert set(installed_packages(dict(torch_npu='2.10', torch_npu_build='a'*64))) == {'eager-npu'}


def test_failed_runtime_probe_does_not_advertise_optional_backends(monkeypatch):
    monkeypatch.setattr(capabilities, 'probe', lambda *a: False)
    assert installed_packages(dict(torch_npu='2.10', torch_npu_build='a'*64,
        triton='3.2', triton_build='b'*64)) == {}


def test_env_versions_cli_matches_retest_identities(monkeypatch, tmp_path, capsys):
    from autofusex.cli import main
    from autofusex.execution import environment

    home = tmp_path / 'uninitialized'
    env = dict(cann='9.2 / rc', autofuse_binary='c'*64, codegen_binary='d'*64,
               torch_npu='2.10', torch_npu_build='a'*64,
               triton='3.2', triton_build='b'*64)
    monkeypatch.setattr(capabilities, 'probe', lambda *args: True)
    monkeypatch.setattr(environment, 'collect', lambda data_dir: env if data_dir == str(home) else {})

    expected = installed_packages(env)
    assert expected['af-mlir']['version'] == '9.2___rc'
    for missing_codegen in (False, True):
        if missing_codegen:
            del env['codegen_binary']
            del expected['af-mlir']
            del expected['af-legacy']
        assert main(['env', 'versions', '--data-dir', str(home)]) == 0
        assert json.loads(capsys.readouterr().out) == {
            'schema_version': 1, 'ok': True, 'data': expected,
        }
    assert not home.exists()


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
