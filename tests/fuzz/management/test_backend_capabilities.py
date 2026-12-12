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
    from autofusex.client import environment_versions

    home = tmp_path / 'uninitialized'
    env = dict(python='3.11.18', package_version='0.13.10',
               cann='9.2 / rc', autofuse_binary='c'*64, codegen_binary='d'*64,
               graph_autofusion='9.2.0', torch='2.10', torch_npu='2.10',
               torch_npu_build='a'*64, triton='3.2', triton_build='b'*64)
    monkeypatch.setattr(capabilities, 'probe', lambda *args: True)
    monkeypatch.setattr(environment_versions, '_runtime', lambda data_dir: (env, installed_packages(env)))

    expected = installed_packages(env)
    assert expected['af-mlir']['version'] == '9.2___rc'
    for missing_codegen in (False, True):
        if missing_codegen:
            del env['codegen_binary']
            del expected['af-mlir']
            del expected['af-legacy']
        assert main(['env', 'versions', '--data-dir', str(home)]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload['schema_version'] == 1 and payload['ok'] is True
        assert payload['data'] == expected
        assert payload['components']['torch-npu'] == {
            'version': '2.10', 'usable': True, 'sha256': None, 'reason': None}
        assert payload['components']['triton-ascend']['version'] == '3.2'
        assert payload['components']['graph-autofusion']['version'] == '9.2.0'
        assert payload['components']['cann']['version'] == '9.2 / rc'
    assert not home.exists()


def test_env_versions_cli_uses_durable_probe_cache(monkeypatch, tmp_path, capsys):
    from autofusex.cli import main
    from autofusex.client import environment_versions

    home = tmp_path / 'client'
    home.mkdir()
    env = dict(python='3.11.18', package_version='0.13.10', cann='9.2',
               autofuse_binary='c'*64, codegen_binary='d'*64,
               graph_autofusion='9.2.0', torch='2.10', torch_npu='2.10',
               torch_npu_build='a'*64, triton='3.2', triton_build='b'*64)
    calls = []
    monkeypatch.setattr(capabilities, 'probe', lambda *args: True)
    monkeypatch.setattr(environment_versions, '_runtime',
                        lambda data_dir: calls.append(data_dir) or (env, installed_packages(env)))

    assert main(['env', 'versions', '--data-dir', str(home)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first['cached'] is False and len(calls) == 1

    assert main(['env', 'versions', '--data-dir', str(home)]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second['cached'] is True and len(calls) == 1
    assert second['components'] == first['components']
    assert second['probed_at'] == first['probed_at']


def test_env_versions_cli_without_data_dir_uses_default_home(monkeypatch, tmp_path, capsys):
    from autofusex.cli import main
    from autofusex.client import environment_versions

    monkeypatch.delenv('AUTOFUSEX_HOME', raising=False)
    monkeypatch.setattr('autofusex.client.paths.default_home', lambda: tmp_path / 'default')
    monkeypatch.setattr(environment_versions, '_runtime',
                        lambda data_dir: ({'python': '3.11', 'package_version': '0.1'}, {}))

    assert main(['env', 'versions']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['ok'] is True
    assert payload['components']['python']['version'] == '3.11'


def test_format_pretty_prints_the_complete_json_envelope(monkeypatch, tmp_path, capsys):
    from autofusex.cli import main
    from autofusex.client import environment_versions

    home = tmp_path / 'uninitialized'
    env = dict(python='3.11.18', package_version='0.13.10', cann='9.2',
               autofuse_binary='c'*64, codegen_binary='d'*64,
               graph_autofusion='9.2.0', torch='2.10', torch_npu='2.10',
               torch_npu_build='a'*64, triton='3.2', triton_build='b'*64)
    monkeypatch.setattr(capabilities, 'probe', lambda *args: True)
    monkeypatch.setattr(environment_versions, '_runtime', lambda data_dir: (env, installed_packages(env)))

    assert main(['env', 'versions', '--data-dir', str(home), '--format']) == 0
    text = capsys.readouterr().out
    assert len(text.splitlines()) > 10
    assert '\n  "components": {' in text
    assert json.loads(text)['ok'] is True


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


def test_format_is_global_for_legacy_commands_and_preserves_script_arguments(capsys):
    from autofusex.cli import _extract_format, main
    argv, pretty = _extract_format(['model', 'run', 'x.py', '--', '--format'])
    assert not pretty and argv[-1] == '--format' and argv[-2] == '--'

    code = main(['daemon', 'status', '--format', '--data-dir', '/nonexistent/afx-test-home'])
    assert code == 3
    text = capsys.readouterr().out
    assert len(text.splitlines()) > 3
    assert json.loads(text)['ok'] is False


def test_combined_backend_probe_runs_once_and_parses_noisy_output(monkeypatch):
    from autofusex.client import backend_capabilities as capabilities
    calls = []
    class Result:
        returncode = 0
        stdout = 'CANN diagnostic line\n{"eager-npu": true, "triton-npu": true}\n'
    monkeypatch.setattr(capabilities, '_cache', {})
    monkeypatch.setattr(capabilities.subprocess, 'run',
                        lambda *args, **kwargs: calls.append((args, kwargs)) or Result())
    assert capabilities.probe_environment('2.10', '3.2') == {'eager-npu', 'triton-npu'}
    assert capabilities.probe_environment('2.10', '3.2') == {'eager-npu', 'triton-npu'}
    assert len(calls) == 1
