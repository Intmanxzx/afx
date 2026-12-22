import sys
import types

import pytest

from autofusex.execution.environment import collect


@pytest.mark.parametrize('loaded', [False, True])
@pytest.mark.parametrize('contents,expected', [
    ('Version=9.3.0-beta.1\n', '9.3.0-beta.1'),
    ('Other=ignored\n Version = 9.3.0-beta.1 \n', '9.3.0-beta.1'),
    ('Version=\n', None), ('Other=9.3.0\n', None), (None, None),
])
def test_cann_always_reads_version_info(tmp_path, monkeypatch, loaded, contents, expected):
    monkeypatch.setattr('autofusex.execution.environment.importlib.util.find_spec', lambda name: None)
    monkeypatch.setenv('ASCEND_HOME_PATH', str(tmp_path))
    if contents is not None:
        (tmp_path/'compiler').mkdir()
        (tmp_path/'compiler/version.info').write_text(contents)
    for name in ('torch_npu', 'torch_npu.npu', 'torch_npu.npu.utils'):
        monkeypatch.delitem(sys.modules, name, raising=False)
        if loaded:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    if loaded:
        def forbidden():
            pytest.fail('CANN runtime accessor must not be used')
        sys.modules['torch_npu.npu.utils'].get_cann_version = forbidden
    assert collect(tmp_path/'home')['cann'] == expected
    if not loaded:
        assert 'torch_npu' not in sys.modules


def test_no_selected_toolkit_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr('autofusex.execution.environment.importlib.util.find_spec', lambda name: None)
    monkeypatch.delenv('ASCEND_HOME_PATH', raising=False)
    assert collect(tmp_path)['cann'] is None


def test_graph_autofusion_run_version_has_precedence(tmp_path, monkeypatch):
    root = tmp_path/'cann-9.3.0'
    monkeypatch.setenv('ASCEND_HOME_PATH', str(root))
    (root/'compiler').mkdir(parents=True)
    (root/'compiler/version.info').write_text('Version=9.3.0\n')
    package = root/'python/site-packages/autofuse'
    package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    graph_version = root/'share/info/graph_autofusion/version.info'
    graph_version.parent.mkdir(parents=True)
    graph_version.write_text('Version=9.2.0\n')
    monkeypatch.setattr('autofusex.execution.environment.importlib.util.find_spec',
                        lambda name: type('Spec', (), {'origin': str(package/'__init__.py')})())
    assert collect(tmp_path/'home')['cann'] == '9.2.0'


def test_fleet_versions_do_not_substitute_toolkit_or_torch():
    from autofusex.execution.environment import backend_versions
    assert backend_versions({'cann':'9.3', 'torch':'2.10'}) == {
        'autofuse':'9.3', 'tensorflow':None, 'torch-npu':None, 'triton-ascend':None}
    assert backend_versions({'graph_autofusion':'9.2', 'torch_npu':'2.10.0.post8.dev20261130',
                             'triton':'3.6.0.post2'}) == {
        'autofuse':'9.2', 'tensorflow':None, 'torch-npu':'2.10.0.post8.dev20261130', 'triton-ascend':'3.6.0.post2'}

def test_fleet_autofuse_version_prefers_manifest_and_adds_binary():
    from autofusex.execution.environment import backend_versions
    env = {'cann':'9.3', 'graph_autofusion':'9.2.0', 'autofuse_binary':'44aadc1fa519' + '0'*52, 'codegen_binary':'55' + '0'*62}
    assert backend_versions(env)['autofuse'].startswith('9.2.0+cac')
    del env['graph_autofusion']
    assert backend_versions(env)['autofuse'].startswith('9.3+cac')


def test_fleet_autofuse_version_adds_binary_mtime_in_beijing_time(monkeypatch):
    import autofusex.execution.environment as environment
    seen = []
    monkeypatch.setattr(environment.time, 'gmtime',
                        lambda value: seen.append(value) or (2026, 12, 5, 10, 34, 0, 4, 339, 0))
    env = {'graph_autofusion':'9.2.0', 'autofuse_binary':'68b' + '0'*61,
           'codegen_binary':'77' + '0'*62, 'autofuse_binary_mtime': 1799000000}
    assert environment.backend_versions(env)['autofuse'].startswith('9.2.0+')
    # 2026-12-05 10:34 Beijing time is 02:34 UTC.
    assert seen == [1799000000 + 8 * 3600]


def test_fleet_autofuse_version_uses_latest_component_mtime(monkeypatch):
    import autofusex.execution.environment as environment
    seen = []
    monkeypatch.setattr(environment.time, 'gmtime',
                        lambda value: seen.append(value) or (2026, 12, 5, 10, 34, 0, 4, 339, 0))
    env = {'graph_autofusion': '9.2.0', 'autofuse_binary': '68b' + '0' * 61,
           'codegen_binary': '77' + '0' * 62, 'autofuse_binary_mtime': 1799000000,
           'codegen_binary_mtime': 1799003600}
    assert environment.backend_versions(env)['autofuse'].startswith('9.2.0+')
    assert seen == [1799003600 + 8 * 3600]


def test_lightweight_version_collection_does_not_scan_torch_or_triton(tmp_path, monkeypatch):
    import autofusex.execution.environment as environment
    monkeypatch.setattr(environment.importlib.util, 'find_spec', lambda name: None)
    monkeypatch.setattr(environment, '_file_digest',
                        lambda *args: pytest.fail('version inventory must not hash torch/triton files'))
    result = environment.collect_versions(tmp_path)
    assert result['python']
    assert 'torch_npu_build' not in result
    assert 'triton_build' not in result


def test_fleet_versions_collect_cann_toolkit_and_ops(tmp_path, monkeypatch):
    from autofusex.execution.environment import backend_versions, collect_versions
    root = tmp_path / 'Ascend'
    cann = root / 'cann'
    (cann / 'compiler').mkdir(parents=True)
    (cann / 'compiler/version.info').write_text('Version=9.3.0\ntimestamp=20261216_154817097\n')
    (cann / 'opp').mkdir()
    (cann / 'opp/version.info').write_text('Version=9.3.0\ntimestamp=20261216_154751262\n')
    (cann / 'aarch64-linux').mkdir()
    (cann / 'aarch64-linux/ascend_ops_install.info').write_text(
        'package_name=Ascend-cann-A3-ops\nversion=9.3.0\n')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('ASCEND_HOME_PATH', raising=False)
    monkeypatch.delenv('ASCEND_TOOLKIT_HOME', raising=False)
    monkeypatch.delenv('CANN_HOME', raising=False)
    monkeypatch.setattr('autofusex.execution.environment.importlib.util.find_spec', lambda name: None)
    result = collect_versions(tmp_path / 'home')
    assert result['cann_toolkit'] == '9.3.0'
    assert result['cann_toolkit_date'] == '2026-12-16'
    assert result['cann_ops'] == '9.3.0'
    assert result['cann_ops_date'] == '2026-12-16'
    versions = backend_versions(result)
    assert versions['cann-toolkit'] == '9.3.0 (2026-12-16)'
    assert versions['cann-ops'] == '9.3.0 (2026-12-16)'


def test_cann_root_discovers_graph_autofusion_and_binary(tmp_path, monkeypatch):
    from autofusex.execution.environment import backend_versions, collect_versions
    root = tmp_path / 'Ascend'
    cann = root / 'cann'
    version = cann / 'share/info/graph_autofusion/version.info'
    version.parent.mkdir(parents=True)
    version.write_text('Version=9.3.0\ntimestamp=20261222_130356092\n')
    binary = cann / 'python/site-packages/autofuse/pyautofuse.so'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'pyautofuse')
    codegen = cann / 'aarch64-linux/lib64/libaihac_codegen.so'
    codegen.parent.mkdir(parents=True)
    codegen.write_bytes(b'codegen')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('CANN_HOME', str(root))
    monkeypatch.delenv('ASCEND_HOME_PATH', raising=False)
    monkeypatch.delenv('ASCEND_TOOLKIT_HOME', raising=False)
    monkeypatch.setattr('autofusex.execution.environment.importlib.util.find_spec', lambda name: None)
    result = collect_versions(tmp_path / 'home')
    assert result['graph_autofusion'] == '9.3.0'
    assert result['autofuse_binary'] and result['codegen_binary']
    versions = backend_versions(result)
    assert versions['autofuse'].startswith('9.3.0+')
    assert len(versions['autofuse'].split('+')) == 3
