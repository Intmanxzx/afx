import fcntl
import json
import os
import sys

import pytest

from autofusex.client.execution_environment import replace_local
from autofusex.client.installation import execution_env
from autofusex.client.store import Store


def spec():
    return {'python': sys.executable, 'env': {'PATH': os.defpath, 'ASCEND_HOME_PATH': '/new/cann'}}


def test_replace_removes_old_fields_and_preserves_client_state(tmp_path):
    store = Store(tmp_path)
    store.put('execution_facts', {'old': True})
    store.put('fuzz_control', {'state': 'stopped'})
    store.put('retest_control', {'state': 'running'})
    store.put('credential', 'fixture')
    with store.connect() as db:
        db.execute("INSERT INTO environments VALUES ('local','local',?,'ready')",
                   (json.dumps({'python': '/old/python', 'env': {'LD_LIBRARY_PATH': '/old/lib'}, 'obsolete': True}),))
        db.execute("INSERT INTO runs VALUES ('history','{}','completed',NULL,NULL)")
    for name in ('client.json', 'config.json', 'task.json', 'upload.sqlite'):
        (tmp_path/name).write_bytes(b'preserved')
    selected = replace_local(store, spec())
    assert 'obsolete' not in selected
    assert selected['env'] == spec()['env']
    assert store.get('execution_facts') is None
    assert store.get('credential') == 'fixture'
    assert store.get('fuzz_control') == {'state': 'stopped'}
    assert store.get('retest_control') == {'state': 'running'}
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM runs').fetchone()[0] == 1
        assert json.loads(db.execute('SELECT manifest FROM environments').fetchone()[0]) == selected
    for name in ('client.json', 'config.json', 'task.json', 'upload.sqlite'):
        assert (tmp_path/name).read_bytes() == b'preserved'
    actual = execution_env({'PATH': '/old/bin', 'ASCEND_OPP_PATH': '/old/opp',
                            'LD_LIBRARY_PATH': '/old/lib', 'HOME': '/kept'}, selected)
    assert actual['PATH'] == os.defpath
    assert actual['HOME'] == '/kept'
    assert 'ASCEND_OPP_PATH' not in actual
    assert 'LD_LIBRARY_PATH' not in actual


@pytest.mark.parametrize('name', ['launcher.lock', 'manager.lock', 'managed-task.lock'])
def test_live_owners_reject_replacement(tmp_path, name):
    store = Store(tmp_path)
    store.put('execution_facts', {'old': True})
    with (tmp_path/name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='environment_in_use'):
            replace_local(store, spec())
    assert store.get('execution_facts') == {'old': True}
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM environments').fetchone()[0] == 0


def test_modern_cli_replacement(tmp_path):
    from autofusex.client.modern_cli import run
    source = tmp_path/'environment.json'
    source.write_text(json.dumps(spec()))
    result = run(['--data-dir', str(tmp_path), 'env', 'replace-local', str(source)])
    assert result['python'] == sys.executable


def test_replace_local_without_file_captures_current_shell(tmp_path, monkeypatch, capsys):
    from autofusex.cli import main
    from autofusex.client.local_session import _local_manifest, refresh
    monkeypatch.setenv('UNMANAGED_SECRET', 'excluded')
    monkeypatch.setenv('PATH', '/selected/bin')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/selected/lib')
    monkeypatch.setenv('LD_PRELOAD', '/selected/preload.so')
    assert main(['env', 'replace-local', '--data-dir', str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)['data']
    assert result['python'] == sys.executable
    assert result['env']['PATH'] == '/selected/bin'
    assert result['env']['LD_LIBRARY_PATH'] == '/selected/lib'
    assert result['env']['LD_PRELOAD'] == '/selected/preload.so'
    assert 'UNMANAGED_SECRET' not in result['env']
    assert refresh(Store(tmp_path)) == result
    assert _local_manifest() == dict(id='local', name='local', python=sys.executable, env=result['env'])


def test_upgrade_keeps_selected_dependencies_but_uses_active_afx(tmp_path, monkeypatch):
    from autofusex.client.activation import select, finish
    from autofusex.client.local_session import refresh
    store = Store(tmp_path)
    selected = replace_local(store, spec())
    monkeypatch.setattr('autofusex.client.activation.install_release', lambda release: None)
    switch = {'target': {'python': '/control/python', 'version': 'new'},
              'previous': {'python': '/control/python', 'version': 'old'}}
    select(store, switch)
    monkeypatch.setenv('ASCEND_HOME_PATH', '/wrong/control/cann')
    assert refresh(store) == selected
    assert execution_env(os.environ, selected)['ASCEND_HOME_PATH'] == '/new/cann'
    finish(store, switch, False)
    assert refresh(store) == selected
