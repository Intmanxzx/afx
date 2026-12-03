import json
from types import SimpleNamespace
from autofusex.client.store import Store
from autofusex.client.artifacts import atomic
from autofusex.client.session_control import reconcile
from autofusex.client import local_session, tasks
from autofusex.client.paths import debug_directory, sync_directory


def test_debug_directory_migrates_legacy_dumps(tmp_path):
    legacy = tmp_path / 'autofuse_compile_debug'
    legacy.mkdir()
    (legacy / 'ascgen_dump_pid_1').mkdir()
    (legacy / 'ascgen_dump_pid_1' / 'graph.txt').write_text('dump')
    target = debug_directory(tmp_path)
    assert target == tmp_path / 'debug' / 'autofuse_compile'
    assert (target / 'ascgen_dump_pid_1' / 'graph.txt').read_text() == 'dump'
    assert not legacy.exists()


def test_sync_directory_migrates_legacy_state(tmp_path):
    legacy = tmp_path / 'platform-sync.sqlite'
    legacy.write_bytes(b'state')
    target = sync_directory(tmp_path)
    assert (target / 'platform-sync.sqlite').read_bytes() == b'state'
    assert not legacy.exists()


def test_local_manifest_preserves_execution_environment(monkeypatch):
    monkeypatch.delenv('ASCEND_TOOLKIT_HOME', raising=False)
    monkeypatch.delenv('ASCEND_OPP_PATH', raising=False)
    monkeypatch.setenv('ASCEND_HOME_PATH', '/opt/cann')
    monkeypatch.setenv('PYTHONPATH', '/opt/cann/python')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/opt/cann/lib64')
    monkeypatch.setenv('PATH', '/opt/cann/bin')
    manifest = local_session._local_manifest({'env': {'CUSTOM': 'kept'}})
    assert manifest['env'] == {
        'CUSTOM': 'kept',
        'ASCEND_HOME_PATH': '/opt/cann',
        'PYTHONPATH': '/opt/cann/python',
        'LD_LIBRARY_PATH': '/opt/cann/lib64',
        'PATH': '/opt/cann/bin',
    }


def test_local_manifest_preserves_registered_interpreter(monkeypatch):
    monkeypatch.setattr(local_session.sys, 'executable', '/control/bin/python')
    manifest = local_session._local_manifest({'python': '/execution/bin/python'})
    assert manifest['python'] == '/execution/bin/python'


def test_local_manifest_keeps_registered_compiler_path(monkeypatch):
    monkeypatch.setenv('PATH', '/usr/bin:/bin')
    manifest = local_session._local_manifest({'env': {'PATH': '/opt/cann/bin:/usr/bin'}})
    # Registered entries keep their order and priority; unseen live entries are
    # appended instead of replacing or duplicating them.
    assert manifest['env']['PATH'] == '/opt/cann/bin:/usr/bin:/bin'


def test_local_manifest_appends_newly_required_runtime_library(monkeypatch):
    monkeypatch.setenv('LD_LIBRARY_PATH', '/cann/lib64:/opt/gcc/lib64')
    manifest = local_session._local_manifest({'env': {'LD_LIBRARY_PATH': '/cann/lib64'}})
    assert manifest['env']['LD_LIBRARY_PATH'] == '/cann/lib64:/opt/gcc/lib64'


def test_local_manifest_prefers_live_runtime_library_path(monkeypatch):
    # A libstdc++ left in the registration by an older toolchain must not be
    # searched before the one the daemon itself loads (CXXABI_1.3.15 case).
    monkeypatch.setenv('LD_LIBRARY_PATH', '/cann/lib64:/opt/gcc-15/lib64')
    registered = {'env': {'LD_LIBRARY_PATH': '/cann/lib64:/opt/gcc-13/lib64:/opt/gcc-15/lib64'}}
    manifest = local_session._local_manifest(registered)
    assert manifest['env']['LD_LIBRARY_PATH'] == '/cann/lib64:/opt/gcc-15/lib64:/opt/gcc-13/lib64'


def test_local_manifest_without_live_library_path_keeps_registration(monkeypatch):
    monkeypatch.delenv('LD_LIBRARY_PATH', raising=False)
    manifest = local_session._local_manifest({'env': {'LD_LIBRARY_PATH': '/cann/lib64:/opt/gcc/lib64'}})
    assert manifest['env']['LD_LIBRARY_PATH'] == '/cann/lib64:/opt/gcc/lib64'


def test_local_manifest_does_not_append_control_pythonpath(monkeypatch):
    monkeypatch.setenv('PYTHONPATH', '/control/python')
    manifest = local_session._local_manifest({'env': {'PYTHONPATH': '/cann/python'}})
    assert manifest['env']['PYTHONPATH'] == '/cann/python'


def test_refresh_repairs_stale_registered_environment(tmp_path, monkeypatch):
    store = Store(tmp_path)
    stale = {'id': 'local', 'name': 'local', 'python': '/execution/bin/python',
             'env': {'LD_LIBRARY_PATH': '/cann/lib64', 'PATH': '/cann/bin'}}
    with store.connect() as db:
        db.execute("INSERT INTO environments VALUES ('local','local',?,'ready')", (json.dumps(stale),))
        db.execute("INSERT INTO metadata VALUES ('execution_facts',?)", (json.dumps({'at': 1, 'value': {}}),))
    monkeypatch.setenv('LD_LIBRARY_PATH', '/cann/lib64:/opt/gcc/lib64')
    monkeypatch.setenv('PATH', '/cann/bin')
    manifest = local_session.refresh(store)
    assert manifest['env']['LD_LIBRARY_PATH'] == '/cann/lib64:/opt/gcc/lib64'
    with store.connect() as db:
        saved = json.loads(db.execute("SELECT manifest FROM environments WHERE id='local'").fetchone()[0])
        assert db.execute("SELECT value FROM metadata WHERE key='execution_facts'").fetchone() is None
    assert saved == manifest
    # Idempotent: a second reconciliation changes nothing.
    assert local_session.refresh(store) == manifest


def test_refresh_reorders_stale_runtime_library_after_live_one(tmp_path, monkeypatch):
    store = Store(tmp_path)
    stale = {'id': 'local', 'name': 'local', 'python': '/execution/bin/python',
             'env': {'LD_LIBRARY_PATH': '/cann/lib64:/opt/gcc-13/lib64:/opt/gcc-15/lib64'}}
    with store.connect() as db:
        db.execute("INSERT INTO environments VALUES ('local','local',?,'ready')", (json.dumps(stale),))
    monkeypatch.setenv('LD_LIBRARY_PATH', '/cann/lib64:/opt/gcc-15/lib64')
    monkeypatch.delenv('PATH', raising=False)
    manifest = local_session.refresh(store)
    assert manifest['env']['LD_LIBRARY_PATH'] == '/cann/lib64:/opt/gcc-15/lib64:/opt/gcc-13/lib64'


def test_refresh_registers_nothing_when_environment_absent(tmp_path):
    store = Store(tmp_path)
    assert local_session.refresh(store) is None
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM environments").fetchone()[0] == 0


def test_session_switches_devices_without_creating_trust(tmp_path, monkeypatch):
    from autofusex.client import execution_runtime
    manager=SimpleNamespace(store=Store(tmp_path), processes={})
    atomic(tmp_path/'client.json', dict(mode='managed'))
    monkeypatch.setattr('autofusex.client.startup_configuration.current', lambda store: json.loads((store.home/'task.json').read_text()))
    monkeypatch.setattr(execution_runtime, 'facts', lambda *args: {'inventory': {'devices': ['npu:0','npu:1']}})
    resolved=[]
    def start(store, spec, operation, processes, **kwargs):
        resolved.append(tasks.prepare(store, spec)['spec'])
        return {'run_id':str(len(resolved))}
    monkeypatch.setattr(tasks, 'start', start)
    for selection in [['npu:0'], ['all'], ['npu:1']]:
        atomic(tmp_path/'task.json', dict(schema_version=1,kind='fuzz_task',environment='local',
            workload=dict(mode='generate'), execution=dict(devices=selection,resources=dict(policy='manual',workers=1,compile_threads=1))))
        local_session.start(manager)
    assert [s['execution']['devices'] for s in resolved]==[['npu:0'], ['npu:0','npu:1'], ['npu:1']]
    assert not (tmp_path/'trust.json').exists()


def test_start_stop_start_and_duplicate_delivery(tmp_path, monkeypatch):
    manager = SimpleNamespace(store=Store(tmp_path), processes={}, active=None)
    starts, stops = [], []
    def start(m):
        starts.append(1)
        m.processes['run'] = object()
        with m.store.connect() as db:
            db.execute("INSERT OR REPLACE INTO runs VALUES ('run','{}','preparing',1,NULL)")
        return {'run_id': 'run'}
    monkeypatch.setattr(local_session, 'start', start)
    monkeypatch.setattr(tasks, 'action', lambda s, r, a, p: stops.append(a))
    def command(identity, state):
        atomic(tmp_path/'daemon-control.json', dict(request_id=identity, state=state))
        reconcile(manager)
    command('one', 'running')
    assert manager.store.get('session_control')['status'] == 'running'
    with manager.store.connect() as db:
        db.execute("UPDATE runs SET state='running' WHERE id='run'")
    command('one', 'running')
    assert manager.store.get('session_control')['status'] == 'succeeded'
    assert len(starts) == 1
    command('two', 'stopped')
    assert stops == ['stop']
    assert manager.store.get('session_control')['state'] == 'stopping'
    manager.processes.clear()
    reconcile(manager)
    assert manager.store.get('session_control')['state'] == 'stopped'
    command('three', 'running')
    assert len(starts) == 2


def test_failed_start_does_not_report_running(tmp_path, monkeypatch):
    manager = SimpleNamespace(store=Store(tmp_path), processes={}, active=None)
    def fail(m): raise PermissionError('private detail')
    monkeypatch.setattr(local_session, 'start', fail)
    atomic(tmp_path/'daemon-control.json', dict(request_id='one', state='running'))
    reconcile(manager)
    result = manager.store.get('session_control')
    assert result['status'] == 'failed' and result['error'] == 'PermissionError'
    assert 'private detail' not in str(result)


def test_worker_failure_before_readiness_is_not_acknowledged(tmp_path, monkeypatch):
    manager = SimpleNamespace(store=Store(tmp_path), processes={}, active=None)
    def start(m):
        with m.store.connect() as db:
            db.execute("INSERT INTO runs VALUES ('run','{}','preparing',1,NULL)")
        return {'run_id': 'run'}
    monkeypatch.setattr(local_session, 'start', start)
    atomic(tmp_path/'daemon-control.json', dict(request_id='one', state='running'))
    reconcile(manager)
    assert manager.store.get('session_control')['status'] == 'running'
    with manager.store.connect() as db:
        db.execute("UPDATE runs SET state='failed' WHERE id='run'")
    reconcile(manager)
    assert manager.store.get('session_control')['status'] == 'failed'


def test_restart_drains_then_starts_once(tmp_path, monkeypatch):
    manager=SimpleNamespace(store=Store(tmp_path),processes={'old':object()},active=None)
    stops=[];starts=[]
    monkeypatch.setattr(tasks,'action',lambda *args:stops.append(args[2]))
    def start(m):
        starts.append(1)
        m.processes['new']=object()
        with m.store.connect() as db:db.execute("INSERT INTO runs VALUES ('new','{}','running',1,NULL)")
        return {'run_id':'new'}
    monkeypatch.setattr(local_session,'start',start)
    atomic(tmp_path/'daemon-control.json',dict(request_id='restart',state='restart'))
    reconcile(manager)
    assert stops==['stop'] and not starts
    manager.processes.clear()
    reconcile(manager)
    reconcile(manager)
    reconcile(manager)
    reconcile(manager)
    assert starts==[1]
    assert manager.store.get('session_control')['status']=='succeeded'
