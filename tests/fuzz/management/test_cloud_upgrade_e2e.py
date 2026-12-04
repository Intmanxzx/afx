"""Real cloud command delivery, wheel installation, supervisor restart and rollback."""
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile

import pytest

import autofusex
from autofusex.client.store import Store
from autofusex.contracts.ipc import request


def make_wheel(root, version, broken=False):
    target = root / ('autofusex-' + version + '-py3-none-any.whl')
    source = Path(__file__).resolve().parents[3] / 'autofusex'
    with zipfile.ZipFile(target, 'w') as wheel:
        for path in source.rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            data = path.read_bytes()
            if path == source/'__init__.py':
                data = data.replace(autofusex.__version__.encode(), version.encode())
            if broken and path == source/'client/daemon.py':
                data = data.replace(b'    def run(self):', b'    def run(self):\n        raise RuntimeError("fixture activation failure")')
            wheel.writestr('autofusex/' + str(path.relative_to(source)), data)
        info = 'autofusex-' + version + '.dist-info/'
        wheel.writestr(info+'METADATA', 'Metadata-Version: 2.1\nName: autofusex\nVersion: '+version+'\n')
        wheel.writestr(info+'WHEEL', 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        wheel.writestr(info+'RECORD', '')
    return target


@pytest.mark.parametrize('broken', [False, True], ids=['activate', 'rollback'])
def test_cloud_command_installs_and_restarts_without_environment_drift(tmp_path, broken):
    old, target = '0.13.1', '0.13.2'
    index = tmp_path/'index'; index.mkdir()
    wheels = [make_wheel(index, old), make_wheel(index, target, broken)]
    simple = index/'simple/autofusex'; simple.mkdir(parents=True)
    (simple/'index.html').write_text(''.join('<a href="../../'+p.name+'">'+p.name+'</a>' for p in wheels))
    from autofusex.client.modern_cli import _default_task
    task = _default_task(); task['results']['upload'] = False
    beats = []
    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args): pass
        def reply(self, value):
            body = json.dumps({'data': value}).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json')
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path == '/api/config/me':
                return self.reply({'config': task, 'revision': 'fixture', 'source': 'default'})
            return super().do_GET()
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or '{}')
            if self.path == '/api/client/heartbeat':
                beats.append(body)
                return self.reply({'update_to': target, 'update_request_id': 'cloud-command'})
            if self.path == '/api/source-jobs/claim': return self.reply({'job': None})
            return self.reply({})
    server = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=str(index)))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    endpoint = 'http://127.0.0.1:' + str(server.server_port)
    venv = tmp_path/'control'
    subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(venv)], check=True, capture_output=True)
    python = str(venv/'bin/python')
    env = dict(os.environ, PIP_INDEX_URL=endpoint+'/simple', PIP_DISABLE_PIP_VERSION_CHECK='1')
    env.pop('PYTHONPATH', None); env.pop('AFX_TASK_HOME', None)
    subprocess.run([python, '-m', 'pip', 'install', '--no-deps', str(wheels[0])], env=env, check=True, capture_output=True)
    home = tmp_path/'home'; store = Store(home)
    # The execution interpreter deliberately differs from the upgraded control interpreter.
    manifest = {'id': 'local', 'name': 'local', 'python': sys.executable,
                'env': {'PATH': os.defpath, 'ASCEND_HOME_PATH': '/selected/cann'}, 'revision': 'selected'}
    with store.connect() as db:
        db.execute("INSERT INTO environments VALUES ('local','local',?,'ready')", (json.dumps(manifest),))
    store.put('retest_control', {'state': 'stopped', 'request_id': 'keep'})
    store.put('effective_policy', {'sync': {'interval': '1s'}})
    (home/'config.json').write_text(json.dumps({'version': 1, 'cpu_workers': 1, 'source_id': '12345678-1234-5678-1234-567812345678'}))
    (home/'client.json').write_text(json.dumps({'mode': 'managed', 'endpoint': endpoint, 'token': 'fixture'}))
    (home/'task.json').write_text(json.dumps(task))
    # Delivery uses the standard cloud command. Route its package download to the fixture index.
    wrapper = ('from autofusex.client import client_updates; '
               'client_updates.DEFAULT_INDEX_URL=' + repr(endpoint+'/simple') + '; '
               'from autofusex.client.supervisor import run; raise SystemExit(run(' + repr(str(home)) + '))')
    site = venv/'lib'/('python'+str(sys.version_info.major)+'.'+str(sys.version_info.minor))/'site-packages'
    import site as site_module
    (site/'fixture-dependencies.pth').write_text('\n'.join(site_module.getsitepackages()) + '\n')
    # The platform advertises versions; this test routes downloads to its private package index.
    customization = "from autofusex.client import client_updates; client_updates.DEFAULT_INDEX_URL=" + repr(endpoint+'/simple')
    if sys.platform != 'linux':
        customization += "; from autofusex.client import upgrade_drain; upgrade_drain.task_processes=lambda home: []"
    (site/'sitecustomize.py').write_text(customization)
    log = tmp_path/'supervisor.log'
    with log.open('w') as output:
        child = subprocess.Popen([python, '-c', wrapper], cwd=tmp_path, env=env, stdout=output, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic()+75
        wanted = 'rolled_back' if broken else 'succeeded'
        while time.monotonic() < deadline:
            assert child.poll() is None, log.read_text()
            switch = store.get('client_switch', {})
            if switch.get('state') == wanted:
                try:
                    status = request(home, {'action': 'status'})
                    if status['agent_version'] == (old if broken else target): break
                except OSError: pass
            time.sleep(.2)
        else: pytest.fail(log.read_text())
        assert switch['state'] == wanted
        with store.connect() as db:
            assert json.loads(db.execute('SELECT manifest FROM environments').fetchone()[0]) == manifest
        assert store.get('retest_control') == {'state': 'stopped', 'request_id': 'keep'}
        assert json.loads((home/'config.json').read_text())['source_id'] == '12345678-1234-5678-1234-567812345678'
        assert beats and all(b['machine_id'] == '12345678-1234-5678-1234-567812345678' for b in beats)
        # A real child of the selected interpreter imports the active AFX installed by upgrade/rollback.
        selected_env = json.loads(subprocess.check_output([python, '-c',
            'import json,os,sys; from autofusex.client.installation import execution_env; '
            'print(json.dumps(execution_env(os.environ,json.loads(sys.argv[1]))))', json.dumps(manifest)],
            cwd=tmp_path, env=env, text=True).splitlines()[-1])
        probe = subprocess.check_output([manifest['python'], '-c',
            'import autofusex,os; print(autofusex.__version__); print(os.environ["ASCEND_HOME_PATH"])'],
            cwd=tmp_path, env=selected_env, text=True)
        assert probe.splitlines() == [old if broken else target, '/selected/cann']
        request(home, {'action': 'shutdown'})
        assert child.wait(timeout=15) == 0
    finally:
        if child.poll() is None:
            child.terminate(); child.wait(timeout=10)
        server.shutdown(); server.server_close()
