"""deploy/platform/install_server.sh must verify what actually runs, not just /healthz.

The functions are sourced with fake systemctl/curl so no service is touched."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / 'deploy' / 'platform' / 'install_server.sh'


def run(tmp_path, body, *, dropins='', execstart='', version=None, expected=None, service='afx-platform'):
    version = importlib.metadata.version('autofusex') if version is None else version
    fake = tmp_path / 'fake-bin'
    fake.mkdir(exist_ok=True)
    (fake / 'systemctl').write_text('''#!/usr/bin/env bash
prop=""; while (($#)); do [[ $1 == -p ]] && prop=$2; shift; done
case $prop in DropInPaths) echo "${FAKE_DROPINS:-}";; ExecStart) echo "${FAKE_EXECSTART:-}";; esac
''')
    (fake / 'curl').write_text('''#!/usr/bin/env bash
echo '{"schema_version":1,"ok":true,"data":{"status":"up","version":"'"${FAKE_VERSION}"'"}}'
''')
    for name in ('systemctl', 'curl'):
        (fake / name).chmod(0o755)
    venv = Path(sys.executable).parent.parent
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", FAKE_DROPINS=dropins,
               FAKE_EXECSTART=execstart, FAKE_VERSION=version, SERVICE=service, VENV=str(venv))
    script = f'''
set -euo pipefail
source "{SCRIPT}"
expected_version() {{ echo "${{FAKE_EXPECTED}}"; }}
{body}
'''
    env['FAKE_EXPECTED'] = env['FAKE_VERSION'] if expected is None else expected
    return subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True)


def test_dropins_are_detected_from_unit_or_directory(tmp_path):
    assert run(tmp_path, 'has_dropins "$SERVICE"', dropins='/etc/systemd/system/afx-platform.service.d/x.conf').returncode == 0
    assert run(tmp_path, 'has_dropins "$SERVICE"').returncode == 1
    unit_dir = tmp_path / 'units'
    (unit_dir / 'afx-platform.service.d').mkdir(parents=True)
    assert run(tmp_path, f'UNIT_DIR={unit_dir}; has_dropins "$SERVICE"').returncode == 0


def test_verification_accepts_matching_interpreter_and_version(tmp_path):
    venv = Path(sys.executable).parent.parent
    result = run(tmp_path, 'verify_deployment "$SERVICE" "$VENV" http://127.0.0.1:8100 "$VENV/bin/python"',
                 execstart=f'{{ path={venv}/bin/python ; argv[]={venv}/bin/python -I }}')
    assert result.returncode == 0, result.stderr


def test_verification_rejects_another_interpreter(tmp_path):
    result = run(tmp_path, 'verify_deployment "$SERVICE" "$VENV" http://127.0.0.1:8100 "$VENV/bin/python"',
                 execstart='{ path=/old/deployment/bin/python ; argv[]=/old/deployment/bin/python -I }')
    assert result.returncode == 1
    assert 'is not running' in result.stderr and '/old/deployment/bin/python' in result.stderr


def test_verification_rejects_stale_served_version(tmp_path):
    venv = Path(sys.executable).parent.parent
    result = run(tmp_path, 'verify_deployment "$SERVICE" "$VENV" http://127.0.0.1:8100 "$VENV/bin/python"',
                 execstart=f'{{ path={venv}/bin/python ; argv[]={venv}/bin/python -I }}', version='0.0.1', expected='9.9.9')
    assert result.returncode == 1
    assert "reports version '0.0.1', expected '9.9.9'" in result.stderr


def test_main_refuses_to_deploy_over_dropins(tmp_path):
    wheel = tmp_path / 'wheel.whl'
    wheel.write_bytes(b'')
    # Build the fakes through the shared helper, then invoke the script directly.
    run(tmp_path, 'true', dropins='/etc/systemd/system/afx-platform.service.d/override.conf')
    result = subprocess.run(['bash', str(SCRIPT), '--wheel', str(wheel), '--root', str(tmp_path / 'root'), '--service', 'afx-platform'],
                            env=dict(os.environ, PATH=f"{tmp_path / 'fake-bin'}:{os.environ['PATH']}", FAKE_DROPINS='/etc/systemd/system/afx-platform.service.d/override.conf'),
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert 'drop-ins' in result.stderr and 'override.conf' in result.stderr
    assert not (tmp_path / 'root').exists()


def test_current_records_the_verified_deployment(tmp_path):
    wheel = tmp_path / 'a.whl'
    wheel.write_bytes(b'wheel')
    target = tmp_path / 'CURRENT'
    result = run(tmp_path, f'write_current "{target}" 1.2.3 "{wheel}" /srv/venv /etc/systemd/system/afx-platform.service')
    assert result.returncode == 0, result.stderr
    import hashlib
    text = target.read_text()
    assert 'version=1.2.3\n' in text and 'venv=/srv/venv\n' in text
    assert 'wheel_sha256=' + hashlib.sha256(b'wheel').hexdigest() in text
