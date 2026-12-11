import json
import sys


def test_resumed_worker_records_installed_wheel_version(tmp_path, monkeypatch):
    from autofusex.client.task_worker import main
    from autofusex.contracts.profile import metadata

    version = '0.14.1+git.abc'
    monkeypatch.setattr(metadata, 'version', lambda package: version)
    prepared = tmp_path / 'prepared.json'
    prepared.write_text(json.dumps({'directory': str(tmp_path), 'resume_queue': True,
                                    'spec': {'kind': 'source_task'}}))
    (tmp_path / 'result.json').write_text(json.dumps({'status': 'passed'}))
    assert main(prepared) == 0
    proof = json.loads((tmp_path / 'worker-version.json').read_text())
    assert proof == {'python': sys.executable, 'version': version}
