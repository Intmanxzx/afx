import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autofusex.client import baize_retests, retest_queue
from autofusex.workloads.fuzz.scheduling import supervisor


@pytest.mark.parametrize('settings', [
    {}, {'ASCEND_GLOBAL_LOG_LEVEL': '0'}, {'ASCEND_GLOBAL_LOG_LEVEL': '3'},
])
def test_baize_uses_shared_logging_policy(tmp_path, monkeypatch, settings):
    (tmp_path / 'task.json').write_text(json.dumps(dict(
        execution=dict(resources=dict(compile_threads=2), timeout='5s'))))
    task = dict(task_id=1, lease_id='lease', spec=dict(environment=settings))
    client = SimpleNamespace(devices=['npu:0'], api=Mock())
    monkeypatch.setenv('ASCEND_GLOBAL_LOG_LEVEL', '1')
    monkeypatch.setattr(retest_queue, 'reject_changed_task', lambda *args: False)
    monkeypatch.setattr(supervisor, '_terminate_group', lambda child: None)

    def spawn(argv, **kwargs):
        env = kwargs['env']
        assert env['ASCEND_GLOBAL_LOG_LEVEL'] == '1'
        assert env['TORCHINDUCTOR_COMPILE_THREADS'] == '2'
        assert supervisor._debug_env({'ASCEND_GLOBAL_LOG_LEVEL': '1'}, tmp_path)[
            'ASCEND_GLOBAL_LOG_LEVEL'] == env['ASCEND_GLOBAL_LOG_LEVEL']
        # Stand in for the execution worker; exercise completion without uploading.
        (tmp_path / 'retest' / 'baize-1-lease' / 'result.json').write_text(
            json.dumps(dict(error='fixture worker result')))
        return Mock()

    launch = Mock(side_effect=spawn)
    monkeypatch.setattr(baize_retests.subprocess, 'Popen', launch)
    baize_retests.synchronize(client, tmp_path, task, {})
    launch.assert_called_once()
    assert client.api.call.call_args.args[2]['terminal_reason'] == 'fixture worker result'
    assert baize_retests.os.environ['ASCEND_GLOBAL_LOG_LEVEL'] == '1'


def test_baize_still_rejects_unsupported_execution_settings(tmp_path, monkeypatch):
    (tmp_path / 'task.json').write_text(json.dumps(dict(
        execution=dict(resources={}, timeout='5s'))))
    task = dict(task_id=1, lease_id='lease', spec=dict(environment={
        'ASCEND_GLOBAL_LOG_LEVEL': '0', 'TORCHINDUCTOR_NPU_BACKEND': 'triton'}))
    client = SimpleNamespace(devices=['npu:0'], api=Mock())
    monkeypatch.setattr(retest_queue, 'reject_changed_task', lambda *args: False)
    launch = Mock()
    monkeypatch.setattr(baize_retests.subprocess, 'Popen', launch)
    baize_retests.synchronize(client, tmp_path, task, {})
    launch.assert_not_called()
    assert client.api.call.call_args.args[2]['terminal_reason'] == (
        'Unsupported case environment: TORCHINDUCTOR_NPU_BACKEND')
