import builtins
import types

from autofusex.workloads.fuzz.scheduling import stage_worker


def test_main_preloads_torch_before_receiving_first_job(monkeypatch):
    events = []

    real_import = builtins.__import__

    def tracked_import(name, *args, **kwargs):
        if name == 'torch':
            events.append('torch')
            return types.SimpleNamespace()
        return real_import(name, *args, **kwargs)

    class EmptySocket:
        def __init__(self, fileno):
            events.append('socket')

        def recv(self, size):
            events.append('recv')
            return b''

    monkeypatch.setattr(builtins, '__import__', tracked_import)
    monkeypatch.setattr(stage_worker.socket, 'socket', EmptySocket)

    stage_worker.main(-1)

    assert events[:2] == ['torch', 'socket']
    assert 'recv' in events
