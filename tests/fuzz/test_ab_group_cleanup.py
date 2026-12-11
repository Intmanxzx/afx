import subprocess
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('platform,inventory,code,allowed', [
    ('darwin', '123', 0, True), ('darwin', '999', 0, False),
    ('darwin', '', 0, False), ('darwin', '123', 1, False),
    ('linux', '123', 0, False),
])
def test_reap_before_disappearance_check(monkeypatch, platform, inventory, code, allowed):
    from autofusex.workloads.fuzz.scheduling import supervisor as s
    events = []
    class Child:
        pid = 999
        def wait(self, timeout): events.append('reap'); return 0
    def denied(*args): raise PermissionError('denied')
    def observe(*args, **kwargs):
        assert events[-1] == 'reap'
        events.append('inventory')
        return SimpleNamespace(returncode=code, stdout=inventory)
    monkeypatch.setattr(s.sys, 'platform', platform)
    monkeypatch.setattr(s.os, 'killpg', denied)
    monkeypatch.setattr(s.subprocess, 'run', observe)
    if allowed:
        s._terminate_group(Child())
        assert events.count('inventory') == 2
    else:
        with pytest.raises(PermissionError): s._terminate_group(Child())


def test_live_leader_permission_error_is_not_swallowed(monkeypatch):
    from autofusex.workloads.fuzz.scheduling import supervisor as s
    class Child:
        pid = 999
        def wait(self, timeout): raise subprocess.TimeoutExpired('worker', timeout)
    def denied(*args): raise PermissionError('denied')
    monkeypatch.setattr(s.sys, 'platform', 'darwin')
    monkeypatch.setattr(s.os, 'killpg', denied)
    with pytest.raises(subprocess.TimeoutExpired): s._terminate_group(Child())
