from autofusex.client import component_listener


def test_client_script_uses_persistent_afxx_client_dir(tmp_path):
    preferred = tmp_path / "afxx-client" / "install_cann_pkg.sh"
    assert component_listener._client_script(tmp_path, "install_cann_pkg.sh") == preferred


def test_resolve_command_uses_persistent_hook(tmp_path):
    hook = tmp_path / "afxx-client" / "component-update.sh"
    hook.parent.mkdir()
    hook.write_text("#!/bin/sh\n")
    hook.chmod(0o755)
    command, error = component_listener._resolve_command(tmp_path, {"component": "torch_npu", "mode": "latest"})
    assert error is None and command[0] == str(hook)


def test_bundled_scripts_are_packaged_and_materialized(tmp_path):
    from pathlib import Path
    import os
    package_dir = Path(component_listener.__file__).resolve().parent / "scripts"
    repo_dir = Path(__file__).resolve().parents[1] / "deploy" / "npu"
    for name in component_listener._SCRIPT_NAMES:
        assert (package_dir / name).read_bytes() == (repo_dir / name).read_bytes()
    target_dir = tmp_path / "afxx-client"
    target_dir.mkdir()
    (target_dir / "component-update.sh").write_text("old\n")
    written = component_listener.ensure_client_scripts(tmp_path)
    assert {path.name for path in written} == set(component_listener._SCRIPT_NAMES)
    for name in component_listener._SCRIPT_NAMES:
        target = target_dir / name
        assert target.read_bytes() == (package_dir / name).read_bytes()
        assert os.access(target, os.X_OK)
    assert component_listener.ensure_client_scripts(tmp_path) == []


def test_daemon_component_runner_starts_one_listener(tmp_path, monkeypatch):
    import json
    from autofusex.client import component_runner
    from autofusex.client.store import Store
    home = tmp_path / "client"
    store = Store(home)
    (home / "client.json").write_text(json.dumps({"mode": "managed"}), encoding="utf-8")
    monkeypatch.setattr(component_runner, "_listener_locked", lambda home: False)
    class Process:
        def __init__(self):
            self.running = True
        def poll(self):
            return None if self.running else 0
        def terminate(self):
            self.running = False
        def wait(self, timeout=None):
            self.running = False
        def kill(self):
            self.running = False
    process = Process()
    launches = []
    monkeypatch.setattr(component_runner.subprocess, "Popen", lambda command, **kwargs: launches.append((command, kwargs)) or process)
    manager = type("Manager", (), {})()
    manager.store = store
    component_runner.tick(manager)
    component_runner.tick(manager)
    assert len(launches) == 1
    assert launches[0][0][1:3] == ["-m", "autofusex.client.component_listener"]
    assert (home / "afxx-client" / "component-update.sh").is_file()
    component_runner.stop(manager)
    assert manager._component_process is None
