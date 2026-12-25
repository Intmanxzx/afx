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
