"""Start and monitor the resident CLI Agent worker from the daemon."""
import os
import subprocess


def stop(manager):
    child = getattr(manager, "_agent_process", None)
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    manager._agent_process = None


def tick(manager):
    store = manager.store
    path = store.home / "client.json"
    if not path.exists():
        stop(manager)
        return
    import json
    client = json.loads(path.read_text())
    config_path = store.home / "agent.json"
    try:
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
    except ValueError:
        config = {"enabled": False}
    enabled = (client.get("mode") == "managed" and config.get("enabled", True) is not False
               and store.get("client_switch", {}).get("state") not in
               {"draining", "staging", "requested", "activating", "stage_failed"})
    if not enabled:
        stop(manager)
        return
    child = getattr(manager, "_agent_process", None)
    if child is not None and child.poll() is None:
        return
    directory = store.home / "agent-runs"
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["AUTOFUSEX_HOME"] = str(store.home)
    with (directory / "worker.log").open("ab") as log:
        manager._agent_process = subprocess.Popen(
            [os.sys.executable, "-m", "autofusex.client.agent_worker", "--home", str(store.home)],
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
