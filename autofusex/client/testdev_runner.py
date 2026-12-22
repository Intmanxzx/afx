"""Start and monitor the test-dev worker subprocess from the daemon."""
import os
import subprocess
import time
from pathlib import Path


def stop(manager):
    child = getattr(manager, "_testdev_process", None)
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
    manager._testdev_process = None


def tick(manager):
    store = manager.store
    path = store.home / "client.json"
    if not path.exists():
        return
    import json
    client = json.loads(path.read_text())
    from autofusex.client.workload_control import execution_enabled, retest_enabled
    enabled = (client.get("mode") == "managed" and (execution_enabled(store) or retest_enabled(store))
               and store.get("client_switch", {}).get("state") not in {"draining", "staging", "requested", "activating", "stage_failed"})
    if not enabled:
        stop(manager)
        return
    child = getattr(manager, "_testdev_process", None)
    if child is not None and child.poll() is None:
        return
    directory = store.home / "testdev"
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["AUTOFUSEX_HOME"] = str(store.home)
    with (directory / "worker.log").open("ab") as log:
        manager._testdev_process = subprocess.Popen(
            [os.sys.executable, "-c",
             "import runpy,sys; path=sys.argv.pop(1); sys.path.pop(0); runpy.run_path(path,run_name='__main__')",
             str(Path(__file__).resolve().with_name("testdev_worker.py")), str(store.home)],
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
