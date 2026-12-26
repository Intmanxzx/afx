"""Run and monitor the resident component update listener from the daemon."""
import fcntl
import json
import os
import subprocess
import time


def stop(manager):
    child = getattr(manager, "_component_process", None)
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    manager._component_process = None


def _listener_locked(home):
    lock_path = home / "component-listener.lock"
    try:
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(lock, fcntl.LOCK_UN)
    except OSError:
        return False
    return False


def tick(manager):
    store = manager.store
    path = store.home / "client.json"
    if not path.exists():
        stop(manager)
        return
    try:
        client = json.loads(path.read_text())
    except (OSError, ValueError):
        stop(manager)
        return
    enabled = (client.get("mode") == "managed"
               and store.get("client_switch", {}).get("state") not in
               {"draining", "staging", "requested", "activating", "stage_failed"})
    if not enabled:
        stop(manager)
        return
    child = getattr(manager, "_component_process", None)
    if child is not None and child.poll() is None:
        return
    if _listener_locked(store.home):
        return
    now = time.monotonic()
    if now < getattr(manager, "_component_retry_at", 0):
        return
    from autofusex.client.component_listener import ensure_client_scripts
    ensure_client_scripts(store.home)
    env = os.environ.copy()
    env["AUTOFUSEX_HOME"] = str(store.home)
    manager._component_process = subprocess.Popen(
        [os.sys.executable, "-m", "autofusex.client.component_listener", "--home", str(store.home)],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    manager._component_retry_at = now + 30
