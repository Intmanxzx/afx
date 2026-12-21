"""Background worker that claims test-dev tasks and executes them with the framework's Python."""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from autofusex.client.platform_transport import API, APIError
from autofusex.client.store import Store


def _log(message):
    print(f"[testdev] {message}", flush=True)


def _settings(home):
    path = home / "testdev.json"
    value = {}
    if path.is_file():
        try:
            value = json.loads(path.read_text())
        except ValueError:
            value = {}
    value = dict(value)
    for key, env in (("tf_python", "AFX_TESTDEV_TF_PYTHON"),
                     ("inductor_python", "AFX_TESTDEV_INDUCTOR_PYTHON"),
                     ("tf_plugin", "AFX_TESTDEV_TF_PLUGIN"),
                     ("cann_home", "AFX_TESTDEV_CANN_HOME"),
                     ("device", "AFX_TESTDEV_DEVICE")):
        if not value.get(key) and os.environ.get(env):
            value[key] = os.environ[env]
    return value


def _python_for(framework, settings):
    if framework == "TF":
        return settings.get("tf_python"), settings.get("tf_plugin")
    if framework == "PyTorch":
        return settings.get("inductor_python") or sys.executable, None
    return None, None


def _device(client_config, settings):
    value = settings.get("device")
    if not value:
        devices = client_config.get("devices") or []
        value = devices[0] if devices else "npu:0"
    value = str(value)
    return value[4:] if value.startswith("npu:") else value


def _detect_versions(settings):
    versions = {}
    tf_python = settings.get("tf_python")
    if tf_python and Path(tf_python).is_file():
        try:
            completed = subprocess.run(
                [tf_python, "-c", "import tensorflow as tf; print(tf.__version__)"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60,
            )
            matches = re.findall(r"\d+\.\d+\.\d+[^\s]*", completed.stdout or "")
            if matches:
                versions["tensorflow"] = matches[-1]
        except Exception:
            pass
    inductor_python = settings.get("inductor_python")
    if inductor_python and Path(inductor_python).is_file():
        try:
            code = ("import json; from autofusex.execution.environment import collect_versions, backend_versions; "
                    "print(json.dumps(backend_versions(collect_versions())))")
            completed = subprocess.run(
                [inductor_python, "-c", code],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60,
            )
            for line in reversed((completed.stdout or "").splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    detected = json.loads(line)
                    if isinstance(detected, dict):
                        versions.update({k: v for k, v in detected.items() if v is not None})
                    break
        except Exception:
            pass
    return versions


def _materialize(bundle, work):
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    root = work.resolve()
    for relative, content in (bundle.get("files") or {}).items():
        if not isinstance(relative, str) or relative.startswith("/") or ".." in Path(relative).parts:
            raise ValueError("unsafe bundle path")
        target = (root / relative).resolve()
        if root not in target.parents:
            raise ValueError("unsafe bundle path")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    xman = work / "smoke-testing" / "cann-ge" / "config" / "xman.ini"
    xman.parent.mkdir(parents=True, exist_ok=True)
    text = xman.read_text(encoding="utf-8") if xman.is_file() else "[COMMON]\n"
    import re
    if re.search(r"^service_under_test\s*=", text, re.M):
        text = re.sub(r"^service_under_test\s*=.*$", f"service_under_test = {bundle.get('suite', 'AutoFuse')}", text, flags=re.M)
    else:
        text = f"[COMMON]\nservice_under_test = {bundle.get('suite', 'AutoFuse')}\n" + text
    xman.write_text(text, encoding="utf-8")
    (work / "logs").mkdir(parents=True, exist_ok=True)
    (work / "smoke-testing" / "cann-ge" / "logs").mkdir(parents=True, exist_ok=True)
    return work


def _execute(api, home, task, settings, client_config):
    task_id = task["task_id"]
    framework = task["framework"]
    python, plugin = _python_for(framework, settings)
    log = ""
    if not python:
        return "fail", f"未配置 {framework} 环境：请在 {home}/testdev.json 中设置 tf_python / inductor_python，或设置 AFX_TESTDEV_TF_PYTHON / AFX_TESTDEV_INDUCTOR_PYTHON"
    if not Path(python).is_file():
        return "fail", f"{framework} Python 不存在：{python}"
    bundle = api.call("GET", f"/api/testdev/tasks/{task_id}/bundle")
    work = home / "testdev" / "runs" / str(task_id)
    _materialize(bundle, work)
    cwd = work / "smoke-testing" / "cann-ge"
    env = dict(os.environ)
    env["ASCEND_PROCESS_LOG_PATH"] = str(cwd / "feature" / task["suite"] / task["iter_name"] / task["feature_name"] / task["case_name"] / "log")
    Path(env["ASCEND_PROCESS_LOG_PATH"]).mkdir(parents=True, exist_ok=True)
    if framework == "TF":
        plugin_dir = plugin or str(Path(python).parent.parent / "tfplugin")
        if Path(plugin_dir).is_dir():
            env["TFPLUGIN_INSTALL_PATH"] = plugin_dir
            env["PYTHONPATH"] = plugin_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if task.get("suite") == "AutoFuse":
        env["AUTOFUSE_FLAGS"] = "--enable_autofuse=true;--autofuse_enable_pass=reduce,concat,slice,transpose,gather,split"
    argv = ["bash", "xfusion_fmk.sh", task["case_name"], _device(client_config, settings)]
    if settings.get("cann_home"):
        env["CANN_HOME"] = settings["cann_home"]
    log_path = work / "run.log"
    try:
        with log_path.open("wb") as output:
            completed = subprocess.run(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=1800)
        log = log_path.read_text(encoding="utf-8", errors="replace")[-90000:]
        passed = completed.returncode == 0
        result_txt = cwd / "result.txt"
        if result_txt.is_file():
            for line in result_txt.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip().startswith(task["case_name"] + "|"):
                    passed = line.strip().endswith("|pass")
                    break
        csv_path = cwd / "result" / task["suite"] / f"{task['feature_name']}_result.csv"
        if csv_path.is_file():
            lines = [line for line in csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
                     if line.startswith(task["case_name"] + ",")]
            if lines:
                passed = "Failed" not in lines[-1]
        if "result=[Failed]" in log:
            passed = False
        return ("pass" if passed else "fail"), log
    except subprocess.TimeoutExpired:
        log = log_path.read_text(encoding="utf-8", errors="replace")[-90000:]
        return "fail", log + "\n[testdev] timeout after 1800s"
    except Exception as error:
        return "fail", f"[testdev] {type(error).__name__}: {error}"


def run(home):
    home = Path(home)
    client_path = home / "client.json"
    if not client_path.is_file():
        return
    lock_dir = home / "testdev"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        client_config = json.loads(client_path.read_text())
        api = API(client_config["endpoint"], client_config["token"], timeout=60)
        store = Store(home)
        machine_id = store.get("machine_id") or socket.gethostname()
        settings = _settings(home)
        versions = _detect_versions(settings)
        _log(f"started machine_id={machine_id} endpoint={client_config['endpoint']} versions={versions}")
        if versions:
            try:
                api.call("POST", "/api/client/heartbeat", {"machine_id": machine_id, "backend_versions": versions})
            except Exception as error:
                _log(f"report versions failed: {type(error).__name__}: {error}")
        while True:
            try:
                result = api.call("POST", "/api/testdev/tasks/claim", {"machine_id": machine_id, "limit": 1, "versions": versions})
                tasks = result.get("tasks") or []
            except Exception as error:
                _log(f"claim failed: {type(error).__name__}: {error}")
                time.sleep(5)
                continue
            if not tasks:
                time.sleep(2)
                continue
            for task in tasks:
                _log(f"task {task['task_id']} framework={task['framework']} case={task.get('case_name')}")
                try:
                    outcome, log = _execute(api, home, task, settings, client_config)
                except Exception as error:
                    outcome, log = "fail", f"[testdev] {type(error).__name__}: {error}"
                try:
                    api.call("POST", f"/api/testdev/tasks/{task['task_id']}/complete", {"result": outcome, "log": log[:100000]})
                except Exception as error:
                    _log(f"complete failed: {type(error).__name__}: {error}")
                _log(f"task {task['task_id']} {outcome}")


if __name__ == "__main__":
    run(sys.argv[1])
