"""Poll platform component update requests and execute/report them locally."""
from __future__ import annotations

import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

from autofusex.client.platform_transport import API
from autofusex.client.store import Store

_COMPONENT_FLAGS = {"af": "--afx", "torch_npu": "--torch-npu", "triton": "--triton-ascend"}
_SCRIPT_NAMES = ("install_cann_pkg.sh", "component-update.sh")


def ensure_client_scripts(home: Path) -> list[Path]:
    """Install/refresh bundled component helper scripts in the client home."""
    source_dir = Path(__file__).resolve().parent / "scripts"
    target_dir = Path(home) / "afxx-client"
    target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    written = []
    for name in _SCRIPT_NAMES:
        source = source_dir / name
        if not source.is_file():
            continue
        target = target_dir / name
        try:
            if target.is_file() and target.read_bytes() == source.read_bytes():
                if not os.access(target, os.X_OK):
                    target.chmod(0o755)
                continue
            temporary = target.with_name(f".{name}.{os.getpid()}.tmp")
            shutil.copyfile(source, temporary)
            temporary.chmod(0o755)
            os.replace(temporary, target)
            written.append(target)
        except OSError as exc:
            _log(Path(home), f"install client script {name} failed: {exc}")
    return written


def _log(home: Path, message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n"
    try:
        with (home / "component-listener.log").open("a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        pass
    try:
        sys.stderr.write(line)
        sys.stderr.flush()
    except OSError:
        pass


def _report(api: API, home: Path, machine_id: str, request_id: str, status: str, **fields) -> None:
    body = {"machine_id": machine_id, "status": status}
    body.update({key: value for key, value in fields.items() if value is not None})
    try:
        api.call("POST", f"/api/client/component-updates/{request_id}/status", body, attempts=2)
    except Exception as exc:
        _log(home, f"report {request_id} {status} failed: {type(exc).__name__}: {exc}")


def _client_script(home: Path, name: str) -> Path:
    return home / "afxx-client" / name


def _resolve_command(home: Path, target: dict):
    component = target.get("component")
    mode = target.get("mode", "latest")
    hook = _client_script(home, "component-update.sh")
    if hook.is_file() and os.access(hook, os.X_OK):
        return [str(hook), str(component), str(mode), str(target.get("date") or ""), str(target.get("pr") or "")], None
    if mode == "pr":
        return None, "AF PR 更新需要配置可执行钩子 component-update.sh；afxx env update 不支持直接传 PR"
    afxx = os.environ.get("AFXX_BIN") or shutil.which("afxx")
    if not afxx:
        return None, "未找到更新执行器：请在 NPU 安装 afxx，或放置可执行钩子 component-update.sh"
    flag = _COMPONENT_FLAGS.get(component)
    if not flag:
        return None, f"不支持的组件: {component}"
    value = target.get("date") if mode == "date" else "latest"
    command = [afxx, "env", "update"]
    config = os.environ.get("AFXX_CONFIG") or str(Path.home() / ".config" / "afxx" / "config.yaml")
    if Path(config).is_file():
        command += ["--config", config]
    command += [flag, str(value), "--stop-client"]
    return command, None


def _detect_framework_versions(home: Path) -> dict:
    try:
        from autofusex.client.testdev_worker import _detect_versions, _settings
        return _detect_versions(_settings(home))
    except Exception:
        return {}


def refresh_versions(api: API, home: Path, machine_id: str) -> None:
    versions = _detect_framework_versions(home)
    if not versions:
        return
    path = home / "backend-versions.json"
    partial = path.with_suffix(".json.tmp")
    try:
        partial.write_text(json.dumps({"versions": versions, "updated_at": time.time()}, ensure_ascii=False),
                           encoding="utf-8")
        os.chmod(partial, 0o600)
        os.replace(partial, path)
    except OSError as exc:
        _log(home, f"write backend versions failed: {exc}")
    try:
        api.call("POST", "/api/client/heartbeat", {"machine_id": machine_id, "backend_versions": versions}, attempts=1)
    except Exception as exc:
        _log(home, f"report backend versions failed: {type(exc).__name__}: {exc}")


def _execute(api: API, home: Path, machine_id: str, target: dict) -> None:
    request_id = str(target.get("request_id") or "")
    if not request_id:
        return
    component = target.get("component") or "unknown"
    label = target.get("date") if target.get("mode") == "date" else (f"PR {target.get('pr')}" if target.get("mode") == "pr" else "latest")
    _log(home, f"claimed {component} -> {label} ({request_id})")
    _report(api, home, machine_id, request_id, "claimed", phase="claimed", message=f"已领取更新任务：{component} {label}")
    command, error = _resolve_command(home, target)
    if error:
        _log(home, f"failed {component}: {error}")
        _report(api, home, machine_id, request_id, "failed", phase="failed", message=error)
        return
    _log(home, f"running {component}: {' '.join(command)}")
    _report(api, home, machine_id, request_id, "running", phase="installing", message=f"开始执行更新：{component} {label}")
    env = os.environ.copy()
    env["AUTOFUSEX_HOME"] = str(home)
    env["AFX_COMPONENT_UPDATE_COMPONENT"] = str(component)
    env["AFX_COMPONENT_UPDATE_MODE"] = str(target.get("mode", "latest"))
    env["AFX_COMPONENT_UPDATE_DATE"] = str(target.get("date") or "")
    env["AFX_COMPONENT_UPDATE_PR"] = str(target.get("pr") or "")
    env["AFX_CLIENT_PYTHON"] = sys.executable
    cann_home = None
    settings = {}
    try:
        settings = json.loads((home / "testdev.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        settings = {}
    if isinstance(settings, dict):
        cann_home = settings.get("cann_home")
        if cann_home:
            env["ASCEND_INSTALL_ROOT"] = str(cann_home)
        if component in {"torch_npu", "triton"}:
            python = ((settings.get("frameworks") or {}).get("PyTorch") or {}).get("python")
            if python:
                env["AFX_COMPONENT_UPDATE_PYTHON"] = str(python)
                try:
                    import yaml
                    config_path = Path(os.environ.get("AFXX_CONFIG") or (home / "afxx-config.yaml"))
                    if config_path.is_file():
                        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
                        if isinstance(cfg, dict):
                            target_python = Path(python).resolve()
                            if target_python.parent.name == "bin" and target_python.parent.parent.name == "venv":
                                cfg["afxx_root"] = str(target_python.parent.parent.parent)
                            if cann_home:
                                cann = dict(cfg.get("cann") or {}) if isinstance(cfg.get("cann"), dict) else {}
                                cann["install_root"] = str(cann_home)
                                cfg["cann"] = cann
                            config_dir = home / "afxx-client"
                            config_dir.mkdir(parents=True, exist_ok=True)
                            generated = config_dir / "afxx-config-update.yaml"
                            generated.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                            generated.chmod(0o600)
                            env["AFXX_CONFIG"] = str(generated)
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, env=env, start_new_session=True)
    except Exception as exc:
        message = f"无法启动更新命令：{type(exc).__name__}: {exc}"
        _report(api, home, machine_id, request_id, "failed", phase="failed", message=message)
        return
    lines = deque(maxlen=80)

    def read_output() -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                lines.append(line.rstrip())
        except Exception:
            pass

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    last_report = 0.0
    while process.poll() is None:
        time.sleep(1)
        if time.monotonic() - last_report >= 2:
            tail = "\n".join(lines)[-4000:]
            message = (lines[-1][:500] if lines else "更新执行中")
            _report(api, home, machine_id, request_id, "running", phase="installing",
                    message=message, log_tail=tail)
            last_report = time.monotonic()
    reader.join(timeout=2)
    tail = "\n".join(lines)[-4000:]
    if process.returncode == 0:
        _log(home, f"success {component}")
        _report(api, home, machine_id, request_id, "success", phase="done",
                message=f"更新完成：{component} {label}", log_tail=tail, progress=100)
        refresh_versions(api, home, machine_id)
    else:
        message = (lines[-1][:500] if lines else f"更新命令退出码 {process.returncode}")
        _log(home, f"failed {component}: {message}")
        _report(api, home, machine_id, request_id, "failed", phase="failed",
                message=message, log_tail=tail)


def tick(api: API, home: Path, machine_id: str) -> bool:
    query = urllib.parse.urlencode({"machine_id": machine_id})
    data = api.call("GET", f"/api/client/component-updates?{query}", attempts=1)
    targets = data.get("component_targets") or {}
    pending = [target for target in targets.values()
               if isinstance(target, dict) and target.get("status") == "pending" and target.get("request_id")]
    if not pending:
        return False
    pending.sort(key=lambda target: (target.get("requested_at") or 0, target.get("request_id") or ""))
    _execute(api, home, machine_id, pending[0])
    return True


def _mainline_progress(api: API, home: Path, run_id: int, machine_id: str, phase: str, message: str, log_tail: str = "") -> None:
    try:
        api.call("POST", f"/api/client/mainline/runs/{run_id}/status", {
            "machine_id": machine_id, "phase": phase, "message": message,
            **({"log_tail": log_tail} if log_tail else {}),
        }, attempts=1)
    except Exception as exc:
        _log(home, f"mainline progress failed: {type(exc).__name__}: {exc}")


def _run_mainline_command(api: API, home: Path, run_id: int, machine_id: str,
                          command: list[str], phase: str, message: str) -> tuple[int, str]:
    _mainline_progress(api, home, run_id, machine_id, phase, message)
    _log(home, f"mainline {phase}: {' '.join(command)}")
    env = os.environ.copy()
    env["AUTOFUSEX_HOME"] = str(home)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, env=env, start_new_session=True)
    lines = deque(maxlen=80)

    def read_output() -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                lines.append(line.rstrip())
        except Exception:
            pass

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    last_report = 0.0
    while process.poll() is None:
        time.sleep(1)
        if time.monotonic() - last_report >= 2:
            _mainline_progress(api, home, run_id, machine_id, phase,
                               lines[-1][:500] if lines else message, "\n".join(lines)[-4000:])
            last_report = time.monotonic()
    reader.join(timeout=2)
    return process.returncode, "\n".join(lines)[-4000:]


def tick_mainline(api: API, home: Path, machine_id: str) -> bool:
    from autofusex.client.workload_control import retest_enabled
    if not retest_enabled(Store(home)):
        return False
    query = urllib.parse.urlencode({"machine_id": machine_id})
    data = api.call("GET", f"/api/client/mainline/pending?{query}", attempts=1)
    runs = data.get("runs") or []
    if not runs:
        return False
    run = runs[0]
    run_id = int(run["run_id"])
    _log(home, f"mainline claimed run {run_id}")
    try:
        api.call("POST", f"/api/client/mainline/runs/{run_id}/claim", {"machine_id": machine_id}, attempts=2)
        if run.get("update_packages"):
            override = os.environ.get("AFX_CANN_INSTALL_SCRIPT")
            script = Path(override) if override else _client_script(home, "install_cann_pkg.sh")
            if not script.is_file():
                raise RuntimeError(f"未找到 CANN 安装脚本：{script}")
            today = time.strftime("%Y%m%d")
            code, tail = _run_mainline_command(
                api, home, run_id, machine_id,
                ["bash", str(script), "--date", today, "--ops-toolkit"],
                "updating_cann", "正在安装最新 Toolkit 和 OPS 包")
            if code != 0:
                raise RuntimeError("Toolkit/OPS 更新失败：" + (tail.splitlines()[-1] if tail.strip() else f"exit {code}"))
            hook = _client_script(home, "component-update.sh")
            if not hook.is_file():
                raise RuntimeError(f"未找到更新钩子：{hook}")
            code, tail = _run_mainline_command(
                api, home, run_id, machine_id,
                [str(hook), "torch_npu", "latest", "", ""],
                "updating_torch_npu", "正在安装最新 torch_npu 包")
            if code != 0:
                raise RuntimeError("torch_npu 更新失败：" + (tail.splitlines()[-1] if tail.strip() else f"exit {code}"))
            refresh_versions(api, home, machine_id)
        _mainline_progress(api, home, run_id, machine_id, "dispatching", "正在下发主线回归用例")
        result = api.call("POST", f"/api/client/mainline/runs/{run_id}/dispatch", {"machine_id": machine_id}, attempts=2)
        _log(home, f"mainline dispatched run {run_id}: {result.get('task_count', 0)} tasks")
    except Exception as exc:
        _log(home, f"mainline failed run {run_id}: {type(exc).__name__}: {exc}")
        try:
            api.call("POST", f"/api/client/mainline/runs/{run_id}/fail", {
                "machine_id": machine_id, "error": f"{type(exc).__name__}: {exc}"[:2000]}, attempts=1)
        except Exception:
            pass
    return True


def run(home: Path, *, once: bool = False, poll_interval: float = 3.0) -> None:
    home = Path(home)
    client_path = home / "client.json"
    if not client_path.is_file():
        return
    lock_path = home / "component-listener.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _log(home, "another component listener is already running")
            return
        client = json.loads(client_path.read_text(encoding="utf-8"))
        if client.get("mode") != "managed":
            return
        ensure_client_scripts(home)
        api = API(client["endpoint"], client["token"], timeout=30)
        store = Store(home)
        machine_id = store.get("machine_id") or socket.gethostname()
        _log(home, f"started machine_id={machine_id}")
        refresh_versions(api, home, machine_id)
        stopping = False

        def stop_handler(signum, frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop_handler)
        signal.signal(signal.SIGINT, stop_handler)
        while not stopping:
            try:
                processed = tick(api, home, machine_id)
                if not processed and not once:
                    processed = tick_mainline(api, home, machine_id)
            except Exception as exc:
                _log(home, f"poll failed: {type(exc).__name__}: {exc}")
                processed = False
            if once:
                break
            if not processed:
                time.sleep(max(0.5, poll_interval))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Poll and execute Autofuse-Debugger component updates")
    parser.add_argument("--home", default=os.environ.get("AUTOFUSEX_HOME") or str(Path.home() / ".local" / "share" / "autofusex"))
    parser.add_argument("--poll-interval", type=float, default=3.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    run(Path(args.home), once=args.once, poll_interval=args.poll_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
