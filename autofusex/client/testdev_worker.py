"""Background worker that claims test-dev tasks and executes them with the framework's Python."""
from __future__ import annotations

import concurrent.futures
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlencode

from autofusex.client.platform_transport import API, APIError
from autofusex.client.store import Store


def _log(message):
    print(f"[testdev] {message}", flush=True)


def _package_plog(home, task_id):
    root = home / "testdev" / "runs" / str(task_id)
    if not root.is_dir():
        return None, "工作区已清理，无法获取 plog"
    files = [path for path in root.rglob("plog-*.log") if path.is_file()]
    if not files:
        return None, "工作区中没有 plog 文件"
    out_dir = home / "testdev" / "plog-uploads"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{task_id}-{time.time_ns()}.tar.gz"
    total = 0
    try:
        with tarfile.open(archive, "w:gz") as tar:
            for path in files:
                total += path.stat().st_size
                if total > 2 * 1024 ** 3:
                    raise ValueError("plog 文件超过 2GB")
                tar.add(path, arcname=str(path.relative_to(root)))
        if archive.stat().st_size > 300 * 1024 * 1024:
            raise ValueError("plog 压缩包超过 300MB")
        return archive, None
    except Exception as error:
        archive.unlink(missing_ok=True)
        return None, str(error)


def _upload_plog(client_config, request_id, machine_id, archive=None, error=None):
    endpoint = client_config["endpoint"].rstrip("/")
    params = {"machine_id": machine_id}
    if error:
        params["error"] = str(error)[:1000]
    query = urlencode(params)
    data = archive.read_bytes() if archive is not None else b""
    request = urllib.request.Request(
        f"{endpoint}/api/client/testdev/plog-requests/{request_id}/upload?{query}",
        data=data, method="POST", headers={
            "Authorization": "Bearer " + client_config["token"],
            "Content-Type": "application/octet-stream",
            "User-Agent": "afx-platform-client",
        })
    with urllib.request.urlopen(request, timeout=300) as response:
        json.loads(response.read())


def _serve_plog_request(home, client_config, machine_id, request):
    request_id = request["request_id"]
    task_id = request["task_id"]
    archive = None
    try:
        archive, error = _package_plog(home, task_id)
        if error:
            _upload_plog(client_config, request_id, machine_id, error=error)
            _log(f"plog request {request_id} task {task_id} failed: {error}")
        else:
            _upload_plog(client_config, request_id, machine_id, archive=archive)
            _log(f"plog request {request_id} task {task_id} ready size={archive.stat().st_size}")
    except Exception as error:
        _log(f"plog request {request_id} failed: {type(error).__name__}: {error}")
        try:
            _upload_plog(client_config, request_id, machine_id, error=f"{type(error).__name__}: {error}")
        except Exception:
            pass
    finally:
        if archive is not None:
            try:
                archive.unlink(missing_ok=True)
            except OSError:
                pass


def _claim_run_kinds(store):
    from autofusex.client.workload_control import execution_enabled, retest_enabled
    kinds = []
    if execution_enabled(store):
        kinds.extend(("batch", "retest"))
    if retest_enabled(store):
        kinds.append("mainline")
    return list(dict.fromkeys(kinds))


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
    frameworks = settings.get("frameworks") or {}
    entry = frameworks.get(framework) if isinstance(frameworks, dict) else None
    if isinstance(entry, dict) and entry.get("python"):
        return entry.get("python"), entry.get("plugin")
    if framework == "TF":
        return settings.get("tf_python"), settings.get("tf_plugin")
    if framework == "PyTorch":
        return settings.get("inductor_python") or sys.executable, None
    return None, None


def _devices(client_config, settings):
    raw = settings.get("devices")
    if not raw and settings.get("device"):
        raw = [settings["device"]]
    if not raw:
        raw = client_config.get("devices") or ["npu:0"]
    if isinstance(raw, str):
        raw = [item.strip() for item in raw.split(",") if item.strip()]
    devices = []
    for value in raw:
        value = str(value)
        if value.startswith("npu:"):
            value = value[4:]
        if value and value not in devices:
            devices.append(value)
    return devices or ["0"]


def _device(client_config, settings):
    return _devices(client_config, settings)[0]


def _concurrency(devices, settings):
    per_device = max(1, min(int(settings.get("per_device_workers", 4)), 12))
    workers = int(settings.get("workers") or len(devices) * per_device)
    return max(1, min(workers, 24)), per_device


def _host_resources(home, settings):
    memory_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3 if hasattr(os, "sysconf") else 0
    available_gb = memory_gb
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available_gb = int(line.split()[1]) / 1024 ** 2
                break
    except OSError:
        pass
    disk_gb = shutil.disk_usage(home if home.exists() else home.parent).free / 1024 ** 3
    return available_gb, disk_gb


def _cgroup_memory():
    """Return cgroup memory limit/used/available in GiB when constrained."""
    limit_path = usage_path = stat_path = None
    for root in (Path("/sys/fs/cgroup"),):
        if (root / "memory.max").is_file():
            limit_path, usage_path, stat_path = root / "memory.max", root / "memory.current", root / "memory.stat"
            break
        if (root / "memory/memory.limit_in_bytes").is_file():
            limit_path = root / "memory/memory.limit_in_bytes"
            usage_path = root / "memory/memory.usage_in_bytes"
            stat_path = root / "memory/memory.stat"
            break
    if not limit_path:
        return None
    try:
        raw_limit = limit_path.read_text().strip()
        if raw_limit == "max":
            return None
        limit = int(raw_limit)
        usage = int(usage_path.read_text().strip())
    except (OSError, ValueError):
        return None
    if limit <= 0 or limit > (1 << 52):
        return None
    reclaimable = 0
    try:
        stat = {}
        for line in stat_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                stat[parts[0]] = int(parts[1])
        reclaimable = stat.get("inactive_file", stat.get("total_inactive_file", 0))
    except (OSError, ValueError):
        reclaimable = 0
    used = max(0, usage - reclaimable)
    available = max(0, limit - used)
    return {"limit_gb": limit / 1024 ** 3, "used_gb": used / 1024 ** 3,
            "available_gb": available / 1024 ** 3, "raw_used_gb": usage / 1024 ** 3}


def _cgroup_oom_snapshot():
    counts = {}
    for path in (Path("/sys/fs/cgroup/memory.events"), Path("/sys/fs/cgroup/memory/memory.events")):
        if not path.is_file():
            continue
        try:
            for line in path.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0].startswith("oom") and not parts[0].endswith("disable"):
                    try:
                        counts[parts[0]] = int(parts[1])
                    except ValueError:
                        pass
        except OSError:
            pass
        break
    try:
        counts["failcnt"] = int(Path("/sys/fs/cgroup/memory/memory.failcnt").read_text().strip())
    except (OSError, ValueError):
        pass
    return counts


def _oom_count(snapshot):
    return sum(value for key, value in (snapshot or {}).items()
               if key.startswith("oom") and not key.endswith("disable"))


def _current_cgroup_marker():
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            path = line.split(":", 2)[-1].strip()
            if path and path != "/":
                marker = path.rsplit("/", 1)[-1]
                if marker and marker != "memory":
                    return marker
    except OSError:
        pass
    return ""


def _dmesg_oom_snapshot():
    try:
        completed = subprocess.run(["dmesg"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    marker = _current_cgroup_marker()
    lines = []
    for line in completed.stdout.splitlines():
        # Some kernels put the cgroup id only in the preceding oom-kill line,
        # not in the following "Killed process" line. Accept both forms.
        if ("Memory cgroup out of memory: Killed process" not in line
                and "oom-kill:constraint=CONSTRAINT_MEMCG" not in line):
            continue
        if marker and marker not in line:
            continue
        lines.append(line.strip()[:500])
    return lines[-50:]


def _oom_detected(returncode, before, after, peak_used_gb=None, cgroup=None, log="",
                  task_failed=None, dmesg_delta=0):
    if task_failed is None:
        task_failed = returncode != 0 or bool(re.search(
            r"result=\[Failed\]|_queue\.Empty|MemoryError|Traceback", log or ""))
    oom_events = _oom_count(after) > _oom_count(before)
    fail_before = int((before or {}).get("failcnt", 0))
    fail_after = int((after or {}).get("failcnt", 0))
    failcnt_hit = fail_after > fail_before
    mem_error = bool(re.search(r"MemoryError\b|std::bad_alloc|Cannot allocate memory", log or ""))
    if returncode in (-9, 137):
        return True
    if mem_error:
        return True
    if dmesg_delta > 0 and task_failed:
        return True
    if oom_events and task_failed:
        return True
    if failcnt_hit and returncode in (-9, 137):
        return True
    return False


def _memory_limited_slots(available_slots, settings, cgroup, inflight=0, baseline_gb=None):
    if not cgroup or available_slots <= 0:
        return available_slots
    reserve = float(settings.get("cgroup_reserve_gb", 16))
    estimate = max(0.1, float(settings.get("task_memory_estimate_gb", 10)))
    used = cgroup["limit_gb"] - cgroup["available_gb"]
    projected = used if baseline_gb is None else max(used, baseline_gb + inflight * estimate)
    budget = max(0.0, cgroup["limit_gb"] - reserve - projected)
    return max(0, min(available_slots, int(budget // estimate)))


def _npu_free_memory_mb(device, settings):
    cann_home = settings.get("cann_home") or os.environ.get("CANN_HOME") or "/usr/local/Ascend"
    env = dict(os.environ)
    paths = [
        str(Path(cann_home) / "cann" / "lib64"),
        str(Path(cann_home) / "lib64"),
        "/usr/local/Ascend/driver/lib64/driver",
        "/usr/local/Ascend/driver/lib64/common",
    ]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    try:
        completed = subprocess.run(["npu-smi", "info"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   text=True, timeout=10, env=env)
        rows = []
        for line in completed.stdout.splitlines():
            matches = re.findall(r"(\d+)\s*/\s*(\d+)", line)
            if matches:
                used, total = map(int, matches[-1])
                if total > 0:
                    rows.append(max(0, total - used))
        index = int(device) if str(device).isdigit() else 0
        return rows[index] if index < len(rows) else None
    except Exception:
        return None


def _wait_resources(device, home, settings, task_id):
    min_host_gb = float(settings.get("min_host_memory_gb", 2))
    min_disk_gb = float(settings.get("min_disk_gb", 2))
    min_npu_mb = int(settings.get("min_free_npu_mb", 1024))
    min_cgroup_gb = float(settings.get("min_cgroup_memory_gb", 10))
    deadline = time.monotonic() + float(settings.get("resource_wait_seconds", 600))
    logged = 0
    while True:
        available_gb, disk_gb = _host_resources(home, settings)
        npu_free = _npu_free_memory_mb(device, settings)
        cgroup = _cgroup_memory()
        reasons = []
        if available_gb < min_host_gb:
            reasons.append(f"主机内存不足 {available_gb:.1f}/{min_host_gb}GB")
        if cgroup and cgroup["available_gb"] < min_cgroup_gb:
            reasons.append(f"容器内存不足 {cgroup['available_gb']:.1f}/{min_cgroup_gb}GB(上限{cgroup['limit_gb']:.1f}GB)")
        if disk_gb < min_disk_gb:
            reasons.append(f"磁盘空间不足 {disk_gb:.1f}/{min_disk_gb}GB")
        if npu_free is not None and npu_free < min_npu_mb:
            reasons.append(f"NPU{device} 显存不足 {npu_free}/{min_npu_mb}MB")
        if not reasons:
            return True
        if time.monotonic() >= deadline:
            _log(f"task {task_id} resource wait timeout on device {device}: {'; '.join(reasons)}; executing anyway")
            return False
        if time.monotonic() - logged > 30:
            _log(f"task {task_id} waiting for resources on device {device}: {'; '.join(reasons)}")
            logged = time.monotonic()
        time.sleep(3)


_LARGE_OUTPUT_PATTERN = re.compile(r"^(?:tf1x|tf2x|torch)_(?:real_cpu|cpu|npu|af|single_op)_output\.txt$")


def _cleanup_large_outputs(home, task_id):
    if os.environ.get("AFX_TESTDEV_KEEP_WORK") == "1" or os.environ.get("AFX_TESTDEV_KEEP_OUTPUTS") == "1":
        return
    work = Path(home) / "testdev" / "runs" / str(task_id) / "smoke-testing" / "cann-ge"
    try:
        for entry in work.iterdir():
            if entry.is_file() and _LARGE_OUTPUT_PATTERN.match(entry.name):
                entry.unlink()
    except OSError:
        pass


def _cleanup_existing_large_outputs(home):
    if os.environ.get("AFX_TESTDEV_KEEP_WORK") == "1" or os.environ.get("AFX_TESTDEV_KEEP_OUTPUTS") == "1":
        return
    root = Path(home) / "testdev" / "runs"
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_dir() and entry.name.isdigit():
            _cleanup_large_outputs(home, entry.name)


def _cleanup_workspace(home, task_id):
    if os.environ.get("AFX_TESTDEV_KEEP_WORK") == "1":
        return
    work = Path(home) / "testdev" / "runs" / str(task_id)
    try:
        if work.is_dir():
            shutil.rmtree(work, ignore_errors=True)
    except OSError:
        pass


def _cleanup_task_caches(home, task_id):
    if os.environ.get("AFX_TESTDEV_KEEP_WORK") == "1" or os.environ.get("AFX_TESTDEV_KEEP_CACHE") == "1":
        return
    root = Path(home) / "testdev" / "runs" / str(task_id)
    for name in ("tmp", "cache"):
        try:
            shutil.rmtree(root / name, ignore_errors=True)
        except OSError:
            pass


def _cleanup_existing_task_caches(home):
    if os.environ.get("AFX_TESTDEV_KEEP_WORK") == "1" or os.environ.get("AFX_TESTDEV_KEEP_CACHE") == "1":
        return
    root = Path(home) / "testdev" / "runs"
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_dir() and entry.name.isdigit():
            for name in ("tmp", "cache"):
                try:
                    shutil.rmtree(entry / name, ignore_errors=True)
                except OSError:
                    pass


def _prune_old_workspaces(home, settings):
    if os.environ.get("AFX_TESTDEV_KEEP_WORK") == "1":
        return
    try:
        days = float(settings.get("runs_retention_days", os.environ.get("AFX_TESTDEV_RUNS_RETENTION_DAYS", "0.25")))
    except (TypeError, ValueError):
        days = 0.25
    if days <= 0:
        return
    root = Path(home) / "testdev" / "runs"
    cutoff = time.time() - days * 86400
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    for entry in entries:
        try:
            if entry.is_dir() and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


def _write_versions_cache(home, versions):
    path = Path(home) / "backend-versions.json"
    partial = path.with_suffix(".json.tmp")
    try:
        partial.write_text(json.dumps({"versions": versions, "updated_at": time.time()}, ensure_ascii=False), encoding="utf-8")
        os.chmod(partial, 0o600)
        os.replace(partial, path)
    except OSError:
        pass


def _detect_versions(settings):
    versions = {}
    tf_python, plugin = _python_for("TF", settings)
    if tf_python and Path(tf_python).is_file():
        try:
            completed = subprocess.run(
                [tf_python, "-c", "import tensorflow as tf; print(tf.__version__)"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60,
            )
            matches = re.findall(r"\d+\.\d+\.\d+[^\s]*", completed.stdout or "")
            if matches:
                versions["tensorflow"] = matches[-1]
                versions["tensorflow_path"] = str(tf_python)
                if plugin:
                    versions["tensorflow_plugin_path"] = str(plugin)
        except Exception:
            pass
    inductor_python, _ = _python_for("PyTorch", settings)
    if inductor_python and Path(inductor_python).is_file():
        try:
            code = ("import json; from autofusex.execution.environment import collect_versions, backend_versions; "
                    "print(json.dumps(backend_versions(collect_versions())))")
            env = os.environ.copy()
            cann_home = settings.get("cann_home")
            if cann_home:
                env["CANN_HOME"] = str(cann_home)
            completed = subprocess.run(
                [inductor_python, "-c", code], env=env,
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


def _lspci_chip():
    try:
        completed = subprocess.run(["lspci"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10)
        line = next((line for line in completed.stdout.splitlines() if "Processing accelerators" in line), "")
        match = re.search(r"Device\s+([0-9a-fA-F]+)", line)
        if match:
            value = match.group(1).lower()
            return value if value.startswith("d") else "d" + value
        line = next((line for line in completed.stdout.splitlines() if "Huawei" in line and "Device" in line), "")
        match = re.search(r"Device\s+([0-9a-fA-F]+)", line)
        if not match:
            return None
        value = match.group(1).lower()
        return value if value.startswith("d") else "d" + value
    except Exception:
        return None


def _compile_debug_dir(cwd, task):
    """Detect legacy cases expecting torch_compile_debug outside cwd."""
    source_path = str(task.get("case_path") or "")
    if source_path.startswith("smoke-testing/cann-ge/"):
        source_path = source_path[len("smoke-testing/cann-ge/"):]
    case_file = Path(source_path)
    if not case_file.is_absolute():
        case_file = Path(cwd) / case_file
    try:
        source = case_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if "torch_compile_debug" not in source:
        return None
    match = re.search(r"current_path\s*=\s*((?:os\.path\.dirname\()+)", source)
    if not match:
        return None
    target = case_file.parent
    for _ in range(match.group(1).count("os.path.dirname")):
        target = target.parent
    return str(target) if target.is_dir() else None


def _prepare_testdev_workspace(cwd, settings):
    cann_home = Path(settings.get("cann_home") or os.environ.get("CANN_HOME") or "/usr/local/Ascend")
    ini = cwd / "config" / "xfusion_fmk.ini"
    if ini.is_file():
        text = ini.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"^run_path\s*=.*$", f"run_path = {cann_home}/cann/", text, flags=re.M)
        if os.uname().machine == "aarch64":
            text = text.replace("x86_64-linux", "aarch64-linux")
        cann_opp = cann_home / "cann" / "opp"
        if (cann_opp / "built-in").is_dir() or (cann_home / "opp" / "built-in").is_dir():
            text = text.replace("op_impl/built-in", "built-in/op_impl").replace("fusion_pass/built_in", "built-in/fusion_pass")
        if (cann_opp / "op_impl" / "built-in").is_dir() or (cann_home / "opp" / "op_impl" / "built-in").is_dir():
            text = text.replace("built-in/op_impl", "op_impl/built-in").replace("built-in/fusion_pass", "fusion_pass/built_in")
        if (cann_opp / "built-in" / "fusion_pass" / "config" / "fusion_config.json").is_file() or (cann_home / "opp" / "built-in" / "fusion_pass" / "config" / "fusion_config.json").is_file():
            text = re.sub(r"^opp_fusion_path\s*=.*$", "opp_fusion_path = opp/built-in/fusion_pass/config", text, flags=re.M)
        ini.write_text(text, encoding="utf-8")
    mapping = {
        "d801": "Cloud_910_env.ini", "d802": "Milan_910B_env.ini", "d803": "Milan_910C_env.ini",
        "d806": "Milan_910D1_env.ini", "d100": "mini_310_env.ini", "d101": "Milan_310B_env.ini",
        "d500": "DC_310P.ini",
    }
    chip = _lspci_chip()
    chip_ini = mapping.get(chip) if chip else None
    if chip_ini and not (cwd / "config" / chip_ini).is_file():
        chip_ini = None
    if settings.get("chip_env_ini"):
        candidate = cwd / "config" / settings["chip_env_ini"]
        if candidate.is_file():
            chip_ini = settings["chip_env_ini"]
    soc_version = settings.get("soc_version")
    xacl = cwd / "libs" / "service" / "offline_infer" / "xaclfk"
    if xacl.is_dir():
        for path in [xacl, *xacl.rglob("*")]:
            try:
                if path.is_file():
                    os.chmod(path, path.stat().st_mode | 0o111)
            except OSError:
                pass
    return chip_ini, soc_version, chip


def _framework_env(python, base_env):
    # msprof and test-dev helpers invoke `python3` from PATH; put the configured
    # framework venv first so they use its interpreter instead of system python3.
    env = dict(base_env)
    bin_dir = os.path.dirname(str(python))
    if bin_dir:
        env["PATH"] = bin_dir + (os.pathsep + env["PATH"] if env.get("PATH") else "")
    return env


def _apply_task_paths(env, home, work):
    task_tmp = Path(work) / "tmp"
    task_cache = Path(work) / "cache"
    lock_dir = Path(home) / "testdev" / "profile-locks"
    for path in (task_tmp, task_cache / "torchinductor", task_cache / "triton", lock_dir):
        path.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(task_tmp)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(task_cache / "torchinductor")
    env["TRITON_CACHE_DIR"] = str(task_cache / "triton")
    env["AFX_PROFILE_LOCK_DIR"] = str(lock_dir)
    return env


def _execute(api, home, task, settings, client_config, device):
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
    env = _framework_env(python, os.environ)
    _apply_task_paths(env, home, work)
    env["PYTHONPATH"] = str(cwd) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    compile_debug_dir = _compile_debug_dir(cwd, task)
    if compile_debug_dir:
        env["TORCH_COMPILE_DEBUG_DIR"] = compile_debug_dir
    env["ASCEND_PROCESS_LOG_PATH"] = str(cwd / "feature" / task["suite"] / task["iter_name"] / task["feature_name"] / task["case_name"] / "log")
    Path(env["ASCEND_PROCESS_LOG_PATH"]).mkdir(parents=True, exist_ok=True)
    if framework == "TF":
        plugin_dir = plugin or str(Path(python).parent.parent / "tfplugin")
        if Path(plugin_dir).is_dir():
            env["TFPLUGIN_INSTALL_PATH"] = plugin_dir
            env["PYTHONPATH"] = plugin_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if task.get("suite") == "AutoFuse":
        env["AUTOFUSE_FLAGS"] = "--enable_autofuse=true;--autofuse_enable_pass=reduce,concat,slice,transpose,gather,split"
    chip_ini, soc_version, chip = _prepare_testdev_workspace(cwd, settings)
    if chip in ("d802", "d803"):
        env["AFX_TESTDEV_COMPARE_MODE"] = "ub_compare"
    env["CANN_HOME"] = settings.get("cann_home") or env.get("CANN_HOME") or "/usr/local/Ascend"
    if soc_version:
        env["SOC_VERSION"] = soc_version
    cann_home = env["CANN_HOME"]
    commands = [
        "set -e",
        f"export CANN_HOME={shlex.quote(cann_home)}",
        'if [ -f "$CANN_HOME/cann/bin/setenv.bash" ]; then source "$CANN_HOME/cann/bin/setenv.bash" >/dev/null 2>&1 || true; '
        'elif [ -f "$CANN_HOME/cann/bin/set_env.sh" ]; then source "$CANN_HOME/cann/bin/set_env.sh" >/dev/null 2>&1 || true; fi',
    ]
    if chip_ini:
        commands.append(f"source {shlex.quote(str(cwd / 'config' / chip_ini))}")
    if soc_version:
        commands.append(f"export SOC_VERSION={shlex.quote(soc_version)}")
    commands.append("mkdir -p log")
    # Override test_config in memory instead of rewriting test-dev files: the source
    # repo hardcodes a machine-specific conda interpreter, but ub_compare must use venv.
    bootstrap = (
        "import os, runpy, sys; "
        "sys.path.insert(0, os.getcwd()); "
        "from libs.autofuse_gen import test_config; "
        "test_config.TORCH_AF_PYTHON_BIN = sys.executable; "
        "test_config.TORCH_NPU_PYTHON_BIN = sys.executable; "
        "mode = os.environ.get('AFX_TESTDEV_COMPARE_MODE'); "
        "mode and setattr(test_config, 'COMPARE_MODE', mode); "
        "script = sys.argv[1]; sys.argv = sys.argv[1:]; "
        "runpy.run_path(script, run_name='__main__')"
    )
    commands.append("exec " + " ".join(shlex.quote(str(part)) for part in [
        python, "-c", bootstrap, "xfusion_fmk.py", task["iter_name"], task["feature_name"], task["case_name"], device]))
    argv = ["bash", "-c", "; ".join(commands)]
    log_path = work / "run.log"
    process = None
    cancelled = False
    timed_out = False

    def stop_process():
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except Exception:
            pass
        try:
            process.wait(timeout=5)
        except Exception:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                process.wait(timeout=5)
            except Exception:
                pass

    oom_before = _cgroup_oom_snapshot()
    dmesg_before = set(_dmesg_oom_snapshot())
    cgroup_before = _cgroup_memory()
    peak_used_gb = cgroup_before.get("raw_used_gb") if cgroup_before else None
    try:
        with log_path.open("wb") as output:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 1800
            last_status_check = 0.0
            while process.poll() is None:
                if time.monotonic() > deadline:
                    timed_out = True
                    stop_process()
                    break
                if time.monotonic() - last_status_check >= 3:
                    last_status_check = time.monotonic()
                    try:
                        machine_query = f"?machine_id={quote(str(task.get('claimed_by') or ''), safe='')}" if task.get("claimed_by") else ""
                        status = api.call("GET", f"/api/testdev/tasks/{task_id}/status{machine_query}")
                        if status.get("status") == "cancelled" or status.get("run_status") == "cancelled":
                            cancelled = True
                            stop_process()
                            break
                    except Exception:
                        pass
                cgroup_now = _cgroup_memory()
                if cgroup_now and cgroup_now.get("raw_used_gb") is not None:
                    peak_used_gb = max(peak_used_gb or 0.0, cgroup_now["raw_used_gb"])
                time.sleep(0.5)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stop_process()
        log = log_path.read_text(encoding="utf-8", errors="replace")[-90000:]
        if cancelled:
            return "cancelled", log + "\n[testdev] task cancelled"
        if timed_out:
            return "fail", log + "\n[testdev] timeout after 1800s"
        oom_after = _cgroup_oom_snapshot()
        cgroup_after = _cgroup_memory()
        if cgroup_after and cgroup_after.get("raw_used_gb") is not None:
            peak_used_gb = max(peak_used_gb or 0.0, cgroup_after["raw_used_gb"])
        dmesg_new = [line for line in _dmesg_oom_snapshot() if line not in dmesg_before]
        bounds = cgroup_after or cgroup_before or {}
        task_failed = process.returncode != 0 or "result=[Failed]" in log or "_queue.Empty" in log
        if _oom_detected(process.returncode, oom_before, oom_after, peak_used_gb, bounds, log,
                         task_failed=task_failed, dmesg_delta=len(dmesg_new)):
            limit_gb = bounds.get("limit_gb")
            peak_text = f"{peak_used_gb:.1f}GB" if peak_used_gb is not None else "未知"
            limit_text = f"{limit_gb:.1f}GB" if limit_gb is not None else "未知"
            delta = _oom_count(oom_after) - _oom_count(oom_before)
            note = (f"宿主内存不足(OOM): returncode={process.returncode}, peak={peak_text}, "
                    f"limit={limit_text}, oom_kill_delta={delta}")
            if dmesg_new:
                note += f", dmesg={dmesg_new[-1][:180]}"
            return "oom", log + "\n[testdev] " + note
        passed = process.returncode == 0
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
        _write_versions_cache(home, versions)
        _log(f"started machine_id={machine_id} endpoint={client_config['endpoint']} versions={versions}")
        if versions:
            try:
                api.call("POST", "/api/client/heartbeat", {"machine_id": machine_id, "backend_versions": versions})
            except Exception as error:
                _log(f"report versions failed: {type(error).__name__}: {error}")
        devices = _devices(client_config, settings)
        workers, per_device = _concurrency(devices, settings)
        cgroup = _cgroup_memory()
        memory_baseline_gb = cgroup["used_gb"] if cgroup else None
        if cgroup:
            _log(f"cgroup memory limit={cgroup['limit_gb']:.1f}GB used={cgroup['used_gb']:.1f}GB available={cgroup['available_gb']:.1f}GB")
        _log(f"concurrency workers={workers} devices={devices} per_device={per_device}")
        _prune_old_workspaces(home, settings)
        _cleanup_existing_large_outputs(home)
        _cleanup_existing_task_caches(home)
        device_semaphores = {device: threading.Semaphore(per_device) for device in devices}
        device_lock = threading.Lock()
        device_cursor = {"next": 0}

        def pick_device():
            with device_lock:
                device = devices[device_cursor["next"] % len(devices)]
                device_cursor["next"] += 1
                return device

        def execute_task(task):
            device = pick_device()
            with device_semaphores[device]:
                _wait_resources(device, home, settings, task["task_id"])
                _log(f"task {task['task_id']} device={device} framework={task['framework']} case={task.get('case_name')}")
                try:
                    return _execute(api, home, task, settings, client_config, device)
                except Exception as error:
                    return "fail", f"[testdev] {type(error).__name__}: {error}"

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="testdev-exec")
        inflight = {}
        next_prune = time.time() + 300
        next_plog_poll = 0.0
        try:
            while True:
                if time.time() >= next_prune:
                    _prune_old_workspaces(home, settings)
                    next_prune = time.time() + 300
                for future in list(inflight):
                    if not future.done():
                        continue
                    task = inflight.pop(future)
                    outcome, log = future.result()
                    first_oom_requeue = outcome == "oom" and int(task.get("oom_retry_count") or 0) == 0
                    _cleanup_large_outputs(home, task["task_id"])
                    _cleanup_task_caches(home, task["task_id"])
                    completed = False
                    try:
                        api.call("POST", f"/api/testdev/tasks/{task['task_id']}/complete", {"result": outcome, "log": log[:100000]})
                        completed = True
                    except Exception as error:
                        _log(f"complete failed: {type(error).__name__}: {error}")
                    if outcome in {"pass", "cancelled"} or not completed or first_oom_requeue:
                        _cleanup_workspace(home, task["task_id"])
                    _log(f"task {task['task_id']} {outcome}")
                    if outcome != "pass" and not first_oom_requeue:
                        try:
                            wake = home / "agent-runs" / "wake"
                            wake.parent.mkdir(parents=True, exist_ok=True)
                            wake.write_text(str(time.time()), encoding="utf-8")
                        except OSError:
                            pass
                if time.time() >= next_plog_poll:
                    next_plog_poll = time.time() + 2
                    try:
                        claimed_plog = api.call("POST", "/api/client/testdev/plog-requests/claim",
                                                {"machine_id": machine_id})
                        request = (claimed_plog or {}).get("request")
                        if request:
                            threading.Thread(target=_serve_plog_request,
                                             args=(home, client_config, machine_id, request),
                                             daemon=True).start()
                    except Exception:
                        pass
                slots = workers - len(inflight)
                slots = _memory_limited_slots(slots, settings, _cgroup_memory(), len(inflight), memory_baseline_gb)
                tasks = []
                if slots > 0:
                    kinds = _claim_run_kinds(store)
                    available_gb, disk_gb = _host_resources(home, settings)
                    if kinds and available_gb >= float(settings.get("min_host_memory_gb", 2)) and disk_gb >= float(settings.get("min_disk_gb", 2)):
                        try:
                            result = api.call("POST", "/api/testdev/tasks/claim", {
                                "machine_id": machine_id, "limit": min(slots, 10), "versions": versions,
                                "run_kinds": kinds})
                            tasks = result.get("tasks") or []
                        except Exception as error:
                            _log(f"claim failed: {type(error).__name__}: {error}")
                            time.sleep(5)
                            continue
                for task in tasks:
                    future = executor.submit(execute_task, task)
                    inflight[future] = task
                if not tasks:
                    time.sleep(1 if inflight else 2)
        finally:
            executor.shutdown(wait=False)


if __name__ == "__main__":
    run(sys.argv[1])
