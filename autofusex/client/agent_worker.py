"""Resident worker that starts short-lived CLI Agents for platform analysis tasks."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import threading
import time
import uuid

from autofusex.client.agent_cli import CliAgent, AgentCliError
from autofusex.client.platform_transport import API, APIError
from autofusex.client.store import Store
from autofusex.server.agent_analysis import (
    ANALYSIS_SKILL, PERFORMANCE_SKILL, CLUSTER_SKILL, KERNEL_FIX_SKILL, skill_descriptor,
)


def _seconds(value, name: str, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AgentCliError(f"invalid {name}") from exc
    if not low <= number <= high:
        raise AgentCliError(f"{name} must be in {low:g}..{high:g} seconds")
    return number


def _workspace_manifest(workspace: Path, task: dict) -> dict:
    """List source, kernel, IR, result and log files for Agent inspection."""
    root = workspace.resolve()
    categories = {"source": [], "kernel": [], "ir": [], "result": [], "log": [], "dump": []}
    seen = set()

    def add(path: Path, kind: str) -> None:
        try:
            relative = path.resolve().relative_to(root).as_posix()
            size = path.stat().st_size
        except (OSError, ValueError):
            return
        if relative in seen:
            return
        seen.add(relative)
        categories[kind].append({"path": relative, "size": size})

    case_path = str((task.get("case") or {}).get("path") or "")
    for prefix in ("smoke-testing/cann-ge/", "cann-ge/"):
        if case_path.startswith(prefix):
            case_path = case_path[len(prefix):]
    if case_path:
        for candidate in (root / case_path, root / "smoke-testing" / "cann-ge" / case_path):
            if candidate.is_file():
                add(candidate, "source")

    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in {".git", "__pycache__", "build"}]
        current = Path(directory)
        relative_dir = current.relative_to(root).as_posix()
        for name in filenames:
            path = current / name
            relative = name if relative_dir == "." else relative_dir + "/" + name
            lower = name.lower()
            suffix = path.suffix.lower()
            parts = relative.lower().split("/")
            if "kernel_meta" in relative.lower():
                if suffix in {".cpp", ".cc", ".cxx", ".h", ".hpp", ".cce", ".json", ".txt"}:
                    add(path, "kernel")
            elif suffix in {".pbtxt", ".pb", ".ir", ".onnx"} or "ge_onnx" in lower or "graph" in lower and suffix == ".pbtxt":
                add(path, "ir")
            elif ("result" in parts[:-1] or "result" in lower) and suffix in {".csv", ".xlsx", ".json", ".txt"}:
                add(path, "result")
            elif suffix == ".log" or lower.startswith(("plog", "slog")):
                add(path, "log")
            elif ("logs" in parts[:-1] or "log" in parts[:-1]) and suffix in {".log", ".txt", ".json"}:
                add(path, "log")
            elif suffix in {".npy", ".bin", ".dump"} or "dump" in relative.lower():
                if suffix not in {".o", ".so"}:
                    add(path, "dump")
    for values in categories.values():
        values.sort(key=lambda item: item["path"])
    return {"root": str(root), **categories,
            "counts": {kind: len(values) for kind, values in categories.items()}}


def _cgroup_memory():
    """Return cgroup memory limit/used/available in GiB when constrained."""
    limit_path = usage_path = stat_path = None
    root = Path("/sys/fs/cgroup")
    if (root / "memory.max").is_file():
        limit_path, usage_path, stat_path = root / "memory.max", root / "memory.current", root / "memory.stat"
    elif (root / "memory" / "memory.limit_in_bytes").is_file():
        limit_path = root / "memory" / "memory.limit_in_bytes"
        usage_path = root / "memory" / "memory.usage_in_bytes"
        stat_path = root / "memory" / "memory.stat"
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
            "available_gb": available / 1024 ** 3}


def _memory_limited_slots(available_slots, settings, cgroup, inflight=0):
    if not cgroup or available_slots <= 0:
        return available_slots
    reserve = float(settings.get("agent_memory_reserve_gb", 8))
    estimate = max(0.1, float(settings.get("agent_memory_estimate_gb", 2)))
    budget = cgroup["available_gb"] - reserve - inflight * estimate
    if budget < estimate:
        return 0
    return max(0, min(available_slots, int(budget // estimate)))


def _settings(home: Path) -> dict:
    path = home / "agent.json"
    try:
        value = json.loads(path.read_text()) if path.is_file() else {}
    except ValueError as exc:
        raise AgentCliError(f"invalid {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AgentCliError("agent.json must contain an object")
    provider = str(value.get("provider") or os.environ.get("AUTOFUSEX_AGENT_CLI") or "cannbot").lower()
    command = value.get("command") or os.environ.get("AUTOFUSEX_AGENT_COMMAND") or provider
    model = str(value.get("model") or os.environ.get("AUTOFUSEX_AGENT_MODEL") or "default")
    timeout = _seconds(value.get("timeout_seconds") or os.environ.get("AUTOFUSEX_AGENT_TIMEOUT") or 300,
                       "timeout_seconds", 300, 1, 3600)
    cluster_timeout = _seconds(
        value.get("cluster_timeout_seconds") or os.environ.get("AUTOFUSEX_AGENT_CLUSTER_TIMEOUT") or 900,
        "cluster_timeout_seconds", 900, 300, 3600)
    probe_interval = _seconds(
        value.get("probe_interval_seconds") or os.environ.get("AUTOFUSEX_AGENT_PROBE_INTERVAL") or 300,
        "probe_interval_seconds", 300, 60, 86400)
    probe_retry = _seconds(
        value.get("probe_retry_seconds") or os.environ.get("AUTOFUSEX_AGENT_PROBE_RETRY") or 60,
        "probe_retry_seconds", 60, 30, 3600)
    probe_timeout = _seconds(
        value.get("probe_timeout_seconds") or os.environ.get("AUTOFUSEX_AGENT_PROBE_TIMEOUT") or 60,
        "probe_timeout_seconds", 60, 1, 600)
    raw_inflight = value.get("max_inflight")
    if raw_inflight is None:
        raw_inflight = os.environ.get("AUTOFUSEX_AGENT_CONCURRENCY", 4)
    if isinstance(raw_inflight, bool):
        raise AgentCliError("max_inflight must be an integer in 1..16")
    try:
        max_inflight = int(raw_inflight)
    except (TypeError, ValueError) as exc:
        raise AgentCliError("max_inflight must be an integer in 1..16") from exc
    if not 1 <= max_inflight <= 16:
        raise AgentCliError("max_inflight must be an integer in 1..16")
    memory_reserve = _seconds(
        value.get("agent_memory_reserve_gb") or os.environ.get("AUTOFUSEX_AGENT_MEMORY_RESERVE_GB") or 8,
        "agent_memory_reserve_gb", 8, 0, 1024)
    memory_estimate = _seconds(
        value.get("agent_memory_estimate_gb") or os.environ.get("AUTOFUSEX_AGENT_MEMORY_ESTIMATE_GB") or 2,
        "agent_memory_estimate_gb", 2, 0.1, 1024)
    raw_repair = value.get("repair_enabled", os.environ.get("AUTOFUSEX_REPAIR_ENABLED", "0"))
    repair_enabled = raw_repair is True or str(raw_repair).strip().lower() in ("1", "true", "yes", "on")
    repair_issue_id = value.get("repair_issue_id") or os.environ.get("AUTOFUSEX_REPAIR_ISSUE_ID") or None
    if repair_issue_id is not None:
        repair_issue_id = str(repair_issue_id).strip() or None
    return {"provider": provider, "command": command, "model": model, "timeout": timeout,
            "repair_enabled": repair_enabled,
            "repair_issue_id": repair_issue_id,
            "repair_timeout": _seconds(value.get("repair_timeout_seconds") or os.environ.get("AUTOFUSEX_REPAIR_TIMEOUT") or 1800, "repair_timeout_seconds", 1800, 300, 86400),
            "cluster_timeout": cluster_timeout,
            "probe_model": value.get("probe_model", True) is not False,
            "probe_interval_seconds": probe_interval,
            "probe_retry_seconds": probe_retry,
            "probe_timeout_seconds": probe_timeout,
            "max_inflight": max_inflight,
            "agent_memory_reserve_gb": memory_reserve,
            "agent_memory_estimate_gb": memory_estimate}


def bundled_capabilities() -> list[dict]:
    analysis = skill_descriptor(ANALYSIS_SKILL)
    performance = skill_descriptor(PERFORMANCE_SKILL)
    cluster = skill_descriptor(CLUSTER_SKILL)
    kernel_fix = skill_descriptor(KERNEL_FIX_SKILL)
    analysis["dimensions"] = ["accuracy", "case_issue", "function"]
    performance["dimensions"] = ["performance"]
    cluster["dimensions"] = []
    kernel_fix["dimensions"] = []
    return [analysis, performance, cluster, kernel_fix]


class AgentWorker:
    """Sequential worker; horizontal scaling is provided by additional Workers."""

    def __init__(self, home: Path, api: API, machine_id: str, cli: CliAgent | None = None):
        self.home = Path(home)
        self.api = api
        self.machine_id = machine_id
        self.settings = _settings(self.home)
        self.cli = cli or CliAgent(**{key: self.settings[key] for key in ("provider", "command", "model", "timeout")})
        self._capability_lock = threading.Lock()
        self._report_lock = threading.Lock()
        self._probe_stop = threading.Event()
        self._probe_thread = None
        self.capability = self._probe()
        self.last_report = 0.0

    def _probe(self) -> dict:
        installed = self.cli.installed
        version = self.cli.detect_version() if installed else ""
        available, reason, checked_at = False, "Agent CLI 未安装", None
        if installed:
            if not self.settings["probe_model"]:
                reason = "未执行模型可用性探测"
            else:
                probe_dir = self.home / "agent-runs" / "probe"
                try:
                    self.cli.run("仅输出一个 JSON 对象：{\"ok\":true}", probe_dir,
                                 timeout=self.settings["probe_timeout_seconds"])
                    available, reason = True, ""
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {str(exc)[:400]}"
            checked_at = int(time.time() * 1000)
        return {
            "agent": {"provider": self.cli.provider, "installed": installed,
                      "ready": installed, "version": version,
                      "reason": "" if installed else "Agent CLI 未安装"},
            "model": {"name": self.cli.model, "available": available,
                      "checked_at": checked_at, "reason": reason,
                      "probe_interval_seconds": int(self.settings["probe_interval_seconds"])},
            "skills": bundled_capabilities(), "max_inflight": self.settings["max_inflight"],
        }

    def capability_snapshot(self) -> dict:
        with self._capability_lock:
            return self.capability

    def ready(self) -> bool:
        capability = self.capability_snapshot()
        return capability["agent"]["ready"] and capability["model"]["available"]

    def report(self, *, force: bool = False) -> None:
        now = time.monotonic()
        with self._report_lock:
            if not force and now - self.last_report < 30:
                return
            self.api.call("POST", "/api/client/heartbeat", {
                "machine_id": self.machine_id, "agent_capability": self.capability_snapshot(),
            }, attempts=2)
            self.last_report = now

    def probe_now(self) -> dict:
        capability = self._probe()
        with self._capability_lock:
            self.capability = capability
        try:
            self.report(force=True)
        except Exception as exc:
            print(f"[agent-worker] capability report {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        return capability

    def _probe_timer(self) -> None:
        while True:
            delay = (self.settings["probe_interval_seconds"] if self.ready()
                     else self.settings["probe_retry_seconds"])
            if self._probe_stop.wait(delay):
                return
            self.probe_now()

    def start_probe_loop(self) -> None:
        if self._probe_thread is not None or not self.settings["probe_model"]:
            return
        self._probe_stop.clear()
        self._probe_thread = threading.Thread(target=self._probe_timer,
                                               name="agent-model-probe", daemon=True)
        self._probe_thread.start()

    def stop_probe_loop(self) -> None:
        self._probe_stop.set()
        if self._probe_thread is not None:
            self._probe_thread.join(timeout=2)
            self._probe_thread = None

    def _complete(self, kind: str, task: dict, status: str, **extra) -> None:
        request = {"machine_id": self.machine_id, "lease_id": task["lease_id"],
                   "attempt": task["attempt"], "request_key": f"{kind}:{task['task_id']}:{task['attempt']}",
                   "status": status, **extra}
        if kind == "analysis":
            path = f"/api/client/agent-analysis/tasks/{task['task_id']}/complete"
        else:
            path = f"/api/client/agent-cluster/tasks/{task['task_id']}/complete"
        return self.api.call("POST", path, request)

    def _failure(self, kind: str, task: dict, error: Exception):
        retryable = bool(getattr(error, "retryable", False))
        try:
            return self._complete(kind, task, "timeout" if "timed out" in str(error).lower() else "failed",
                                  retryable=retryable, error=f"{type(error).__name__}: {str(error)[:1500]}")
        except Exception:
            return None

    def _monitor(self, kind: str, task: dict, stopping: threading.Event) -> None:
        path = (f"/api/client/agent-analysis/tasks/{task['task_id']}/events" if kind == "analysis"
                else f"/api/client/agent-cluster/tasks/{task['task_id']}/events")
        while not stopping.wait(30):
            try:
                self.api.call("POST", path, {"machine_id": self.machine_id, "lease_id": task["lease_id"],
                              "phase": "running", "message": "CLI Agent 运行中"}, attempts=1)
            except Exception as exc:
                print(f"[agent-worker] monitor {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    def _with_monitor(self, kind: str, task: dict, action):
        stopping = threading.Event()
        monitor = threading.Thread(target=self._monitor, args=(kind, task, stopping),
                                   name=f"agent-{kind}-monitor", daemon=True)
        monitor.start()
        try:
            return action()
        finally:
            stopping.set()
            monitor.join(timeout=1)

    def _cleanup_analysis_workspace(self, task: dict, workspace_path) -> None:
        if os.environ.get("AFX_TESTDEV_KEEP_WORK") == "1":
            return
        runs_root = (self.home / "testdev" / "runs").resolve()
        task_id = task.get("testdev_task_id")
        if task_id is not None:
            target = runs_root / str(task_id)
        elif workspace_path:
            target = Path(workspace_path).resolve().parent.parent
        else:
            return
        try:
            target = target.resolve()
            if runs_root in target.parents and target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        except OSError:
            pass

    def _run_analysis(self, task: dict) -> None:
        workdir = self.home / "agent-runs" / f"analysis-{task['task_id']}" / f"attempt-{task['attempt']}"
        workspace_path = None
        self.api.call("POST", f"/api/client/agent-analysis/tasks/{task['task_id']}/events", {
            "machine_id": self.machine_id, "lease_id": task["lease_id"],
            "phase": "running", "message": "CLI Agent 已启动",
        }, attempts=2)
        prompt_task = {key: value for key, value in task.items() if key != "lease_id"}
        workspace = task.get("workspace") if isinstance(task.get("workspace"), dict) else {}
        relative = workspace.get("relative_path")
        if relative and workspace.get("execution_client") == self.machine_id:
            candidate = (self.home / relative).resolve()
            root = self.home.resolve()
            if root in candidate.parents and candidate.is_dir():
                workspace_path = candidate
                prompt_task["workspace_path"] = str(candidate)
                prompt_task["workspace_manifest"] = _workspace_manifest(candidate, task)
        skill_name = (task.get("skill") or {}).get("name") or ANALYSIS_SKILL
        prompt = (
            f"使用 {skill_name} Skill 分析以下单个失败用例。严格遵守 Skill 的输出 JSON 协议。\n"
            "必须优先读取 workspace_path 下的源码、融合 kernel、IR、result CSV、日志等文件，"
            "不能只依据 log_excerpt/source_excerpt；文件清单见 workspace_manifest。"
            "读取文件时不要人为限制行数，相关文件按需完整检查。\n"
            "输出必须包含 root_cause_chain 与 evidence 文件级证据链，并引用具体文件路径/行号/片段。\n"
            "summary 必须给出具体根因结论，不能只写现象或泛化描述；root_cause_chain 必须解释具体内核/IR/调度逻辑如何导致错误结果。\n"
            "必须检查 workspace_manifest 中存在的 fused_kernel、ir、result_csv、log、source 文件，并在 evidence 中给出多个文件级证据；无法确认时在 missing_evidence 说明并降低 confidence。\n"
            "不要修改工作区文件、不要执行有副作用的命令、不要创建 Issue。\n"
            "最终只输出一个合法 JSON 对象；字符串内换行、双引号、反斜杠必须按 JSON 转义，不要输出解释或代码块。\n"
            + json.dumps(prompt_task, ensure_ascii=False)
        )
        try:
            result = self._with_monitor("analysis", task,
                lambda: self.cli.run(prompt, workdir, skill_name=skill_name, artifact_name="finding.json",
                                     read_dirs=[workspace_path] if workspace_path else []))
        except Exception as exc:
            response = self._failure("analysis", task, exc)
            if not (isinstance(response, dict) and response.get("retry")):
                self._cleanup_analysis_workspace(task, workspace_path)
            return
        finding = result.get("finding") if isinstance(result.get("finding"), dict) else result
        finding = dict(finding)
        finding.setdefault("case_key", task["case"]["case_key"])
        finding.setdefault("exec_uuid", task["exec_uuid"])
        finding.setdefault("dimension", task["dimension"])
        if finding.get("insufficient_evidence") is True:
            response = self._complete("analysis", task, "insufficient_evidence",
                                      error=str(finding.get("summary") or "证据不足")[:2000])
        else:
            response = self._complete("analysis", task, "success", finding=finding,
                                      agent={"provider": self.cli.provider, "model": self.cli.model})
        if not (isinstance(response, dict) and response.get("retry")):
            self._cleanup_analysis_workspace(task, workspace_path)

    def _run_cluster(self, task: dict) -> None:
        workdir = self.home / "agent-runs" / f"cluster-{task['task_id']}" / f"attempt-{task['attempt']}"
        prompt_task = {key: value for key, value in task.items() if key != "lease_id"}
        prompt = (
            f"使用 {CLUSTER_SKILL} Skill 对本批有效 finding 直接完成聚类。"
            "本批每个 finding 必须且只能归入一个当前聚类。"
            "允许输出多个 create_new 聚类结果；每个操作只能包含同一 problem dimension 的 finding。"
            "输入 JSON 已包含全部所需内容，不要用 grep 在 prompt.txt 中反复搜索；"
            "找不到匹配的已有聚类时直接输出 create_new，不要循环检索。"
            "仅输出聚类操作 JSON，不直接创建 Issue。\n"
            "最终只输出一个合法 JSON 对象；字符串内换行、双引号、反斜杠必须按 JSON 转义，不要输出解释或代码块。\n"
            + json.dumps(prompt_task, ensure_ascii=False)
        )
        try:
            result = self._with_monitor("cluster", task,
                lambda: self.cli.run(prompt, workdir, skill_name=CLUSTER_SKILL, artifact_name="cluster.json",
                                     timeout=self.settings["cluster_timeout"]))
        except Exception as exc:
            self._failure("cluster", task, exc)
            return
        operations = result.get("operations") if isinstance(result, dict) else None
        valid_ops = {"create_new", "assign_existing", "merge", "split", "needs_review"}
        if (not isinstance(operations, list) or not 1 <= len(operations) <= 1000
                or any(not isinstance(op, dict) or op.get("operation") not in valid_ops for op in operations)):
            self._failure("cluster", task, AgentCliError("cluster result has invalid operations", retryable=True))
            return
        try:
            self._complete("cluster", task, "success", operations=operations,
                           base_cluster_revision=task["base_cluster_revision"])
        except Exception as exc:
            if getattr(exc, "status", None) == 400:
                self._failure("cluster", task, AgentCliError(f"invalid cluster result: {exc}", retryable=True))
            else:
                self._failure("cluster", task, exc)

    def claim_analysis_tasks(self, limit: int = 1) -> list[dict]:
        self.report()
        if not self.ready():
            return []
        capability = self.capability_snapshot()
        claimed = self.api.call("POST", "/api/client/agent-analysis/tasks/claim", {
            "machine_id": self.machine_id, "capability": capability, "limit": max(1, int(limit)),
        })
        return claimed.get("tasks") or []

    def claim_cluster_tasks(self) -> list[dict]:
        self.report()
        if not self.ready():
            return []
        clustered = self.api.call("POST", "/api/client/agent-cluster/tasks/claim", {
            "machine_id": self.machine_id, "capability": self.capability_snapshot(),
        })
        return clustered.get("tasks") or []

    def _repair_lease_path(self) -> Path:
        return self.home / "repair-lease.json"

    def _remember_repair_lease(self, issue: dict) -> None:
        path = self._repair_lease_path()
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({
            "issue_id": issue["issue_id"], "lease_id": issue["lease_id"],
            "agent_id": issue.get("agent_id"),
        }, ensure_ascii=False), encoding="utf-8")
        temp.chmod(0o600)
        os.replace(temp, path)

    def _forget_repair_lease(self) -> None:
        try:
            self._repair_lease_path().unlink()
        except FileNotFoundError:
            pass

    def recover_repair_lease(self) -> bool:
        """Release a lease left by a previous worker before claiming new repair work."""
        path = self._repair_lease_path()
        if not path.is_file():
            return True
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = None
        issue_id = state.get("issue_id") if isinstance(state, dict) else None
        lease_id = state.get("lease_id") if isinstance(state, dict) else None
        if not isinstance(issue_id, str) or not issue_id or not isinstance(lease_id, str) or not lease_id:
            self._forget_repair_lease()
            return True
        try:
            self.api.call("POST", f"/api/issues/{issue_id}/release", {
                "request_key": "repair-recover-" + issue_id + "-" + uuid.uuid4().hex,
                "lease_id": lease_id,
            })
            print(f"[agent-worker] recovered stale repair lease {issue_id}", flush=True)
        except APIError as exc:
            if exc.status != 404 and exc.code != "lease_lost":
                print(f"[agent-worker] repair lease recovery {issue_id} {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                return False
        except Exception as exc:
            print(f"[agent-worker] repair lease recovery {issue_id} {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            return False
        self._forget_repair_lease()
        return True

    def claim_repair_issue(self) -> dict | None:
        if not self.settings.get("repair_enabled"):
            return None
        if not self.recover_repair_lease():
            return None
        self.report()
        if not self.ready():
            return None
        agent_id = ("repair-" + self.machine_id)[:64]
        body = {"request_key": "repair-claim-" + uuid.uuid4().hex, "agent_id": agent_id}
        if self.settings.get("repair_issue_id"):
            body["issue_id"] = self.settings["repair_issue_id"]
        value = self.api.call("POST", "/api/issues/repair/claim", body)
        if isinstance(value, dict) and value.get("lease_id"):
            issue = {"issue_id": value.get("issue_id"), "lease_id": value["lease_id"], "agent_id": agent_id}
            self._remember_repair_lease(issue)
            return value
        return None

    def _release_repair(self, issue: dict, reason: str) -> None:
        try:
            self.api.call("POST", f"/api/issues/{issue['issue_id']}/release", {
                "request_key": "repair-release-" + uuid.uuid4().hex,
                "lease_id": issue["lease_id"],
            })
            self._forget_repair_lease()
        except Exception as exc:
            if isinstance(exc, APIError) and (exc.status == 404 or exc.code == "lease_lost"):
                self._forget_repair_lease()
            print(f"[agent-worker] repair release {issue.get('issue_id')} {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    def _run_repair(self, issue: dict) -> None:
        issue_id = issue["issue_id"]
        workdir = self.home / "repair-runs" / f"{issue_id}-{uuid.uuid4().hex[:8]}"
        workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            case_page = self.api.call("GET", f"/api/issues/{issue_id}/cases?role=affected&scope=current&limit=200")
            cases = case_page.get("cases", []) if isinstance(case_page, dict) else []
            prompt = (
                f"使用 {KERNEL_FIX_SKILL} Skill 修复问题 {issue_id} 的所有当前失败用例。\n"
                "必须先读取问题详情、现有证据和当前失败用例，再在独立工作区克隆/修改目标仓库；"
                "使用环境中的 GITCODE_API_TOKEN 读取目标仓库、推送个人 fork 分支并创建面向目标仓库的 PR。\n"
                "必须修复并验证该问题当前列出的每一个失败用例，不要把临时 kernel/.so/cache 提交进 PR。\n"
                "验收按当前 issue 维度执行：accuracy issue 必须精度通过且功能正常，"
                "function issue 必须功能通过且精度通过；纯性能失败（如 SingleOpProfFailed、"
                "性能 ratio 不达标）不要阻塞本 issue，记入 performance_failures 并继续；"
                "performance issue 必须性能通过。\n"
                "每验证完一个用例，立即向当前工作目录的 repair-progress.jsonl 追加一行 JSON："
                "{\"case_key\":\"...\",\"status\":\"passed|failed|performance_failed|unresolvable\",\"reason\":\"...\"}；"
                "无法修复或不属于 AutoFusion 的用例也要逐条写入 status=unresolvable，"
                "并在 reason 中给出该用例自身的具体原因：不能只写现象或复现数据，必须说明误差/失败来自哪个组件、"
                "为什么不在 AutoFusion 可修复范围、应修改哪里（例如 GE 前端精度策略、硬件算子累加顺序、测试阈值或环境问题），"
                "不要用整个 issue 的汇总原因代替单个用例原因；不要等全部用例结束再写。"
                "如果最终判定整个 issue 无法修复（resolvable=false），输出前也必须为每个当前用例写入对应的 progress 行。\n"
                "最终只输出一个 JSON 对象，格式："
                '{"pr_url":"https://...","commit_sha":"<40位提交SHA>",'
                '"verification":{"commit_sha":"<同上>","all_passed":true,"total":N,'
                '"passed":N,"failed":0,"cases":[{"case_key":"...","passed":true}]}}\n'
                "字符串内换行、双引号、反斜杠必须按 JSON 转义，不要输出解释或代码块。\n"
                "如果确认不是 AutoFusion/Graph-autofusion 问题（例如用例、框架、环境或上游非 AF 算子问题），"
                "或不在 AutoFusion 源码内可修复，不要创建 PR，只输出 "
                "{\"resolvable\":false,\"reason\":\"具体归属和证据\"}。\n"
                + json.dumps({"issue": issue, "cases": cases}, ensure_ascii=False)
            )
            progress_path = workdir / "repair-progress.jsonl"
            progress_seen = [0]
            progress_stop = threading.Event()
            valid = {"pending", "running", "passed", "failed", "performance_failed", "unresolvable", "skipped"}

            def sync_progress():
                try:
                    lines = progress_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    while progress_seen[0] < len(lines):
                        line = lines[progress_seen[0]]
                        progress_seen[0] += 1
                        try:
                            item = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(item, dict):
                            continue
                        case_key = item.get("case_key") or item.get("case")
                        status = item.get("status")
                        if not isinstance(case_key, str) or not case_key or status not in valid:
                            continue
                        reason = item.get("reason")
                        try:
                            self.api.call("POST", f"/api/issues/{issue_id}/repair-progress", {
                                "lease_id": issue["lease_id"], "case_key": case_key, "status": status,
                                "reason": str(reason)[:2000] if reason is not None else None,
                            }, attempts=2)
                        except Exception as exc:
                            print(f"[agent-worker] repair progress {case_key} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                except OSError:
                    pass

            def monitor_progress():
                while not progress_stop.is_set():
                    sync_progress()
                    progress_stop.wait(2)

            progress_thread = threading.Thread(target=monitor_progress, name="repair-progress", daemon=True)
            progress_thread.start()
            try:
                result = self.cli.run(
                    prompt, workdir, skill_name=KERNEL_FIX_SKILL, artifact_name="repair.json",
                    timeout=self.settings["repair_timeout"], allow_write=True,
                    read_dirs=[self.home, workdir, Path("/mnt/workspace"), Path("/usr/local/Ascend")]
                )
            finally:
                progress_stop.set()
                progress_thread.join(timeout=5)
                sync_progress()
            if not isinstance(result, dict):
                raise AgentCliError("repair agent did not return a JSON object", retryable=False)
            if result.get("resolvable") is False or result.get("status") in {"not_autofusion", "unresolvable"}:
                reason = str(result.get("reason") or "确认不是 AutoFusion 问题，无法在 AutoFusion 源码内修复")[:2000]
                self.api.call("POST", f"/api/issues/{issue_id}/unresolvable", {
                    "request_key": "repair-unresolvable-" + issue_id + "-" + uuid.uuid4().hex,
                    "lease_id": issue["lease_id"], "reason": reason,
                })
                self._forget_repair_lease()
                return
            pr_url, verification = result.get("pr_url"), result.get("verification")
            if not isinstance(pr_url, str) or not pr_url.startswith(("http://", "https://")):
                raise AgentCliError("repair agent did not return pr_url", retryable=False)
            if not isinstance(verification, dict) or verification.get("all_passed") is not True:
                raise AgentCliError("repair agent did not prove all cases passed", retryable=False)
            self.api.call("POST", f"/api/issues/{issue_id}/pr", {
                "request_key": "repair-pr-" + issue_id + "-" + str(result.get("commit_sha") or uuid.uuid4().hex),
                "pr_url": pr_url,
                "verification": verification,
            })
            self._release_repair(issue, "PR submitted")
        except Exception as exc:
            print(f"[agent-worker] repair {issue_id} {type(exc).__name__}: {str(exc)[:500]}", flush=True)
            self._release_repair(issue, str(exc))

    def run_once(self) -> bool:
        tasks = self.claim_analysis_tasks(1)
        if tasks:
            self._run_analysis(tasks[0])
            return True
        tasks = self.claim_cluster_tasks()
        if tasks:
            self._run_cluster(tasks[0])
            return True
        return False


def run(home: Path, *, once: bool = False, poll_interval: float = 2.0) -> int:
    home = Path(home).resolve()
    client_path = home / "client.json"
    if not client_path.is_file():
        return 0
    client = json.loads(client_path.read_text())
    if client.get("mode") != "managed":
        return 0
    lock_path = home / "agent-worker.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        store = Store(home)
        machine_id = store.get("machine_id") or socket.gethostname()
        api = API(client["endpoint"], client["token"], timeout=60)
        worker = AgentWorker(home, api, machine_id)
        worker.report(force=True)
        stopping = False

        def stop_handler(signum, frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop_handler)
        signal.signal(signal.SIGINT, stop_handler)
        if not once:
            worker.start_probe_loop()
        concurrency = worker.settings["max_inflight"]
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=concurrency,
                                                         thread_name_prefix="agent-task")

        def execute(kind: str, task: dict) -> None:
            try:
                if kind == "analysis":
                    worker._run_analysis(task)
                elif kind == "repair":
                    worker._run_repair(task)
                else:
                    worker._run_cluster(task)
            except Exception as exc:
                print(f"[agent-worker] {kind} task {task.get('task_id')} "
                      f"{type(exc).__name__}: {str(exc)[:500]}", flush=True)

        inflight = {}
        memory_blocked = False
        try:
            while not stopping:
                for future in list(inflight):
                    if not future.done():
                        continue
                    kind, task = inflight.pop(future)
                    try:
                        future.result()
                    except Exception as exc:
                        print(f"[agent-worker] {kind} task {task.get('task_id')} "
                              f"{type(exc).__name__}: {str(exc)[:500]}", flush=True)
                processed = False
                free = concurrency - len(inflight)
                if free > 0 and worker.ready():
                    cgroup = _cgroup_memory()
                    slots = _memory_limited_slots(free, worker.settings, cgroup, len(inflight))
                    if slots <= 0:
                        if cgroup and not memory_blocked:
                            print(f"[agent-worker] waiting for memory limit={cgroup['limit_gb']:.1f}GB "
                                  f"available={cgroup['available_gb']:.1f}GB "
                                  f"reserve={worker.settings['agent_memory_reserve_gb']:.1f}GB", flush=True)
                        memory_blocked = bool(cgroup)
                    else:
                        memory_blocked = False
                        try:
                            tasks = worker.claim_analysis_tasks(slots)
                            for task in tasks:
                                future = executor.submit(execute, "analysis", task)
                                inflight[future] = ("analysis", task)
                            processed = bool(tasks)
                            if not tasks and not any(kind == "cluster" for kind, _ in inflight.values()):
                                clusters = worker.claim_cluster_tasks()
                                for task in clusters:
                                    future = executor.submit(execute, "cluster", task)
                                    inflight[future] = ("cluster", task)
                                processed = processed or bool(clusters)
                            if not inflight and worker.settings.get("repair_enabled"):
                                repair = worker.claim_repair_issue()
                                if repair:
                                    future = executor.submit(execute, "repair", repair)
                                    inflight[future] = ("repair", repair)
                                    processed = True
                        except Exception as exc:
                            print(f"[agent-worker] {type(exc).__name__}: {str(exc)[:500]}", flush=True)
                wake = home / "agent-runs" / "wake"
                if wake.exists():
                    try:
                        wake.unlink()
                    except OSError:
                        pass
                    time.sleep(0.1)
                    continue
                if once:
                    break
                if inflight:
                    time.sleep(0.2 if processed else 0.5)
                else:
                    time.sleep(max(0.5, poll_interval))
        finally:
            if stopping:
                terminate = getattr(worker.cli, "terminate_active", None)
                if terminate:
                    terminate()
                deadline = time.monotonic() + 15
                for future in list(inflight):
                    try:
                        future.result(timeout=max(0.0, deadline - time.monotonic()))
                    except Exception:
                        pass
            executor.shutdown(wait=False, cancel_futures=True)
            worker.stop_probe_loop()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run CLI Agents for automatic failed-case analysis and clustering")
    parser.add_argument("--home", default=os.environ.get("AUTOFUSEX_HOME") or str(Path.home() / ".local" / "share" / "autofusex"))
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=2.0)
    args = parser.parse_args(argv)
    return run(Path(args.home), once=args.once, poll_interval=args.poll_interval)


if __name__ == "__main__":
    raise SystemExit(main())
