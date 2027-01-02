from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time

import pytest

from autofusex.client.agent_cli import AgentCliError, CliAgent
from autofusex.client.agent_worker import AgentWorker, _memory_limited_slots, _settings
from autofusex.client import agent_runner
from autofusex.client.store import Store as ClientStore


def _fake_cli_script(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(0o700)
    return path


def test_agent_settings_and_memory_limited_slots(tmp_path):
    (tmp_path / "agent.json").write_text(json.dumps({"max_inflight": 4}), encoding="utf-8")
    settings = _settings(tmp_path)
    assert settings["max_inflight"] == 4
    assert settings["agent_memory_reserve_gb"] == 8
    assert settings["agent_memory_estimate_gb"] == 2
    assert _memory_limited_slots(4, settings, {"limit_gb": 70, "used_gb": 10, "available_gb": 60}, 0) == 4
    assert _memory_limited_slots(4, settings, {"limit_gb": 70, "used_gb": 59, "available_gb": 11}, 0) == 1
    assert _memory_limited_slots(4, settings, {"limit_gb": 70, "used_gb": 61, "available_gb": 9}, 0) == 0
    assert _memory_limited_slots(4, settings, {"limit_gb": 70, "used_gb": 60, "available_gb": 10}, 1) == 0
    assert _memory_limited_slots(4, settings, None, 0) == 4


def test_cli_agent_stops_process_group_and_collects_json(tmp_path):
    script = _fake_cli_script(tmp_path / "fake_agent.py", """
import json, pathlib, sys
prompt = sys.argv[-1]
pathlib.Path('received.txt').write_text(prompt)
result = {'case_key': 'M:testdev:1', 'exec_uuid': 'testdev-1', 'dimension': 'function',
          'failure_stage': 'runtime', 'cause_code': 'compile_defect', 'summary': '真实错误机制',
          'confidence': 0.9, 'evidence_refs': ['log']}
print(json.dumps({'type':'text','part':{'text':json.dumps(result)}}))
""")
    cli = CliAgent(provider="cannbot", command=(sys.executable, str(script)), model="test", timeout=20)
    result = cli.run("分析这个用例", tmp_path / "run", skill_name="afx-failure-analysis")
    assert result["cause_code"] == "compile_defect"
    assert (tmp_path / "run" / "received.txt").read_text() == "分析这个用例"
    assert json.loads((tmp_path / "run" / "result.json").read_text()) == result
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["returncode"] == 0 and run["timed_out"] is False
    assert "compile_defect" in (tmp_path / "run" / "agent.log").read_text()


def test_cli_agent_timeout_terminates_process_group(tmp_path):
    script = _fake_cli_script(tmp_path / "slow_agent.py", "import time\ntime.sleep(30)\n")
    cli = CliAgent(provider="cannbot", command=(sys.executable, str(script)), model="test", timeout=1)
    with pytest.raises(AgentCliError, match="timed out") as error:
        cli.run("slow", tmp_path / "slow")
    assert error.value.retryable is True
    assert json.loads((tmp_path / "slow" / "run.json").read_text())["timed_out"] is True


def test_cli_agent_terminate_active_stops_running_child(tmp_path):
    script = _fake_cli_script(tmp_path / "slow_agent.py", "import time\ntime.sleep(30)\n")
    cli = CliAgent(provider="cannbot", command=(sys.executable, str(script)), model="test", timeout=30)
    errors = []

    def run():
        try:
            cli.run("slow", tmp_path / "active")
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(0.5)
    cli.terminate_active(grace=1)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert errors and isinstance(errors[0], AgentCliError)


class _FakeApi:
    def __init__(self, task):
        self.task = task
        self.calls = []

    def call(self, method, path, body=None, **kwargs):
        self.calls.append((method, path, body))
        if path == "/api/client/heartbeat":
            return {}
        if path == "/api/client/agent-analysis/tasks/claim":
            return {"tasks": [self.task]}
        if path.endswith("/events"):
            return {"accepted": True}
        if path.endswith("/complete"):
            return {"status": body["status"], "finding_id": "FND-test"}
        raise AssertionError(path)


class _FakeCli:
    installed = True
    provider = "cannbot"
    model = "test-model"

    def detect_version(self):
        return "fake-cli-1"

    def run(self, prompt, workdir, **kwargs):
        if "ok" in prompt:
            return {"ok": True}
        return {"failure_stage": "runtime", "cause_code": "shared_root", "summary": "根因说明",
                "confidence": 0.9, "evidence_refs": ["log"]}


def test_worker_claims_and_completes_analysis_with_cli_identity(tmp_path):
    task = {"task_id": 7, "run_id": 3, "lease_id": "lease", "attempt": 1,
            "case": {"case_id": 1, "case_key": "M:testdev:1"}, "exec_uuid": "testdev-7",
            "dimension": "function"}
    api = _FakeApi(task)
    worker = AgentWorker(tmp_path, api, "npu-1", cli=_FakeCli())
    assert worker.ready() is True
    assert worker.settings["probe_interval_seconds"] == 300
    assert worker.settings["probe_retry_seconds"] == 60
    assert worker.settings["probe_timeout_seconds"] == 60
    assert worker.capability["model"]["probe_interval_seconds"] == 300
    assert worker.run_once() is True
    complete = next(call for call in api.calls if call[1].endswith("/complete"))
    body = complete[2]
    assert body["request_key"] == "analysis:7:1"
    assert body["finding"]["case_key"] == "M:testdev:1"
    assert body["finding"]["exec_uuid"] == "testdev-7"
    assert body["finding"]["dimension"] == "function"
    assert body["agent"] == {"provider": "cannbot", "model": "test-model"}
    heartbeat = next(call for call in api.calls if call[1] == "/api/client/heartbeat")
    skills = heartbeat[2]["agent_capability"]["skills"]
    assert {skill["name"] for skill in skills} == {"afx-failure-analysis", "afx-performance-analysis", "afx-failure-clustering", "kernel问题定位及修复"}


def test_worker_passes_local_workspace_and_manifest_to_agent_prompt(tmp_path):
    workspace = tmp_path / "testdev" / "runs" / "5" / "smoke-testing" / "cann-ge"
    workspace.mkdir(parents=True)
    (workspace / "feature" / "AutoFuse").mkdir(parents=True)
    source = workspace / "feature" / "AutoFuse" / "case.py"
    source.write_text("print('case')\n")
    kernel_dir = workspace / "kernel_meta_1" / "kernel_meta"
    kernel_dir.mkdir(parents=True)
    kernel = kernel_dir / "fused_kernel.cpp"
    kernel.write_text("void kernel() {}\n")
    ir = workspace / "ge_onnx_00000000_graph_0_Build.pbtxt"
    ir.write_text("graph {}\n")
    result = workspace / "result" / "AutoFuse" / "case_result.csv"
    result.parent.mkdir(parents=True)
    result.write_text("case,Failed\n")
    log = workspace / "logs" / "run.log"
    log.parent.mkdir(parents=True)
    log.write_text("ERROR example\n")
    prompts = []

    class CaptureCli(_FakeCli):
        def run(self, prompt, workdir, **kwargs):
            if "仅输出一个 JSON 对象" in prompt:
                return {"ok": True}
            prompts.append(prompt)
            return super().run(prompt, workdir, **kwargs)

    task = {"task_id": 8, "run_id": 3, "lease_id": "lease", "attempt": 1,
            "case": {"case_id": 1, "case_key": "M:testdev:1", "path": "smoke-testing/cann-ge/feature/AutoFuse/case.py"},
            "exec_uuid": "testdev-8", "dimension": "function",
            "workspace": {"execution_client": "npu-1", "relative_path": "testdev/runs/5/smoke-testing/cann-ge", "available": True}}
    worker = AgentWorker(tmp_path, _FakeApi(task), "npu-1", cli=CaptureCli())
    assert worker.run_once() is True
    assert prompts and str(workspace.resolve()) in prompts[0]
    assert "workspace_manifest" in prompts[0]
    assert "fused_kernel.cpp" in prompts[0]
    assert "case_result.csv" in prompts[0]
    assert "ge_onnx_00000000_graph_0_Build.pbtxt" in prompts[0]
    assert "不要人为限制行数" in prompts[0]
    assert "root_cause_chain" in prompts[0]
    assert not workspace.exists()


def test_worker_recovers_stale_repair_lease_before_claim(tmp_path):
    lease_file = tmp_path / "repair-lease.json"
    lease_file.write_text(json.dumps({"issue_id": "A999", "lease_id": "lease-old", "agent_id": "repair-x"}))
    calls = []

    class Api:
        def call(self, method, path, body=None, **kwargs):
            calls.append((method, path, body))
            if path == "/api/issues/A999/release":
                return {"issue_id": "A999", "status": "open"}
            raise AssertionError(path)

    worker = AgentWorker(tmp_path, Api(), "npu-1", cli=_FakeCli())
    assert worker.recover_repair_lease() is True
    assert not lease_file.exists()
    assert calls == [("POST", "/api/issues/A999/release",
                      {"request_key": calls[0][2]["request_key"], "lease_id": "lease-old"})]


def test_worker_persists_repair_lease_for_next_startup_recovery(tmp_path):
    (tmp_path / "agent.json").write_text(json.dumps({"repair_enabled": True}), encoding="utf-8")
    calls = []

    class Api:
        def call(self, method, path, body=None, **kwargs):
            calls.append((method, path, body))
            if path == "/api/client/heartbeat":
                return {}
            if path == "/api/issues/repair/claim":
                return {"issue_id": "A1000", "lease_id": "lease-new"}
            raise AssertionError(path)

    worker = AgentWorker(tmp_path, Api(), "npu-1", cli=_FakeCli())
    issue = worker.claim_repair_issue()
    assert issue["lease_id"] == "lease-new"
    assert json.loads((tmp_path / "repair-lease.json").read_text()) == {
        "issue_id": "A1000", "lease_id": "lease-new", "agent_id": "repair-npu-1"}


def test_daemon_runner_starts_only_one_agent_worker(tmp_path, monkeypatch):
    home = tmp_path / "client"
    ClientStore(home)
    (home / "client.json").write_text(json.dumps({"mode": "managed"}), encoding="utf-8")

    class Process:
        def __init__(self):
            self.running = True
            self.terminated = False

        def poll(self):
            return None if self.running else 0

        def terminate(self):
            self.terminated = True
            self.running = False

        def wait(self, timeout=None):
            self.running = False

        def kill(self):
            self.running = False

    process = Process()
    launches = []
    monkeypatch.setattr(agent_runner.subprocess, "Popen", lambda command, **kwargs: launches.append((command, kwargs)) or process)
    manager = type("Manager", (), {})()
    manager.store = ClientStore(home)
    agent_runner.tick(manager)
    agent_runner.tick(manager)
    assert len(launches) == 1
    assert launches[0][0][1:3] == ["-m", "autofusex.client.agent_worker"]
    agent_runner.stop(manager)
    assert process.terminated is True


def test_cli_agent_version_uses_full_wrapper_command_not_python(tmp_path):
    script = _fake_cli_script(tmp_path / "versioned_agent.py", """
import sys
if '--version' in sys.argv:
    print('cannbot 1.2.3')
""")
    cli = CliAgent(provider="cannbot", command=(sys.executable, str(script)), model="cannbot/auto", timeout=20)
    assert cli.detect_version() == "cannbot 1.2.3"


def test_worker_refreshes_capability_when_background_probe_changes(tmp_path):
    class FlakyCli(_FakeCli):
        available = True

        def run(self, prompt, workdir, **kwargs):
            if "ok" in prompt:
                if not self.available:
                    raise AgentCliError("model subscription unavailable", retryable=True)
                return {"ok": True}
            return super().run(prompt, workdir, **kwargs)

    task = {"task_id": 1, "run_id": 1, "lease_id": "lease", "attempt": 1,
            "case": {"case_id": 1, "case_key": "M:testdev:1"}, "exec_uuid": "testdev-1",
            "dimension": "function"}
    api = _FakeApi(task)
    cli = FlakyCli()
    worker = AgentWorker(tmp_path, api, "npu-1", cli=cli)
    assert worker.ready() is True
    cli.available = False
    capability = worker.probe_now()
    assert capability["model"]["available"] is False and worker.ready() is False
    assert "subscription unavailable" in capability["model"]["reason"]
    assert api.calls[-1][1] == "/api/client/heartbeat"
    assert api.calls[-1][2]["agent_capability"]["model"]["available"] is False
    cli.available = True
    assert worker.probe_now()["model"]["available"] is True and worker.ready() is True


def test_codex_cli_uses_read_only_exec_and_parses_agent_message(tmp_path):
    script = _fake_cli_script(tmp_path / "fake_codex.py", """
import json, pathlib, sys
pathlib.Path('argv.json').write_text(json.dumps(sys.argv))
prompt = sys.stdin.read()
pathlib.Path('prompt.txt').write_text(prompt)
result = {'cause_code':'codex_result','summary':'ok','confidence':0.8,'evidence_refs':['log']}
print(json.dumps({'type':'thread.started','thread_id':'00000000-0000-0000-0000-000000000001'}))
print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':json.dumps(result)}}))
print(json.dumps({'type':'turn.completed'}))
""")
    cli = CliAgent(provider="codex", command=(sys.executable, str(script)), model="default", timeout=20)
    result = cli.run("分析失败用例", tmp_path / "codex", skill_name="afx-failure-analysis")
    assert result["cause_code"] == "codex_result"
    assert (tmp_path / "codex" / "prompt.txt").read_text() == "分析失败用例"
    argv = json.loads((tmp_path / "codex" / "argv.json").read_text())
    assert "exec" in argv and "--json" in argv
    assert argv[argv.index("--sandbox") + 1] == "read-only"
    assert "--model" not in argv
    assert argv[-1] == "-"


def test_cli_agent_allows_workspace_external_read(tmp_path):
    script = _fake_cli_script(tmp_path / "agent.py", "print('{}')\n")
    cli = CliAgent(provider="cannbot", command=(sys.executable, str(script)), model="test")
    env = cli.safe_env("afx-failure-analysis", [tmp_path])
    permissions = json.loads(env["OPENCODE_CONFIG_CONTENT"])["permission"]
    assert permissions["read"] == "allow"
    rules = permissions["external_directory"]
    assert rules["*"] == "deny"
    assert rules[str(tmp_path.resolve())] == "allow"
    assert rules[str(tmp_path.resolve()) + "/**"] == "allow"


def test_cli_agent_moves_large_cannbot_prompt_to_workspace_file(tmp_path):
    script = _fake_cli_script(tmp_path / "fake_agent.py", """
import json, pathlib, sys
pathlib.Path('argv.json').write_text(json.dumps(sys.argv))
print(json.dumps({'type':'text','part':{'text':json.dumps({'ok': True})}}))
""")
    cli = CliAgent(provider="cannbot", command=(sys.executable, str(script)), model="test", timeout=20)
    prompt = "x" * 70000
    result = cli.run(prompt, tmp_path / "run", skill_name="afx-failure-analysis")
    assert result == {"ok": True}
    argv = json.loads((tmp_path / "run" / "argv.json").read_text())
    assert len(argv[-1]) < 200
    assert "-f" in argv
    assert argv[argv.index("-f") + 1].endswith("prompt.txt")
    assert (tmp_path / "run" / "prompt.txt").read_text() == prompt


def test_analysis_cleanup_removes_workspace_without_workspace_path(tmp_path):
    workspace = tmp_path / "testdev" / "runs" / "9" / "smoke-testing" / "cann-ge"
    workspace.mkdir(parents=True)
    worker = AgentWorker(tmp_path, _FakeApi({}), "npu-1", cli=_FakeCli())
    worker._cleanup_analysis_workspace({"testdev_task_id": 9}, None)
    assert not (tmp_path / "testdev" / "runs" / "9").exists()
