import json
import os
import time

from autofusex.client import testdev_worker


def test_cleanup_large_outputs_and_prune_old_workspaces(tmp_path):
    work = tmp_path / "testdev" / "runs" / "5" / "smoke-testing" / "cann-ge"
    work.mkdir(parents=True)
    for name in ("tf1x_real_cpu_output.txt", "tf1x_npu_output.txt", "tf1x_af_output.txt", "run.log", "inputs.txt"):
        (work / name).write_text("x")
    testdev_worker._cleanup_large_outputs(tmp_path, 5)
    assert not (work / "tf1x_real_cpu_output.txt").exists()
    assert not (work / "tf1x_npu_output.txt").exists()
    assert not (work / "tf1x_af_output.txt").exists()
    assert (work / "run.log").exists()
    assert (work / "inputs.txt").exists()

    old = tmp_path / "testdev" / "runs" / "4"
    old.mkdir(parents=True)
    os.utime(old, (time.time() - 3 * 86400, time.time() - 3 * 86400))
    testdev_worker._prune_old_workspaces(tmp_path, {"runs_retention_days": 2})
    assert not old.exists()
    assert (tmp_path / "testdev" / "runs" / "5").exists()



def test_cleanup_workspace_and_existing_large_outputs(tmp_path):
    first = tmp_path / "testdev" / "runs" / "6" / "smoke-testing" / "cann-ge"
    first.mkdir(parents=True)
    (first / "tf1x_npu_output.txt").write_text("big")
    (first / "run.log").write_text("log")
    testdev_worker._cleanup_existing_large_outputs(tmp_path)
    assert not (first / "tf1x_npu_output.txt").exists()
    assert (first / "run.log").exists()
    testdev_worker._cleanup_workspace(tmp_path, 6)
    assert not (tmp_path / "testdev" / "runs" / "6").exists()



def test_framework_env_puts_venv_bin_first(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    env = testdev_worker._framework_env(str(python), {"PATH": "/usr/local/bin:/usr/bin"})
    assert env["PATH"].split(os.pathsep)[0] == str(python.parent)
    assert env["PATH"].endswith("/usr/local/bin:/usr/bin")


def test_concurrency_caps_total_24_and_per_device_12():
    from autofusex.client.testdev_worker import _concurrency
    assert _concurrency(["0"], {"workers": 30, "per_device_workers": 20}) == (24, 12)
    assert _concurrency(["0", "1"], {"workers": 24, "per_device_workers": 12}) == (24, 12)
    assert _concurrency(["0"], {}) == (4, 4)


def test_default_workspace_retention_is_six_hours(tmp_path):
    old = tmp_path / "testdev" / "runs" / "7"
    old.mkdir(parents=True)
    os.utime(old, (time.time() - 7 * 3600, time.time() - 7 * 3600))
    testdev_worker._prune_old_workspaces(tmp_path, {})
    assert not old.exists()


def test_compile_debug_dir_redirects_legacy_case_path(tmp_path):
    cwd = tmp_path / "smoke-testing" / "cann-ge"
    case = cwd / "feature/AutoFuse/AutoFuseGE/fuzz/FuzzCase/Feature/tc_case.py"
    case.parent.mkdir(parents=True)
    case.write_text("current_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(case_path))))\n"
                    "cache_path = current_path + '/torch_compile_debug/'\n", encoding="utf-8")
    got = testdev_worker._compile_debug_dir(cwd, {"case_path": "smoke-testing/cann-ge/feature/AutoFuse/AutoFuseGE/fuzz/FuzzCase/Feature/tc_case.py"})
    assert got == str(cwd / "feature/AutoFuse")


def test_fuzz_inductor_case_is_classified_pytorch():
    from autofusex.server.testdev import classify_source
    framework, evidence = classify_source("", "smoke-testing/cann-ge/feature/AutoFuse/AutoFuseGE/fuzz/FuzzInductor/aten_op_add/torch_add_case_22_scalar.py")
    assert framework == "PyTorch"


def test_memory_limited_slots_uses_cgroup_budget():
    cgroup = {"limit_gb": 70.0, "used_gb": 30.0, "available_gb": 40.0}
    assert testdev_worker._memory_limited_slots(8, {"cgroup_reserve_gb": 16, "task_memory_estimate_gb": 10}, cgroup) == 2
    assert testdev_worker._memory_limited_slots(8, {"cgroup_reserve_gb": 16, "task_memory_estimate_gb": 4}, cgroup) == 6
    assert testdev_worker._memory_limited_slots(8, {"cgroup_reserve_gb": 16, "task_memory_estimate_gb": 10}, cgroup, inflight=1, baseline_gb=30) == 1
    assert testdev_worker._memory_limited_slots(8, {"cgroup_reserve_gb": 16, "task_memory_estimate_gb": 10}, cgroup, inflight=3, baseline_gb=30) == 0
    idle = {"limit_gb": 70.0, "used_gb": 2.0, "available_gb": 68.0}
    assert testdev_worker._memory_limited_slots(8, {"cgroup_reserve_gb": 16, "task_memory_estimate_gb": 10}, idle, inflight=5, baseline_gb=2) == 0
    assert testdev_worker._memory_limited_slots(8, {}, None) == 8


def test_oom_detection_uses_cgroup_events_and_returncode():
    assert testdev_worker._oom_detected(-9, {}, {}, 60, {"limit_gb": 70}) is True
    assert testdev_worker._oom_detected(137, {}, {}, 60, {"limit_gb": 70}) is True
    assert testdev_worker._oom_detected(1, {"oom_kill": 1}, {"oom_kill": 2}, 10, {"limit_gb": 70}) is True
    assert testdev_worker._oom_detected(1, {"oom_kill": 1}, {"oom_kill": 1}, 10, {"limit_gb": 70}) is False
    assert testdev_worker._oom_detected(1, {}, {}, 10, {"limit_gb": 70}, "MemoryError: unable to allocate") is True
    assert testdev_worker._oom_detected(0, {"oom_kill": 1}, {"oom_kill": 2}, 10, {"limit_gb": 70}) is False


def test_oom_detection_handles_inner_child_oom_with_outer_zero_exit():
    assert testdev_worker._oom_detected(
        0, {"oom_kill": 1}, {"oom_kill": 2}, 20, {"limit_gb": 70},
        "write result : result=[Failed], err_percent=[Exception] _queue.Empty") is True
    assert testdev_worker._oom_detected(
        0, {}, {}, 20, {"limit_gb": 70},
        "write result : result=[Failed] _queue.Empty", dmesg_delta=1) is True
    assert testdev_worker._oom_detected(
        0, {"oom_kill": 1}, {"oom_kill": 2}, 20, {"limit_gb": 70},
        "write result : result=[Pass]") is False


def test_apply_task_paths_isolates_tmp_cache_and_locks(tmp_path):
    work = tmp_path / "testdev" / "runs" / "8"
    work.mkdir(parents=True)
    env = testdev_worker._apply_task_paths({"PATH": "/usr/bin"}, tmp_path, work)
    assert env["TMPDIR"] == str(work / "tmp")
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(work / "cache" / "torchinductor")
    assert env["TRITON_CACHE_DIR"] == str(work / "cache" / "triton")
    assert env["AFX_PROFILE_LOCK_DIR"] == str(tmp_path / "testdev" / "profile-locks")
    from pathlib import Path
    for key in ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "AFX_PROFILE_LOCK_DIR"):
        assert Path(env[key]).is_dir()


def test_cleanup_task_caches_keeps_logs_and_plog(tmp_path):
    work = tmp_path / "testdev" / "runs" / "9"
    (work / "tmp").mkdir(parents=True)
    (work / "cache" / "torchinductor").mkdir(parents=True)
    (work / "cache" / "torchinductor" / "a.py").write_text("x")
    log = work / "smoke-testing" / "cann-ge" / "feature" / "x" / "log" / "plog-1.log"
    log.parent.mkdir(parents=True)
    log.write_text("plog")
    testdev_worker._cleanup_task_caches(tmp_path, 9)
    assert not (work / "tmp").exists()
    assert not (work / "cache").exists()
    assert log.exists()


def test_cleanup_existing_task_caches_prunes_old_but_keeps_logs(tmp_path):
    first = tmp_path / "testdev" / "runs" / "10"
    (first / "tmp").mkdir(parents=True)
    (first / "cache").mkdir(parents=True)
    (first / "run.log").write_text("log")
    testdev_worker._cleanup_existing_task_caches(tmp_path)
    assert not (first / "tmp").exists()
    assert not (first / "cache").exists()
    assert (first / "run.log").exists()



def test_dmesg_oom_snapshot_accepts_constraint_line_with_cgroup_marker(monkeypatch):
    class Result:
        stdout = "\n".join([
            "[1.0] oom-kill:constraint=CONSTRAINT_MEMCG,cpuset=pod-marker,task=python,pid=42",
            "[1.1] Memory cgroup out of memory: Killed process 42 (python)",
            "[1.2] oom-kill:constraint=CONSTRAINT_MEMCG,cpuset=other-pod,task=python,pid=43",
        ])
    monkeypatch.setattr(testdev_worker, "_current_cgroup_marker", lambda: "pod-marker")
    monkeypatch.setattr(testdev_worker.subprocess, "run", lambda *args, **kwargs: Result())
    lines = testdev_worker._dmesg_oom_snapshot()
    assert len(lines) == 1 and "oom-kill:constraint=CONSTRAINT_MEMCG" in lines[0]


def test_write_versions_cache_preserves_testdev_paths(tmp_path):
    versions = {"tensorflow": "1.15.0", "tensorflow_path": "/mnt/workspace/tf/venv/bin/python"}
    testdev_worker._write_versions_cache(tmp_path, versions)
    data = json.loads((tmp_path / "backend-versions.json").read_text())
    assert data["versions"] == versions
    assert isinstance(data["updated_at"], float)
