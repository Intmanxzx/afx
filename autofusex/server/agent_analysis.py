"""Automatic per-case CLI Agent analysis and batch clustering for test-dev runs.

The execution uploader remains synchronous. A failed test-dev task creates an
analysis task in the same transaction; the legacy issue clusterer is bypassed
for those executions. A cluster task becomes ready only after the source run and
all of its analysis tasks are terminal.
"""
from __future__ import annotations

import hashlib
from importlib.resources import files
import json
import re
import secrets
from typing import Any

from autofusex.server import db as read_db
from autofusex.server.issues import IssueError
from autofusex.server.store import now_ms, get_content

ANALYSIS_SKILL = "afx-failure-analysis"
PERFORMANCE_SKILL = "afx-performance-analysis"
CLUSTER_SKILL = "afx-failure-clustering"
KERNEL_FIX_SKILL = "kernel问题定位及修复"
INSTALL_SKILL = "afx-install"
SKILL_VERSIONS = {ANALYSIS_SKILL: "1.3.0", PERFORMANCE_SKILL: "1.0.0", CLUSTER_SKILL: "1.3.0", KERNEL_FIX_SKILL: "1.0.0", INSTALL_SKILL: "1.0.0"}
SKILL_NAMES = (ANALYSIS_SKILL, PERFORMANCE_SKILL, CLUSTER_SKILL, KERNEL_FIX_SKILL)
PAGE_SKILL_NAMES = SKILL_NAMES + (INSTALL_SKILL,)
MAX_ATTEMPTS = 3
LEASE_MS = 30 * 60_000
CLUSTER_BATCH_SIZE = 8
CLUSTER_RETRY_BATCH_SIZE = 4
CLUSTER_MAX_WAIT_MS = 10 * 60_000
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SKILL_NAME = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_.-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_STORED_DIMENSIONS = {"function", "accuracy", "performance"}
_DIMENSIONS = _STORED_DIMENSIONS | {"case_issue"}
_ACTIVE = ("pending", "claimed")


def analysis_skill_for_dimension(dimension: str) -> str:
    return PERFORMANCE_SKILL if dimension == "performance" else ANALYSIS_SKILL


def skill_descriptor(name: str) -> dict[str, str]:
    if name not in PAGE_SKILL_NAMES:
        raise ValueError("unknown Agent skill")
    resource = files("autofusex").joinpath("client/skills").joinpath(name).joinpath("SKILL.md")
    raw = resource.read_bytes()
    return {"name": name, "version": SKILL_VERSIONS[name], "sha256": hashlib.sha256(raw).hexdigest()}


def clean_capability(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise IssueError("invalid", "agent_capability must be an object", 400)
    agent = raw.get("agent")
    model = raw.get("model")
    skills = raw.get("skills")
    if not isinstance(agent, dict) or not isinstance(model, dict) or not isinstance(skills, list):
        raise IssueError("invalid", "agent_capability requires agent, model and skills", 400)
    provider = agent.get("provider")
    if not isinstance(provider, str) or not _NAME.fullmatch(provider):
        raise IssueError("invalid", "Agent provider is invalid", 400)
    for key in ("installed", "ready"):
        if type(agent.get(key)) is not bool:
            raise IssueError("invalid", f"Agent {key} must be boolean", 400)
    if type(model.get("available")) is not bool:
        raise IssueError("invalid", "model.available must be boolean", 400)
    model_name = model.get("name")
    if not isinstance(model_name, str) or not 1 <= len(model_name) <= 256:
        raise IssueError("invalid", "model.name is required", 400)
    if len(skills) > 32:
        raise IssueError("invalid", "too many Agent skills", 400)
    clean_skills = []
    for skill in skills:
        if not isinstance(skill, dict):
            raise IssueError("invalid", "Skill entries must be objects", 400)
        name, version, digest = skill.get("name"), skill.get("version") or "", skill.get("sha256") or ""
        dimensions = skill.get("dimensions") or []
        if (not isinstance(name, str) or not _SKILL_NAME.fullmatch(name)
                or not isinstance(version, str) or len(version) > 128
                or not isinstance(digest, str) or len(digest) > 128
                or not isinstance(dimensions, list)
                or any(not isinstance(value, str) or len(value) > 64 for value in dimensions)):
            raise IssueError("invalid", "invalid Skill metadata", 400)
        clean_skills.append({"name": name, "version": version, "sha256": digest,
                             "dimensions": sorted(set(dimensions))})
    checked_at = model.get("checked_at")
    if checked_at is not None and (type(checked_at) is not int or checked_at < 0):
        raise IssueError("invalid", "model.checked_at must be a timestamp", 400)
    probe_interval = model.get("probe_interval_seconds")
    if probe_interval is not None and (type(probe_interval) is not int
                                       or not 60 <= probe_interval <= 86400):
        raise IssueError("invalid", "model.probe_interval_seconds must be in 60..86400", 400)
    max_inflight = raw.get("max_inflight", 1)
    if type(max_inflight) is not int or not 1 <= max_inflight <= 16:
        raise IssueError("invalid", "max_inflight must be in 1..16", 400)
    model_data = {"name": model_name, "available": model["available"], "checked_at": checked_at,
                  "reason": str(model.get("reason") or "")[:500]}
    if probe_interval is not None:
        model_data["probe_interval_seconds"] = probe_interval
    return {
        "agent": {"provider": provider, "installed": agent["installed"], "ready": agent["ready"],
                  "version": str(agent.get("version") or "")[:128],
                  "reason": str(agent.get("reason") or "")[:500]},
        "model": model_data,
        "skills": clean_skills,
        "max_inflight": max_inflight,
    }


def record_capability(conn, client_id: int, raw: Any) -> dict[str, Any]:
    capability = clean_capability(raw)
    conn.execute("UPDATE clients SET agent_capability=?, agent_capability_at=? WHERE client_id=?",
                 (json.dumps(capability, sort_keys=True), now_ms(), client_id))
    return capability


def _client(conn, principal, machine_id: str):
    if not isinstance(machine_id, str) or not 1 <= len(machine_id) <= 128:
        raise IssueError("invalid", "machine_id is required", 400)
    row = read_db.fetch_one(conn, "agent_analysis.client",
                            "SELECT * FROM clients WHERE user_id=? AND machine_id=? AND deleted_at IS NULL",
                            (principal.user_id, machine_id))
    if row is None:
        raise IssueError("not_found", "client is not registered", 404)
    return row


def _probe_fresh(model: dict[str, Any]) -> bool:
    interval = model.get("probe_interval_seconds")
    if interval is None:
        return True  # Backward compatibility for older clients.
    checked_at = model.get("checked_at")
    return (isinstance(checked_at, int)
            and now_ms() - checked_at <= interval * 2000 + 60_000)


def task_block_reason(capability_raw: Any) -> str | None:
    """Return why a machine may not execute tasks when its Agent is abnormal."""
    if capability_raw is None or capability_raw == "":
        return None  # legacy client without capability reporting
    try:
        capability = json.loads(capability_raw) if isinstance(capability_raw, str) else capability_raw
    except (TypeError, ValueError):
        return "Agent 状态未知"
    if not isinstance(capability, dict):
        return "Agent 状态未知"
    agent = capability.get("agent") or {}
    model = capability.get("model") or {}
    if not isinstance(agent, dict) or not isinstance(model, dict):
        return "Agent 状态未知"
    if not agent.get("installed"):
        return "Agent 未安装"
    if not agent.get("ready"):
        return str(agent.get("reason") or "Agent 未就绪")[:200]
    if not model.get("available"):
        return str(model.get("reason") or "模型不可用")[:200]
    if not _probe_fresh(model):
        return "Agent 探测过期"
    return None


def _supports(capability: dict[str, Any], skill_name: str | None = None,
              dimension: str | None = None) -> bool:
    agent, model = capability["agent"], capability["model"]
    return bool(agent["installed"] and agent["ready"] and model["available"] and _probe_fresh(model))


def _claim_capability(conn, principal, machine_id: str, raw: Any, skill_name: str,
                      dimension: str | None = None) -> dict[str, Any]:
    client = _client(conn, principal, machine_id)
    capability = record_capability(conn, client["client_id"], raw)
    heartbeat = client["last_heartbeat_at"]
    if heartbeat is None or now_ms() - heartbeat > 300_000:
        return {"ok": False, "reason": "client_offline"}
    agent, model = capability["agent"], capability["model"]
    if not agent["installed"] or not agent["ready"] or not model["available"]:
        return {"ok": False, "reason": "agent_or_model_unavailable"}
    if not _probe_fresh(model):
        return {"ok": False, "reason": "agent_probe_stale"}
    if _supports(capability):
        return {"ok": True, "capability": capability}
    return {"ok": False, "reason": "agent_or_model_unavailable"}


def _event(conn, kind: str, task_id: int, phase: str, message: str = "") -> None:
    conn.execute("INSERT INTO agent_task_events(task_kind,task_id,at,phase,message) VALUES(?,?,?,?,?)",
                 (kind, task_id, now_ms(), phase, message[:2000]))


def enqueue_failure(conn, testdev_task_id: int) -> int | None:
    """Create one idempotent analysis task for a completed failed test-dev task."""
    row = read_db.fetch_one(conn, "agent_analysis.enqueue",
        "SELECT t.*,r.status AS run_status FROM testdev_tasks t JOIN testdev_runs r ON r.run_id=t.run_id "
        "WHERE t.task_id=?", (testdev_task_id,))
    if (row is None or row["status"] != "done" or not row["result"]
            or row["result"] in ("pass", "cancelled")):
        return None
    now = now_ms()
    dimension = row["failure_type"] if row["failure_type"] in _DIMENSIONS else "function"
    skill = skill_descriptor(analysis_skill_for_dimension(dimension))
    cursor = conn.execute(
        "INSERT OR IGNORE INTO agent_analysis_tasks(run_id,testdev_task_id,case_id,exec_uuid,dimension,status,"
        "attempt,skill_name,skill_version,skill_sha256,created_at,updated_at) VALUES(?,?,?,?,?,'pending',0,?,?,?,?,?)",
        (row["run_id"], testdev_task_id, row["case_id"], f"testdev-{testdev_task_id}",
         dimension, skill["name"], skill["version"], skill["sha256"], now, now))
    if cursor.rowcount:
        task_id = cursor.lastrowid
        _event(conn, "analysis", task_id, "pending", "失败用例已自动进入 Agent 分析队列")
        return task_id
    return read_db.scalar(conn, "agent_analysis.existing",
                          "SELECT task_id FROM agent_analysis_tasks WHERE testdev_task_id=?", (testdev_task_id,))


def _unclustered_findings(conn, run_id: int):
    return read_db.fetch_all(conn, "agent_analysis.unclustered_findings",
        "SELECT a.task_id,a.dimension,a.created_at FROM agent_analysis_tasks a "
        "JOIN agent_findings f ON f.task_id=a.task_id "
        "WHERE a.run_id=? AND a.status='succeeded' AND f.finding_id IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM agent_cluster_cases cc WHERE cc.analysis_task_id=a.task_id) "
        "ORDER BY a.task_id", (run_id,))


def maybe_create_cluster(conn, run_id: int) -> int | None:
    """Create an incremental cluster batch while execution is still running."""
    run = read_db.fetch_one(conn, "agent_analysis.run_ready", "SELECT status FROM testdev_runs WHERE run_id=?", (run_id,))
    if run is None:
        return None
    active_cluster = read_db.scalar(conn, "agent_analysis.cluster_active",
        "SELECT task_id FROM agent_cluster_tasks WHERE run_id=? AND status IN ('pending','claimed') "
        "ORDER BY task_id DESC LIMIT 1", (run_id,))
    if active_cluster:
        return active_cluster
    rows = _unclustered_findings(conn, run_id)
    if not rows:
        return None
    now = now_ms()
    latest_status = read_db.scalar(conn, "agent_analysis.cluster_latest_status",
        "SELECT status FROM agent_cluster_tasks WHERE run_id=? ORDER BY task_id DESC LIMIT 1", (run_id,))
    retry_mode = latest_status in ("failed", "timeout")
    batch_size = CLUSTER_RETRY_BATCH_SIZE if retry_mode else CLUSTER_BATCH_SIZE
    if run["status"] != "running":
        active_analysis = read_db.scalar(conn, "agent_analysis.analysis_active",
            "SELECT COUNT(*) FROM agent_analysis_tasks WHERE run_id=? AND status IN ('pending','claimed')", (run_id,)) or 0
        if active_analysis:
            return None
    elif not retry_mode and len(rows) < batch_size and now - rows[0]["created_at"] < CLUSTER_MAX_WAIT_MS:
        return None
    batch = rows[:batch_size]
    revision = (read_db.scalar(conn, "agent_analysis.cluster_revision_latest",
        "SELECT MAX(analysis_revision) FROM agent_cluster_tasks WHERE run_id=?", (run_id,)) or 0) + 1
    skill = skill_descriptor(CLUSTER_SKILL)
    cursor = conn.execute(
        "INSERT INTO agent_cluster_tasks(run_id,analysis_revision,status,attempt,skill_name,skill_version,skill_sha256,"
        "finding_ids_json,created_at,updated_at) VALUES(?,?,'pending',0,?,?,?,?,?,?)",
        (run_id, revision, skill["name"], skill["version"], skill["sha256"],
         json.dumps([row["task_id"] for row in batch]), now, now))
    task_id = cursor.lastrowid
    _event(conn, "cluster", task_id, "pending",
           f"增量聚类任务已就绪：本批 {len(batch)} 个 finding（第 {revision} 批）")
    return task_id


def _create_due_clusters(conn) -> None:
    runs = read_db.fetch_all(conn, "agent_analysis.cluster_due_runs",
        "SELECT DISTINCT a.run_id FROM agent_analysis_tasks a JOIN agent_findings f ON f.task_id=a.task_id "
        "WHERE a.status='succeeded' AND f.finding_id IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM agent_cluster_cases cc WHERE cc.analysis_task_id=a.task_id) "
        "ORDER BY a.run_id")
    for row in runs:
        maybe_create_cluster(conn, row["run_id"])


def cancel_run_analysis(store, principal, run_id: int) -> dict[str, Any]:
    """Cancel all pending or claimed Agent analyses for one test-dev run."""
    principal.require_write()
    with store.write() as conn:
        run = read_db.fetch_one(conn, "agent_analysis.detail_run",
                                "SELECT created_by FROM testdev_runs WHERE run_id=?", (run_id,))
        if run is None:
            raise IssueError("not_found", "test-dev run not found", 404)
        if principal.role != "admin" and run["created_by"] != principal.user_id:
            raise IssueError("forbidden", "cannot cancel another user's run analysis", 403)
        now = now_ms()
        rows = read_db.fetch_all(conn, "agent_analysis.cancel_tasks",
            "SELECT task_id FROM agent_analysis_tasks WHERE run_id=? "
            "AND status IN ('pending','claimed') AND cancelled_at IS NULL", (run_id,))
        count = conn.execute(
            "UPDATE agent_analysis_tasks SET status='failed',error='用户取消分析',cancelled_at=?,"
            "claimed_by=NULL,lease_id=NULL,lease_expires_at=NULL,finished_at=COALESCE(finished_at,?),updated_at=? "
            "WHERE run_id=? AND status IN ('pending','claimed') AND cancelled_at IS NULL",
            (now, now, now, run_id)).rowcount
        for row in rows:
            _event(conn, "analysis", row["task_id"], "cancelled", "用户取消分析")
    return {"run_id": run_id, "cancelled": count}


def _requeue_expired(conn, table: str) -> None:
    now = now_ms()
    conn.execute(
        f"UPDATE {table} SET status='pending',claimed_by=NULL,lease_id=NULL,lease_expires_at=NULL,updated_at=? "
        "WHERE status='claimed' AND lease_expires_at<? AND attempt<?", (now, now, MAX_ATTEMPTS))
    conn.execute(
        f"UPDATE {table} SET status='failed',error='Agent 任务租约已过期且超过重试次数',finished_at=?,updated_at=? "
        "WHERE status='claimed' AND lease_expires_at<? AND attempt>=?", (now, now, now, MAX_ATTEMPTS))


def _analysis_payload(conn, row) -> dict[str, Any]:
    task = read_db.fetch_one(conn, "agent_analysis.analysis_payload",
        "SELECT a.*,t.case_path,t.log,t.failure_reason,t.claimed_by AS execution_client,c.case_name,c.framework,"
        "c.content_id FROM agent_analysis_tasks a JOIN testdev_tasks t ON t.task_id=a.testdev_task_id "
        "JOIN testdev_cases c ON c.case_id=a.case_id WHERE a.task_id=?", (row["task_id"],))
    source = ""
    if task["content_id"] is not None:
        raw = get_content(conn, task["content_id"])
        source = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw or "")
    environment = read_db.fetch_one(conn, "agent_analysis.analysis_environment",
        "SELECT npu_arch,afx_version,backend_versions FROM clients WHERE machine_id=? ORDER BY client_id DESC LIMIT 1",
        (task["execution_client"] or "",))
    case_key = f"M:testdev:{task['case_id']}"
    return {
        "task_id": task["task_id"], "run_id": task["run_id"], "lease_id": row["lease_id"],
        "attempt": row["attempt"], "lease_expires_at": row["lease_expires_at"],
        "case": {"case_id": task["case_id"], "case_key": case_key, "name": task["case_name"],
                 "path": task["case_path"], "framework": task["framework"]},
        "exec_uuid": task["exec_uuid"], "testdev_task_id": task["testdev_task_id"],
        "dimension": task["dimension"], "failure_reason": task["failure_reason"],
        "skill": {"name": task["skill_name"], "version": task["skill_version"], "sha256": task["skill_sha256"]},
        "evidence_refs": {"execution": task["exec_uuid"], "log": task["exec_uuid"], "source": case_key},
        "evidence": {"log_excerpt": task["log"] or "", "source_excerpt": source},
        "workspace": {
            "execution_client": task["execution_client"],
            "relative_path": f"testdev/runs/{task['testdev_task_id']}/smoke-testing/cann-ge",
            "available": bool(task["execution_client"] and task["execution_client"] == row["claimed_by"]),
        },
        "environment": dict(environment) if environment else {},
    }


def claim_analysis(store, principal, body: dict) -> dict[str, Any]:
    principal.require_write()
    machine_id = body.get("machine_id")
    limit = body.get("limit", 1)
    if type(limit) is not int or not 1 <= limit <= 16:
        raise IssueError("invalid", "limit must be in 1..16", 400)
    with store.write() as conn:
        allowed = _claim_capability(conn, principal, machine_id, body.get("capability"), ANALYSIS_SKILL)
        if not allowed["ok"]:
            return {"tasks": [], "reason": allowed["reason"]}
        _requeue_expired(conn, "agent_analysis_tasks")
        now = now_ms()
        rows = read_db.fetch_all(conn, "agent_analysis.claim_pending",
            "SELECT a.*,t.claimed_by AS execution_client FROM agent_analysis_tasks a "
            "JOIN testdev_tasks t ON t.task_id=a.testdev_task_id WHERE a.status='pending' "
            "AND t.claimed_by=? ORDER BY a.task_id LIMIT ?",
            (machine_id, limit * 4))
        tasks = []
        for row in rows:
            if not _supports(allowed["capability"], analysis_skill_for_dimension(row["dimension"]), row["dimension"]):
                continue
            lease_id = secrets.token_hex(16)
            attempt = row["attempt"] + 1
            changed = conn.execute(
                "UPDATE agent_analysis_tasks SET status='claimed',claimed_by=?,lease_id=?,lease_expires_at=?,"
                "attempt=?,started_at=COALESCE(started_at,?),updated_at=? WHERE task_id=? AND status='pending'",
                (machine_id, lease_id, now + LEASE_MS, attempt, now, now, row["task_id"])).rowcount
            if not changed:
                continue
            claimed = read_db.fetch_one(conn, "agent_analysis.claimed",
                                        "SELECT * FROM agent_analysis_tasks WHERE task_id=?", (row["task_id"],))
            tasks.append(_analysis_payload(conn, claimed))
            _event(conn, "analysis", row["task_id"], "claimed", f"attempt={attempt}")
            if len(tasks) >= limit:
                break
        return {"tasks": tasks, "reason": None if tasks else "no_matching_tasks"}


def _finding(conn, task, raw: Any) -> tuple[dict[str, Any], str]:
    if not isinstance(raw, dict):
        raise IssueError("invalid", "finding must be an object", 400)
    finding = dict(raw)
    case_key = f"M:testdev:{task['case_id']}"
    finding.setdefault("case_key", case_key)
    finding.setdefault("exec_uuid", task["exec_uuid"])
    finding.setdefault("dimension", task["dimension"])
    if finding["case_key"] != case_key or finding["exec_uuid"] != task["exec_uuid"]:
        raise IssueError("invalid", "finding case or execution identity mismatch", 400)
    if finding.get("dimension") not in _DIMENSIONS:
        raise IssueError("invalid", "finding.dimension must be function, accuracy, performance or case_issue", 400)
    cause_code, stage, summary = finding.get("cause_code"), finding.get("failure_stage"), finding.get("summary")
    if not isinstance(cause_code, str) or not _NAME.fullmatch(cause_code):
        raise IssueError("invalid", "finding.cause_code is invalid", 400)
    if not isinstance(stage, str) or not 1 <= len(stage) <= 64:
        raise IssueError("invalid", "finding.failure_stage is required", 400)
    if not isinstance(summary, str) or not 1 <= len(summary.strip()) <= 8000:
        raise IssueError("invalid", "finding.summary is required", 400)
    confidence = finding.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise IssueError("invalid", "finding.confidence must be in [0,1]", 400)
    refs = finding.get("evidence_refs")
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 16
            or any(not isinstance(ref, str) or not ref.strip() or len(ref) > 128 for ref in refs)):
        raise IssueError("invalid", "finding.evidence_refs must be a nonempty list of evidence references", 400)
    finding["confidence"] = float(confidence)
    family = str(finding.get("root_cause_family") or "").strip().lower()
    family = re.sub(r"[^a-z0-9_]+", "_", family).strip("_")[:64]
    finding["root_cause_family"] = family
    finding["primary_op"] = str(finding.get("primary_op") or "")[:256]
    finding["suggested_fix"] = str(finding.get("suggested_fix") or "")[:4000]
    finding_id = "FND" + secrets.token_hex(10)
    return finding, finding_id


def _body_hash(body: dict) -> bytes:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).digest()


def _prior_receipt(conn, machine_id: str, request_key: str, body: dict):
    row = read_db.fetch_one(conn, "agent_analysis.receipt",
                            "SELECT body_hash,response FROM agent_analysis_requests WHERE machine_id=? AND request_key=?",
                            (machine_id, request_key))
    if row is None:
        return None
    if row["body_hash"] != _body_hash(body):
        raise IssueError("conflict", "request_key reused with a different body", 409)
    return json.loads(row["response"])


def _save_receipt(conn, machine_id: str, request_key: str, body: dict, response: dict) -> None:
    conn.execute("INSERT INTO agent_analysis_requests(machine_id,request_key,body_hash,response,created_at) VALUES(?,?,?,?,?)",
                 (machine_id, request_key, _body_hash(body), json.dumps(response), now_ms()))


def _leased(conn, table: str, task_id: int, body: dict):
    row = read_db.fetch_one(conn, f"agent_analysis.leased.{table}", f"SELECT * FROM {table} WHERE task_id=?", (task_id,))
    if row is None:
        raise IssueError("not_found", "Agent task not found", 404)
    if (row["status"] != "claimed" or row["claimed_by"] != body.get("machine_id")
            or row["lease_id"] != body.get("lease_id") or row["attempt"] != body.get("attempt")):
        raise IssueError("lease_lost", "Agent task lease or attempt is no longer valid", 409)
    if row["lease_expires_at"] < now_ms():
        raise IssueError("lease_lost", "Agent task lease has expired", 409)
    return row


def complete_analysis(store, principal, task_id: int, body: dict) -> dict[str, Any]:
    principal.require_write()
    machine_id, request_key = body.get("machine_id"), body.get("request_key")
    if not isinstance(request_key, str) or not 1 <= len(request_key) <= 128:
        raise IssueError("invalid", "request_key is required", 400)
    with store.write() as conn:
        prior = _prior_receipt(conn, machine_id, request_key, body)
        if prior is not None:
            return prior
        task = _leased(conn, "agent_analysis_tasks", task_id, body)
        status = body.get("status")
        if status not in ("success", "insufficient_evidence", "failed", "timeout"):
            raise IssueError("invalid", "invalid Agent completion status", 400)
        now = now_ms()
        finding_id = None
        retry = status in ("failed", "timeout") and bool(body.get("retryable")) and task["attempt"] < MAX_ATTEMPTS
        if status == "success":
            finding, finding_id = _finding(conn, task, body.get("finding"))
            if finding["dimension"] != task["dimension"]:
                conn.execute("UPDATE testdev_tasks SET failure_type=? WHERE task_id=?",
                             (finding["dimension"], task["testdev_task_id"]))
                conn.execute("UPDATE mainline_tasks SET failure_type=? WHERE testdev_task_id=?",
                             (finding["dimension"], task["testdev_task_id"]))
                if finding["dimension"] in _STORED_DIMENSIONS:
                    conn.execute("UPDATE agent_analysis_tasks SET dimension=? WHERE task_id=?",
                                 (finding["dimension"], task_id))
            metadata = body.get("agent") if isinstance(body.get("agent"), dict) else {}
            conn.execute(
                "INSERT INTO agent_findings(finding_id,task_id,run_id,case_id,exec_uuid,provider,model,skill_name,"
                "skill_version,skill_sha256,finding_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (finding_id, task_id, task["run_id"], task["case_id"], task["exec_uuid"],
                 str(metadata.get("provider") or "")[:128], str(metadata.get("model") or "")[:256],
                 task["skill_name"], task["skill_version"], task["skill_sha256"],
                 json.dumps(finding, ensure_ascii=False), now))
        if retry:
            conn.execute("UPDATE agent_analysis_tasks SET status='pending',claimed_by=NULL,lease_id=NULL,"
                         "lease_expires_at=NULL,error=?,updated_at=? WHERE task_id=?",
                         (str(body.get("error") or status)[:2000], now, task_id))
        else:
            stored_status = "succeeded" if status == "success" else status
            conn.execute("UPDATE agent_analysis_tasks SET status=?,finding_id=?,error=?,claimed_by=NULL,lease_id=NULL,"
                         "lease_expires_at=NULL,finished_at=?,updated_at=? WHERE task_id=?",
                         (stored_status, finding_id, str(body.get("error") or "")[:2000], now, now, task_id))
        _event(conn, "analysis", task_id, "retry" if retry else status, str(body.get("error") or "")[:500])
        response = {"task_id": task_id, "status": "pending" if retry else status,
                    "finding_id": finding_id, "retry": retry}
        _save_receipt(conn, machine_id, request_key, body, response)
        if not retry:
            maybe_create_cluster(conn, task["run_id"])
        return response


def _progress(store, principal, table: str, kind: str, task_id: int, body: dict) -> dict[str, Any]:
    principal.require_write()
    with store.write() as conn:
        task = read_db.fetch_one(conn, f"agent_analysis.progress.{kind}", f"SELECT * FROM {table} WHERE task_id=?", (task_id,))
        if (task is None or task["status"] != "claimed" or task["claimed_by"] != body.get("machine_id")
                or task["lease_id"] != body.get("lease_id")):
            raise IssueError("lease_lost", "Agent task lease is no longer valid", 409)
        phase = str(body.get("phase") or "running")[:64]
        conn.execute(f"UPDATE {table} SET lease_expires_at=?,updated_at=? WHERE task_id=?",
                     (now_ms() + LEASE_MS, now_ms(), task_id))
        _event(conn, kind, task_id, phase, str(body.get("message") or "")[:2000])
        return {"task_id": task_id, "accepted": True}


def progress_analysis(store, principal, task_id: int, body: dict) -> dict[str, Any]:
    return _progress(store, principal, "agent_analysis_tasks", "analysis", task_id, body)


def progress_cluster(store, principal, task_id: int, body: dict) -> dict[str, Any]:
    return _progress(store, principal, "agent_cluster_tasks", "cluster", task_id, body)


_CLUSTER_FINDING_FIELDS = (
    "analysis_task_id", "finding_id", "case_key", "dimension", "root_cause_family",
    "failure_stage", "cause_code", "primary_op", "summary", "root_cause_chain", "evidence_refs", "confidence",
)


def _finding_payloads(conn, run_id: int, task_ids=None, *, compact: bool = False) -> list[dict[str, Any]]:
    if task_ids is None:
        rows = read_db.fetch_all(conn, "agent_analysis.cluster_findings",
            "SELECT f.*,a.task_id AS analysis_task_id FROM agent_findings f JOIN agent_analysis_tasks a ON a.task_id=f.task_id "
            "WHERE f.run_id=? ORDER BY f.task_id", (run_id,))
    else:
        if not task_ids:
            return []
        marks = ",".join("?" for _ in task_ids)
        rows = read_db.fetch_all(conn, "agent_analysis.cluster_findings_batch",
            "SELECT f.*,a.task_id AS analysis_task_id FROM agent_findings f JOIN agent_analysis_tasks a ON a.task_id=f.task_id "
            f"WHERE f.run_id=? AND a.task_id IN ({marks}) ORDER BY f.task_id", (run_id, *task_ids))
    result = []
    for row in rows:
        finding = json.loads(row["finding_json"])
        finding.update(analysis_task_id=row["analysis_task_id"], finding_id=row["finding_id"],
                       provider=row["provider"], model=row["model"],
                       skill={"name": row["skill_name"], "version": row["skill_version"], "sha256": row["skill_sha256"]})
        if compact:
            compact_finding = {key: finding[key] for key in _CLUSTER_FINDING_FIELDS if key in finding}
            for key, limit in (("summary", 1000), ("root_cause_chain", 800)):
                value = compact_finding.get(key)
                if isinstance(value, str) and len(value) > limit:
                    compact_finding[key] = value[:limit] + "…"
            finding = compact_finding
        result.append(finding)
    return result


def _cluster_revision(conn) -> int:
    return read_db.scalar(conn, "agent_analysis.cluster_revision", "SELECT revision FROM agent_cluster_state WHERE id=1") or 0


def _cluster_cards_for_batch(conn, dimensions, findings, limit=20, summary_limit=240):
    """Select and compress only the most relevant existing clusters for this batch."""
    if not dimensions:
        return []
    marks = ",".join("?" for _ in dimensions)
    clusters = read_db.fetch_all(conn, "agent_analysis.cluster_cards",
        "SELECT c.cluster_id,c.dimension,c.root_cause_family,c.title,c.summary,c.issue_id,c.updated_at,"
        "(SELECT COUNT(*) FROM agent_cluster_cases cc WHERE cc.cluster_id=c.cluster_id) AS case_count "
        f"FROM agent_clusters c WHERE c.status='active' AND c.dimension IN ({marks}) "
        "ORDER BY c.updated_at DESC LIMIT 500", tuple(dimensions))
    terms = set()
    for finding in findings:
        for key in ("cause_code", "primary_op", "failure_stage"):
            value = str(finding.get(key) or "").lower()
            terms.update(re.findall(r"[a-z0-9_]{3,}", value))
        summary = str(finding.get("summary") or "").lower()
        terms.update(re.findall(r"[a-z0-9_]{4,}", summary)[:40])
    ranked = []
    for row in clusters:
        title = str(row["title"] or "")
        summary = str(row["summary"] or "")
        haystack = (title + " " + summary).lower()
        score = sum(1 for term in terms if term in haystack)
        ranked.append((score, int(row["updated_at"] or 0), row))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    cards = []
    budget = 16000
    used = 0
    for _score, _updated, row in ranked[:limit]:
        card = {
            "cluster_id": row["cluster_id"], "dimension": row["dimension"],
            "root_cause_family": row["root_cause_family"] or "",
            "title": str(row["title"] or "")[:120],
            "summary": str(row["summary"] or "")[:summary_limit],
            "issue_id": row["issue_id"], "case_count": row["case_count"],
        }
        size = len(json.dumps(card, ensure_ascii=False).encode("utf-8")) + 2
        if cards and used + size > budget:
            break
        cards.append(card)
        used += size
    return cards


def claim_cluster(store, principal, body: dict) -> dict[str, Any]:
    principal.require_write()
    machine_id = body.get("machine_id")
    with store.write() as conn:
        allowed = _claim_capability(conn, principal, machine_id, body.get("capability"), CLUSTER_SKILL)
        if not allowed["ok"]:
            return {"tasks": [], "reason": allowed["reason"]}
        _requeue_expired(conn, "agent_cluster_tasks")
        _create_due_clusters(conn)
        row = read_db.fetch_one(conn, "agent_analysis.cluster_pending",
                                "SELECT * FROM agent_cluster_tasks WHERE status='pending' ORDER BY task_id LIMIT 1")
        if row is None:
            return {"tasks": [], "reason": "no_matching_tasks"}
        now = now_ms()
        lease_id, attempt = secrets.token_hex(16), row["attempt"] + 1
        changed = conn.execute(
            "UPDATE agent_cluster_tasks SET status='claimed',claimed_by=?,lease_id=?,lease_expires_at=?,attempt=?,"
            "base_cluster_revision=?,started_at=COALESCE(started_at,?),updated_at=? WHERE task_id=? AND status='pending'",
            (machine_id, lease_id, now + LEASE_MS, attempt, _cluster_revision(conn), now, now, row["task_id"])).rowcount
        if not changed:
            return {"tasks": [], "reason": "claim_conflict"}
        _event(conn, "cluster", row["task_id"], "claimed", f"attempt={attempt}")
        claimed = read_db.fetch_one(conn, "agent_analysis.cluster_claimed",
                                    "SELECT * FROM agent_cluster_tasks WHERE task_id=?", (row["task_id"],))
        batch_ids = None
        if claimed["finding_ids_json"]:
            try:
                batch_ids = [int(value) for value in json.loads(claimed["finding_ids_json"])]
            except (TypeError, ValueError):
                batch_ids = []
        findings = _finding_payloads(conn, claimed["run_id"], batch_ids, compact=True)
        dimensions = sorted({item.get("dimension") for item in findings if item.get("dimension")})
        cards = _cluster_cards_for_batch(conn, dimensions, findings)
        task = {"task_id": row["task_id"], "run_id": row["run_id"], "analysis_revision": row["analysis_revision"],
                "lease_id": lease_id, "attempt": attempt, "lease_expires_at": now + LEASE_MS,
                "skill": {"name": row["skill_name"], "version": row["skill_version"], "sha256": row["skill_sha256"]},
                "incremental": True,
                "batch_finding_ids": [item["analysis_task_id"] for item in findings],
                "findings": findings,
                "existing_clusters": cards,
                "base_cluster_revision": claimed["base_cluster_revision"]}
        return {"tasks": [task], "reason": None}


def complete_cluster(store, principal, task_id: int, body: dict) -> dict[str, Any]:
    principal.require_write()
    machine_id, request_key = body.get("machine_id"), body.get("request_key")
    if not isinstance(request_key, str) or not 1 <= len(request_key) <= 128:
        raise IssueError("invalid", "request_key is required", 400)
    with store.write() as conn:
        prior = _prior_receipt(conn, machine_id, request_key, body)
        if prior is not None:
            return prior
        task = _leased(conn, "agent_cluster_tasks", task_id, body)
        status = body.get("status")
        if status not in ("success", "failed", "timeout"):
            raise IssueError("invalid", "invalid cluster completion status", 400)
        retry = status in ("failed", "timeout") and bool(body.get("retryable")) and task["attempt"] < MAX_ATTEMPTS
        now = now_ms()
        result: dict[str, Any] = {}
        if status == "success":
            if body.get("base_cluster_revision") != _cluster_revision(conn):
                raise IssueError("cluster_conflict", "聚类输入版本已变化，请重新领取后分析", 409)
            from autofusex.server import agent_clustering
            result = agent_clustering.apply(conn, task, body.get("operations"))
        if retry:
            conn.execute("UPDATE agent_cluster_tasks SET status='pending',claimed_by=NULL,lease_id=NULL,"
                         "lease_expires_at=NULL,error=?,updated_at=? WHERE task_id=?",
                         (str(body.get("error") or status)[:2000], now, task_id))
        else:
            conn.execute("UPDATE agent_cluster_tasks SET status=?,operations_json=?,error=?,claimed_by=NULL,lease_id=NULL,"
                         "lease_expires_at=NULL,finished_at=?,updated_at=? WHERE task_id=?",
                         ("succeeded" if status == "success" else status, json.dumps(body.get("operations") or [], ensure_ascii=False),
                          str(body.get("error") or "")[:2000], now, now, task_id))
        _event(conn, "cluster", task_id, "retry" if retry else status, str(body.get("error") or "")[:500])
        response = {"task_id": task_id, "status": "pending" if retry else status, "retry": retry, **result}
        _save_receipt(conn, machine_id, request_key, body, response)
        if not retry and status == "success":
            maybe_create_cluster(conn, task["run_id"])
        return response


def run_summary(conn, run_id: int) -> dict[str, Any]:
    failed = read_db.scalar(conn, "agent_analysis.summary_failed",
        "SELECT COUNT(*) FROM testdev_tasks WHERE run_id=? AND status='done' AND result<>'pass' AND result<>'cancelled'",
        (run_id,)) or 0
    counts = {row["status"]: row["count"] for row in read_db.fetch_all(conn, "agent_analysis.summary_analysis",
        "SELECT status,COUNT(*) AS count FROM agent_analysis_tasks WHERE run_id=? GROUP BY status", (run_id,))}
    cancelled = read_db.scalar(conn, "agent_analysis.summary_cancelled",
        "SELECT COUNT(*) FROM agent_analysis_tasks WHERE run_id=? AND cancelled_at IS NOT NULL", (run_id,)) or 0
    findings = counts.get("succeeded", 0)
    cluster = read_db.fetch_one(conn, "agent_analysis.summary_cluster",
        "SELECT status,task_id FROM agent_cluster_tasks WHERE run_id=? ORDER BY analysis_revision DESC,task_id DESC LIMIT 1",
        (run_id,))
    unclustered = len(_unclustered_findings(conn, run_id))
    cluster_count = read_db.scalar(conn, "agent_analysis.summary_clusters",
        "SELECT COUNT(DISTINCT c.cluster_id) FROM agent_clusters c JOIN agent_cluster_cases cc ON cc.cluster_id=c.cluster_id "
        "JOIN agent_analysis_tasks a ON a.task_id=cc.analysis_task_id WHERE a.run_id=? AND c.status='active'", (run_id,)) or 0
    if not failed:
        state = "not_needed"
    elif sum(counts.values()) < failed:
        state = "waiting_execution"
    elif counts.get("pending", 0) + counts.get("claimed", 0):
        state = "analyzing"
    elif cancelled and not findings:
        state = "cancelled"
    elif not findings:
        state = "no_clusterable_findings"
    elif cluster is None:
        state = "waiting_cluster"
    elif cluster["status"] in ("pending", "claimed"):
        state = "clustering"
    elif unclustered:
        state = "waiting_cluster"
    elif cluster["status"] == "succeeded":
        state = "clustered"
    else:
        state = "cluster_failed"
    issue_rows = read_db.fetch_all(conn, "agent_analysis.summary_issues",
        "SELECT DISTINCT c.issue_id, c.dimension FROM agent_clusters c JOIN agent_cluster_cases cc ON cc.cluster_id=c.cluster_id "
        "JOIN agent_analysis_tasks a ON a.task_id=cc.analysis_task_id WHERE a.run_id=? AND c.issue_id IS NOT NULL ORDER BY c.issue_id",
        (run_id,))
    issue_ids = [row[0] for row in issue_rows]
    by_dimension = {}
    for issue_id, dimension in issue_rows:
        by_dimension.setdefault(dimension or "case_issue", []).append(issue_id)
    order = ("function", "accuracy", "performance", "case_issue")
    issue_groups = [{"dimension": dimension, "issue_ids": by_dimension[dimension]}
                    for dimension in order if dimension in by_dimension]
    issue_groups.extend({"dimension": dimension, "issue_ids": ids}
                        for dimension, ids in sorted(by_dimension.items()) if dimension not in order)
    return {"state": state, "failed_cases": failed, "analysis_total": sum(counts.values()),
            "analysis_pending": counts.get("pending", 0) + counts.get("claimed", 0),
            "analysis_succeeded": findings,
            "analysis_failed": max(0, counts.get("failed", 0) + counts.get("timeout", 0)
                                   + counts.get("insufficient_evidence", 0) - cancelled),
            "analysis_cancelled": cancelled,
            "cluster_task_id": cluster["task_id"] if cluster else None,
            "cluster_status": cluster["status"] if cluster else None,
            "cluster_count": cluster_count, "issue_ids": issue_ids, "issue_groups": issue_groups,
            "unclustered_findings": unclustered,
            "clustered_findings": max(0, findings - unclustered)}


def _analysis_payloads(conn, run_id: int) -> list[dict[str, Any]]:
    rows = read_db.fetch_all(conn, "agent_analysis.analysis_status",
        "SELECT task_id,case_id,status,dimension,error,claimed_by,attempt,cancelled_at FROM agent_analysis_tasks "
        "WHERE run_id=? ORDER BY task_id", (run_id,))
    return [{"task_id": row["task_id"], "case_key": f"M:testdev:{row['case_id']}",
             "status": "cancelled" if row["cancelled_at"] else row["status"],
             "dimension": row["dimension"], "error": row["error"],
             "claimed_by": row["claimed_by"], "attempt": row["attempt"]} for row in rows]


def run_detail(store, principal, run_id: int) -> dict[str, Any]:
    conn = store.reader()
    run = read_db.fetch_one(conn, "agent_analysis.detail_run", "SELECT created_by FROM testdev_runs WHERE run_id=?", (run_id,))
    if run is None or principal.role != "admin" and run["created_by"] != principal.user_id:
        raise IssueError("not_found", "test-dev run not found", 404)
    from autofusex.server import agent_clustering
    return {"summary": run_summary(conn, run_id), "findings": _finding_payloads(conn, run_id),
            "analyses": _analysis_payloads(conn, run_id),
            "clusters": agent_clustering.list_for_run(conn, run_id)}
