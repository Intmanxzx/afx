"""Apply decisions produced by the clustering CLI Agent and generate issues separately.

No legacy failure-signature clustering is used here. Signatures written to the
issues table are opaque cluster identities, not grouping rules.
"""
from __future__ import annotations

import hashlib
import json
import secrets
from typing import Any

from autofusex.server import db as read_db
from autofusex.server.issues import IssueError, DIMENSION_PREFIX, event as issue_event
from autofusex.server.store import now_ms

_OPERATIONS = {"create_new", "assign_existing", "merge", "split", "needs_review"}


def _cluster(conn, cluster_id: Any, *, allow_inactive: bool = False):
    if not isinstance(cluster_id, str) or not cluster_id:
        raise IssueError("invalid", "cluster_id is required", 400)
    row = read_db.fetch_one(conn, "agent_clustering.cluster", "SELECT * FROM agent_clusters WHERE cluster_id=?", (cluster_id,))
    if row is None or not allow_inactive and row["status"] != "active":
        raise IssueError("invalid", f"active cluster not found: {cluster_id}", 400)
    return row


def _new_cluster(conn, operation: dict, dimension: str, status: str = "active",
                 root_cause_family: str = "") -> str:
    title, summary = operation.get("title"), operation.get("summary") or operation.get("reason")
    if not isinstance(title, str) or not 1 <= len(title.strip()) <= 300:
        raise IssueError("invalid", "cluster title is required", 400)
    if not isinstance(summary, str) or not 1 <= len(summary.strip()) <= 8000:
        raise IssueError("invalid", "cluster summary is required", 400)
    confidence = operation.get("confidence", 0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise IssueError("invalid", "cluster confidence must be in [0,1]", 400)
    cluster_id = "AC" + secrets.token_hex(10)
    now = now_ms()
    conn.execute("INSERT INTO agent_clusters(cluster_id,dimension,root_cause_family,title,summary,status,confidence,"
                 "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                 (cluster_id, dimension, root_cause_family or None, title.strip(), summary.strip(),
                  status, float(confidence), now, now))
    return cluster_id


def _case_family(cases: list[dict[str, Any]]) -> str:
    families = {case.get("root_cause_family") or "" for case in cases}
    return families.pop() if len(families) == 1 else ""


def _family_cluster(conn, dimension: str, family: str) -> str | None:
    if not family:
        return None
    rows = read_db.fetch_all(conn, "agent_clustering.family_cluster",
        "SELECT cluster_id FROM agent_clusters WHERE status='active' AND dimension=? AND root_cause_family=? "
        "ORDER BY created_at,cluster_id LIMIT 2", (dimension, family))
    return rows[0]["cluster_id"] if len(rows) == 1 else None


def _available_cases(conn, run_id: int, task_ids=None) -> dict[int, dict[str, Any]]:
    if task_ids is None:
        rows = read_db.fetch_all(conn, "agent_clustering.available_cases",
            "SELECT a.task_id,a.run_id,a.dimension,f.finding_json FROM agent_analysis_tasks a "
            "LEFT JOIN agent_findings f ON f.task_id=a.task_id WHERE a.run_id=?", (run_id,))
    else:
        if not task_ids:
            return {}
        marks = ",".join("?" for _ in task_ids)
        rows = read_db.fetch_all(conn, "agent_clustering.available_cases_batch",
            "SELECT a.task_id,a.run_id,a.dimension,f.finding_json FROM agent_analysis_tasks a "
            "LEFT JOIN agent_findings f ON f.task_id=a.task_id "
            f"WHERE a.run_id=? AND a.task_id IN ({marks})", (run_id, *task_ids))
    result = {}
    for row in rows:
        if row["finding_json"] is None:
            continue
        finding = json.loads(row["finding_json"])
        dimension = finding.get("dimension") or row["dimension"]
        result[row["task_id"]] = {"analysis_task_id": row["task_id"], "case_key": finding["case_key"],
                                  "exec_uuid": finding["exec_uuid"], "dimension": dimension,
                                  "root_cause_family": finding.get("root_cause_family") or "",
                                  "run_id": row["run_id"], "current": True,
                                  "evidence_refs": finding.get("evidence_refs") or []}
    return result


def _historical_cases(conn, cluster_ids: list[str]) -> dict[int, dict[str, Any]]:
    if not cluster_ids:
        return {}
    marks = ",".join("?" for _ in cluster_ids)
    rows = read_db.fetch_all(conn, "agent_clustering.historical_cases",
        f"SELECT cc.analysis_task_id,cc.case_key,c.dimension,a.run_id FROM agent_cluster_cases cc "
        f"JOIN agent_clusters c ON c.cluster_id=cc.cluster_id "
        f"JOIN agent_analysis_tasks a ON a.task_id=cc.analysis_task_id WHERE cc.cluster_id IN ({marks})", cluster_ids)
    return {row["analysis_task_id"]: {"analysis_task_id": row["analysis_task_id"], "case_key": row["case_key"],
            "dimension": row["dimension"], "run_id": row["run_id"], "current": False,
            "evidence_refs": []} for row in rows}


def _selected_cases(operation: dict, available: dict[int, dict[str, Any]], *,
                    current_only: bool = True) -> list[dict[str, Any]]:
    raw_ids = operation.get("analysis_task_ids")
    if raw_ids is None:
        raw_ids = operation.get("case_task_ids")
    selected: dict[int, dict[str, Any]] = {}
    if raw_ids is not None:
        if not isinstance(raw_ids, list) or not raw_ids:
            raise IssueError("invalid", "analysis_task_ids must be a nonempty list", 400)
        for value in raw_ids:
            if type(value) is not int or value not in available:
                raise IssueError("invalid", f"unknown analysis_task_id: {value}", 400)
            selected[value] = available[value]
    else:
        keys = operation.get("case_keys")
        if not isinstance(keys, list) or not keys or any(not isinstance(key, str) for key in keys):
            raise IssueError("invalid", "case_keys must be a nonempty string list", 400)
        for key in keys:
            matches = [case for case in available.values() if case["case_key"] == key]
            if len(matches) != 1:
                raise IssueError("invalid", f"case_key is missing or ambiguous: {key}", 400)
            selected[matches[0]["analysis_task_id"]] = matches[0]
    if current_only and any(not case.get("current", False) for case in selected.values()):
        raise IssueError("invalid", "only findings from the current run can be assigned", 400)
    return list(selected.values())


def _check_dimension(cases: list[dict[str, Any]], expected: str | None = None) -> str:
    dimensions = {case["dimension"] for case in cases}
    if len(dimensions) != 1 or expected and dimensions != {expected}:
        raise IssueError("invalid", "one cluster operation must use a single problem dimension", 400)
    return dimensions.pop()


def _group_by_dimension(cases: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        groups.setdefault(case["dimension"], []).append(case)
    return list(groups.items())


def _check_refs(operation: dict, cases: list[dict[str, Any]]) -> None:
    refs = operation.get("evidence_refs") or []
    if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
        raise IssueError("invalid", "cluster evidence_refs must be strings", 400)
    allowed = {ref for case in cases for ref in case.get("evidence_refs", [])}
    if any(ref not in allowed for ref in refs):
        raise IssueError("invalid", "cluster evidence_refs must come from the selected findings", 400)


def _add_cases(conn, cluster_id: str, cases: list[dict[str, Any]], operation: dict) -> None:
    reason = str(operation.get("reason") or "")[:4000]
    confidence = float(operation.get("confidence", 0.0))
    now = now_ms()
    for case in cases:
        # One analysis finding has exactly one current cluster owner. Historical
        # issue handling remains a separate consumer of the resulting mapping.
        conn.execute("DELETE FROM agent_cluster_cases WHERE analysis_task_id=?", (case["analysis_task_id"],))
        conn.execute("INSERT INTO agent_cluster_cases(cluster_id,analysis_task_id,case_key,reason,confidence,created_at) "
                     "VALUES(?,?,?,?,?,?)",
                     (cluster_id, case["analysis_task_id"], case["case_key"], reason, confidence, now))
    conn.execute("UPDATE agent_clusters SET updated_at=? WHERE cluster_id=?", (now, cluster_id))


def _merge(conn, operation: dict) -> list[str]:
    target = _cluster(conn, operation.get("target_cluster_id") or operation.get("cluster_id"))
    sources = operation.get("source_cluster_ids")
    if not isinstance(sources, list) or not sources or any(not isinstance(value, str) for value in sources):
        raise IssueError("invalid", "merge requires source_cluster_ids", 400)
    touched = [target["cluster_id"]]
    for source_id in sources:
        if source_id == target["cluster_id"]:
            continue
        source = _cluster(conn, source_id)
        if source["dimension"] != target["dimension"]:
            raise IssueError("invalid", "cannot merge clusters from different dimensions", 400)
        conn.execute("INSERT OR IGNORE INTO agent_cluster_cases(cluster_id,analysis_task_id,case_key,reason,confidence,created_at) "
                     "SELECT ?,analysis_task_id,case_key,reason,confidence,? FROM agent_cluster_cases WHERE cluster_id=?",
                     (target["cluster_id"], now_ms(), source_id))
        conn.execute("DELETE FROM agent_cluster_cases WHERE cluster_id=?", (source_id,))
        if not target["root_cause_family"] and source["root_cause_family"]:
            conn.execute("UPDATE agent_clusters SET root_cause_family=? WHERE cluster_id=?",
                         (source["root_cause_family"], target["cluster_id"]))
            target = dict(target)
            target["root_cause_family"] = source["root_cause_family"]
        conn.execute("UPDATE agent_clusters SET status='merged',merged_into=?,updated_at=? WHERE cluster_id=?",
                     (target["cluster_id"], now_ms(), source_id))
        touched.append(source_id)
    return touched


def _split(conn, operation: dict, available: dict[int, dict[str, Any]]) -> list[str]:
    source = _cluster(conn, operation.get("cluster_id"))
    groups = operation.get("groups")
    if not isinstance(groups, list) or len(groups) < 2:
        raise IssueError("invalid", "split requires at least two groups", 400)
    touched = [source["cluster_id"]]
    seen = set()
    for group in groups:
        if not isinstance(group, dict):
            raise IssueError("invalid", "split groups must be objects", 400)
        cases = _selected_cases(group, available, current_only=False)
        _check_dimension(cases, source["dimension"])
        ids = {case["analysis_task_id"] for case in cases}
        if seen & ids:
            raise IssueError("invalid", "a case cannot appear in two split groups", 400)
        seen.update(ids)
        new_id = _new_cluster(conn, group, source["dimension"])
        _add_cases(conn, new_id, cases, group)
        touched.append(new_id)
    if seen:
        conn.execute("UPDATE agent_clusters SET updated_at=? WHERE cluster_id=?", (now_ms(), source["cluster_id"]))
    return touched


def _issue_for_cluster(conn, cluster_id: str) -> str | None:
    cluster = read_db.fetch_one(conn, "agent_clustering.issue_cluster", "SELECT * FROM agent_clusters WHERE cluster_id=?", (cluster_id,))
    if cluster is None or cluster["status"] != "active":
        return None
    rows = read_db.fetch_all(conn, "agent_clustering.issue_executions",
        "SELECT cc.analysis_task_id,e.exec_id,e.case_id,e.case_revision,e.backend,e.npu_arch,e.exec_uuid "
        "FROM agent_cluster_cases cc JOIN agent_analysis_tasks a ON a.task_id=cc.analysis_task_id "
        "JOIN executions e ON e.exec_uuid=a.exec_uuid WHERE cc.cluster_id=? ORDER BY cc.analysis_task_id", (cluster_id,))
    if not rows:
        return None
    now = now_ms()
    issue_id = cluster["issue_id"]
    created = False
    if issue_id is None:
        # This digest is only an opaque database identity for the Agent-created
        # cluster; it is never used to decide grouping.
        signature = hashlib.sha256(("agent-cluster:" + cluster_id).encode()).digest()[:16]
        cursor = conn.execute(
            "INSERT INTO issues(issue_id,dimension,backend,signature,category,title,log_summary,status,"
            "first_seen_at,last_seen_at,updated_at) VALUES('',?,?,?,'Agent 聚类',?,?,'open',?,?,?)",
            (cluster["dimension"], rows[0]["backend"], signature, cluster["title"], cluster["summary"], now, now, now))
        issue_id = f"{DIMENSION_PREFIX[cluster['dimension']]}{cursor.lastrowid}"
        conn.execute("UPDATE issues SET issue_id=?,primary_category='Agent',cluster_generation=2,"
                     "comparison_scope='general',issue_type=?,treatment='normal' WHERE issue_no=?",
                     (issue_id, DIMENSION_PREFIX[cluster["dimension"]], cursor.lastrowid))
        conn.execute("UPDATE agent_clusters SET issue_id=?,updated_at=? WHERE cluster_id=?", (issue_id, now, cluster_id))
        issue_event(conn, issue_id, "agent", "created", None, "open", f"Agent 聚类 {cluster_id}")
        created = True
    stale_issues: set[str] = set()
    for row in rows:
        old = read_db.fetch_all(conn, "agent_clustering.other_issue_cases",
            "SELECT DISTINCT issue_id FROM issue_cases WHERE case_id=? AND issue_id<>? AND role='affected'",
            (row["case_id"], issue_id))
        for item in old:
            stale_issues.add(item["issue_id"])
            conn.execute("DELETE FROM issue_cases WHERE issue_id=? AND case_id=? AND role='affected'",
                         (item["issue_id"], row["case_id"]))
        conn.execute("INSERT OR IGNORE INTO issue_cases(issue_id,case_id,role,npu_arch,case_revision,first_exec_id,"
                     "last_exec_id,added_at,backend,result) VALUES(?,?,'affected',?,?,?,?,?,?,'fail')",
                     (issue_id, row["case_id"], row["npu_arch"], row["case_revision"], row["exec_id"],
                      row["exec_id"], now, row["backend"]))
        conn.execute("INSERT INTO issue_current(case_id,backend,npu_arch,issue_id,exec_id) VALUES(?,?,?,?,?) "
                     "ON CONFLICT(case_id,npu_arch) DO UPDATE SET backend=excluded.backend,issue_id=excluded.issue_id,exec_id=excluded.exec_id",
                     (row["case_id"], row["backend"], row["npu_arch"], issue_id, row["exec_id"]))
    for old_issue in stale_issues:
        old_count = read_db.scalar(conn, "agent_clustering.issue_count",
                                   "SELECT COUNT(DISTINCT case_id) FROM issue_cases WHERE issue_id=? AND role='affected'",
                                   (old_issue,)) or 0
        conn.execute("UPDATE issues SET case_count=?, updated_at=? WHERE issue_id=?", (old_count, now, old_issue))
    count = read_db.scalar(conn, "agent_clustering.issue_count",
                           "SELECT COUNT(DISTINCT case_id) FROM issue_cases WHERE issue_id=? AND role='affected'", (issue_id,)) or 0
    conn.execute("UPDATE issues SET title=?,log_summary=?,case_count=?,last_seen_at=?,updated_at=? WHERE issue_id=?",
                 (cluster["title"], cluster["summary"], count, now, now, issue_id))
    if not created:
        issue_event(conn, issue_id, "agent", "cluster_updated", None, None, f"Agent 聚类 {cluster_id} 已更新")
    return issue_id


def apply(conn, cluster_task, operations: Any) -> dict[str, Any]:
    if not isinstance(operations, list) or not 1 <= len(operations) <= 1000:
        raise IssueError("invalid", "operations must contain 1..1000 Agent decisions", 400)
    run_id = cluster_task["run_id"]
    raw_ids = cluster_task["finding_ids_json"] if "finding_ids_json" in cluster_task.keys() else None
    batch_ids = None
    if raw_ids:
        try:
            batch_ids = [int(value) for value in json.loads(raw_ids)]
        except (TypeError, ValueError):
            raise IssueError("invalid", "invalid cluster batch finding ids", 400) from None
    available = _available_cases(conn, run_id, batch_ids)
    if not available:
        raise IssueError("invalid", "no valid findings are available for clustering", 400)
    touched: list[str] = []
    for operation in operations:
        if not isinstance(operation, dict) or operation.get("operation") not in _OPERATIONS:
            raise IssueError("invalid", "unsupported Agent cluster operation", 400)
        kind = operation["operation"]
        if kind == "merge":
            touched.extend(_merge(conn, operation))
            continue
        if kind == "split":
            source_id = operation.get("cluster_id")
            if isinstance(source_id, str):
                available.update(_historical_cases(conn, [source_id]))
            touched.extend(_split(conn, operation, available))
            continue
        cases = _selected_cases(operation, available)
        _check_refs(operation, cases)
        if kind == "create_new":
            # An Agent decision may cover findings from several problem
            # dimensions; store one cluster per dimension so every cluster
            # keeps a single dimension while the task still yields multiple
            # clustering results.
            for dimension, group in _group_by_dimension(cases):
                family = _case_family(group)
                existing_id = _family_cluster(conn, dimension, family)
                if existing_id:
                    _add_cases(conn, existing_id, group, operation)
                    touched.append(existing_id)
                    continue
                cluster_id = _new_cluster(conn, operation, dimension, root_cause_family=family)
                _add_cases(conn, cluster_id, group, operation)
                touched.append(cluster_id)
            continue
        if kind == "assign_existing":
            dimension = _check_dimension(cases)
            cluster = _cluster(conn, operation.get("cluster_id"))
            if cluster["dimension"] != dimension:
                raise IssueError("invalid", "finding dimension does not match target cluster", 400)
            family = _case_family(cases)
            if not cluster["root_cause_family"] and family:
                conn.execute("UPDATE agent_clusters SET root_cause_family=? WHERE cluster_id=?",
                             (family, cluster["cluster_id"]))
            _add_cases(conn, cluster["cluster_id"], cases, operation)
            touched.append(cluster["cluster_id"])
            continue
        existing = operation.get("cluster_id")
        if existing:
            dimension = _check_dimension(cases)
            cluster = _cluster(conn, existing)
            if cluster["dimension"] != dimension:
                raise IssueError("invalid", "finding dimension does not match target cluster", 400)
            conn.execute("UPDATE agent_clusters SET status='needs_review',updated_at=? WHERE cluster_id=?",
                         (now_ms(), cluster["cluster_id"]))
            _add_cases(conn, cluster["cluster_id"], cases, operation)
            touched.append(cluster["cluster_id"])
        else:
            for dimension, group in _group_by_dimension(cases):
                cluster_id = _new_cluster(conn, operation, dimension, status="needs_review",
                                          root_cause_family=_case_family(group))
                _add_cases(conn, cluster_id, group, operation)
                touched.append(cluster_id)
    # A successful batch must account for every valid finding exactly once. The
    # unique owner index prevents duplicates; this explicit check prevents an
    # otherwise valid JSON response from silently dropping difficult cases.
    missing = [task_id for task_id in available if read_db.scalar(
        conn, "agent_clustering.missing_finding",
        "SELECT 1 FROM agent_cluster_cases WHERE analysis_task_id=?", (task_id,)) is None]
    if missing:
        raise IssueError("invalid", "聚类结果遗漏了本批有效 finding: " + ",".join(map(str, missing)), 400)
    # Increment once per accepted batch. Readers and retries can detect that the
    # clustering input changed without relying on wall-clock timestamps.
    conn.execute("UPDATE agent_cluster_state SET revision=revision+1 WHERE id=1")
    issue_ids = []
    for cluster_id in dict.fromkeys(touched):
        issue_id = _issue_for_cluster(conn, cluster_id)
        if issue_id:
            issue_ids.append(issue_id)
    return {"cluster_ids": list(dict.fromkeys(touched)), "issue_ids": list(dict.fromkeys(issue_ids))}


def list_for_run(conn, run_id: int) -> list[dict[str, Any]]:
    rows = read_db.fetch_all(conn, "agent_clustering.list",
        "SELECT DISTINCT c.* FROM agent_clusters c JOIN agent_cluster_cases cc ON cc.cluster_id=c.cluster_id "
        "JOIN agent_analysis_tasks a ON a.task_id=cc.analysis_task_id WHERE a.run_id=? ORDER BY c.created_at,c.cluster_id",
        (run_id,))
    result = []
    for row in rows:
        members = read_db.fetch_all(conn, "agent_clustering.members",
            "SELECT analysis_task_id,case_key,reason,confidence FROM agent_cluster_cases WHERE cluster_id=? ORDER BY analysis_task_id",
            (row["cluster_id"],))
        result.append({**dict(row), "members": [dict(member) for member in members]})
    return result
