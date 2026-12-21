"""Download test-dev cases, classify framework by imports, and dispatch tasks."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from autofusex.server.issues import IssueError
from autofusex.server.store import now_ms

DEFAULT_REPO = "https://gitcode.com/cann/test-dev.git"
DEFAULT_REF = "master"
DEFAULT_SUITE = "AutoFuse"
CASE_PATH = re.compile(
    r"^smoke-testing/cann-ge/feature/([^/]+)/([^/]+)/([^/]+)/([^/]+)\.py$"
)
FRAMEWORK_ALIASES = {
    "tf": "TF",
    "tensorflow": "TF",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "inductor": "PyTorch",
}


def _normalize(value):
    if value is None or value == "":
        return None
    key = str(value).strip().lower()
    if key not in FRAMEWORK_ALIASES:
        raise IssueError("invalid", "framework must be tf or pytorch", 400)
    return FRAMEWORK_ALIASES[key]


def _git(args, cwd=None):
    result = subprocess.run(
        ["git", *args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if result.returncode != 0:
        raise IssueError("testdev_git_failed", result.stderr.strip() or "git command failed", 502)
    return result.stdout


def _repo_dir(store):
    return store.dir / "testdev" / "repo"


def _head(store):
    repo = _repo_dir(store)
    if not (repo / ".git").exists():
        raise IssueError("not_found", "test-dev has not been synced; call /api/testdev/sync first", 404)
    try:
        return _git(["rev-parse", "refs/testdev/head"], cwd=repo).strip()
    except IssueError:
        return _git(["rev-parse", "HEAD"], cwd=repo).strip()


def classify_source(source):
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return "UNKNOWN", {"imports": [], "reason": f"syntax error: {error.msg}"}
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    has_tf = "tensorflow" in imports
    has_torch = "torch" in imports or "torch_npu" in imports
    if has_tf and not has_torch:
        return "TF", {"imports": sorted(imports)}
    if has_torch and not has_tf:
        return "PyTorch", {"imports": sorted(imports)}
    reason = "both tensorflow and torch imported" if has_tf and has_torch else "no tensorflow/torch import"
    return "UNKNOWN", {"imports": sorted(imports), "reason": reason}


def _case_rows(repo, commit, suite):
    names = _git(["ls-tree", "-r", "--name-only", commit], cwd=repo).splitlines()
    rows = []
    for path in names:
        match = CASE_PATH.fullmatch(path)
        if not match:
            continue
        case_suite, iter_name, feature_name, case_name = match.groups()
        if case_name == "__init__":
            continue
        if suite and case_suite != suite:
            continue
        rows.append({
            "path": path,
            "suite": case_suite,
            "iter_name": iter_name,
            "feature_name": feature_name,
            "case_name": case_name,
        })
    return sorted(rows, key=lambda item: item["path"])


def sync(store, principal, *, repo=DEFAULT_REPO, ref=DEFAULT_REF, suite=DEFAULT_SUITE, limit=500):
    principal.require_write()
    repo_path = _repo_dir(store)
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    if not (repo_path / ".git").exists():
        if repo_path.exists() and any(repo_path.iterdir()):
            raise IssueError("invalid", f"test-dev cache is not empty: {repo_path}", 409)
        argv = ["clone", "--no-checkout", "--depth", "1", "--branch", ref]
        if "://" in str(repo):
            argv += ["--filter=blob:none"]
        argv += [str(repo), str(repo_path)]
        _git(argv)
    else:
        _git(["fetch", "--depth", "1", "origin", ref], cwd=repo_path)
    fetch_head = repo_path / ".git" / "FETCH_HEAD"
    commit = _git(["rev-parse", "FETCH_HEAD"], cwd=repo_path).strip() if fetch_head.exists() else _git(["rev-parse", "HEAD"], cwd=repo_path).strip()
    if fetch_head.exists():
        fetched = _git(["rev-parse", "FETCH_HEAD"], cwd=repo_path).strip()
        if fetched:
            commit = fetched
    _git(["update-ref", "refs/testdev/head", commit], cwd=repo_path)
    paths = _case_rows(repo_path, commit, suite)
    total = len(paths)
    if limit is not None and limit > 0:
        paths = paths[:limit]
    stamp = now_ms()
    with store.write() as conn:
        for item in paths:
            source = _git(["show", f"{commit}:{item['path']}"], cwd=repo_path)
            framework, evidence = classify_source(source)
            digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
            existing = conn.execute(
                "SELECT case_id, classified_by, framework, evidence FROM testdev_cases WHERE path=?",
                (item["path"],),
            ).fetchone()
            if existing and existing["classified_by"] == "manual":
                conn.execute(
                    "UPDATE testdev_cases SET suite=?, iter_name=?, feature_name=?, case_name=?, "
                    "source_commit=?, content_sha256=?, updated_at=? WHERE case_id=?",
                    (item["suite"], item["iter_name"], item["feature_name"], item["case_name"],
                     commit, digest, stamp, existing["case_id"]),
                )
            else:
                conn.execute(
                    "INSERT INTO testdev_cases(path,suite,iter_name,feature_name,case_name,source_commit,"
                    "content_sha256,framework,evidence,classified_by,updated_at) VALUES(?,?,?,?,?,?,?,?,?, 'auto', ?) "
                    "ON CONFLICT(path) DO UPDATE SET suite=excluded.suite, iter_name=excluded.iter_name, "
                    "feature_name=excluded.feature_name, case_name=excluded.case_name, "
                    "source_commit=excluded.source_commit, content_sha256=excluded.content_sha256, "
                    "framework=excluded.framework, evidence=excluded.evidence, classified_by='auto', updated_at=excluded.updated_at",
                    (item["path"], item["suite"], item["iter_name"], item["feature_name"], item["case_name"],
                     commit, digest, framework, json.dumps(evidence, ensure_ascii=False), stamp),
                )
    return {"commit": commit, "suite": suite, "total": total, "synced": len(paths), "limit": limit}


def _row(row):
    item = dict(row)
    if "evidence" in item and isinstance(item["evidence"], str):
        try:
            item["evidence"] = json.loads(item["evidence"])
        except ValueError:
            pass
    return item


def list_cases(store, *, framework=None, q="", page=1, limit=100):
    if page < 1 or not 1 <= limit <= 500:
        raise IssueError("invalid", "invalid page or limit", 400)
    clauses, args = [], []
    if framework:
        wanted = _normalize(framework)
        if wanted:
            clauses.append("framework=?")
            args.append(wanted)
    if q:
        clauses.append("(path LIKE ? OR case_name LIKE ? OR feature_name LIKE ?)")
        args.extend([f"%{q}%"] * 3)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    conn = store.reader()
    total = conn.execute("SELECT COUNT(*) FROM testdev_cases" + where, args).fetchone()[0]
    offset = (page - 1) * limit
    rows = conn.execute(
        "SELECT * FROM testdev_cases" + where + " ORDER BY case_id LIMIT ? OFFSET ?",
        [*args, limit, offset],
    ).fetchall()
    return {"total": total, "page": page, "limit": limit, "cases": [_row(r) for r in rows]}


def set_framework(store, principal, case_id, framework):
    principal.require_write()
    chosen = _normalize(framework)
    if not chosen:
        raise IssueError("invalid", "framework is required", 400)
    with store.write() as conn:
        row = conn.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
        if row is None:
            raise IssueError("not_found", "test-dev case not found", 404)
        evidence = _row(row)["evidence"]
        evidence = dict(evidence) if isinstance(evidence, dict) else {}
        evidence["manual"] = {"framework": chosen, "by": principal.user_id, "at": now_ms()}
        conn.execute(
            "UPDATE testdev_cases SET framework=?, evidence=?, classified_by='manual', updated_at=? WHERE case_id=?",
            (chosen, json.dumps(evidence, ensure_ascii=False), now_ms(), case_id),
        )
        row = conn.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
    return _row(row)


def create_run(store, principal, *, case_ids, frameworks=None):
    principal.require_write()
    if not case_ids:
        raise IssueError("invalid", "case_ids is required", 400)
    overrides = {str(k): v for k, v in (frameworks or {}).items()}
    with store.write() as conn:
        rows = []
        unknown = []
        for case_id in case_ids:
            row = conn.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
            if row is None:
                raise IssueError("not_found", f"test-dev case not found: {case_id}", 404)
            chosen = _normalize(overrides.get(str(case_id)))
            if not chosen:
                chosen = row["framework"] if row["framework"] in ("TF", "PyTorch") else None
            if not chosen:
                unknown.append(case_id)
                continue
            rows.append((row, chosen))
        if unknown:
            raise IssueError("framework_required", "请先为未知框架用例选择框架: " + ", ".join(map(str, unknown)), 409)
        stamp = now_ms()
        cur = conn.execute(
            "INSERT INTO testdev_runs(status, created_by, created_at) VALUES('pending', ?, ?)",
            (principal.user_id, stamp),
        )
        run_id = cur.lastrowid
        for row, chosen in rows:
            conn.execute(
                "INSERT INTO testdev_tasks(run_id,case_id,case_path,source_commit,framework,status,created_at) "
                "VALUES(?,?,?,?,?,'pending',?)",
                (run_id, row["case_id"], row["path"], row["source_commit"], chosen, stamp),
            )
    return get_run(store, run_id)


def get_run(store, run_id):
    conn = store.reader()
    run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()
    if run is None:
        raise IssueError("not_found", "test-dev run not found", 404)
    tasks = conn.execute("SELECT * FROM testdev_tasks WHERE run_id=? ORDER BY task_id", (run_id,)).fetchall()
    return {"run": dict(run), "tasks": [dict(t) for t in tasks]}


def list_runs(store, limit=50):
    rows = store.reader().execute(
        "SELECT * FROM testdev_runs ORDER BY run_id DESC LIMIT ?", (limit,)
    ).fetchall()
    return {"runs": [dict(r) for r in rows]}


def claim_tasks(store, principal, *, machine_id, limit=10):
    principal.require_write()
    if not isinstance(machine_id, str) or not machine_id:
        raise IssueError("invalid", "machine_id is required", 400)
    limit = max(1, min(int(limit), 50))
    stamp = now_ms()
    with store.write() as conn:
        rows = conn.execute(
            "SELECT t.*, c.suite, c.iter_name, c.feature_name, c.case_name FROM testdev_tasks t "
            "JOIN testdev_cases c ON c.case_id=t.case_id WHERE t.status='pending' ORDER BY t.task_id LIMIT ?",
            (limit,),
        ).fetchall()
        tasks = []
        for row in rows:
            conn.execute(
                "UPDATE testdev_tasks SET status='claimed', claimed_by=?, lease_expires_at=? WHERE task_id=?",
                (machine_id, stamp + 3600_000, row["task_id"]),
            )
            conn.execute("UPDATE testdev_runs SET status='running' WHERE run_id=? AND status='pending'", (row["run_id"],))
            task = dict(row)
            task["status"] = "claimed"
            task["claimed_by"] = machine_id
            tasks.append(task)
    return {"tasks": tasks}


def complete_task(store, principal, task_id, *, result="pass", log=""):
    principal.require_write()
    if not isinstance(result, str) or len(result) > 200:
        raise IssueError("invalid", "result must be a short string", 400)
    if not isinstance(log, str) or len(log) > 100000:
        raise IssueError("invalid", "log is too large", 400)
    stamp = now_ms()
    with store.write() as conn:
        row = conn.execute("SELECT * FROM testdev_tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            raise IssueError("not_found", "test-dev task not found", 404)
        conn.execute(
            "UPDATE testdev_tasks SET status='done', result=?, log=?, finished_at=? WHERE task_id=?",
            (result, log, stamp, task_id),
        )
        remaining = conn.execute(
            "SELECT COUNT(*) FROM testdev_tasks WHERE run_id=? AND status<>'done'", (row["run_id"],)
        ).fetchone()[0]
        if remaining == 0:
            conn.execute(
                "UPDATE testdev_runs SET status='done', finished_at=? WHERE run_id=?",
                (stamp, row["run_id"]),
            )
    return get_run(store, row["run_id"])
