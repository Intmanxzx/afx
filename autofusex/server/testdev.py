"""Download test-dev cases, classify framework by imports, and dispatch tasks."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from autofusex.server.issues import IssueError
from autofusex.server.store import get_content, now_ms, put_content

DEFAULT_REPO = "https://gitcode.com/cann/test-dev.git"
DEFAULT_REF = "master"
DEFAULT_SUITE = ""
CASE_PATH = re.compile(
    r"^smoke-testing/cann-ge/feature/([^/]+)/([^/]+)/([^/]+)/([^/]+)\.py$"
)
FRAMEWORK_ALIASES = {
    "tf": "TF",
    "tf1": "TF",
    "tf2": "TF",
    "tensorflow": "TF",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "torch_npu": "PyTorch",
    "inductor": "PyTorch",
}


def _normalize(value):
    if value is None or value == "":
        return None
    key = str(value).strip().lower()
    if key not in FRAMEWORK_ALIASES:
        raise IssueError("invalid", f"invalid framework {value!r}; expected tf or pytorch", 400)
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


def classify_source(source, path=""):
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return "UNKNOWN", {"imports": [], "reason": f"syntax error: {error.msg}"}
    imports = set()
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imports.add(root)
                aliases[alias.asname or root] = root
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            imports.add(root)
            for alias in node.names:
                aliases[alias.asname or alias.name] = root
    usage = {"tensorflow": 0, "torch": 0, "torch_npu": 0}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            root = aliases.get(node.id)
            if root in usage:
                usage[root] += 1
    has_tf = "tensorflow" in imports
    has_torch = "torch" in imports or "torch_npu" in imports
    tf_used = usage["tensorflow"] > 0
    torch_used = usage["torch"] + usage["torch_npu"] > 0
    if has_tf and not has_torch:
        return "TF", {"imports": sorted(imports)}
    if has_torch and not has_tf:
        return "PyTorch", {"imports": sorted(imports)}
    if has_tf and has_torch:
        if tf_used and not torch_used:
            return "TF", {"imports": sorted(imports), "reason": "torch imported but unused"}
        if torch_used and not tf_used:
            return "PyTorch", {"imports": sorted(imports), "reason": "tensorflow imported but unused"}
        lower = str(path).lower()
        tf_hint = bool(re.search(r"(^|[/_.-])tf\d*([/_.-]|$)", lower))
        torch_hint = "torch" in lower or "inductor" in lower
        if tf_hint and not torch_hint:
            return "TF", {"imports": sorted(imports), "reason": "path hints TF"}
        if torch_hint and not tf_hint:
            return "PyTorch", {"imports": sorted(imports), "reason": "path hints PyTorch"}
        return "UNKNOWN", {"imports": sorted(imports), "reason": "both tensorflow and torch used"}
    return "UNKNOWN", {"imports": sorted(imports), "reason": "no tensorflow/torch import"}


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
        existing = {
            row["path"]: row for row in conn.execute(
                "SELECT path, classified_by, revision FROM testdev_cases"
            ).fetchall()
        }
        for item in paths:
            current = existing.get(item["path"])
            if current and (current["classified_by"] == "manual" or current["revision"] > 1):
                conn.execute(
                    "UPDATE testdev_cases SET suite=?, iter_name=?, feature_name=?, case_name=?, "
                    "source_commit=?, updated_at=? WHERE path=?",
                    (item["suite"], item["iter_name"], item["feature_name"], item["case_name"],
                     commit, stamp, item["path"]),
                )
            else:
                conn.execute(
                    "INSERT INTO testdev_cases(path,suite,iter_name,feature_name,case_name,source_commit,"
                    "content_sha256,framework,evidence,classified_by,updated_at,content_id,base_content_id,revision,source_type) "
                    "VALUES(?,?,?,?,?,?,'','UNKNOWN','{}','pending',?,NULL,NULL,1,'testdev') "
                    "ON CONFLICT(path) DO UPDATE SET suite=excluded.suite, iter_name=excluded.iter_name, "
                    "feature_name=excluded.feature_name, case_name=excluded.case_name, source_commit=excluded.source_commit, "
                    "framework='UNKNOWN', evidence='{}', classified_by='pending', updated_at=excluded.updated_at",
                    (item["path"], item["suite"], item["iter_name"], item["feature_name"], item["case_name"], commit, stamp),
                )
    start_background(store)
    return {"commit": commit, "suite": suite, "total": total, "synced": len(paths), "limit": limit}


def _batch_sources(repo, rows):
    """Read multiple blobs with one git cat-file process to avoid per-file fetch overhead."""
    request = "".join(f"{row['source_commit']}:{row['path']}\n" for row in rows).encode()
    result = subprocess.run(["git", "cat-file", "--batch"], cwd=repo, input=request,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise IssueError("testdev_git_failed", result.stderr.decode("utf-8", "replace"), 502)
    data = result.stdout
    pos = 0
    values = []
    for _ in rows:
        newline = data.index(b"\n", pos)
        header = data[pos:newline].decode("utf-8", "replace").split()
        pos = newline + 1
        if len(header) < 3 or header[1] != "blob":
            values.append("")
            continue
        size = int(header[2])
        values.append(data[pos:pos + size].decode("utf-8", "replace"))
        pos += size + 1
    return values


def classify_pending(store, *, limit=None, batch_size=100, workers=32):
    """Classify pending test-dev cases synchronously in parallel batches."""
    repo = _repo_dir(store)
    processed = 0
    while limit is None or processed < limit:
        conn = store.reader()
        rows = conn.execute(
            "SELECT * FROM testdev_cases WHERE classified_by='pending' ORDER BY case_id LIMIT ?",
            (batch_size if limit is None else min(batch_size, limit - processed),),
        ).fetchall()
        if not rows:
            break

        try:
            sources = _batch_sources(repo, rows)
        except Exception:
            def read(row):
                try:
                    return _git(["show", f"{row['source_commit']}:{row['path']}"], cwd=repo)
                except Exception:
                    return None
            with ThreadPoolExecutor(max_workers=min(workers, len(rows))) as pool:
                sources = list(pool.map(read, rows))
        with store.write() as wc:
            for row, source in zip(rows, sources):
                if source is None:
                    framework, evidence = "UNKNOWN", {"reason": "source read failed"}
                    content_id = None
                else:
                    framework, evidence = classify_source(source, row["path"])
                    content_id = put_content(wc, source.encode("utf-8"))
                digest = hashlib.sha256((source or "").encode("utf-8")).hexdigest() if source is not None else row["content_sha256"]
                wc.execute(
                    "UPDATE testdev_cases SET content_id=COALESCE(?, content_id), base_content_id=COALESCE(?, base_content_id), "
                    "content_sha256=?, framework=?, evidence=?, classified_by='auto', updated_at=? "
                    "WHERE case_id=? AND classified_by='pending'",
                    (content_id, content_id, digest, framework, json.dumps(evidence, ensure_ascii=False), now_ms(), row["case_id"]),
                )
                processed += 1
        if len(rows) < batch_size:
            break
    return processed


_WORKERS = {}
_STATUS = {}
_WORKER_LOCK = threading.Lock()


def _worker_loop(store, key):
    try:
        while True:
            processed = classify_pending(store)
            status = status_info(store)
            _STATUS[key] = status
            if not processed or not status["pending"]:
                break
    except Exception as error:
        _STATUS[key] = dict(_STATUS.get(key, {}), running=False, last_error=str(error))
    finally:
        with _WORKER_LOCK:
            _WORKERS.pop(key, None)
        _STATUS.setdefault(key, {})["running"] = False


def status_info(store):
    conn = store.reader()
    total = conn.execute("SELECT COUNT(*) FROM testdev_cases WHERE source_type='testdev'").fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM testdev_cases WHERE classified_by='pending'").fetchone()[0]
    classified = total - pending
    with _WORKER_LOCK:
        running = bool(_WORKERS.get(str(store.dir)))
    return {"total": total, "classified": classified, "pending": pending, "running": running,
            "last_error": _STATUS.get(str(store.dir), {}).get("last_error")}


def start_background(store):
    key = str(store.dir)
    with _WORKER_LOCK:
        if key in _WORKERS and _WORKERS[key].is_alive():
            return status_info(store)
        thread = threading.Thread(target=_worker_loop, args=(store, key), name="testdev-classify", daemon=True)
        _WORKERS[key] = thread
        thread.start()
    return status_info(store)


def resume_background(store):
    status = status_info(store)
    if status["pending"] > 0 and not status["running"]:
        return start_background(store)
    return status


def _ensure_classified(store, rows):
    pending = [r for r in rows if r["classified_by"] == "pending"]
    if pending:
        classify_pending(store, limit=len(pending))


def _row(row):
    item = dict(row)
    if "evidence" in item and isinstance(item["evidence"], str):
        try:
            item["evidence"] = json.loads(item["evidence"])
        except ValueError:
            pass
    if item.get("source_type") == "imported":
        item["baseline_status"] = "imported"
    elif item.get("classified_by") == "pending" or item.get("content_id") is None:
        item["baseline_status"] = "pending"
    elif item.get("base_content_id") is not None and item.get("content_id") == item.get("base_content_id"):
        item["baseline_status"] = "same"
    else:
        item["baseline_status"] = "modified"
    return item


def list_cases(store, *, framework=None, q="", page=1, limit=100):
    if page < 1 or not 1 <= limit <= 500:
        raise IssueError("invalid", "invalid page or limit", 400)
    clauses, args = [], []
    if framework:
        if str(framework).strip().upper() == "UNKNOWN":
            clauses.append("framework='UNKNOWN' AND classified_by<>'pending'")
        else:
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


def _history(conn, case_id, action, actor, before, after):
    conn.execute(
        "INSERT INTO testdev_history(case_id, action, actor, before, after, at) VALUES(?,?,?,?,?,?)",
        (case_id, action, actor, before, after, now_ms()),
    )


def _source(conn, row):
    content_id = row["content_id"] if "content_id" in row.keys() else None
    if content_id is None:
        return ""
    value = get_content(conn, content_id)
    return value.decode("utf-8", "replace") if value is not None else ""


def get_case(store, case_id):
    conn = store.reader()
    row = conn.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
    if row is None:
        raise IssueError("not_found", "test-dev case not found", 404)
    if row["classified_by"] == "pending":
        _ensure_classified(store, [row])
        row = store.reader().execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
    item = _row(row)
    item["source"] = _source(store.reader(), row)
    return item


def edit_case(store, principal, case_id, source):
    principal.require_write()
    if not isinstance(source, str) or not source or len(source.encode("utf-8")) > 512 * 1024:
        raise IssueError("invalid", "source must be 1 byte..512 KiB", 400)
    with store.write() as conn:
        row = conn.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
        if row is None:
            raise IssueError("not_found", "test-dev case not found", 404)
        if row["classified_by"] == "pending":
            _ensure_classified(store, [row])
            row = conn.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
        before = _source(conn, row)
        framework, evidence = classify_source(source, row["path"])
        content_id = put_content(conn, source.encode("utf-8"))
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        conn.execute(
            "UPDATE testdev_cases SET content_id=?, content_sha256=?, framework=?, evidence=?, "
            "classified_by='auto', revision=revision+1, updated_at=? WHERE case_id=?",
            (content_id, digest, framework, json.dumps(evidence, ensure_ascii=False), now_ms(), case_id),
        )
        _history(conn, case_id, "页面修改", principal.user_id, before, source)
    return get_case(store, case_id)


def reset_cases(store, principal, *, case_ids=None, all_cases=False):
    principal.require_write()
    conn = store.write()
    with conn as c:
        if all_cases:
            rows = c.execute("SELECT * FROM testdev_cases ORDER BY case_id").fetchall()
        else:
            if not case_ids:
                raise IssueError("invalid", "case_ids is required", 400)
            rows = []
            for case_id in case_ids:
                row = c.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
                if row is not None:
                    rows.append(row)
        applied, skipped, items = 0, 0, []
        for row in rows:
            if row["source_type"] != "testdev" or row["base_content_id"] is None:
                skipped += 1
                items.append({"case_id": row["case_id"], "status": "skipped"})
                continue
            before = _source(c, row)
            base_id = row["base_content_id"]
            if base_id is None and row["source_commit"] and row["path"]:
                source_text = _git(["show", f"{row['source_commit']}:{row['path']}"], cwd=_repo_dir(store))
                base_id = put_content(c, source_text.encode("utf-8"))
            base = get_content(c, base_id) if base_id is not None else None
            source = base.decode("utf-8", "replace") if base is not None else before
            framework, evidence = classify_source(source, row["path"])
            digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
            c.execute(
                "UPDATE testdev_cases SET content_id=?, content_sha256=?, framework=?, evidence=?, "
                "classified_by='auto', revision=revision+1, updated_at=? WHERE case_id=?",
                (base_id, digest, framework, json.dumps(evidence, ensure_ascii=False), now_ms(), row["case_id"]),
            )
            _history(c, row["case_id"], "基线重置", principal.user_id, before, source)
            applied += 1
            items.append({"case_id": row["case_id"], "status": "applied"})
    return {"applied": applied, "skipped": skipped, "items": items}


def import_case(store, principal, *, name, source):
    principal.require_write()
    if not isinstance(name, str) or not name.lower().endswith(".py") or "/" in name or "\\" in name or len(name) > 200:
        raise IssueError("invalid", "name must be a .py filename", 400)
    if not isinstance(source, str) or not source or len(source.encode("utf-8")) > 512 * 1024:
        raise IssueError("invalid", "source must be 1 byte..512 KiB", 400)
    framework, evidence = classify_source(source)
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    with store.write() as conn:
        base_name = Path(name).stem
        existing = conn.execute("SELECT path FROM testdev_cases WHERE path LIKE ?", ("imported/%",)).fetchall()
        used = {row["path"] for row in existing}
        path = f"imported/{name}"
        suffix = 1
        while path in used:
            suffix += 1
            path = f"imported/{base_name}_{suffix}.py"
        content_id = put_content(conn, source.encode("utf-8"))
        cur = conn.execute(
            "INSERT INTO testdev_cases(path,suite,iter_name,feature_name,case_name,source_commit,content_sha256,"
            "framework,evidence,classified_by,updated_at,content_id,base_content_id,revision,source_type) "
            "VALUES(?, 'Imported','imported','imported',?, '', ?, ?, ?, 'auto', ?, ?, NULL, 1, 'imported')",
            (path, base_name, digest, framework, json.dumps(evidence, ensure_ascii=False), now_ms(), content_id),
        )
        case_id = cur.lastrowid
        _history(conn, case_id, "导入用例", principal.user_id, "—", source)
    return get_case(store, case_id)


def case_history(store, case_id):
    conn = store.reader()
    if conn.execute("SELECT 1 FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone() is None:
        raise IssueError("not_found", "test-dev case not found", 404)
    rows = conn.execute("SELECT * FROM testdev_history WHERE case_id=? ORDER BY history_id DESC", (case_id,)).fetchall()
    return {"case_id": case_id, "history": [dict(r) for r in rows]}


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


def create_run(store, principal, *, case_ids=None, frameworks=None, label=None,
               all_cases=False, framework=None, q=None, environments=None,
               run_kind="batch", source_run_ids=None):
    principal.require_write()
    if not all_cases and not case_ids:
        raise IssueError("invalid", "case_ids is required unless all_cases is true", 400)
    if not isinstance(environments, list) or not environments or not all(isinstance(x, str) and x for x in environments):
        raise IssueError("environment_required", "请选择执行环境（至少选择一个客户端）", 400)
    environments = list(dict.fromkeys(environments))[:50]
    overrides = {str(k): v for k, v in (frameworks or {}).items()}
    with store.write() as conn:
        rows = []
        unknown = []
        skipped_unknown = 0
        skipped_pending = 0
        if all_cases:
            clauses, args = ["source_type='testdev'"], []
            if framework:
                if str(framework).strip().upper() == "UNKNOWN":
                    raise IssueError("invalid", "全量批跑只能使用已识别为 TF/PyTorch 的用例", 400)
                wanted = _normalize(framework)
                if wanted:
                    clauses.append("framework=?")
                    args.append(wanted)
            if q:
                clauses.append("(path LIKE ? OR case_name LIKE ? OR feature_name LIKE ?)")
                args.extend([f"%{q}%"] * 3)
            candidates = conn.execute(
                "SELECT * FROM testdev_cases WHERE " + " AND ".join(clauses) + " ORDER BY case_id", args
            ).fetchall()
            for row in candidates:
                if row["classified_by"] == "pending":
                    skipped_pending += 1
                    continue
                if row["framework"] not in ("TF", "PyTorch"):
                    skipped_unknown += 1
                    continue
                rows.append((row, row["framework"]))
        else:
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
            "INSERT INTO testdev_runs(status, created_by, created_at, label, environments, run_kind, source_run_ids) "
            "VALUES('pending', ?, ?, ?, ?, ?, ?)",
            (principal.user_id, stamp, (label or "").strip()[:80] or None, json.dumps(environments, ensure_ascii=False),
             run_kind if run_kind in ("batch", "retest") else "batch",
             json.dumps(source_run_ids) if source_run_ids else None),
        )
        run_id = cur.lastrowid
        tasks = [
            (run_id, row["case_id"], row["path"], row["source_commit"], chosen, stamp)
            for row, chosen in rows
        ]
        if tasks:
            conn.executemany(
                "INSERT INTO testdev_tasks(run_id,case_id,case_path,source_commit,framework,status,created_at) "
                "VALUES(?,?,?,?,?,'pending',?)", tasks
            )
        else:
            conn.execute("UPDATE testdev_runs SET status='done', finished_at=? WHERE run_id=?", (stamp, run_id))
    result = get_run(store, run_id, page=1, limit=min(100, max(1, len(rows))))
    result["skipped_unknown"] = skipped_unknown
    result["skipped_pending"] = skipped_pending
    result["task_count"] = len(rows)
    return result


def retest_runs(store, principal, *, run_ids=None, environments=None, label=None, request_key=None):
    principal.require_write()
    if not isinstance(run_ids, list) or not 1 <= len(run_ids) <= 200 \
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in run_ids):
        raise IssueError("invalid", "run_ids must list 1..200 run ids", 400)
    run_ids = list(dict.fromkeys(run_ids))
    if not isinstance(environments, list) or not environments or not all(isinstance(x, str) and x for x in environments):
        raise IssueError("invalid", "environments must be a nonempty list", 400)
    conn = store.reader()
    marks = ','.join('?' for _ in run_ids)
    runs = conn.execute(f"SELECT run_id, created_by, environments FROM testdev_runs WHERE run_id IN ({marks})", run_ids).fetchall()
    if len(runs) != len(run_ids):
        raise IssueError("not_found", "unknown run in selection", 404)
    if principal.role != "admin" and any(row["created_by"] != principal.user_id for row in runs):
        raise IssueError("forbidden", "cannot retest another user's run", 403)
    required_arches = set()
    for run in runs:
        envs = []
        if run["environments"]:
            try:
                envs = json.loads(run["environments"])
            except ValueError:
                envs = []
        required_arches.update(_run_npu_arches(conn, run["run_id"], envs))
    if len(required_arches) > 1:
        raise IssueError("invalid", "所选批跑记录的执行芯片型号不一致，无法一起复测", 400)
    env_marks = ','.join('?' for _ in environments)
    selected_clients = conn.execute(
        f"SELECT machine_id, npu_arch FROM clients WHERE deleted_at IS NULL AND machine_id IN ({env_marks})", environments
    ).fetchall()
    if len(selected_clients) != len(set(environments)):
        raise IssueError("not_found", "unknown environment in selection", 404)
    env_arches = {row["npu_arch"] for row in selected_clients if row["npu_arch"]}
    if len(env_arches) > 1:
        raise IssueError("invalid", "不能同时选择不同芯片版本的环境", 400)
    if required_arches and env_arches and env_arches != required_arches:
        raise IssueError("invalid", "复测环境芯片型号必须与原始批跑一致", 400)
    tasks = conn.execute(
        f"SELECT DISTINCT case_id, framework FROM testdev_tasks WHERE run_id IN ({marks}) ORDER BY case_id",
        run_ids,
    ).fetchall()
    case_ids = []
    frameworks = {}
    for task in tasks:
        case_ids.append(task["case_id"])
        if task["framework"] in ("TF", "PyTorch"):
            frameworks[str(task["case_id"])] = task["framework"]
    if not case_ids:
        raise IssueError("invalid", "所选批跑记录没有可复测的用例", 400)
    return create_run(store, principal, case_ids=case_ids, frameworks=frameworks,
                      label=label, environments=environments, run_kind="retest", source_run_ids=run_ids)


def _run_npu_arches(conn, run_id, environments):
    return [row[0] for row in conn.execute(
        "SELECT DISTINCT npu_arch FROM clients WHERE npu_arch IS NOT NULL AND npu_arch<>'' "
        "AND (machine_id IN (SELECT value FROM json_each(?)) "
        "OR machine_id IN (SELECT DISTINCT claimed_by FROM testdev_tasks WHERE run_id=? AND claimed_by IS NOT NULL)) "
        "ORDER BY npu_arch", (json.dumps(environments or []), run_id))]


def _environment_stats(conn, run_id, environments):
    rows = conn.execute(
        "SELECT claimed_by AS environment, COUNT(DISTINCT case_id) AS case_count, COUNT(*) AS execution_count, "
        "COALESCE(SUM(CASE WHEN status='done' AND result='pass' THEN 1 ELSE 0 END),0) AS success_count, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' THEN 1 ELSE 0 END),0) AS fail_count "
        "FROM testdev_tasks WHERE run_id=? AND claimed_by IS NOT NULL AND claimed_by<>'' GROUP BY claimed_by",
        (run_id,),
    ).fetchall()
    by_env = {row["environment"]: dict(row) for row in rows}
    names = list(environments or []) + [key for key in by_env if key not in (environments or [])]
    result = []
    for name in dict.fromkeys(names):
        stats = by_env.get(name) or {"case_count": 0, "execution_count": 0, "success_count": 0, "fail_count": 0}
        snapshot = conn.execute(
            "SELECT env_versions, env_afx_version, env_npu_arch FROM testdev_tasks "
            "WHERE run_id=? AND claimed_by=? AND (env_versions IS NOT NULL OR env_afx_version IS NOT NULL OR env_npu_arch IS NOT NULL) "
            "ORDER BY task_id DESC LIMIT 1", (run_id, name)).fetchone()
        client = conn.execute(
            "SELECT display_name, hostname, npu_arch, afx_version, backend_versions FROM clients "
            "WHERE machine_id=? ORDER BY client_id DESC LIMIT 1", (name,)).fetchone()
        versions = {}
        raw_versions = snapshot["env_versions"] if snapshot and snapshot["env_versions"] else (client["backend_versions"] if client else None)
        if raw_versions:
            try:
                versions = json.loads(raw_versions)
                if isinstance(versions, str):
                    versions = json.loads(versions)
            except ValueError:
                versions = {}
        if not isinstance(versions, dict):
            versions = {}
        afx_version = (snapshot["env_afx_version"] if snapshot and snapshot["env_afx_version"] else None) or (client["afx_version"] if client else None)
        npu_arch = (snapshot["env_npu_arch"] if snapshot and snapshot["env_npu_arch"] else None) or (client["npu_arch"] if client else None)
        result.append({
            "environment": name,
            "display_name": (client["display_name"] or client["hostname"]) if client else name,
            "npu_arch": npu_arch,
            "afx_version": afx_version,
            "backend_versions": versions,
            "case_count": stats["case_count"],
            "execution_count": stats["execution_count"],
            "success_count": stats["success_count"],
            "fail_count": stats["fail_count"],
            "function_fail_count": stats["fail_count"],
            "accuracy_fail_count": 0,
            "performance_fail_count": 0,
        })
    return result


def stop_run(store, principal, run_id):
    principal.require_write()
    with store.write() as conn:
        run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise IssueError("not_found", "test-dev run not found", 404)
        if principal.role != "admin" and run["created_by"] != principal.user_id:
            raise IssueError("forbidden", "cannot stop another user's run", 403)
        stamp = now_ms()
        cancelled = conn.execute(
            "UPDATE testdev_tasks SET status='cancelled', result='cancelled', finished_at=COALESCE(finished_at, ?) "
            "WHERE run_id=? AND status IN ('pending','claimed')", (stamp, run_id)).rowcount
        if run["status"] not in ("done", "cancelled"):
            conn.execute("UPDATE testdev_runs SET status='cancelled', finished_at=? WHERE run_id=?", (stamp, run_id))
    return dict(get_run(store, run_id, page=1, limit=1, principal=principal), cancelled=cancelled)


def resume_run(store, principal, run_id):
    principal.require_write()
    with store.write() as conn:
        run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise IssueError("not_found", "test-dev run not found", 404)
        if principal.role != "admin" and run["created_by"] != principal.user_id:
            raise IssueError("forbidden", "cannot resume another user's run", 403)
        count = conn.execute(
            "UPDATE testdev_tasks SET status='pending', result=NULL, log=NULL, claimed_by=NULL, "
            "lease_expires_at=NULL, finished_at=NULL, env_versions=NULL, env_afx_version=NULL, env_npu_arch=NULL "
            "WHERE run_id=? AND status='cancelled'", (run_id,)).rowcount
        if count == 0:
            raise IssueError("invalid", "没有可继续的用例", 400)
        conn.execute("UPDATE testdev_runs SET status='pending', finished_at=NULL WHERE run_id=?", (run_id,))
    return dict(get_run(store, run_id, page=1, limit=1, principal=principal), resumed=count)


def task_status(store, task_id, principal=None):
    conn = store.reader()
    row = conn.execute(
        "SELECT t.task_id,t.status,t.result,t.run_id,r.status AS run_status "
        "FROM testdev_tasks t JOIN testdev_runs r ON r.run_id=t.run_id WHERE t.task_id=?", (task_id,)).fetchone()
    if row is None:
        raise IssueError("not_found", "test-dev task not found", 404)
    return dict(row)


def get_run(store, run_id, *, page=1, limit=200, principal=None):
    page = max(1, int(page))
    limit = max(1, min(int(limit), 500))
    conn = store.reader()
    run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()
    if run is None:
        raise IssueError("not_found", "test-dev run not found", 404)
    if principal is not None and principal.role != "admin" and run["created_by"] != principal.user_id:
        raise IssueError("not_found", "test-dev run not found", 404)
    total = conn.execute("SELECT COUNT(*) FROM testdev_tasks WHERE run_id=?", (run_id,)).fetchone()[0]
    counts = conn.execute(
        "SELECT "
        "COALESCE(SUM(CASE WHEN status='done' AND result='pass' THEN 1 ELSE 0 END), 0) AS passed, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' THEN 1 ELSE 0 END), 0) AS failed, "
        "COALESCE(SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END), 0) AS cancelled, "
        "COALESCE(SUM(CASE WHEN status IN ('pending','claimed') THEN 1 ELSE 0 END), 0) AS pending "
        "FROM testdev_tasks WHERE run_id=?", (run_id,)
    ).fetchone()
    offset = (page - 1) * limit
    tasks = conn.execute(
        "SELECT * FROM testdev_tasks WHERE run_id=? ORDER BY task_id LIMIT ? OFFSET ?",
        (run_id, limit, offset),
    ).fetchall()
    run_data = dict(run)
    if isinstance(run_data.get("environments"), str):
        try:
            run_data["environments"] = json.loads(run_data["environments"])
        except ValueError:
            run_data["environments"] = []
    if isinstance(run_data.get("source_run_ids"), str):
        try:
            run_data["source_run_ids"] = json.loads(run_data["source_run_ids"])
        except ValueError:
            run_data["source_run_ids"] = []
    passed, failed, pending = counts["passed"], counts["failed"], counts["pending"]
    run_data["environment_stats"] = _environment_stats(conn, run_id, run_data.get("environments"))
    run_data["npu_arches"] = _run_npu_arches(conn, run_id, run_data.get("environments"))
    return {"run": run_data, "tasks": [dict(t) for t in tasks], "task_total": total,
            "passed": passed, "failed": failed, "pending": pending, "cancelled": counts["cancelled"],
            "completed": passed + failed,
            "page": page, "limit": limit}


def list_runs(store, principal, limit=50, scope="mine", run_kind="batch"):
    clauses, args = [], []
    if run_kind in ("batch", "retest"):
        clauses.append("r.run_kind=?")
        args.append(run_kind)
    if not (scope == "all" and principal.role == "admin"):
        clauses.append("r.created_by=?")
        args.append(principal.user_id)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    rows = store.reader().execute(
        "SELECT r.*, COUNT(t.task_id) AS task_total, "
        "COALESCE(SUM(CASE WHEN t.status='done' AND t.result='pass' THEN 1 ELSE 0 END), 0) AS passed, "
        "COALESCE(SUM(CASE WHEN t.status='done' AND t.result<>'pass' THEN 1 ELSE 0 END), 0) AS failed, "
        "COALESCE(SUM(CASE WHEN t.status<>'done' THEN 1 ELSE 0 END), 0) AS pending "
        "FROM testdev_runs r LEFT JOIN testdev_tasks t ON t.run_id=r.run_id" + where +
        " GROUP BY r.run_id ORDER BY r.run_id DESC LIMIT ?", (*args, limit)
    ).fetchall()
    runs = []
    conn = store.reader()
    for row in rows:
        item = dict(row)
        if isinstance(item.get("environments"), str):
            try:
                item["environments"] = json.loads(item["environments"])
            except ValueError:
                item["environments"] = []
        if isinstance(item.get("source_run_ids"), str):
            try:
                item["source_run_ids"] = json.loads(item["source_run_ids"])
            except ValueError:
                item["source_run_ids"] = []
        item["environment_stats"] = _environment_stats(conn, item["run_id"], item.get("environments"))
        item["npu_arches"] = _run_npu_arches(conn, item["run_id"], item.get("environments"))
        runs.append(item)
    return {"runs": runs}


def list_task_records(store, principal, *, scope="mine", page=1, limit=100):
    page = max(1, int(page))
    limit = max(1, min(int(limit), 500))
    clauses, args = [], []
    if not (scope == "all" and principal.role == "admin"):
        clauses.append("r.created_by=?")
        args.append(principal.user_id)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    conn = store.reader()
    total = conn.execute(
        "SELECT COUNT(*) FROM testdev_tasks t JOIN testdev_runs r ON r.run_id=t.run_id" + where, args
    ).fetchone()[0]
    offset = (page - 1) * limit
    rows = conn.execute(
        "SELECT t.*, r.label AS run_label, r.created_at AS run_created_at, r.created_by, r.status AS run_status "
        "FROM testdev_tasks t JOIN testdev_runs r ON r.run_id=t.run_id" + where +
        " ORDER BY t.task_id DESC LIMIT ? OFFSET ?", (*args, limit, offset)
    ).fetchall()
    return {"total": total, "page": page, "limit": limit, "cases": [dict(r) for r in rows]}


_BUNDLE_CACHE = {}
_BUNDLE_LOCK = threading.Lock()


def task_bundle(store, task_id):
    conn = store.reader()
    task = conn.execute(
        "SELECT t.*, c.suite, c.iter_name, c.feature_name, c.case_name FROM testdev_tasks t "
        "JOIN testdev_cases c ON c.case_id=t.case_id WHERE t.task_id=?", (task_id,)
    ).fetchone()
    if task is None:
        raise IssueError("not_found", "test-dev task not found", 404)
    commit, suite, case_path = task["source_commit"], task["suite"], task["case_path"]
    key = (str(store.dir), commit, suite)
    with _BUNDLE_LOCK:
        shared = _BUNDLE_CACHE.get(key)
    repo = _repo_dir(store)
    if shared is None:
        base = ["smoke-testing/cann-ge/libs", "smoke-testing/cann-ge/config", "smoke-testing/cann-ge/xfusion_fmk.py", "smoke-testing/cann-ge/xfusion_fmk.sh"]
        names = _git(["ls-tree", "-r", "--name-only", commit, "--", *base], cwd=repo).splitlines()
        from concurrent.futures import ThreadPoolExecutor

        def read(path):
            try:
                return path, _git(["show", f"{commit}:{path}"], cwd=repo)
            except Exception:
                return path, None

        with ThreadPoolExecutor(max_workers=min(32, max(1, len(names)))) as pool:
            shared = {path: content for path, content in pool.map(read, names) if content is not None}
        with _BUNDLE_LOCK:
            _BUNDLE_CACHE[key] = shared
    case_source = _git(["show", f"{commit}:{case_path}"], cwd=repo)
    files = dict(shared)
    files[case_path] = case_source
    return {"commit": commit, "suite": suite, "files": files}


def claim_tasks(store, principal, *, machine_id, limit=10, versions=None):
    principal.require_write()
    if not isinstance(machine_id, str) or not machine_id:
        raise IssueError("invalid", "machine_id is required", 400)
    if versions is not None and (not isinstance(versions, dict) or len(versions) > 32
            or not all(isinstance(k, str) and len(k) <= 64 and (v is None or isinstance(v, str) and len(v) <= 256)
                       for k, v in versions.items())):
        raise IssueError("invalid", "versions must map component to version string", 400)
    limit = max(1, min(int(limit), 50))
    stamp = now_ms()
    with store.write() as conn:
        rows = conn.execute(
            "SELECT t.*, c.suite, c.iter_name, c.feature_name, c.case_name FROM testdev_tasks t "
            "JOIN testdev_cases c ON c.case_id=t.case_id JOIN testdev_runs r ON r.run_id=t.run_id "
            "WHERE t.status='pending' AND (r.environments IS NULL OR r.environments='' OR "
            "EXISTS (SELECT 1 FROM json_each(r.environments) WHERE value=?)) ORDER BY t.task_id LIMIT ?",
            (machine_id, limit),
        ).fetchall()
        client = conn.execute(
            "SELECT npu_arch, afx_version, backend_versions FROM clients WHERE machine_id=? ORDER BY client_id DESC LIMIT 1",
            (machine_id,),
        ).fetchone()
        merged_versions = {}
        if client and client["backend_versions"]:
            try:
                merged_versions.update(json.loads(client["backend_versions"]))
            except (TypeError, ValueError):
                pass
        if versions:
            merged_versions.update({k: v for k, v in versions.items() if v is not None})
        tasks = []
        for row in rows:
            conn.execute(
                "UPDATE testdev_tasks SET status='claimed', claimed_by=?, lease_expires_at=?, "
                "env_versions=?, env_afx_version=?, env_npu_arch=? WHERE task_id=?",
                (machine_id, stamp + 3600_000,
                 json.dumps(merged_versions) if merged_versions else None,
                 client["afx_version"] if client else None,
                 client["npu_arch"] if client else None,
                 row["task_id"]),
            )
            conn.execute("UPDATE testdev_runs SET status='running' WHERE run_id=? AND status='pending'", (row["run_id"],))
            task = dict(row)
            task["status"] = "claimed"
            task["claimed_by"] = machine_id
            tasks.append(task)
    return {"tasks": tasks}


def _failure_summary(log):
    for line in reversed((log or "").splitlines()):
        text = line.strip()
        if text and ("Error" in text or "Exception" in text or "Failed" in text or "fail" in text.lower()):
            return text[:500]
    return "testdev case failed"


def _record_execution(store, principal, task_id):
    conn = store.reader()
    task = conn.execute(
        "SELECT t.*, c.suite, c.iter_name, c.feature_name, c.case_name, c.path, c.content_sha256, c.revision "
        "FROM testdev_tasks t JOIN testdev_cases c ON c.case_id=t.case_id WHERE t.task_id=?", (task_id,)
    ).fetchone()
    if task is None:
        return
    client = conn.execute(
        "SELECT hostname, npu_arch, afx_version FROM clients WHERE machine_id=? ORDER BY client_id DESC LIMIT 1",
        (task["claimed_by"] or "",),
    ).fetchone()
    machine_id = task["claimed_by"] or "testdev"
    fingerprint = task["content_sha256"] if len(task["content_sha256"] or "") == 64 else hashlib.sha256(task["path"].encode()).hexdigest()
    passed = task["result"] == "pass"
    log = (task["log"] or "")[-200000:]
    body = {
        "protocol_version": 1,
        "request_key": f"testdev-task-{task_id}-{task['result']}",
        "client": {
            "machine_id": machine_id,
            "hostname": client["hostname"] if client else None,
            "npu_arch": client["npu_arch"] if client else "",
            "afx_version": client["afx_version"] if client else None,
        },
        "run": {"run_uuid": f"testdev-run-{task['run_id']}-{machine_id[:24]}", "kind": "import"},
        "items": [{
            "exec_uuid": f"testdev-{task_id}",
            "case": {
                "case_key": f"M:testdev:{task['case_id']}",
                "case_source": "model",
                "graph_fingerprint": fingerprint,
                "is_dynamic": False,
                "shape_count": 1,
                "external_ref": task["path"][:512],
                "features": {"op_category": ["TestDev"]},
                "op_types": ["testdev"],
                "dtypes": [],
            },
            "backend": "af-legacy",
            "npu_arch": client["npu_arch"] if client else "",
            "env": {},
            "function_status": "pass" if passed else "runtime_fail",
            "fail_stage": None if passed else "runtime",
            "accuracy_status": "pass" if passed else None,
            "accuracy_ref": "cpu" if passed else None,
            "e2e_ns": 0,
            "compile_ns": 0,
            "kernel_ns": 0,
            "log_summary": "pass" if passed else _failure_summary(log),
            "log": log or None,
            "created_at": now_ms(),
            "capture_version": 1,
        }],
    }
    from autofusex.server.ingest import Ingestor
    Ingestor(store).upload(principal, body, json.dumps(body, ensure_ascii=False).encode("utf-8"))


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
        if row["status"] == "cancelled":
            conn.execute("UPDATE testdev_tasks SET log=? WHERE task_id=?", (log, task_id))
            return get_run(store, row["run_id"], page=1, limit=1, principal=principal)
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
    try:
        _record_execution(store, principal, task_id)
    except Exception:
        pass
    return get_run(store, row["run_id"])
