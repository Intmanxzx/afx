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
DEFAULT_SUITE = "AutoFuse"
CASE_SUITE_PREFIX = "smoke-testing/cann-ge/feature/AutoFuse/"
CASE_PATH = re.compile(
    r"^smoke-testing/cann-ge/feature/([^/]+)/(.+)\.py$"
)
TASK_LEASE_MS = 5 * 60_000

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
    text = str(path or "")
    if CASE_PATH.match(text):
        lower = text.lower()
        name = Path(text).name.lower()
        if ("_torch" in name or "_inductor" in name or "inductor" in lower
                or name.startswith("torch_")):
            return "PyTorch", {"rule": "filename", "reason": "filename/path indicates PyTorch/Inductor"}
        return "TF", {"rule": "filename", "reason": "filename does not contain _torch/_inductor"}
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
        case_suite, relative = match.groups()
        parts = relative.split("/")
        if len(parts) < 3:
            continue
        case_name = parts[-1]
        if case_name == "__init__":
            continue
        if suite and case_suite != suite:
            continue
        feature_name = parts[-2]
        iter_name = "/".join(parts[:-2]) or feature_name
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
        existing_rows = conn.execute(
            "SELECT case_id, path, classified_by, revision, source_commit, source_type FROM testdev_cases"
        ).fetchall()
        existing = {row["path"]: row for row in existing_rows}
        current_paths = {item["path"] for item in paths}
        for item in paths:
            current = existing.get(item["path"])
            if current is not None and current["source_commit"] == commit:
                continue
            if current and (current["classified_by"] == "manual" or current["revision"] > 1):
                conn.execute(
                    "UPDATE testdev_cases SET suite=?, iter_name=?, feature_name=?, case_name=?, "
                    "source_commit=?, updated_at=? WHERE path=?",
                    (item["suite"], item["iter_name"], item["feature_name"], item["case_name"],
                     commit, stamp, item["path"]),
                )
            else:
                framework, evidence = classify_source("", item["path"])
                conn.execute(
                    "INSERT INTO testdev_cases(path,suite,iter_name,feature_name,case_name,source_commit,"
                    "content_sha256,framework,evidence,classified_by,updated_at,content_id,base_content_id,revision,source_type) "
                    "VALUES(?,?,?,?,?,?,'',?,?,'auto',?,NULL,NULL,1,'testdev') "
                    "ON CONFLICT(path) DO UPDATE SET suite=excluded.suite, iter_name=excluded.iter_name, "
                    "feature_name=excluded.feature_name, case_name=excluded.case_name, source_commit=excluded.source_commit, "
                    "framework=excluded.framework, evidence=excluded.evidence, classified_by='auto', "
                    "content_id=NULL, base_content_id=NULL, content_sha256='', updated_at=excluded.updated_at",
                    (item["path"], item["suite"], item["iter_name"], item["feature_name"], item["case_name"], commit,
                     framework, json.dumps(evidence, ensure_ascii=False), stamp),
                )
        if limit is None or limit <= 0:
            referenced = {row[0] for row in conn.execute("SELECT DISTINCT case_id FROM testdev_tasks")}
            referenced.update(row[0] for row in conn.execute("SELECT DISTINCT testdev_case_id FROM mainline_tasks"))
            referenced.update(row[0] for row in conn.execute("SELECT DISTINCT testdev_case_id FROM mainline_issue_cases"))
            stale = [row for row in existing_rows
                     if row["path"] not in current_paths and row["source_type"] == "testdev"
                     and row["classified_by"] != "manual" and row["revision"] <= 1]
            archived = [row["case_id"] for row in stale if row["case_id"] in referenced]
            remove = [row["case_id"] for row in stale if row["case_id"] not in referenced]
            for offset in range(0, len(archived), 500):
                batch = archived[offset:offset + 500]
                marks = ",".join("?" for _ in batch)
                conn.execute(f"UPDATE testdev_cases SET source_type='archived', updated_at=? WHERE case_id IN ({marks})",
                             (stamp, *batch))
            for offset in range(0, len(remove), 500):
                batch = remove[offset:offset + 500]
                marks = ",".join("?" for _ in batch)
                conn.execute(f"DELETE FROM testdev_cases WHERE case_id IN ({marks})", batch)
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


def classify_pending(store, *, limit=None, batch_size=200, workers=32):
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

        fast = {row["case_id"] for row in rows
                if CASE_PATH.match(row["path"] or "") and (row["path"] or "").startswith(CASE_SUITE_PREFIX)}
        slow_rows = [row for row in rows if row["case_id"] not in fast]
        sources = {}
        if slow_rows:
            try:
                loaded = _batch_sources(repo, slow_rows)
            except Exception:
                def read(row):
                    try:
                        return _git(["show", f"{row['source_commit']}:{row['path']}"], cwd=repo)
                    except Exception:
                        return None
                with ThreadPoolExecutor(max_workers=min(workers, len(slow_rows))) as pool:
                    loaded = list(pool.map(read, slow_rows))
            sources = {row["case_id"]: source for row, source in zip(slow_rows, loaded)}
        with store.write() as wc:
            for row in rows:
                if row["case_id"] in fast:
                    framework, evidence = classify_source("", row["path"])
                    wc.execute(
                        "UPDATE testdev_cases SET framework=?, evidence=?, classified_by='auto', updated_at=? "
                        "WHERE case_id=? AND classified_by='pending'",
                        (framework, json.dumps(evidence, ensure_ascii=False), now_ms(), row["case_id"]),
                    )
                    processed += 1
                    continue
                source = sources.get(row["case_id"])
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
        existing = _WORKERS.get(key)
        if existing is None or not existing.is_alive():
            thread = threading.Thread(target=_worker_loop, args=(store, key), name="testdev-classify", daemon=True)
            _WORKERS[key] = thread
            thread.start()
    # status_info acquires _WORKER_LOCK, so never call it while holding the lock.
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


def _load_baseline_source(conn, store, row):
    if row["content_id"] is not None or row["source_type"] != "testdev" or not row["source_commit"] or not row["path"]:
        return row
    source = _git(["show", f"{row['source_commit']}:{row['path']}"], cwd=_repo_dir(store))
    encoded = source.encode("utf-8")
    content_id = put_content(conn, encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    conn.execute(
        "UPDATE testdev_cases SET content_id=?, base_content_id=?, content_sha256=COALESCE(NULLIF(content_sha256,''), ?), updated_at=? WHERE case_id=?",
        (content_id, content_id, digest, now_ms(), row["case_id"]),
    )
    return conn.execute("SELECT * FROM testdev_cases WHERE case_id=?", (row["case_id"],)).fetchone()


def _row(row):
    item = dict(row)
    if "evidence" in item and isinstance(item["evidence"], str):
        try:
            item["evidence"] = json.loads(item["evidence"])
        except ValueError:
            pass
    if item.get("source_type") == "imported":
        item["baseline_status"] = "imported"
    elif item.get("classified_by") == "pending":
        item["baseline_status"] = "pending"
    elif item.get("content_id") is None:
        item["baseline_status"] = "same"
    elif item.get("base_content_id") is not None and item.get("content_id") == item.get("base_content_id"):
        item["baseline_status"] = "same"
    else:
        item["baseline_status"] = "modified"
    return item


def _repo_consistency_clause(value):
    if not value:
        return None
    parts = [str(v).strip().lower() for v in str(value).split(",") if str(v).strip()]
    if not parts:
        return None
    if not set(parts) <= {"yes", "no"}:
        raise IssueError("invalid", "invalid repo_consistent value", 400)
    if "yes" in parts and "no" in parts:
        return None
    same = ("(source_type='testdev' AND classified_by<>'pending' AND content_id IS NOT NULL "
            "AND base_content_id IS NOT NULL AND content_id=base_content_id)")
    return same if "yes" in parts else f"NOT {same}"


def _directory_filter(directory):
    tokens = [token for token in re.split(r"[/\s]+", str(directory or "").strip()) if token][:8]
    clauses, args = [], []
    for token in tokens:
        pattern = "%" + token.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        clauses.append("(lower(suite) LIKE ? ESCAPE '\\' OR lower(iter_name) LIKE ? ESCAPE '\\' "
                       "OR lower(feature_name) LIKE ? ESCAPE '\\' OR lower(path) LIKE ? ESCAPE '\\')")
        args.extend([pattern] * 4)
    return clauses, args


def list_cases(store, *, framework=None, q="", directory=None, repo_consistent=None, page=1, limit=100):
    if page < 1 or not 1 <= limit <= 500:
        raise IssueError("invalid", "invalid page or limit", 400)
    clauses, args = ["(source_type='imported' OR (source_type='testdev' AND path LIKE ?))"], [CASE_SUITE_PREFIX + "%"]
    if framework:
        parts = [str(value).strip() for value in str(framework).split(",") if str(value).strip()]
        wants_unknown = any(value.upper() == "UNKNOWN" for value in parts)
        wanted = []
        for value in parts:
            if value.upper() == "UNKNOWN":
                continue
            normalized = _normalize(value)
            if normalized and normalized not in wanted:
                wanted.append(normalized)
        framework_clauses, framework_args = [], []
        if wanted:
            framework_clauses.append("framework IN (" + ",".join("?" for _ in wanted) + ")")
            framework_args.extend(wanted)
        if wants_unknown:
            framework_clauses.append("(framework='UNKNOWN' AND classified_by<>'pending')")
        if framework_clauses:
            clauses.append("(" + " OR ".join(framework_clauses) + ")")
            args.extend(framework_args)
    if q:
        clauses.append("(path LIKE ? OR case_name LIKE ? OR feature_name LIKE ?)")
        args.extend([f"%{q}%"] * 3)
    repo_clause = _repo_consistency_clause(repo_consistent)
    if repo_clause:
        clauses.append(repo_clause)
    directory_clauses, directory_args = _directory_filter(directory)
    clauses.extend(directory_clauses)
    args.extend(directory_args)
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
    if row["content_id"] is None and row["source_type"] == "testdev":
        try:
            with store.write() as conn:
                row = _load_baseline_source(conn, store, row)
        except Exception:
            pass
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
        row = _load_baseline_source(conn, store, row)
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
            # Only rewrite cases that differ from their repository baseline or were
            # manually classified; re-writing 100k unchanged rows blocks the writer
            # and builds an unbounded response.
            skipped = c.execute(
                "SELECT COUNT(*) FROM testdev_cases WHERE source_type<>'testdev'"
            ).fetchone()[0]
            rows = c.execute(
                "SELECT * FROM testdev_cases WHERE source_type='testdev' AND base_content_id IS NOT NULL "
                "AND content_id IS NOT NULL AND classified_by<>'pending' "
                "AND (content_id<>base_content_id OR classified_by='manual') "
                "ORDER BY case_id"
            ).fetchall()
            items = []
        else:
            if not case_ids:
                raise IssueError("invalid", "case_ids is required", 400)
            rows = []
            for case_id in case_ids:
                row = c.execute("SELECT * FROM testdev_cases WHERE case_id=?", (case_id,)).fetchone()
                if row is not None:
                    rows.append(row)
            skipped, items = 0, []
        applied = 0
        for row in rows:
            if row["source_type"] != "testdev":
                skipped += 1
                if not all_cases:
                    items.append({"case_id": row["case_id"], "status": "skipped"})
                continue
            before = _source(c, row)
            base_id = row["base_content_id"]
            if base_id is None and row["source_commit"] and row["path"]:
                source_text = _git(["show", f"{row['source_commit']}:{row['path']}"], cwd=_repo_dir(store))
                base_id = put_content(c, source_text.encode("utf-8"))
                c.execute("UPDATE testdev_cases SET base_content_id=? WHERE case_id=?", (base_id, row["case_id"]))
            if base_id is None:
                skipped += 1
                if not all_cases:
                    items.append({"case_id": row["case_id"], "status": "skipped"})
                continue
            base = get_content(c, base_id)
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
            if not all_cases:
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


def _environment_unavailable(conn, machine_id):
    row = conn.execute(
        "SELECT display_name,last_heartbeat_at,target_afx_version,update_status,workload_states,agent_capability "
        "FROM clients WHERE machine_id=? AND deleted_at IS NULL ORDER BY client_id DESC LIMIT 1",
        (machine_id,),
    ).fetchone()
    if row is None:
        return "环境不存在"
    name = row["display_name"] or machine_id
    if not row["last_heartbeat_at"] or now_ms() - row["last_heartbeat_at"] > 5 * 60_000:
        return f"执行环境不可用：{name}（离线）"
    if row["target_afx_version"]:
        return f"执行环境不可用：{name}（客户端需要升级或正在升级）"
    try:
        update = json.loads(row["update_status"] or "{}")
    except (TypeError, ValueError):
        update = {}
    if update.get("state") in {"queued", "running", "activating"} or update.get("phase") in {"stopping", "upgrading"}:
        return f"执行环境不可用：{name}（客户端正在升级）"
    from autofusex.server.agent_analysis import task_block_reason
    blocked = task_block_reason(row["agent_capability"])
    if blocked:
        return f"执行环境不可用：{name}（Agent 状态异常：{blocked}，禁止执行任务）"
    return None


def _default_run_label(kind: str, stamp: int, task_count: int, source_run_ids=None) -> str:
    value = f"{kind}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(stamp / 1000))}-{task_count}例"
    if kind == "复测" and source_run_ids:
        value += "-来源#" + ",".join(str(item) for item in source_run_ids[:3])
    return value[:80]


def create_run(store, principal, *, case_ids=None, case_names=None, frameworks=None, label=None,
               all_cases=False, framework=None, q=None, directory=None, repo_consistent=None, environments=None,
               run_kind="batch", source_run_ids=None):
    principal.require_write()
    selectors = int(bool(all_cases)) + int(bool(case_ids)) + int(case_names is not None)
    if selectors == 0:
        raise IssueError("invalid", "case_ids, case_names or all_cases is required", 400)
    if selectors > 1:
        raise IssueError("invalid", "choose one of case_ids, case_names or all_cases", 400)
    if case_names is not None:
        if (not isinstance(case_names, list) or not 1 <= len(case_names) <= 500
                or any(not isinstance(name, str) or not name.strip() or len(name) > 256 for name in case_names)):
            raise IssueError("invalid", "case_names must list 1..500 non-empty strings", 400)
        cleaned = []
        for name in case_names:
            value = name.strip()
            if value.lower().endswith(".py"):
                value = value[:-3]
            if value:
                cleaned.append(value)
        case_names = list(dict.fromkeys(cleaned))
        if not case_names:
            raise IssueError("invalid", "case_names must list 1..500 non-empty strings", 400)
    if not isinstance(environments, list) or not environments or not all(isinstance(x, str) and x for x in environments):
        raise IssueError("environment_required", "请选择执行环境（至少选择一个客户端）", 400)
    environments = list(dict.fromkeys(environments))[:50]
    overrides = {str(k): v for k, v in (frameworks or {}).items()}
    with store.write() as conn:
        for machine_id in environments:
            reason = _environment_unavailable(conn, machine_id)
            if reason:
                raise IssueError("environment_unavailable", reason, 409)
        rows = []
        unknown = []
        skipped_unknown = 0
        skipped_pending = 0
        if all_cases:
            clauses, args = ["source_type='testdev'", "path LIKE ?"], [CASE_SUITE_PREFIX + "%"]
            if framework:
                parts = [str(value).strip() for value in str(framework).split(",") if str(value).strip()]
                if any(value.upper() == "UNKNOWN" for value in parts):
                    raise IssueError("invalid", "全量批跑只能使用已识别为 TF/PyTorch 的用例", 400)
                wanted = []
                for value in parts:
                    normalized = _normalize(value)
                    if normalized and normalized not in wanted:
                        wanted.append(normalized)
                if wanted:
                    clauses.append("framework IN (" + ",".join("?" for _ in wanted) + ")")
                    args.extend(wanted)
            if q:
                clauses.append("(path LIKE ? OR case_name LIKE ? OR feature_name LIKE ?)")
                args.extend([f"%{q}%"] * 3)
            repo_clause = _repo_consistency_clause(repo_consistent)
            if repo_clause:
                clauses.append(repo_clause)
            directory_clauses, directory_args = _directory_filter(directory)
            clauses.extend(directory_clauses)
            args.extend(directory_args)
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
        elif case_names is not None:
            marks = ",".join("?" for _ in case_names)
            found = conn.execute(
                f"SELECT * FROM testdev_cases WHERE case_name IN ({marks}) ORDER BY case_id", tuple(case_names)
            ).fetchall()
            by_name = {}
            for row in found:
                by_name.setdefault(row["case_name"], []).append(row)
            missing = [name for name in case_names if name not in by_name]
            if missing:
                preview = ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else "")
                raise IssueError("not_found", f"用例执行名称不存在: {preview}", 404)
            ambiguous = [name for name in case_names if len(by_name[name]) > 1]
            if ambiguous:
                preview = ", ".join(ambiguous[:20]) + (" ..." if len(ambiguous) > 20 else "")
                raise IssueError("invalid", f"用例执行名称不唯一: {preview}", 400)
            unknown_names = []
            for name in case_names:
                row = by_name[name][0]
                chosen = _normalize(overrides.get(str(row["case_id"])))
                if not chosen:
                    chosen = row["framework"] if row["framework"] in ("TF", "PyTorch") else None
                if not chosen:
                    unknown_names.append(name)
                    continue
                rows.append((row, chosen))
            if unknown_names:
                preview = ", ".join(unknown_names[:20]) + (" ..." if len(unknown_names) > 20 else "")
                raise IssueError("framework_required", f"以下用例框架未知，请先设置框架: {preview}", 409)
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
        normalized_kind = run_kind if run_kind in ("batch", "retest") else "batch"
        label_text = (label or "").strip()[:80]
        if not label_text:
            label_text = _default_run_label(
                "复测" if normalized_kind == "retest" else ("全量批跑" if all_cases else "批跑"),
                stamp, len(rows), source_run_ids)
        cur = conn.execute(
            "INSERT INTO testdev_runs(status, created_by, created_at, label, environments, run_kind, source_run_ids) "
            "VALUES('pending', ?, ?, ?, ?, ?, ?)",
            (principal.user_id, stamp, label_text, json.dumps(environments, ensure_ascii=False),
             normalized_kind,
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


def retest_runs(store, principal, *, run_ids=None, case_ids=None, environments=None, label=None, request_key=None,
                q=None, outcome=None, failure_type=None, analysis_status=None, reason=None, issue=None):
    principal.require_write()
    if not isinstance(run_ids, list) or not 1 <= len(run_ids) <= 200 \
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in run_ids):
        raise IssueError("invalid", "run_ids must list 1..200 run ids", 400)
    run_ids = list(dict.fromkeys(run_ids))
    if case_ids is not None:
        if not isinstance(case_ids, list) or not 1 <= len(case_ids) <= 500 \
                or not all(isinstance(i, int) and not isinstance(i, bool) for i in case_ids):
            raise IssueError("invalid", "case_ids must list 1..500 case ids", 400)
        case_ids = list(dict.fromkeys(case_ids))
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
    required_families = {_arch_family(value) for value in required_arches}
    if len(required_families) > 1:
        raise IssueError("invalid", "所选批跑记录的执行芯片系列不一致，无法一起复测", 400)
    env_marks = ','.join('?' for _ in environments)
    selected_clients = conn.execute(
        f"SELECT machine_id, npu_arch FROM clients WHERE deleted_at IS NULL AND machine_id IN ({env_marks})", environments
    ).fetchall()
    if len(selected_clients) != len(set(environments)):
        raise IssueError("not_found", "unknown environment in selection", 404)
    env_arches = {row["npu_arch"] for row in selected_clients if row["npu_arch"]}
    env_families = {_arch_family(row["npu_arch"]) for row in selected_clients if row["npu_arch"]}
    if len(env_families) > 1:
        raise IssueError("invalid", "不能同时选择不同芯片系列的环境", 400)
    if required_families and env_families and env_families != required_families:
        raise IssueError("invalid", "复跑环境芯片系列必须与原始批跑一致（A2/A3 系列可混用）", 400)
    task_where = [f"t.run_id IN ({marks})"]
    task_args = list(run_ids)
    if case_ids is not None:
        task_where.append(f"t.case_id IN ({','.join('?' for _ in case_ids)})")
        task_args.extend(case_ids)
    q_text = str(q or "").strip()
    if q_text:
        like = f"%{q_text}%"
        normalized = q_text.lower()
        terms = [
            "t.case_path LIKE ?", "c.case_name LIKE ?", "c.feature_name LIKE ?",
            "t.framework LIKE ?", "t.status LIKE ?", "t.result LIKE ?",
            "t.failure_type LIKE ?", "t.failure_reason LIKE ?", "t.claimed_by LIKE ?",
            "f.finding_json LIKE ?", "cl.issue_id LIKE ?", "i.title LIKE ?", "cl.title LIKE ?",
        ]
        values = [like] * len(terms)
        if "用例问题" in q_text or "case_issue" in normalized:
            terms.append("t.failure_type='case_issue'")
        elif "功能" in q_text or "function" in normalized:
            terms.append("t.failure_type='function'")
        elif "性能" in q_text or "performance" in normalized:
            terms.append("t.failure_type='performance'")
        elif "精度" in q_text or "accuracy" in normalized:
            terms.append("t.failure_type='accuracy'")
        elif "框架" in q_text or "framework" in normalized:
            terms.append("t.failure_type='framework'")
        elif "oom" in normalized or "内存不足" in q_text or "OOM" in q_text:
            terms.append("t.failure_type='oom'")
        if "成功" in q_text:
            terms.append("(t.status='done' AND t.result='pass')")
        if "失败" in q_text:
            terms.append("(t.status='done' AND t.result<>'pass')")
        if "待执行" in q_text or normalized == "pending":
            terms.append("t.status='pending'")
        if "执行中" in q_text or normalized == "claimed":
            terms.append("t.status='claimed'")
        if "已取消" in q_text or normalized == "cancelled":
            terms.append("t.status='cancelled'")
        task_where.append("(" + " OR ".join(terms) + ")")
        task_args.extend(values)
    outcomes = [value for value in str(outcome or "").split(",") if value in {"pass", "fail", "claimed", "pending", "cancelled"}]
    if outcomes:
        parts, values = [], []
        for value in outcomes:
            if value == "pass":
                parts.append("(t.status='done' AND t.result='pass')")
            elif value == "fail":
                parts.append("(t.status='done' AND t.result<>'pass')")
            else:
                parts.append("t.status=?")
                values.append(value)
        task_where.append("(" + " OR ".join(parts) + ")")
        task_args.extend(values)
    failure_types = [value for value in str(failure_type or "").split(",")
                     if value in {"function", "performance", "accuracy", "case_issue", "oom", "framework", "environment"}]
    if failure_types:
        task_where.append("t.failure_type IN (" + ",".join("?" for _ in failure_types) + ")")
        task_args.extend(failure_types)
    analysis_statuses = [value for value in str(analysis_status or "").split(",")
                         if value in {"pending", "claimed", "succeeded", "insufficient_evidence",
                                      "failed", "cancelled", "none"}]
    if analysis_statuses:
        parts, values = [], []
        for value in analysis_statuses:
            if value == "none":
                parts.append("a.task_id IS NULL")
            elif value == "failed":
                parts.append("(a.status IN ('failed','timeout') OR a.cancelled_at IS NOT NULL)")
            elif value == "cancelled":
                parts.append("(a.cancelled_at IS NOT NULL OR a.status='cancelled')")
            else:
                parts.append("a.status=?")
                values.append(value)
        task_where.append("(" + " OR ".join(parts) + ")")
        task_args.extend(values)
    reason_text = str(reason or "").strip()
    if reason_text:
        like = f"%{reason_text}%"
        task_where.append("(t.failure_reason LIKE ? OR f.finding_json LIKE ?)")
        task_args.extend([like, like])
    issue_text = str(issue or "").strip()
    if issue_text:
        like = f"%{issue_text}%"
        task_where.append("(cl.issue_id LIKE ? OR i.title LIKE ? OR cl.title LIKE ?)")
        task_args.extend([like, like, like])
    task_from = (
        " FROM testdev_tasks t JOIN testdev_cases c ON c.case_id=t.case_id"
        " LEFT JOIN agent_analysis_tasks a ON a.testdev_task_id=t.task_id"
        " LEFT JOIN agent_findings f ON f.task_id=a.task_id"
        " LEFT JOIN agent_cluster_cases cc ON cc.analysis_task_id=a.task_id"
        " LEFT JOIN agent_clusters cl ON cl.cluster_id=cc.cluster_id"
        " LEFT JOIN issues i ON i.issue_id=cl.issue_id"
    )
    tasks = conn.execute(
        "SELECT DISTINCT t.case_id, t.framework, c.case_name, c.source_type" + task_from +
        " WHERE " + " AND ".join(task_where) + " ORDER BY t.case_id",
        tuple(task_args),
    ).fetchall()
    case_ids = []
    frameworks = {}
    for task in tasks:
        case_id, framework = task["case_id"], task["framework"]
        if task["source_type"] == "archived":
            matches = conn.execute(
                "SELECT case_id, framework FROM testdev_cases "
                "WHERE source_type='testdev' AND case_name=? ORDER BY case_id",
                (task["case_name"],),
            ).fetchall()
            if len(matches) != 1:
                raise IssueError("invalid", f"旧用例已失效且无法匹配当前用例：{task['case_name']}", 409)
            case_id, framework = matches[0]["case_id"], matches[0]["framework"]
        if case_id not in case_ids:
            case_ids.append(case_id)
        if framework in ("TF", "PyTorch"):
            frameworks[str(case_id)] = framework
    if not case_ids:
        raise IssueError("invalid", "所选批跑记录没有可复测的用例", 400)
    return create_run(store, principal, case_ids=case_ids, frameworks=frameworks,
                      label=label, environments=environments, run_kind="retest", source_run_ids=run_ids)


def _arch_family(value):
    text = str(value or "").lower()
    if not text:
        return ""
    if "910" in text:
        return "A2/A3"
    if "950" in text:
        return "A5"
    return str(value)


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
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' THEN 1 ELSE 0 END),0) AS fail_count, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='function' THEN 1 ELSE 0 END),0) AS function_fail_count, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='performance' THEN 1 ELSE 0 END),0) AS performance_fail_count, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='accuracy' THEN 1 ELSE 0 END),0) AS accuracy_fail_count, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='case_issue' THEN 1 ELSE 0 END),0) AS case_issue_fail_count, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='oom' THEN 1 ELSE 0 END),0) AS oom_fail_count "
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
            "function_fail_count": stats.get("function_fail_count", 0),
            "accuracy_fail_count": stats.get("accuracy_fail_count", 0),
            "performance_fail_count": stats.get("performance_fail_count", 0),
            "case_issue_fail_count": stats.get("case_issue_fail_count", 0),
            "oom_fail_count": stats.get("oom_fail_count", 0),
        })
    return result


def retry_task(store, principal, task_id):
    """Requeue one completed or cancelled test-dev task in its existing run."""
    principal.require_write()
    with store.write() as conn:
        task = conn.execute("SELECT * FROM testdev_tasks WHERE task_id=?", (task_id,)).fetchone()
        if task is None:
            raise IssueError("not_found", "test-dev task not found", 404)
        run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (task["run_id"],)).fetchone()
        if run is None:
            raise IssueError("not_found", "test-dev run not found", 404)
        if principal.role != "admin" and run["created_by"] != principal.user_id:
            raise IssueError("forbidden", "cannot retry another user's run", 403)
        if task["status"] not in ("done", "cancelled"):
            raise IssueError("invalid", "only completed or cancelled tasks can be retried", 400)
        conn.execute("DELETE FROM agent_analysis_tasks WHERE testdev_task_id=?", (task_id,))
        conn.execute(
            "UPDATE testdev_tasks SET status='pending', result=NULL, log=NULL, failure_type=NULL, "
            "failure_reason=NULL, started_at=NULL, finished_at=NULL, claimed_by=NULL, lease_expires_at=NULL, "
            "env_versions=NULL, env_afx_version=NULL, env_npu_arch=NULL, exclusive_run=0, exclusive_machine=NULL, "
            "oom_retry_count=0 WHERE task_id=?", (task_id,))
        if run["status"] in ("done", "cancelled"):
            conn.execute("UPDATE testdev_runs SET status='pending', finished_at=NULL WHERE run_id=?", (run["run_id"],))
        updated = dict(conn.execute("SELECT * FROM testdev_tasks WHERE task_id=?", (task_id,)).fetchone())
    return {"task_id": task_id, "run_id": task["run_id"], "status": "pending"}


def retry_tasks(store, principal, run_id, *, task_ids=None, q=None, outcome=None, failure_type=None,
                analysis_status=None, reason=None, issue=None, request_key=None):
    """Requeue completed/cancelled tasks in place, optionally matching filters."""
    principal.require_write()
    if task_ids is not None:
        if not isinstance(task_ids, list) or not 1 <= len(task_ids) <= 5000 \
                or not all(isinstance(i, int) and not isinstance(i, bool) for i in task_ids):
            raise IssueError("invalid", "task_ids must list 1..5000 task ids", 400)
        task_ids = list(dict.fromkeys(task_ids))
    q_text = str(q or "").strip()
    outcome_text = str(outcome or "").strip()
    failure_text = str(failure_type or "").strip()
    analysis_text = str(analysis_status or "").strip()
    reason_text = str(reason or "").strip()
    issue_text = str(issue or "").strip()
    if task_ids is None and not any((q_text, outcome_text, failure_text, analysis_text, reason_text, issue_text)):
        raise IssueError("invalid", "task_ids or filters are required", 400)
    with store.write() as conn:
        run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise IssueError("not_found", "test-dev run not found", 404)
        if principal.role != "admin" and run["created_by"] != principal.user_id:
            raise IssueError("forbidden", "cannot retry another user's run", 403)
        where = ["t.run_id=?", "t.status IN ('done','cancelled')"]
        args = [run_id]
        if task_ids is not None:
            where.append(f"t.task_id IN ({','.join('?' for _ in task_ids)})")
            args.extend(task_ids)
        if q_text:
            like = f"%{q_text}%"
            normalized = q_text.lower()
            terms = [
                "t.case_path LIKE ?", "c.case_name LIKE ?", "c.feature_name LIKE ?",
                "t.framework LIKE ?", "t.status LIKE ?", "t.result LIKE ?",
                "t.failure_type LIKE ?", "t.failure_reason LIKE ?", "t.claimed_by LIKE ?",
                "f.finding_json LIKE ?", "cl.issue_id LIKE ?", "i.title LIKE ?", "cl.title LIKE ?",
            ]
            values = [like] * len(terms)
            if "用例问题" in q_text or "case_issue" in normalized:
                terms.append("t.failure_type='case_issue'")
            elif "功能" in q_text or "function" in normalized:
                terms.append("t.failure_type='function'")
            elif "性能" in q_text or "performance" in normalized:
                terms.append("t.failure_type='performance'")
            elif "精度" in q_text or "accuracy" in normalized:
                terms.append("t.failure_type='accuracy'")
            elif "框架" in q_text or "framework" in normalized:
                terms.append("t.failure_type='framework'")
            elif "oom" in normalized or "内存不足" in q_text or "OOM" in q_text:
                terms.append("t.failure_type='oom'")
            if "成功" in q_text:
                terms.append("(t.status='done' AND t.result='pass')")
            if "失败" in q_text:
                terms.append("(t.status='done' AND t.result<>'pass')")
            where.append("(" + " OR ".join(terms) + ")")
            args.extend(values)
        outcomes = [value for value in outcome_text.split(",") if value in {"pass", "fail", "claimed", "pending", "cancelled"}]
        if outcomes:
            parts, values = [], []
            for value in outcomes:
                if value == "pass":
                    parts.append("(t.status='done' AND t.result='pass')")
                elif value == "fail":
                    parts.append("(t.status='done' AND t.result<>'pass')")
                else:
                    parts.append("t.status=?")
                    values.append(value)
            where.append("(" + " OR ".join(parts) + ")")
            args.extend(values)
        failure_types = [value for value in failure_text.split(",")
                         if value in {"function", "performance", "accuracy", "case_issue", "oom", "framework", "environment"}]
        if failure_types:
            where.append("t.failure_type IN (" + ",".join("?" for _ in failure_types) + ")")
            args.extend(failure_types)
        analysis_statuses = [value for value in analysis_text.split(",")
                             if value in {"pending", "claimed", "succeeded", "insufficient_evidence",
                                          "failed", "cancelled", "none"}]
        if analysis_statuses:
            parts, values = [], []
            for value in analysis_statuses:
                if value == "none":
                    parts.append("a.task_id IS NULL")
                elif value == "failed":
                    parts.append("(a.status IN ('failed','timeout') OR a.cancelled_at IS NOT NULL)")
                elif value == "cancelled":
                    parts.append("(a.cancelled_at IS NOT NULL OR a.status='cancelled')")
                else:
                    parts.append("a.status=?")
                    values.append(value)
            where.append("(" + " OR ".join(parts) + ")")
            args.extend(values)
        if reason_text:
            like = f"%{reason_text}%"
            where.append("(t.failure_reason LIKE ? OR f.finding_json LIKE ?)")
            args.extend([like, like])
        if issue_text:
            like = f"%{issue_text}%"
            where.append("(cl.issue_id LIKE ? OR i.title LIKE ? OR cl.title LIKE ?)")
            args.extend([like, like, like])
        task_from = (
            " FROM testdev_tasks t JOIN testdev_cases c ON c.case_id=t.case_id"
            " LEFT JOIN agent_analysis_tasks a ON a.testdev_task_id=t.task_id"
            " LEFT JOIN agent_findings f ON f.task_id=a.task_id"
            " LEFT JOIN agent_cluster_cases cc ON cc.analysis_task_id=a.task_id"
            " LEFT JOIN agent_clusters cl ON cl.cluster_id=cc.cluster_id"
            " LEFT JOIN issues i ON i.issue_id=cl.issue_id"
        )
        rows = conn.execute(
            "SELECT DISTINCT t.task_id" + task_from + " WHERE " + " AND ".join(where) + " ORDER BY t.task_id",
            tuple(args),
        ).fetchall()
        ids = [row[0] for row in rows]
        if not ids:
            raise IssueError("invalid", "没有可重试的用例", 400)
        skipped = max(0, len(task_ids) - len(ids)) if task_ids is not None else 0
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM agent_analysis_tasks WHERE testdev_task_id IN ({marks})", tuple(chunk))
            conn.execute(
                "UPDATE testdev_tasks SET status='pending', result=NULL, log=NULL, failure_type=NULL, "
                "failure_reason=NULL, started_at=NULL, finished_at=NULL, claimed_by=NULL, lease_expires_at=NULL, "
                "env_versions=NULL, env_afx_version=NULL, env_npu_arch=NULL, exclusive_run=0, exclusive_machine=NULL, "
                f"oom_retry_count=0 WHERE task_id IN ({marks})", tuple(chunk))
        if run["status"] in ("done", "cancelled"):
            conn.execute("UPDATE testdev_runs SET status='pending', finished_at=NULL WHERE run_id=?", (run_id,))
    return {"run_id": run_id, "retried": len(ids), "skipped": skipped, "task_ids": ids}


def _plog_file_path(store, request_id: int):
    return store.dir / "testdev" / "plogs" / f"{request_id}.tar.gz"


PLOG_TTL_MS = 60 * 60 * 1000
PLOG_MAX_TOTAL_BYTES = 2 * 1024 ** 3


def _prune_plog_requests(store, conn):
    cutoff = now_ms() - PLOG_TTL_MS
    rows = conn.execute(
        "SELECT request_id FROM testdev_plog_requests WHERE status IN ('ready','failed') AND updated_at<?",
        (cutoff,),
    ).fetchall()
    for row in rows:
        try:
            _plog_file_path(store, row["request_id"]).unlink(missing_ok=True)
        except OSError:
            pass
        conn.execute("DELETE FROM testdev_plog_requests WHERE request_id=?", (row["request_id"],))
    ready = conn.execute(
        "SELECT request_id,size FROM testdev_plog_requests WHERE status='ready' ORDER BY updated_at ASC"
    ).fetchall()
    total = sum(int(row["size"] or 0) for row in ready)
    for row in ready:
        if total <= PLOG_MAX_TOTAL_BYTES:
            break
        size = int(row["size"] or 0)
        try:
            _plog_file_path(store, row["request_id"]).unlink(missing_ok=True)
        except OSError:
            pass
        conn.execute("DELETE FROM testdev_plog_requests WHERE request_id=?", (row["request_id"],))
        total -= size


def request_plog(store, principal, task_id):
    principal.require_write()
    with store.write() as conn:
        task = conn.execute(
            "SELECT t.task_id,t.run_id,r.created_by FROM testdev_tasks t "
            "JOIN testdev_runs r ON r.run_id=t.run_id WHERE t.task_id=?", (task_id,)).fetchone()
        if task is None:
            raise IssueError("not_found", "test-dev task not found", 404)
        if principal.role != "admin" and task["created_by"] != principal.user_id:
            raise IssueError("forbidden", "cannot access another user's task", 403)
        _prune_plog_requests(store, conn)
        stamp = now_ms()
        cursor = conn.execute(
            "INSERT INTO testdev_plog_requests(task_id,run_id,requested_by,status,created_at,updated_at) "
            "VALUES(?,?,?,'pending',?,?)",
            (task_id, task["run_id"], principal.user_id, stamp, stamp))
        request_id = cursor.lastrowid
    return {"request_id": request_id, "task_id": task_id, "status": "pending"}


def claim_plog_request(store, principal, machine_id):
    principal.require_write()
    if not isinstance(machine_id, str) or not machine_id:
        raise IssueError("invalid", "machine_id is required", 400)
    with store.write() as conn:
        now = now_ms()
        conn.execute(
            "UPDATE testdev_plog_requests SET status='pending',claimed_by=NULL,lease_expires_at=NULL,updated_at=? "
            "WHERE status='claimed' AND lease_expires_at<?", (now, now))
        row = conn.execute(
            "SELECT p.request_id,p.task_id,p.run_id FROM testdev_plog_requests p "
            "JOIN testdev_tasks t ON t.task_id=p.task_id "
            "WHERE p.status='pending' AND t.claimed_by=? ORDER BY p.request_id LIMIT 1",
            (machine_id,)).fetchone()
        if row is None:
            return {"request": None}
        conn.execute(
            "UPDATE testdev_plog_requests SET status='claimed',claimed_by=?,lease_expires_at=?,updated_at=? "
            "WHERE request_id=? AND status='pending'",
            (machine_id, now + 10 * 60_000, now, row["request_id"]))
    return {"request": {"request_id": row["request_id"], "task_id": row["task_id"], "run_id": row["run_id"]}}


def upload_plog_request(store, principal, request_id, *, machine_id, data, error=None):
    principal.require_write()
    with store.write() as conn:
        row = conn.execute("SELECT * FROM testdev_plog_requests WHERE request_id=?", (request_id,)).fetchone()
        if row is None:
            raise IssueError("not_found", "plog request not found", 404)
        if row["claimed_by"] and row["claimed_by"] != machine_id:
            raise IssueError("forbidden", "plog request claimed by another client", 403)
        now = now_ms()
        if error or not data:
            try:
                _plog_file_path(store, request_id).unlink(missing_ok=True)
            except OSError:
                pass
            conn.execute(
                "UPDATE testdev_plog_requests SET status='failed',error=?,size=NULL,updated_at=? WHERE request_id=?",
                (str(error or "没有可下载的 plog 文件")[:1000], now, request_id))
            return {"request_id": request_id, "status": "failed"}
        path = _plog_file_path(store, request_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        conn.execute(
            "UPDATE testdev_plog_requests SET status='ready',error=NULL,size=?,updated_at=? WHERE request_id=?",
            (len(data), now, request_id))
        _prune_plog_requests(store, conn)
    return {"request_id": request_id, "status": "ready", "size": len(data)}


def _plog_request_row(conn, principal, request_id):
    row = conn.execute("SELECT * FROM testdev_plog_requests WHERE request_id=?", (request_id,)).fetchone()
    if row is None:
        raise IssueError("not_found", "plog request not found", 404)
    if principal.role != "admin" and row["requested_by"] != principal.user_id:
        raise IssueError("forbidden", "cannot access another user's plog request", 403)
    return row


def plog_request_status(store, principal, request_id):
    conn = store.reader()
    row = _plog_request_row(conn, principal, request_id)
    return {"request_id": row["request_id"], "task_id": row["task_id"], "status": row["status"],
            "error": row["error"], "size": row["size"],
            "filename": f"testdev-{row['task_id']}-plog.tar.gz"}


def consume_plog_request(store, request_id):
    with store.write() as conn:
        try:
            _plog_file_path(store, request_id).unlink(missing_ok=True)
        except OSError:
            pass
        conn.execute("DELETE FROM testdev_plog_requests WHERE request_id=?", (request_id,))


def plog_request_file(store, principal, request_id):
    conn = store.reader()
    row = _plog_request_row(conn, principal, request_id)
    if row["status"] != "ready":
        raise IssueError("invalid", row["error"] or "plog 文件尚未准备好", 409)
    path = _plog_file_path(store, request_id)
    if not path.is_file():
        raise IssueError("not_found", "plog 文件不存在或已过期", 404)
    return path, f"testdev-{row['task_id']}-plog.tar.gz"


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


def resume_run(store, principal, run_id, environments=None):
    principal.require_write()
    with store.write() as conn:
        run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise IssueError("not_found", "test-dev run not found", 404)
        if principal.role != "admin" and run["created_by"] != principal.user_id:
            raise IssueError("forbidden", "cannot resume another user's run", 403)
        chosen_envs = None
        if environments is not None:
            if not isinstance(environments, list) or not environments or not all(isinstance(x, str) and x for x in environments):
                raise IssueError("environment_required", "请选择执行环境（至少选择一个客户端）", 400)
            chosen_envs = list(dict.fromkeys(environments))[:50]
            for machine_id in chosen_envs:
                reason = _environment_unavailable(conn, machine_id)
                if reason:
                    raise IssueError("environment_unavailable", reason, 409)
            arches = {
                conn.execute("SELECT npu_arch FROM clients WHERE machine_id=? AND deleted_at IS NULL ORDER BY client_id DESC LIMIT 1",
                             (machine_id,)).fetchone()[0] or ""
                for machine_id in chosen_envs
            }
            if len({arch for arch in arches if arch}) > 1:
                raise IssueError("invalid", "不能同时选择不同芯片版本的环境", 400)
        count = conn.execute(
            "UPDATE testdev_tasks SET status='pending', result=NULL, log=NULL, failure_type=NULL, failure_reason=NULL, claimed_by=NULL, "
            "lease_expires_at=NULL, started_at=NULL, finished_at=NULL, env_versions=NULL, env_afx_version=NULL, env_npu_arch=NULL, "
            "exclusive_run=0, exclusive_machine=NULL, oom_retry_count=0 "
            "WHERE run_id=? AND status='cancelled'", (run_id,)).rowcount
        if count == 0:
            raise IssueError("invalid", "没有可继续的用例", 400)
        if chosen_envs is not None:
            conn.execute("UPDATE testdev_runs SET status='pending', finished_at=NULL, environments=? WHERE run_id=?",
                         (json.dumps(chosen_envs, ensure_ascii=False), run_id))
        else:
            conn.execute("UPDATE testdev_runs SET status='pending', finished_at=NULL WHERE run_id=?", (run_id,))
    return dict(get_run(store, run_id, page=1, limit=1, principal=principal), resumed=count)


def task_status(store, task_id, principal=None, machine_id=None):
    if machine_id:
        with store.write() as conn:
            conn.execute(
                "UPDATE testdev_tasks SET lease_expires_at=? WHERE task_id=? AND status='claimed' AND claimed_by=?",
                (now_ms() + TASK_LEASE_MS, task_id, machine_id),
            )
    conn = store.reader()
    row = conn.execute(
        "SELECT t.task_id,t.status,t.result,t.run_id,r.status AS run_status "
        "FROM testdev_tasks t JOIN testdev_runs r ON r.run_id=t.run_id WHERE t.task_id=?", (task_id,)).fetchone()
    if row is None:
        raise IssueError("not_found", "test-dev task not found", 404)
    return dict(row)


def get_run(store, run_id, *, page=1, limit=200, principal=None, q="", outcome="",
            failure_type="", analysis_status="", reason="", issue="", sort=""):
    page = max(1, int(page))
    limit = max(1, min(int(limit), 500))
    conn = store.reader()
    run = conn.execute("SELECT * FROM testdev_runs WHERE run_id=?", (run_id,)).fetchone()
    if run is None:
        raise IssueError("not_found", "test-dev run not found", 404)
    if principal is not None and principal.role != "admin" and run["created_by"] != principal.user_id:
        raise IssueError("not_found", "test-dev run not found", 404)
    q = str(q or "").strip()
    task_from = (
        " FROM testdev_tasks t JOIN testdev_cases c ON c.case_id=t.case_id"
        " LEFT JOIN agent_analysis_tasks a ON a.testdev_task_id=t.task_id"
        " LEFT JOIN agent_findings f ON f.task_id=a.task_id"
        " LEFT JOIN agent_cluster_cases cc ON cc.analysis_task_id=a.task_id"
        " LEFT JOIN agent_clusters cl ON cl.cluster_id=cc.cluster_id"
        " LEFT JOIN issues i ON i.issue_id=cl.issue_id"
    )
    where, args = " WHERE t.run_id=?", [run_id]
    if q:
        like = f"%{q}%"
        normalized = q.lower()
        terms = [
            "t.case_path LIKE ?", "c.case_name LIKE ?", "c.feature_name LIKE ?",
            "t.framework LIKE ?", "t.status LIKE ?", "t.result LIKE ?",
            "t.failure_type LIKE ?", "t.failure_reason LIKE ?", "t.claimed_by LIKE ?",
            "f.finding_json LIKE ?", "cl.issue_id LIKE ?", "i.title LIKE ?", "cl.title LIKE ?",
        ]
        values = [like] * len(terms)
        if "用例问题" in q or "case_issue" in normalized:
            terms.append("t.failure_type='case_issue'")
        elif "功能" in q or "function" in normalized:
            terms.append("t.failure_type='function'")
        elif "性能" in q or "performance" in normalized:
            terms.append("t.failure_type='performance'")
        elif "精度" in q or "accuracy" in normalized:
            terms.append("t.failure_type='accuracy'")
        elif "框架" in q or "framework" in normalized:
            terms.append("t.failure_type='framework'")
        elif "oom" in normalized or "内存不足" in q or "OOM" in q:
            terms.append("t.failure_type='oom'")
        if "成功" in q:
            terms.append("(t.status='done' AND t.result='pass')")
        if "失败" in q:
            terms.append("(t.status='done' AND t.result<>'pass')")
        if "待执行" in q or normalized == "pending":
            terms.append("t.status='pending'")
        if "执行中" in q or normalized == "claimed":
            terms.append("t.status='claimed'")
        if "已取消" in q or normalized == "cancelled":
            terms.append("t.status='cancelled'")
        where += " AND (" + " OR ".join(terms) + ")"
        args.extend(values)
    outcomes = [value for value in str(outcome or "").split(",") if value in {"pass", "fail", "claimed", "pending", "cancelled"}]
    if outcomes:
        parts, values = [], []
        for value in outcomes:
            if value == "pass":
                parts.append("(t.status='done' AND t.result='pass')")
            elif value == "fail":
                parts.append("(t.status='done' AND t.result<>'pass')")
            else:
                parts.append("t.status=?")
                values.append(value)
        where += " AND (" + " OR ".join(parts) + ")"
        args.extend(values)
    failure_types = [value for value in str(failure_type or "").split(",")
                     if value in {"function", "performance", "accuracy", "case_issue", "oom", "framework", "environment"}]
    if failure_types:
        where += " AND t.failure_type IN (" + ",".join("?" for _ in failure_types) + ")"
        args.extend(failure_types)
    analysis_statuses = [value for value in str(analysis_status or "").split(",")
                         if value in {"pending", "claimed", "succeeded", "insufficient_evidence",
                                      "failed", "cancelled", "none"}]
    if analysis_statuses:
        parts, values = [], []
        for value in analysis_statuses:
            if value == "none":
                parts.append("a.task_id IS NULL")
            elif value == "failed":
                parts.append("(a.status IN ('failed','timeout') OR a.cancelled_at IS NOT NULL)")
            elif value == "cancelled":
                parts.append("(a.cancelled_at IS NOT NULL OR a.status='cancelled')")
            else:
                parts.append("a.status=?")
                values.append(value)
        where += " AND (" + " OR ".join(parts) + ")"
        args.extend(values)
    reason = str(reason or "").strip()
    if reason:
        like = f"%{reason}%"
        where += " AND (t.failure_reason LIKE ? OR f.finding_json LIKE ?)"
        args.extend([like, like])
    issue = str(issue or "").strip()
    if issue:
        like = f"%{issue}%"
        where += " AND (cl.issue_id LIKE ? OR i.title LIKE ? OR cl.title LIKE ?)"
        args.extend([like, like, like])
    run_total = conn.execute("SELECT COUNT(*) FROM testdev_tasks WHERE run_id=?", (run_id,)).fetchone()[0]
    total = conn.execute("SELECT COUNT(*)" + task_from + where, args).fetchone()[0]
    counts = conn.execute(
        "SELECT "
        "COALESCE(SUM(CASE WHEN status='done' AND result='pass' THEN 1 ELSE 0 END), 0) AS passed, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' THEN 1 ELSE 0 END), 0) AS failed, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='function' THEN 1 ELSE 0 END), 0) AS function_failed, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='performance' THEN 1 ELSE 0 END), 0) AS performance_failed, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='accuracy' THEN 1 ELSE 0 END), 0) AS accuracy_failed, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='case_issue' THEN 1 ELSE 0 END), 0) AS case_issue_failed, "
        "COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='oom' THEN 1 ELSE 0 END), 0) AS oom_failed, "
        "COALESCE(SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END), 0) AS cancelled, "
        "COALESCE(SUM(CASE WHEN status IN ('pending','claimed') THEN 1 ELSE 0 END), 0) AS pending "
        "FROM testdev_tasks WHERE run_id=?", (run_id,)
    ).fetchone()
    offset = (page - 1) * limit
    time_expr = "COALESCE(t.started_at, t.finished_at)"
    sort = str(sort or "").strip()
    if sort == "time_asc":
        order = f"({time_expr} IS NULL), {time_expr} ASC, t.task_id ASC"
    else:
        order = f"({time_expr} IS NULL), {time_expr} DESC, t.task_id DESC"
    tasks = conn.execute(
        "SELECT t.*" + task_from + where + " ORDER BY " + order + " LIMIT ? OFFSET ?",
        [*args, limit, offset],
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
    from autofusex.server import agent_analysis
    run_data["agent_analysis"] = agent_analysis.run_summary(conn, run_id)
    run_counts = {"task_total": run_total, "passed": passed, "failed": failed, "pending": pending,
                  "cancelled": counts["cancelled"], "function_failed": counts["function_failed"],
                  "performance_failed": counts["performance_failed"], "accuracy_failed": counts["accuracy_failed"],
                  "case_issue_failed": counts["case_issue_failed"], "oom_failed": counts["oom_failed"],
                  "completed": passed + failed}
    run_data.update(run_counts)
    response = {"run": run_data, "tasks": [dict(t) for t in tasks], **run_counts,
                "page": page, "limit": limit}
    # Paging follows the filtered task set; run.task_total keeps the whole-run total.
    response["task_total"] = total
    return response


def list_runs(store, principal, limit=20, page=1, scope="mine", run_kind="batch"):
    page = max(1, int(page))
    limit = max(1, min(int(limit), 500))
    clauses, args = [], []
    if run_kind in ("batch", "retest"):
        clauses.append("r.run_kind=?")
        args.append(run_kind)
    if not (scope == "all" and principal.role == "admin"):
        clauses.append("r.created_by=?")
        args.append(principal.user_id)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    conn = store.reader()
    total = conn.execute("SELECT COUNT(*) FROM testdev_runs r" + where, args).fetchone()[0]
    offset = (page - 1) * limit
    rows = conn.execute(
        "SELECT r.*, COALESCE(s.task_total,0) AS task_total, "
        "COALESCE(s.passed,0) AS passed, COALESCE(s.failed,0) AS failed, "
        "COALESCE(s.function_failed,0) AS function_failed, "
        "COALESCE(s.performance_failed,0) AS performance_failed, "
        "COALESCE(s.accuracy_failed,0) AS accuracy_failed, "
        "COALESCE(s.case_issue_failed,0) AS case_issue_failed, "
        "COALESCE(s.oom_failed,0) AS oom_failed, COALESCE(s.pending,0) AS pending "
        "FROM testdev_runs r LEFT JOIN testdev_run_stats s ON s.run_id=r.run_id" + where +
        " ORDER BY r.run_id DESC LIMIT ? OFFSET ?", (*args, limit, offset)
    ).fetchall()
    runs = []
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
        from autofusex.server import agent_analysis
        item["agent_analysis"] = agent_analysis.run_summary(conn, item["run_id"])
        runs.append(item)
    return {"runs": runs, "total": total, "page": page, "limit": limit}


def list_task_records(store, principal, *, scope="mine", page=1, limit=20, sort=""):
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
    time_expr = "COALESCE(t.started_at, t.finished_at)"
    sort = str(sort or "").strip()
    if sort == "time_asc":
        order = f"({time_expr} IS NULL), {time_expr} ASC, t.task_id ASC"
        index_name = "testdev_tasks_time_asc"
    else:
        order = f"({time_expr} IS NULL), {time_expr} DESC, t.task_id DESC"
        index_name = "testdev_tasks_time_desc"
    index_hint = f" INDEXED BY {index_name}" if total > 50000 else ""
    rows = conn.execute(
        "SELECT t.*, r.label AS run_label, r.created_at AS run_created_at, r.created_by, r.status AS run_status "
        "FROM testdev_tasks t" + index_hint + " JOIN testdev_runs r ON r.run_id=t.run_id" + where +
        " ORDER BY " + order + " LIMIT ? OFFSET ?", (*args, limit, offset)
    ).fetchall()
    cases = [dict(r) for r in rows]
    issue_map = {}
    for start in range(0, len(cases), 400):
        chunk = cases[start:start + 400]
        pairs = ",".join("(?,?)" for _ in chunk)
        pair_args = [value for row in chunk for value in (row["run_id"], row["case_id"])]
        for issue_row in conn.execute(
                "SELECT a.run_id, a.case_id, c.issue_id FROM agent_clusters c "
                "JOIN agent_cluster_cases cc ON cc.cluster_id=c.cluster_id "
                "JOIN agent_analysis_tasks a ON a.task_id=cc.analysis_task_id "
                "WHERE c.issue_id IS NOT NULL AND (a.run_id,a.case_id) IN (" + pairs + ") "
                "ORDER BY c.updated_at DESC, c.cluster_id DESC", pair_args):
            issue_map.setdefault((issue_row["run_id"], issue_row["case_id"]), issue_row["issue_id"])
    for row in cases:
        row["issue_id"] = issue_map.get((row["run_id"], row["case_id"]))
    return {"total": total, "page": page, "limit": limit, "cases": cases}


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
        base = ["smoke-testing/cann-ge/libs", "smoke-testing/cann-ge/config",
                "smoke-testing/cann-ge/xfusion_fmk.py", "smoke-testing/cann-ge/xfusion_fmk.sh",
                "smoke-testing/cann-ge/feature/AutoFuse/Schedule/common",
                "smoke-testing/cann-ge/feature/AutoFuse/TopologyFuseFuzz/common"]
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


def claim_tasks(store, principal, *, machine_id, limit=10, versions=None, run_kinds=None):
    principal.require_write()
    if not isinstance(machine_id, str) or not machine_id:
        raise IssueError("invalid", "machine_id is required", 400)
    if versions is not None and (not isinstance(versions, dict) or len(versions) > 32
            or not all(isinstance(k, str) and len(k) <= 64 and (v is None or isinstance(v, str) and len(v) <= 256)
                       for k, v in versions.items())):
        raise IssueError("invalid", "versions must map component to version string", 400)
    if run_kinds is not None:
        if (not isinstance(run_kinds, list) or len(run_kinds) > 3
                or not all(kind in ('batch', 'retest', 'mainline') for kind in run_kinds)):
            raise IssueError("invalid", "run_kinds must list batch, retest or mainline", 400)
        run_kinds = list(dict.fromkeys(run_kinds))
        if not run_kinds:
            return {"tasks": []}
    limit = max(1, min(int(limit), 50))
    stamp = now_ms()
    with store.write() as conn:
        from autofusex.server.agent_analysis import task_block_reason
        client_row = conn.execute(
            "SELECT agent_capability FROM clients WHERE machine_id=? AND deleted_at IS NULL "
            "ORDER BY client_id DESC LIMIT 1", (machine_id,)).fetchone()
        blocked = task_block_reason(client_row["agent_capability"] if client_row else None)
        if blocked:
            return {"tasks": [], "blocked": f"Agent 状态异常：{blocked}，禁止执行任务"}
        conn.execute(
            "UPDATE testdev_tasks SET status='pending',claimed_by=NULL,lease_expires_at=NULL,started_at=NULL "
            "WHERE status='claimed' AND ("
            "(lease_expires_at IS NOT NULL AND lease_expires_at<?) OR "
            "NOT EXISTS (SELECT 1 FROM clients c WHERE c.machine_id=testdev_tasks.claimed_by "
            "AND c.deleted_at IS NULL AND c.last_heartbeat_at>=?))",
            (stamp, stamp - 120_000),
        )
        kind_sql = ""
        kind_args = []
        if run_kinds is not None:
            kind_sql = " AND r.run_kind IN (" + ",".join("?" for _ in run_kinds) + ")"
            kind_args = run_kinds
        active_exclusive = conn.execute(
            "SELECT 1 FROM testdev_tasks WHERE status='claimed' AND claimed_by=? AND exclusive_run=1 LIMIT 1",
            (machine_id,),
        ).fetchone()
        if active_exclusive:
            return {"tasks": []}
        env_sql = (" AND (r.environments IS NULL OR r.environments='' OR "
                   "EXISTS (SELECT 1 FROM json_each(r.environments) WHERE value=?))")
        exclusive_row = conn.execute(
            "SELECT t.*, c.suite, c.iter_name, c.feature_name, c.case_name FROM testdev_tasks t "
            "JOIN testdev_cases c ON c.case_id=t.case_id JOIN testdev_runs r ON r.run_id=t.run_id "
            "WHERE t.status='pending' AND t.exclusive_run=1" + kind_sql + env_sql +
            " AND (t.exclusive_machine IS NULL OR t.exclusive_machine=? OR NOT EXISTS ("
            "SELECT 1 FROM clients c WHERE c.machine_id=t.exclusive_machine AND c.deleted_at IS NULL "
            "AND c.last_heartbeat_at>=?)) ORDER BY t.task_id LIMIT 1",
            (*kind_args, machine_id, machine_id, stamp - 120_000),
        ).fetchone()
        if exclusive_row is not None:
            active_any = conn.execute(
                "SELECT COUNT(*) FROM testdev_tasks WHERE status='claimed' AND claimed_by=?", (machine_id,)
            ).fetchone()[0]
            if active_any:
                return {"tasks": []}
            rows = [exclusive_row]
        else:
            rows = conn.execute(
                "SELECT t.*, c.suite, c.iter_name, c.feature_name, c.case_name FROM testdev_tasks t "
                "JOIN testdev_cases c ON c.case_id=t.case_id JOIN testdev_runs r ON r.run_id=t.run_id "
                "WHERE t.status='pending' AND t.exclusive_run=0" + kind_sql + env_sql +
                " ORDER BY t.task_id LIMIT ?",
                (*kind_args, machine_id, limit),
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
                "env_versions=?, env_afx_version=?, env_npu_arch=?, started_at=?, "
                "exclusive_machine=CASE WHEN exclusive_run=1 THEN ? ELSE exclusive_machine END WHERE task_id=?",
                (machine_id, stamp + TASK_LEASE_MS,
                 json.dumps(merged_versions) if merged_versions else None,
                 client["afx_version"] if client else None,
                 client["npu_arch"] if client else None,
                 stamp, machine_id, row["task_id"]),
            )
            conn.execute("UPDATE testdev_runs SET status='running' WHERE run_id=? AND status='pending'", (row["run_id"],))
            task = dict(row)
            task["status"] = "claimed"
            task["claimed_by"] = machine_id
            task["started_at"] = stamp
            tasks.append(task)
    return {"tasks": tasks}


def _failure_summary(log):
    for line in reversed((log or "").splitlines()):
        text = line.strip()
        if text and ("Error" in text or "Exception" in text or "Failed" in text or "fail" in text.lower()):
            return text[:500]
    return "testdev case failed"


def _clean_log_line(line):
    text = line.strip()
    return re.sub(r"^\[\d{4}-[^\]]+\]\[[A-Z]+\]\s*", "", text)


def _root_error_line(log):
    candidates = []
    for raw in (log or "").splitlines():
        line = _clean_log_line(raw)
        if not line or "warning:" in line or line.startswith("ACL_ERROR"):
            continue
        if re.search(r"(?:^|[\s:])(?:[A-Za-z_][\w.]*(?:Error|Exception)):", line) \
                or "conda python not found" in line or "Slog checked failed" in line \
                or "check precision failed" in line or "performance deterioration" in line \
                or "compare with benchmark failed" in line:
            candidates.append(line)
    return candidates[-1][:500] if candidates else ""


def _task_failure_reason(failure_type, err_percent, err_msg, log):
    code = (err_percent or "").strip()
    message = (err_msg or "").strip()
    lower_code = code.lower()
    if failure_type == "oom":
        for raw in reversed((log or "").splitlines()):
            line = _clean_log_line(raw)
            if "宿主内存不足" in line or "OOM" in line:
                return ("宿主内存不足（OOM），独占重试后仍失败：" + line)[:500]
        return "宿主内存不足（OOM），独占重试后仍失败"
    if failure_type == "accuracy":
        for raw in reversed((log or "").splitlines()):
            line = _clean_log_line(raw)
            if re.search(r"check precision failed|precision failed|accuracy.*fail|精度.*失败", line, re.I):
                return line[:500]
        return (message or "精度校验未通过")[:500]
    if failure_type == "framework":
        return "框架/并发 profiling 冲突：Triton 内层 profiler 抢占性能数据文件"
    if failure_type == "environment":
        root = _root_error_line(log)
        return (root or message or code or "环境问题")[:500]
    if failure_type == "performance":
        if lower_code == "filenotexist":
            missing = []
            for raw in (log or "").splitlines():
                match = re.search(r"Can not find\s+([^\s]+)", raw)
                if match and match.group(1) not in missing:
                    missing.append(match.group(1))
            if missing:
                return ("缺少性能数据文件：" + "、".join(missing[:4]))[:500]
            return "性能数据文件不存在（FileNotExist）"
        labels = {
            "NoAFOp": "未发现 AutoFuse 融合算子", "UBProfFailed": "UB 性能校验失败",
            "SingleOpProfFailed": "单算子性能校验失败", "CompareStepTimeFailed": "迭代耗时对比失败",
            "compare_with_benchmark_failed": "与标杆性能对比失败", "GetMemFailed": "获取 HBM 内存数据失败",
            "CheckMemFailed": "HBM 内存校验失败", "pgoError": "PGO 性能校验失败",
        }
        if code in labels:
            return (labels[code] + (f"：{message}" if message else ""))[:500]
        root = _root_error_line(log)
        if root:
            return root[:500]
        return (message or code or "性能校验未通过")[:500]
    if lower_code == "slogerror":
        for raw in reversed((log or "").splitlines()):
            line = _clean_log_line(raw)
            if "Slog checked failed" in line or "An 'ERROR' that shouldn't exist" in line:
                return line[:500]
        return (message or "运行日志检查失败（slogError）")[:500]
    if lower_code == "exception":
        for raw in reversed((log or "").splitlines()):
            line = _clean_log_line(raw)
            if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception)\b", line) or re.search(r"(?:Error|Exception):", line):
                return line[:500]
        return (message or "用例执行异常（Exception）")[:500]
    labels = {
        "cpuError": "CPU 运行失败", "realCpuError": "实机 CPU 运行失败", "npuError": "NPU 运行失败",
        "npu_inferError": "NPU 推理失败", "afError": "AF 运行失败", "af_inferError": "AF 推理失败",
        "AllCaseFailed": "全部用例失败", "PartOfCaseFailed": "部分用例失败",
        "CheckFuseNodeFailed": "融合节点数校验失败",
    }
    label = labels.get(code, code or "用例失败")
    root = _root_error_line(log)
    if root and root not in label:
        return f"{label}：{root}"[:500]
    if message and message not in ("cpu run failed", "npu run failed", "af run failed"):
        return f"{label}：{message}"[:500]
    return label[:500]


def _is_oom_log(log):
    text = log or ""
    return bool(re.search(r"宿主内存不足\(OOM\)|MemoryError\b|std::bad_alloc|Cannot allocate memory", text))


def _is_framework_profile_failure(log):
    low = (log or "").lower()
    missing_profile = ("can not find op_summary" in low or "can not find step_trace" in low)
    nested_profile = ("profile_result/triton_" in low or "nested profiler" in low)
    return missing_profile and nested_profile


def _is_environment_failure(log):
    low = (log or "").lower()
    markers = (
        "glibcxx_", "libstdc++.so", "no module named", "modulenotfounderror",
        "no such file or directory", "command not found", "cannot open shared object file",
        "libge_runner.so", "npu-smi",
    )
    return any(marker in low for marker in markers)


def classify_task_failure(result, log):
    if result == "pass":
        return None, None
    log = log or ""
    if result == "oom" or _is_oom_log(log):
        return "oom", _task_failure_reason("oom", "", "", log)
    if _is_framework_profile_failure(log):
        return "framework", _task_failure_reason("framework", "", "", log)
    if _is_environment_failure(log):
        return "environment", _task_failure_reason("environment", "", "", log)
    final_percent, final_message = "", ""
    for line in reversed(log.splitlines()):
        match = re.search(r"write result\s*:.*?result=\[([^\]]*)\],\s*err_percent=\[([^\]]*)\],\s*max_threshold=\[[^\]]*\],\s*err_msg=\[(.*)\]", line)
        if match:
            final_percent, final_message = match.group(2).strip(), match.group(3).strip()
            break
    text = f"{final_percent} {final_message}".lower()
    if any(key in text for key in ("precision", "accuracy", "精度", "误差")):
        failure_type = "accuracy"
    elif final_percent in {
        "NoAFOp", "UBProfFailed", "SingleOpProfFailed", "CompareStepTimeFailed",
        "compare_with_benchmark_failed", "GetMemFailed", "CheckMemFailed", "pgoError",
    } or any(key in text for key in (
        "filenotexist", "noafop", "ubproffailed", "singleopproffailed", "comparestepthread",
        "getmemfailed", "checkmemfailed", "compare_with_benchmark_failed", "pgoerror",
        "performance", "deterioration", "step time", "iteration time",
    )):
        failure_type = "performance"
    elif "check precision failed" in log.lower():
        failure_type = "accuracy"
    else:
        failure_type = "function"
    return failure_type, _task_failure_reason(failure_type, final_percent, final_message, log)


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
            "log_summary": "pass" if passed else (task["failure_reason"] or _failure_summary(log)),
            "log": log or None,
            "created_at": now_ms(),
            "capture_version": 1,
        }],
    }
    from autofusex.server.ingest import Ingestor
    # The execution fact is retained immediately, but issue creation waits for
    # the automatic CLI Agent analysis and batch clustering result.
    Ingestor(store, defer_issue=True).upload(principal, body, json.dumps(body, ensure_ascii=False).encode("utf-8"))


def complete_task(store, principal, task_id, *, result="pass", log=""):
    principal.require_write()
    if not isinstance(result, str) or len(result) > 200:
        raise IssueError("invalid", "result must be a short string", 400)
    if not isinstance(log, str) or len(log) > 100000:
        raise IssueError("invalid", "log is too large", 400)
    stamp = now_ms()
    requeued_oom = False
    with store.write() as conn:
        row = conn.execute("SELECT * FROM testdev_tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            raise IssueError("not_found", "test-dev task not found", 404)
        if row["status"] == "cancelled":
            conn.execute("UPDATE testdev_tasks SET log=? WHERE task_id=?", (log, task_id))
            return get_run(store, row["run_id"], page=1, limit=1, principal=principal)
        oom = result == "oom" or (result != "pass" and _is_oom_log(log))
        if oom and int(row["oom_retry_count"] or 0) == 0:
            conn.execute(
                "UPDATE testdev_tasks SET status='pending', result=NULL, log=?, failure_type='oom', "
                "failure_reason=?, claimed_by=NULL, lease_expires_at=NULL, started_at=NULL, finished_at=NULL, "
                "exclusive_run=1, exclusive_machine=?, oom_retry_count=1 WHERE task_id=?",
                (log, "宿主内存不足（OOM），已自动排队独占重试", row["claimed_by"], task_id),
            )
            requeued_oom = True
        else:
            if oom:
                result = "fail"
                failure_type, failure_reason = "oom", _task_failure_reason("oom", "", "", log)
            else:
                failure_type, failure_reason = classify_task_failure(result, log)
            conn.execute(
                "UPDATE testdev_tasks SET status='done', result=?, log=?, failure_type=?, failure_reason=?, finished_at=? WHERE task_id=?",
                (result, log, failure_type, failure_reason, stamp, task_id),
            )
            from autofusex.server import agent_analysis
            agent_analysis.enqueue_failure(conn, task_id)
            remaining = conn.execute(
                "SELECT COUNT(*) FROM testdev_tasks WHERE run_id=? AND status<>'done'", (row["run_id"],)
            ).fetchone()[0]
            if remaining == 0:
                conn.execute(
                    "UPDATE testdev_runs SET status='done', finished_at=? WHERE run_id=?",
                    (stamp, row["run_id"]),
                )
                agent_analysis.maybe_create_cluster(conn, row["run_id"])
    if requeued_oom:
        return get_run(store, row["run_id"])
    try:
        _record_execution(store, principal, task_id)
    except Exception:
        pass
    try:
        from autofusex.server import mainline
        mainline.record_task_result(store, task_id, result, failure_type, failure_reason)
    except Exception:
        pass
    return get_run(store, row["run_id"])
