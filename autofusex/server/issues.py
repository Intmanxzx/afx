"""Issue clustering and lifecycle (design 2, 4.5).

Clustering runs inside the ingest transaction whenever an execution becomes a
current head. Lifecycle writes (claim, renew, release, verify, knowledge) are
idempotent by request_key and guarded by the issue lease: only the lease holder
can move an issue forward; the web UI cannot bypass it.
"""
from __future__ import annotations
from autofusex.server import db as read_db

import hashlib
import json
import re
import secrets
import sqlite3

from autofusex.server.auth import Principal
from autofusex.server.comparisons import accuracy_pass
from autofusex.server.store import Store, now_ms, get_content

DIMENSION_PREFIX = {"function": "F", "accuracy": "A", "performance": "P", "case_issue": "C"}
DIMENSION_LABEL = {"function": "功能", "accuracy": "精度", "performance": "性能", "case_issue": "用例"}

ACTIVE = ("claimed", "verifying", "regressing", "summarizing")
TERMINAL = ("resolved", "closed")
REPRO_LIMIT = 50


class IssueError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


# -- signatures -----------------------------------------------------------------
_NORMALIZE = [
    (re.compile(r"0x[0-9a-fA-F]+"), "<address>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[- T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)*"), "<time>"),
    (re.compile(r"graph=\S+"), "graph=<graph>"),
    (re.compile(r"\s+"), " "),
]

# Generated AscendC sources and tiling-data types contain per-case names.
# Keep the diagnostic shape while removing those unstable instance details so
# equivalent compiler failures share one signature and title.
_TILING_SOURCE = re.compile(r"(?:\S*/)?[^\s/:]+_tiling_func\.cpp")
_TILING_LOCATION = re.compile(r"(tiling_func\.cpp):\d+:\d+")
_TILING_MEMBER = re.compile(
    r"no member named '([^']+)' in '([^']*TilingData)'(?:; did you mean '([^']+)')?", re.I)
_TILING_DATA = re.compile(r"AscGraph[^'\s]+TilingData")
# torch_npu reports the generated asc_kernel.py command in the exception. The
# runtime path, worker id, graph hash and launch command are per-attempt data;
# retaining them partitions one build failure into one issue per execution.
_ASCEND_KERNEL_BUILD = re.compile(
    r"^(?:(?:torch\._inductor\.exc\.)?InductorError:\s*)?"
    r"RuntimeError:\s*Failed to build ascend kernel(?:, trigger bug)?"
    r"(?: by following command(?::.*)?)?$", re.I)
ASCEND_KERNEL_BUILD_SUMMARY = "RuntimeError: Failed to build ascend kernel"


def normalize(text: str | None) -> str:
    """Normalize metadata only; preserve op names, dtypes, codes and values."""
    text = next((line.strip() for line in (text or "").splitlines() if line.strip()), "")
    text = re.sub(r"(\[ERROR\]\s+\w+)\([^)]*\):", r"\1:", text)
    text = re.sub(r":\d+\]\d*", "]", text)
    text = _TILING_SOURCE.sub("tiling_func.cpp", text)
    text = _TILING_LOCATION.sub(r"\1", text)
    text = _TILING_MEMBER.sub(
        lambda match: (
            "no member named 'xxx' in 'AscGraphxxxTilingData'"
            + ("; did you mean 'xxx'" if match.group(3) else "")
        ), text)
    text = _TILING_DATA.sub("AscGraphxxxTilingData", text)
    if _ASCEND_KERNEL_BUILD.fullmatch(text):
        return ASCEND_KERNEL_BUILD_SUMMARY
    for pattern, replacement in _NORMALIZE:
        text = pattern.sub(replacement, text)
    return text.strip()


def _digest(*parts) -> bytes:
    return hashlib.sha256("\x1f".join(parts).encode()).digest()[:16]


# Bugs usually live in the hardest op of a graph; one primary category keeps clusters coarse enough.
CATEGORY_PRIORITY = ("Reduce", "Transpose", "Concat", "Split", "Gather", "Scatter",
                     "View", "Reshape", "Broadcast", "Elementwise")


def primary_category(categories) -> str:
    canonical = {name.lower(): name for name in CATEGORY_PRIORITY}
    found = {canonical.get(str(value).lower(), "Unknown") for value in categories or []}
    return next((name for name in CATEGORY_PRIORITY if name in found), "Unknown")


def case_traits(conn, case_id: int) -> dict:
    row = read_db.fetch_one(conn, 'issues.case_traits.1', "SELECT case_key, case_source, case_revision, op_types, dtypes, node_count FROM cases "
                       "WHERE case_id=?", (case_id,))
    categories = sorted(r[0] for r in read_db.fetch_all(conn, 'issues.case_traits.2', "SELECT v.value FROM case_features f JOIN feature_registry r USING(feature_id) "
        "JOIN feature_values v ON v.value_id=f.value_id WHERE f.case_id=? AND r.name='op_category'", (case_id,)))
    return {"case_key": row["case_key"], "case_source": row["case_source"], "revision": row["case_revision"],
            "ops": row["op_types"] or "", "dtypes": row["dtypes"] or "", "node_count": row["node_count"] or 0,
            "categories": ",".join(categories) or "uncategorized", "primary": primary_category(categories)}


def _source_digest(source: str, *parts) -> bytes:
    """NNSmith keeps its historical key; other sources get their own namespace."""
    return _digest(*parts) if source == 'nnsmith' else _digest('case-source', source, *parts)


def issue_sources(conn, issue_id: str) -> tuple[str, ...]:
    """Return distinct case sources for an issue's affected evidence."""
    return tuple(row[0] for row in read_db.fetch_all(
        conn, 'issues.issue_sources',
        "SELECT DISTINCT c.case_source FROM issue_cases ic JOIN cases c USING(case_id) "
        "WHERE ic.issue_id=? AND ic.role='affected' ORDER BY c.case_source", (issue_id,)))


_PLOG_PREFIX = re.compile(
    r"^\[ERROR\]\s+\w+\([^)]*\):\d{4}-\d{2}-\d{2}-\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)*\s+\[[^\]\r\n]+:\d+\]\d*\s*", re.I)


def function_title(backend, stage, summary, primary):
    line = next((line.strip() for line in (summary or "").splitlines() if line.strip()), "")
    body = normalize(_PLOG_PREFIX.sub("", line)).strip() or stage
    prefix, suffix = f"[{backend}] {stage}: ", f" ({primary})"
    return prefix + body[:max(0, 300 - len(prefix) - len(suffix))] + suffix


def _display_issue(row):
    out = dict(row)
    # Older rows store the normalized signature as their title. Rebuild from
    # the retained original summary so existing issues benefit without a migration.
    if out.get("cluster_generation", 1) == 1 and out["dimension"] == "function" and out["log_summary"]:
        category = re.search(r" \(([^()]*)\)$", out["title"])
        if category:
            out["title"] = function_title(out["backend"], out["category"],
                                          out["log_summary"], category[1])
    return out


def function_signature(execution, traits):
    status, stage = execution["function_status"], execution["fail_stage"] or "unknown"
    norm = normalize(execution["log_summary"]) or "No diagnostic evidence"
    attribution = status + ":" + stage
    # Graph composition is a filter trait, not part of a functional failure.
    sig = _source_digest(traits['case_source'], "function", attribution, norm)
    return sig, attribution, f"{attribution}: {norm} ({traits['primary']})"[:300]


def accuracy_bucket(execution) -> str:
    rel, absolute = execution["max_rel_err"], execution["max_abs_err"]
    if rel is None and absolute is None:
        return "unknown"
    if (rel or 0) >= 1 or (absolute or 0) >= 1:
        return "severe"
    return "mild"


def accuracy_signature(execution, traits):
    primary = traits["primary"]
    source = traits['case_source']
    classification = dict(execution).get('accuracy_classification')
    if classification:
        parts = [primary, classification.get('anomaly', 'unknown'), classification['severity'], classification['ratio'], classification['pattern']]
        category = ' · '.join(parts)
        return _source_digest(source, 'accuracy-v3', *parts), category, '精度失败 · ' + category
    return _source_digest(source, "accuracy", primary), primary, f"精度失败 · {primary}"


def slowdown_bucket(ratio: float) -> str:
    if ratio >= 5:
        return ">5x"
    if ratio >= 2:
        return "2-5x"
    return "1.2-2x"


def performance_signature(backend, anchor, ratio, traits):
    primary = traits["primary"]
    return _source_digest(traits['case_source'], "performance", primary), primary, f"性能问题 · {primary}"


def failure_dimension(execution) -> str | None:
    if execution["function_status"] not in ("pass", "unsupported", "invalid"):
        return "function"
    if execution["function_status"] == "pass" and execution["accuracy_status"] == "fail":
        return "accuracy"
    return None


def execution_signature(conn, execution, traits=None):
    """Signature stored on every failing execution of an issue backend (any run kind)."""
    dimension = failure_dimension(execution)
    if dimension is None:
        return None
    traits = traits or case_traits(conn, execution["case_id"])
    if dimension == 'accuracy':
        execution = accuracy_execution(conn, execution)
    return (function_signature if dimension == "function" else accuracy_signature)(execution, traits)[0]


def accuracy_execution(conn, execution):
    execution = dict(execution)
    if execution.get('detail_content_id'):
        raw = get_content(conn, execution['detail_content_id'])
        detail = json.loads(raw) if raw else {}
        from autofusex.execution.accuracy import classify
        execution['accuracy_classification'] = classify(detail.get('accuracy_evidence', {}),
            detail.get('accuracy_classification', {}).get('features', []) if detail.get('accuracy_classification') else [])
    return execution


def same_function_issue(conn, left, right):
    """Concurrent pre-upgrade repairs can retain IDs for the same new signature."""
    rows = read_db.fetch_all(conn, 'issues.same_function_issue.1', "SELECT category,log_summary,comparison_scope FROM issues WHERE issue_id IN (?,?) "
                        "AND dimension='function' AND cluster_generation=2", (left, right))
    return (len(rows) == 2 and rows[0]['comparison_scope'] == rows[1]['comparison_scope']
            and rows[0]['category'] == rows[1]['category']
            and normalize(rows[0]['log_summary']) == normalize(rows[1]['log_summary'])
            and issue_sources(conn, left) == issue_sources(conn, right))


# -- clustering hook ------------------------------------------------------------
def _setting(conn, key):
    from autofusex.server.store import DEFAULT_SETTINGS
    row = read_db.fetch_one(conn, 'issues._setting.1', "SELECT value FROM platform_settings WHERE key=?", (key,))
    return json.loads(row[0]) if row else DEFAULT_SETTINGS[key]


def _execution(conn, exec_id):
    return read_db.fetch_one(conn, 'issues._execution.1', "SELECT exec_id, case_id, case_revision, backend, npu_arch, function_status, fail_stage, accuracy_status, "
        "accuracy_ref, max_abs_err, max_rel_err, kernel_ns, log_summary, created_at, detail_content_id, log_content_id FROM executions WHERE exec_id=?", (exec_id,))


def config(conn) -> dict:
    """Clustering settings, read once per upload transaction."""
    return {"backends": _setting(conn, "issue.backends"), "anchor": _setting(conn, "issue.perf_anchor"),
            "slowdown": _setting(conn, "issue.perf_slowdown")}


def on_head(conn: sqlite3.Connection, case_id: int, exec_id: int, cfg: dict | None = None) -> None:
    """Single current-state transition after an execution head changes."""
    cfg = cfg or config(conn)
    execution = _execution(conn, exec_id)
    refresh_case_state(conn, case_id, execution['npu_arch'], cfg)


def refresh_case_state(conn, case_id, arch, cfg=None, *, preserve_evidence=False):
    """Shared transition for uploads, classification repairs and offline refresh."""
    from autofusex.server import comparisons
    cfg = cfg or config(conn)
    anchor = cfg["anchor"]
    heads = comparisons.current_heads(conn, case_id, arch)
    comparisons.refresh(conn, case_id, arch, cfg, heads=heads)
    from autofusex.server.case_issue import representative
    target = representative(heads, cfg)
    if target is not None:
        reconcile(conn, target, heads.get(anchor), cfg=cfg, preserve_evidence=preserve_evidence)

    from autofusex.server import regression
    regression.refresh(conn, case_id, arch)


def _classify_execution(conn, execution, anchor, cfg, traits):
    dimension = failure_dimension(execution)
    signature = None
    execution = dict(execution)
    if dimension == "function":
        from autofusex.server.error_logs import issue_summary
        detail = get_content(conn, execution['detail_content_id']) if execution.get('detail_content_id') else None
        log = get_content(conn, execution['log_content_id']) if execution.get('log_content_id') else None
        execution['log_summary'] = issue_summary(detail, log, execution['log_summary'], execution['function_status'])
    if dimension == "accuracy":
        execution = accuracy_execution(conn, execution)
    summary = execution["log_summary"]
    if dimension:
        signature = {"function": function_signature, "accuracy": accuracy_signature}[dimension](execution, traits)
    measured = anchor is not None and _timed(anchor) and _timed(execution)
    if dimension is None and measured:
        ratio = execution["kernel_ns"] / anchor["kernel_ns"]
        if ratio >= cfg["slowdown"]:
            dimension = "performance"
            signature = performance_signature(execution["backend"], cfg["anchor"], ratio, traits)
            summary = f"kernel {ratio:.2f}x slower than {cfg['anchor']}"
    return dimension, signature, summary, measured


def verification_error_changed(conn, source_id, execution, anchor=None):
    """Compare candidate evidence without attaching it to a different issue."""
    original = read_db.fetch_one(conn, 'issues.verification_baseline',
        "SELECT e.*,i.dimension FROM issue_cases c JOIN issues i USING(issue_id) "
        "JOIN executions e ON e.exec_id=c.first_exec_id AND e.case_revision=? "
        "WHERE c.issue_id=? AND c.case_id=? AND c.npu_arch=? AND c.backend=? AND c.role='affected'",
        (execution['case_revision'], source_id, execution['case_id'], execution['npu_arch'], execution['backend']))
    if not original or original['dimension'] == 'performance':
        return False
    traits = case_traits(conn, execution['case_id'])
    cfg = config(conn)
    dimension, signature, _, _ = _classify_execution(conn, execution, anchor, cfg, traits)
    if not signature:
        return False
    previous, baseline, _, _ = _classify_execution(conn, original, None, cfg, traits)
    if not baseline or previous == 'accuracy' and dimension == 'function':
        return False
    if dimension != previous:
        return True
    if dimension == 'function':
        phases = {'build_fail': 0, 'gen_fail': 0, 'ascgraph_fail': 1, 'compile_fail': 2, 'runtime_fail': 3}
        old, new = phases.get(original['function_status']), phases.get(execution['function_status'])
        if old is None or new is None or new < old or execution['fail_stage'] == 'environment':
            return False
        if old == new and original['fail_stage'] != execution['fail_stage']:
            # Distinct compiler passes need evidence of their relative order.
            return False
    return signature[0] != baseline[0]


def reconcile(conn, execution, anchor=None, *, cfg=None, preserve_evidence=False):
    """Update issue evidence and ownership for an ordinary execution head."""
    cfg = cfg or config(conn)
    traits = case_traits(conn, execution['case_id'])
    if execution['case_revision'] != traits['revision']:
        return None
    dimension, signature, summary, measured = _classify_execution(conn, execution, anchor, cfg, traits)
    manual = read_db.fetch_one(conn, 'issues.manual_assignment',
        'SELECT issue_id,backend,exec_id FROM issue_manual_assignments WHERE case_id=? AND npu_arch=?',
        (execution['case_id'], execution['npu_arch']))
    if manual:
        key = execution['case_id'], execution['npu_arch']
        # Only fresh evidence on the marked backend can release a manual owner.
        if manual['backend'] != execution['backend'] or manual['exec_id'] == execution['exec_id']:
            return manual['issue_id']
        if not dimension and not accuracy_pass(execution):
            args = (execution['exec_id'], *key)
            conn.execute('UPDATE issue_manual_assignments SET exec_id=? WHERE case_id=? AND npu_arch=?', args)
            conn.execute('UPDATE issue_current SET exec_id=? WHERE case_id=? AND npu_arch=?', args)
            return manual['issue_id']
        conn.execute('DELETE FROM issue_manual_assignments WHERE case_id=? AND npu_arch=?', key)
    target_id = None
    if signature:
        target_id = _attach(conn, dimension, execution["backend"], *signature, summary, execution, traits,
                            preserve_evidence=preserve_evidence)
    conn.execute("UPDATE executions SET issue_signature=? WHERE exec_id=?",
                 (signature[0] if signature else None, execution['exec_id']))
    previous = read_db.fetch_one(conn, 'issues.reconcile.2', "SELECT issue_id FROM issue_current WHERE case_id=? AND npu_arch=?", (execution['case_id'],execution['npu_arch']))
    if target_id:
        conn.execute("INSERT INTO issue_current VALUES(?,?,?,?,?) ON CONFLICT "
                     "DO UPDATE SET backend=excluded.backend,issue_id=excluded.issue_id,exec_id=excluded.exec_id",
                     (execution['case_id'],execution['backend'],execution['npu_arch'],target_id,execution['exec_id']))
    elif execution['function_status'] != 'pass' or measured or not previous or read_db.fetch_one(conn, 'issues.reconcile.4', "SELECT dimension FROM issues WHERE issue_id=?", (previous[0],))[0] != 'performance':
        conn.execute("DELETE FROM issue_current WHERE case_id=? AND npu_arch=?",
                     (execution['case_id'],execution['npu_arch']))
    actual = read_db.fetch_one(conn, 'issues.reconcile.actual_membership',
        'SELECT issue_id FROM issue_current WHERE case_id=? AND npu_arch=?',
        (execution['case_id'], execution['npu_arch']))
    before_id, after_id = previous[0] if previous else None, actual[0] if actual else None
    if before_id != after_id:
        conn.execute("INSERT INTO issue_movements(case_id,backend,npu_arch,from_issue_id,to_issue_id,exec_id,actor,source,at) "
                     "VALUES(?,?,?,?,?,?,'system','automatic',?)", (execution['case_id'], execution['backend'],
                     execution['npu_arch'], before_id, after_id, execution['exec_id'], now_ms()))
        for changed_id in (before_id, after_id):
            if changed_id:
                conn.execute("UPDATE issues SET membership_status=CASE WHEN duplicate_of IS NOT NULL THEN 'merged' "
                             "WHEN EXISTS(SELECT 1 FROM issue_current WHERE issue_id=?) THEN 'active' ELSE 'empty' END "
                             "WHERE issue_id=?", (changed_id, changed_id))
    if previous and previous[0] != target_id:
        event(conn,previous[0],'system','current_membership_changed',None,None,
              f"case {execution['case_id']} {execution['backend']} → {target_id or 'none'}")
    if preserve_evidence:
        if before_id and before_id != after_id:
            close_unclaimed_empty(conn, before_id)
        return target_id
    rows = read_db.fetch_all(conn, 'issues.reconcile.1', "SELECT ic.issue_id, i.dimension, i.status, i.frozen_at FROM issue_cases ic JOIN issues i USING(issue_id) "
        "WHERE ic.case_id=? AND ic.npu_arch=? AND ic.backend=? AND ic.role='affected' "
        "AND ic.stale=0 AND COALESCE(ic.result,'')<>'skip'", (execution["case_id"], execution["npu_arch"], execution["backend"]))
    for row in rows:
        if row["status"] in ACTIVE or row["frozen_at"] is not None:
            continue
        if target_id is None and (execution["function_status"] != "pass" or
                                  row["dimension"] == "performance" and not measured):
            continue
        same = row['issue_id'] == target_id
        result = "pass" if target_id is None else "fail" if same else "skip"
        reason = f"→ {target_id}" if result == "skip" else None
        conn.execute("UPDATE issue_cases SET result=?, pick_reason=?, last_exec_id=? WHERE issue_id=? "
                     "AND role='affected' AND case_id=? AND npu_arch=? AND backend=?",
                     (result, reason, execution["exec_id"], row["issue_id"], execution["case_id"], execution["npu_arch"], execution["backend"]))
        if result == "skip":
            event(conn, row["issue_id"], "system", "case_reclassified", None, None,
                  f"{traits['case_key']} ({execution['npu_arch']}) → {target_id}")
    if before_id and before_id != after_id:
        close_unclaimed_empty(conn, before_id)
    return target_id


def close_unclaimed_empty(conn, issue_id=None):
    """Close untouched issues once their current membership is empty.

    Historical failures and transfers remain evidence, not pending work for
    this issue. A specific ID keeps normal membership transitions bounded;
    omitting it is reserved for an explicit catch-up of existing empty issues.
    """
    candidates = read_db.fetch_all(conn, 'issues.auto_close_empty_candidates',
        "SELECT i.* FROM issues i WHERE " + ("i.issue_id=? AND " if issue_id else "") +
        "i.status='open' AND i.claimed_at IS NULL AND i.owner_user IS NULL "
        "AND i.lease_id IS NULL AND i.agent_id IS NULL AND i.round_no=0 "
        "AND i.fix_version IS NULL AND i.fix_sha256 IS NULL AND i.fix_ref IS NULL "
        "AND i.knowledge_id IS NULL AND i.frozen_at IS NULL AND i.duplicate_of IS NULL "
        "AND NOT EXISTS (SELECT 1 FROM issue_current cur WHERE cur.issue_id=i.issue_id) "
        "AND NOT EXISTS (SELECT 1 FROM round_transfers x JOIN retest_tasks t USING(task_id) JOIN issues src ON src.issue_id=t.issue_id "
        "WHERE x.target_issue_id=i.issue_id AND t.detail='pending_issue_assignment' AND src.status NOT IN ('resolved','closed')) "
        "AND NOT EXISTS (SELECT 1 FROM issue_events ev WHERE ev.issue_id=i.issue_id AND ev.kind='claimed') "
        "AND NOT EXISTS (SELECT 1 FROM issue_rounds r WHERE r.issue_id=i.issue_id)",
        (issue_id,) if issue_id else (), timeout=read_db.TIMEOUT_SECONDS if issue_id else 60)
    for issue in candidates:
        reason = '当前关联用例已清空，且问题从未领取，自动关闭'
        _set_status(conn, issue, 'closed', 'system', 'auto_closed_empty', reason,
                    close_reason=reason, resolved_at=now_ms(), membership_status='empty')
    return [issue['issue_id'] for issue in candidates]


def _timed(row) -> bool:
    return (row["function_status"] == "pass" and row["accuracy_status"] == "pass"
            and row["kernel_ns"] is not None and row["kernel_ns"] > 0)


def signature_target(conn, dimension, sig):
    alias = read_db.fetch_one(conn, 'issues.signature_target.1', "SELECT issue_id FROM issue_signature_alias WHERE dimension=? AND backend=? AND signature=?", (dimension, "", sig))
    issue = None
    if alias is not None:
        issue = read_db.fetch_one(conn, 'issues.signature_target.2', "SELECT * FROM issues WHERE issue_id=?", (alias[0],))
    if issue is None:
        issue = read_db.fetch_one(conn, 'issues.signature_target.3', "SELECT * FROM issues WHERE dimension=? AND cluster_generation=2 AND signature=?", (dimension, sig))
    return issue


def _attach(conn, dimension, backend, sig, category, title, summary, execution, traits, *, preserve_evidence=False):
    from autofusex.server.issue_pairs import scope_for, scoped_signature, pair_number
    now = now_ms()
    scope = scope_for(conn, execution)
    raw_sig = sig
    sig = scoped_signature(sig, scope)
    existing = read_db.fetch_one(conn, 'issues._attach.1', 'SELECT i.* FROM issue_current ic JOIN issues i USING(issue_id) '
        'WHERE ic.case_id=? AND ic.backend=? AND ic.npu_arch=? AND ic.exec_id=? '
        'AND i.dimension=? AND i.comparison_scope=?', (execution['case_id'], backend, execution['npu_arch'], execution['exec_id'], dimension, scope))
    if existing is not None and (existing['signature'] == sig or existing['canonical_signature'] == sig):
        return existing['issue_id']
    issue = signature_target(conn, dimension, sig)
    similar = None
    if issue is not None and (issue["frozen_at"] is not None or issue['status'] == 'verifying'):
        # A dependency refresh of the same head must not manufacture a successor.
        member = read_db.fetch_one(conn, 'issues._attach.2', 'SELECT exec_id FROM issue_current WHERE issue_id=? AND case_id=? '
                              'AND backend=? AND npu_arch=?', (issue['issue_id'], execution['case_id'], backend, execution['npu_arch']))
        if member is not None and member[0] == execution['exec_id']:
            return issue['issue_id']
        similar = issue
        issue = read_db.fetch_one(conn, 'issues._attach.3', "SELECT * FROM issues WHERE dimension=? AND canonical_signature=? "
                             "AND frozen_at IS NULL AND status<>'verifying' ORDER BY issue_no DESC LIMIT 1", (dimension, sig))
    if issue is None:
        stored_sig = _digest(sig.hex(), similar["issue_id"], secrets.token_hex(16)) if similar else sig
        cur = conn.execute(
            "INSERT INTO issues(issue_id, dimension, backend, signature, category, title, log_summary, status, "
            "first_seen_at, last_seen_at, updated_at) VALUES('', ?,?,?,?,?,?, 'open', ?,?,?)",
            (dimension, backend, stored_sig, category, title[:300], (summary or ""), now, now, now))
        number = cur.lastrowid if similar else pair_number(conn, dimension, raw_sig, scope, cur.lastrowid)
        issue_id = f"{'M' if scope == 'mlir' else ''}{DIMENSION_PREFIX[dimension]}{number}"
        conn.execute("UPDATE issues SET issue_id=?, primary_category=?, cluster_generation=2, "
                     "comparison_scope=?,pair_no=?,treatment=?,issue_type=? WHERE issue_no=?",
                     (issue_id, traits['primary'], scope, number,
                      'normal' if scope == 'mlir' else 'low',
                      ('M' if scope == 'mlir' else '') + DIMENSION_PREFIX[dimension], cur.lastrowid))
        if similar:
            conn.execute("UPDATE issues SET similar_to=?, canonical_signature=?, treatment='high', "
                         "fix_version=?,fix_sha256=?,fix_ref=? WHERE issue_id=?",
                         (similar['issue_id'], sig, similar['fix_version'], similar['fix_sha256'],
                          similar['fix_ref'], issue_id))
            conn.execute("INSERT OR REPLACE INTO issue_signature_alias VALUES(?,?,?,?)",
                         (dimension, "", sig, issue_id))
            event(conn, issue_id, "system", "similar_issue", None, None, similar['issue_id'])
        elif similar is None:
            related = read_db.fetch_one(conn, 'issues._attach.related',
                "SELECT i.issue_id FROM issue_cases ic JOIN issues i USING(issue_id) "
                "WHERE ic.case_id=? AND ic.npu_arch=? AND ic.backend=? AND i.issue_id<>? "
                "AND i.status NOT IN ('closed','resolved') ORDER BY i.updated_at DESC LIMIT 1",
                (execution['case_id'], execution['npu_arch'], backend, issue_id))
            if related is not None:
                conn.execute("UPDATE issues SET similar_to=? WHERE issue_id=?", (related[0], issue_id))
                event(conn, issue_id, "system", "related_issue", None, None, related[0])
        event(conn, issue_id, "system", "created", None, "open", title[:300])
        issue = read_db.fetch_one(conn, 'issues._attach.4', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
    issue_id = issue["issue_id"]
    new_case = read_db.fetch_one(conn, 'issues._attach.5', "SELECT 1 FROM issue_cases WHERE issue_id=? AND case_id=? AND role='affected' LIMIT 1", (issue_id,execution['case_id'])) is None
    inserted = conn.execute(
        "INSERT OR IGNORE INTO issue_cases(issue_id, case_id, role, npu_arch, case_revision, first_exec_id, "
        "last_exec_id, added_at, backend, result) VALUES(?,?, 'affected', ?,?,?,?,?,?, 'fail')",
        (issue_id, execution["case_id"], execution["npu_arch"], traits["revision"], execution["exec_id"],
         execution["exec_id"], now, backend)).rowcount
    if inserted and issue["pr_verification"]:
        conn.execute("UPDATE issues SET pr_verification=NULL WHERE issue_id=?", (issue_id,))
        event(conn, issue_id, "system", "pr_verification_invalidated", None, None, "new affected case added")
    if not inserted and issue["status"] not in ACTIVE and not preserve_evidence:
        conn.execute("UPDATE issue_cases SET last_exec_id=?, case_revision=?, stale=0, result='fail', pick_reason=NULL WHERE issue_id=? "
                     "AND role='affected' AND case_id=? AND npu_arch=? AND backend=?",
                     (execution["exec_id"], traits["revision"], issue_id, execution["case_id"], execution["npu_arch"], backend))
    conn.execute("UPDATE issues SET case_count=case_count+?, last_seen_at=?, updated_at=? WHERE issue_id=?",
                 (int(new_case), now, now, issue_id))
    return issue_id


def mark_stale(conn, case_id: int, revision: int) -> None:
    """Imported case graph replaced: its old issue memberships no longer describe the case."""
    old_ids = [row[0] for row in read_db.fetch_all(conn, 'issues.stale_members',
        'SELECT DISTINCT issue_id FROM issue_current WHERE case_id=?', (case_id,))]
    conn.execute("INSERT INTO issue_movements(case_id,backend,npu_arch,from_issue_id,exec_id,actor,source,at) "
                 "SELECT case_id,backend,npu_arch,issue_id,exec_id,'system','graph_replaced',? FROM issue_current WHERE case_id=?",
                 (now_ms(), case_id))
    conn.execute('DELETE FROM issue_manual_assignments WHERE case_id=?', (case_id,))
    conn.execute("DELETE FROM issue_current WHERE case_id=?", (case_id,))
    for identity in old_ids:
        conn.execute("UPDATE issues SET membership_status=CASE WHEN duplicate_of IS NOT NULL THEN 'merged' "
                     "WHEN EXISTS(SELECT 1 FROM issue_current WHERE issue_id=?) THEN 'active' ELSE 'empty' END WHERE issue_id=?",
                     (identity, identity))
    conn.execute("DELETE FROM case_comparisons WHERE case_id=?", (case_id,))
    rows = read_db.fetch_all(conn, 'issues.mark_stale.1', "SELECT DISTINCT issue_id FROM issue_cases WHERE case_id=? AND case_revision<? AND stale=0 AND issue_id IN (SELECT issue_id FROM issues WHERE frozen_at IS NULL)", (case_id, revision))
    conn.execute("UPDATE issue_cases SET stale=1 WHERE case_id=? AND case_revision<? AND issue_id IN (SELECT issue_id FROM issues WHERE frozen_at IS NULL)", (case_id, revision))
    for row in rows:
        event(conn, row[0], "system", "case_stale", None, None, f"case {case_id} graph replaced (rev {revision})")
    from autofusex.server import regression
    regression.refresh(conn, case_id)
    for identity in old_ids:
        close_unclaimed_empty(conn, identity)


def event(conn, issue_id, actor, kind, from_status, to_status, detail=None):
    conn.execute("INSERT INTO issue_events(issue_id, at, actor, kind, from_status, to_status, detail) "
                 "VALUES(?,?,?,?,?,?,?)", (issue_id, now_ms(), actor, kind, from_status, to_status, detail))


# -- idempotent writes ------------------------------------------------------------
def idempotent(store: Store, principal: Principal, route: str, request_key, body: dict, action):
    """Run action(conn) once per (user, request_key); identical retries return the first response."""
    if not isinstance(request_key, str) or not 1 <= len(request_key) <= 128:
        raise IssueError("invalid", "request_key must be a string of 1..128 chars")
    body_hash = hashlib.sha256(json.dumps([route, body], sort_keys=True).encode()).digest()
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'issues.idempotent.1', "SELECT body_hash, response FROM agent_requests WHERE user_id=? AND request_key=?", (principal.user_id, request_key))
        if row is not None:
            if row["body_hash"] != body_hash:
                raise IssueError("conflict", "request_key reused with a different request", 409)
            return json.loads(row["response"])
        expire_leases(conn)
        result = action(conn)
        conn.execute("INSERT INTO agent_requests VALUES(?,?,?,?,?,?,?)",
                     (principal.user_id, request_key, route, body_hash, 200, json.dumps(result), now_ms()))
        return result


def expire_leases(conn) -> None:
    now = now_ms()
    for row in read_db.fetch_all(conn, 'issues.expire_leases.1', "SELECT issue_id, status, owner_user, agent_id FROM issues WHERE lease_id IS NOT NULL "
                            "AND lease_expires_at<=?", (now,)):
        to_status = "open" if row["status"] == "claimed" else row["status"]
        conn.execute("UPDATE issues SET status=?, owner_user=NULL, agent_id=NULL, lease_id=NULL, "
                     "lease_expires_at=NULL, updated_at=? WHERE issue_id=?", (to_status, now, row["issue_id"]))
        event(conn, row["issue_id"], "system", "lease_expired", row["status"], to_status,
              f"{row['owner_user']}/{row['agent_id']}")


def _holder(conn, principal: Principal, issue_id: str, lease_id) -> sqlite3.Row:
    issue = read_db.fetch_one(conn, 'issues._holder.1', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
    if issue is None:
        raise IssueError("not_found", "issue not found", 404)
    if not isinstance(lease_id, str) or issue["lease_id"] != lease_id or issue["owner_user"] != principal.user_id:
        raise IssueError("lease_lost", "lease is not held by this caller (expired, released or taken over)", 409)
    return issue


def _set_status(conn, issue, to_status, actor, kind, detail=None, **fields):
    fields["status"] = to_status
    fields["updated_at"] = now_ms()
    assignments = ", ".join(f"{k}=?" for k in fields)
    conn.execute(f"UPDATE issues SET {assignments} WHERE issue_id=?", (*fields.values(), issue["issue_id"]))
    if to_status in TERMINAL and kind not in ('merged', 'auto_closed_empty'):
        from autofusex.server.issue_assignment import finalize_skips
        finalize_skips(conn, issue['issue_id'], actor)
    event(conn, issue["issue_id"], actor, kind, issue["status"], to_status, detail)


# -- lifecycle ----------------------------------------------------------------------
_AGENT = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _issue_ids(body):
    ids = body.get("issue_ids")
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 200
            or any(not isinstance(value, str) or not value for value in ids)):
        raise IssueError("invalid", "issue_ids must be a nonempty list of issue IDs")
    return list(dict.fromkeys(ids))


def _owner_target(conn, user_id):
    if not isinstance(user_id, str) or not user_id:
        raise IssueError("invalid", "user_id is required")
    user = read_db.fetch_one(conn, "issues.owner_target",
        "SELECT user_id FROM users WHERE user_id=? AND status='active' AND role IN ('admin','developer')", (user_id,))
    if user is None:
        raise IssueError("invalid", "target user is unavailable")
    return user_id


def _change_issue_owner(conn, issue, principal, target, kind):
    old = issue["owner_user"]
    if old == target:
        return False
    now = now_ms()
    _set_status(conn, issue, "claimed" if issue["status"] == "open" else issue["status"],
                principal.user_id, kind, f"{old or '-'} -> {target}",
                owner_user=target, previous_owner=old if old else issue["previous_owner"],
                agent_id=None, lease_id=None, lease_expires_at=None,
                claimed_at=issue["claimed_at"] or now)
    return True


def assign(store: Store, principal: Principal, body: dict):
    """Admin assigns one or more active issues to an active handler."""
    principal.require_admin()
    ids = _issue_ids(body)

    def action(conn):
        target = _owner_target(conn, body.get("user_id"))
        changed = []
        for issue_id in ids:
            issue = read_db.fetch_one(conn, "issues.assign.get", "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
            if issue is None:
                raise IssueError("not_found", f"issue not found: {issue_id}", 404)
            if issue["status"] in TERMINAL or issue["duplicate_of"] or issue["membership_status"] == "merged":
                raise IssueError("wrong_state", f"issue cannot be assigned: {issue_id}", 409)
            if _change_issue_owner(conn, issue, principal, target, "assigned"):
                changed.append(issue_id)
        return {"issue_ids": ids, "user_id": target, "count": len(changed)}

    body = dict(body)
    return idempotent(store, principal, "assign", body.pop("request_key", None), body, action)


def transfer(store: Store, principal: Principal, body: dict):
    """Current handler transfers owned issues to another active handler."""
    principal.require_write()
    ids = _issue_ids(body)

    def action(conn):
        target = _owner_target(conn, body.get("user_id"))
        changed = []
        for issue_id in ids:
            issue = read_db.fetch_one(conn, "issues.transfer.get", "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
            if issue is None:
                raise IssueError("not_found", f"issue not found: {issue_id}", 404)
            if principal.role != "admin" and issue["owner_user"] != principal.user_id:
                raise IssueError("forbidden", f"issue is not owned by caller: {issue_id}", 403)
            if issue["status"] in TERMINAL or issue["duplicate_of"] or issue["membership_status"] == "merged":
                raise IssueError("wrong_state", f"issue cannot be transferred: {issue_id}", 409)
            if _change_issue_owner(conn, issue, principal, target, "transferred"):
                changed.append(issue_id)
        return {"issue_ids": ids, "user_id": target, "count": len(changed)}

    body = dict(body)
    return idempotent(store, principal, "transfer", body.pop("request_key", None), body, action)


def claim_many(store: Store, principal: Principal, body: dict):
    """Claim a set of unowned open issues for the caller."""
    principal.require_write()
    ids = _issue_ids(body)

    def action(conn):
        now = now_ms()
        claimed, skipped = [], []
        for issue_id in ids:
            issue = read_db.fetch_one(conn, "issues.claim_many.get", "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
            if issue is None:
                raise IssueError("not_found", f"issue not found: {issue_id}", 404)
            if (issue["status"] != "open" or issue["owner_user"] is not None or issue["lease_id"] is not None
                    or issue["treatment"] == "ignore" or issue["duplicate_of"] or issue["membership_status"] == "merged"):
                skipped.append(issue_id)
                continue
            agent_id = f"web-{issue_id.lower()}"[:64]
            lease_id = secrets.token_hex(16)
            _set_status(conn, issue, "claimed", principal.user_id, "claimed", agent_id,
                        owner_user=principal.user_id, agent_id=agent_id, lease_id=lease_id,
                        claimed_at=now, lease_expires_at=now + _setting(conn, "issue.lease_days") * 86_400_000)
            claimed.append(issue_id)
        return {"issue_ids": claimed, "skipped_issue_ids": skipped, "count": len(claimed)}

    body = dict(body)
    return idempotent(store, principal, "claim-many", body.pop("request_key", None), body, action)


def claim(store: Store, principal: Principal, body: dict):
    principal.require_write()
    agent_id = body.get("agent_id")
    if not isinstance(agent_id, str) or not _AGENT.match(agent_id):
        raise IssueError("invalid", "agent_id must be 1..64 chars of letters, digits, _ . : -")
    wanted = body.get("issue_id")
    dimension, backend = body.get("dimension"), body.get("backend")
    primary_category = body.get("primary_category")
    if dimension is not None and dimension not in DIMENSION_PREFIX:
        raise IssueError("invalid", "dimension must be function, accuracy, performance or case_issue")
    if primary_category is not None and (not isinstance(primary_category, str) or not primary_category.strip()):
        raise IssueError("invalid", "primary_category must be a non-empty string")

    def action(conn):
        if body.get("repair"):
            configured = read_db.fetch_one(conn, 'issues.repair.gitcode',
                "SELECT 1 FROM clients WHERE user_id=? AND deleted_at IS NULL AND gitcode_configured=1 "
                "AND last_heartbeat_at>=?", (principal.user_id, now_ms() - 300_000))
            if configured is None:
                raise IssueError("gitcode_token_required", "该账户未配置 GitCode Token，不能领取修复任务", 403)
        held = read_db.fetch_one(conn, 'issues.action.1', "SELECT issue_id FROM issues WHERE owner_user=? AND agent_id=? AND lease_id IS NOT NULL AND (pr_url IS NULL OR pr_url='')", (principal.user_id, agent_id))
        if held is not None:
            raise IssueError("agent_busy", f"agent already holds {held[0]}; release it first", 409)
        if wanted is not None:
            issue = read_db.fetch_one(conn, 'issues.action.10', "SELECT * FROM issues WHERE issue_id=?", (wanted,))
            if issue is None:
                raise IssueError("not_found", "issue not found", 404)
            if issue["treatment"] == "ignore" or issue["status"] in TERMINAL or issue["lease_id"] is not None:
                raise IssueError("unavailable", f"issue is {issue['status']} or held by someone else", 409)
        else:
            where, args = ["status='open'", "lease_id IS NULL", "pr_url IS NULL", "treatment<>'ignore'", "EXISTS (SELECT 1 FROM issue_current cur WHERE cur.issue_id=issues.issue_id)"], []
            if dimension:
                where.append("dimension=?")
                args.append(dimension)
            if backend:
                where.append("EXISTS (SELECT 1 FROM issue_cases ic WHERE ic.issue_id=issues.issue_id AND ic.backend=?)")
                args.append(backend)
            if primary_category:
                where.append("primary_category=?")
                args.append(primary_category.strip())
            order = ("ORDER BY CASE treatment WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, "
                     "case_count DESC, issue_no")
            if body.get("repair"):
                order = ("ORDER BY CASE dimension WHEN 'accuracy' THEN 0 WHEN 'function' THEN 1 "
                         "WHEN 'performance' THEN 2 WHEN 'case_issue' THEN 3 ELSE 4 END, "
                         "CASE treatment WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, case_count DESC, issue_no")
            issue = read_db.fetch_one(conn, 'issues.action.11', f"SELECT * FROM issues WHERE {' AND '.join(where)} "
                                 f"{order} LIMIT 1", args)
            if issue is None:
                return None
        lease_id = secrets.token_hex(16)
        now = now_ms()
        to_status = "claimed" if issue["status"] == "open" else issue["status"]
        _set_status(conn, issue, to_status, principal.user_id, "claimed", agent_id, owner_user=principal.user_id,
                    agent_id=agent_id, lease_id=lease_id, claimed_at=now,
                    lease_expires_at=now + _setting(conn, "issue.lease_days") * 86_400_000)
        return dict(detail(conn, issue["issue_id"], repro=True), lease_id=lease_id)
    return idempotent(store, principal, "claim", body.pop("request_key", None), body, action)


def renew(store: Store, principal: Principal, issue_id: str, body: dict):
    principal.require_write()

    def action(conn):
        issue = _holder(conn, principal, issue_id, body.get("lease_id"))
        expires = now_ms() + _setting(conn, "issue.lease_days") * 86_400_000
        conn.execute("UPDATE issues SET lease_expires_at=?, updated_at=? WHERE issue_id=?",
                     (expires, now_ms(), issue["issue_id"]))
        return {"issue_id": issue_id, "lease_expires_at": expires}
    return idempotent(store, principal, f"renew:{issue_id}", body.pop("request_key", None), body, action)


def release(store: Store, principal: Principal, issue_id: str, body: dict):
    principal.require_write()

    def action(conn):
        issue = _holder(conn, principal, issue_id, body.get("lease_id"))
        to_status = "open" if issue["status"] == "claimed" else issue["status"]
        _set_status(conn, issue, to_status, principal.user_id, "released", issue["agent_id"], owner_user=None,
                    previous_owner=issue["owner_user"] or issue["previous_owner"],
                    agent_id=None, lease_id=None, lease_expires_at=None)
        return {"issue_id": issue_id, "status": to_status}
    return idempotent(store, principal, f"release:{issue_id}", body.pop("request_key", None), body, action)


_VERSION = re.compile(r"^[A-Za-z0-9_.+-]{1,64}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


def verify(store: Store, principal: Principal, issue_id: str, body: dict):
    """Freeze the affected cases and queue a verification round on their own arch (design 2)."""
    principal.require_write()
    if body.get("task_ids") is not None or body.get("round_no") is not None:
        from autofusex.server.issue_retry import retry
        return retry(store, principal, issue_id, body)
    version, sha = body.get("fix_version"), body.get("fix_sha256")
    if not isinstance(version, str) or not _VERSION.match(version):
        raise IssueError("invalid", "fix_version must be an exact package version")
    if not isinstance(sha, str) or not _SHA.match(sha):
        raise IssueError("invalid", "fix_sha256 must be 64 lowercase hex chars")
    fix_ref = body.get("fix_ref")
    if fix_ref is not None and (not isinstance(fix_ref, str) or len(fix_ref) > 512):
        raise IssueError("invalid", "fix_ref must be a string of at most 512 chars")

    def action(conn):
        return _verify_action(conn, principal, issue_id, body, version, sha, fix_ref)
    return idempotent(store, principal, f"verify:{issue_id}", body.pop("request_key", None), body, action)


def _round_users(conn, principal, issue_id, round_no, users=None, inherit=None):
    if users is not None:
        principal.require_admin()
        if not isinstance(users, list) or not users or any(not isinstance(u, str) for u in users):
            raise IssueError('invalid', 'user_ids must be a nonempty user list')
    elif inherit is not None:
        users = [r[0] for r in read_db.fetch_all(conn, 'issues._round_users.2', 'SELECT user_id FROM issue_round_users WHERE issue_id=? AND round_no=?', (issue_id, inherit))]
    if not users:
        owner = read_db.fetch_one(conn, 'issues._round_users.1', 'SELECT owner_user FROM issues WHERE issue_id=?', (issue_id,))
        users = [owner[0] if owner and owner[0] else principal.user_id]
    users = list(dict.fromkeys(users))
    for user in users:
        if not read_db.fetch_one(conn, 'issues._round_users.3', "SELECT 1 FROM users WHERE user_id=? AND status='active' AND role IN ('admin','developer')", (user,)):
            raise IssueError('invalid', 'inactive or unknown user: ' + user)
    conn.executemany('INSERT INTO issue_round_users VALUES(?,?,?)', [(issue_id, round_no, user) for user in users])


def _verify_action(conn, principal, issue_id, body, version, sha, fix_ref):
    from autofusex.server import retests
    if principal.role == 'admin':
        issue = read_db.fetch_one(conn, 'issues._verify_action.2', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
        if issue is None:
            raise IssueError('not_found', 'issue not found', 404)
    else:
        issue = _holder(conn, principal, issue_id, body.get("lease_id"))
    supplemental = issue['frozen_at'] is not None
    if supplemental:
        if issue['status'] in ('verifying', 'regressing') or read_db.fetch_one(conn, 'issues._verify_action.3', "SELECT 1 FROM retest_tasks WHERE issue_id=? AND status IN ('pending','leased')", (issue_id,)):
            raise IssueError('wrong_state', 'an issue round is already running', 409)
    elif issue["status"] != "claimed":
        raise IssueError("wrong_state", f"verify needs status claimed, issue is {issue['status']}", 409)
    candidate_version = version if version is not None else issue['fix_version']
    candidate_sha = sha if sha is not None else issue['fix_sha256']
    if not candidate_version or not candidate_sha:
        raise IssueError('invalid', 'an exact candidate version and SHA are required')
    # Verify every current member. Historical members that moved to another
    # issue are evidence, not targets for this issue's candidate.
    cases = read_db.fetch_all(conn, 'issues._verify_action.1', "SELECT case_id,npu_arch,backend FROM issue_current WHERE issue_id=? "
        "ORDER BY case_id,npu_arch,backend", (issue_id,))
    if not cases:
        raise IssueError("no_cases", "issue has no affected cases to verify", 409)
    round_no = issue["round_no"] + 1
    conn.execute("INSERT INTO issue_rounds(issue_id, round_no, kind, fix_version, fix_sha256, started_at) "
                 "VALUES(?,?, 'verify', ?,?,?)", (issue_id, round_no, candidate_version, candidate_sha, now_ms()))
    _round_users(conn, principal, issue_id, round_no, body.get('user_ids'))
    reuse = False
    tasks = retests.create_tasks(conn, issue, round_no, [(c["case_id"], c["npu_arch"], c["backend"]) for c in cases],
                                 candidate_version, candidate_sha)
    _set_status(conn, issue, "verifying", principal.user_id, "verify_submitted",
                f"round {round_no} version {candidate_version} tasks {tasks}; reuse_regression={bool(reuse)}",
                round_no=round_no, fix_version=candidate_version,
                fix_sha256=candidate_sha, fix_ref=(fix_ref if fix_ref is not None else
                    issue["fix_ref"] if (candidate_version, candidate_sha) ==
                    (issue["fix_version"], issue["fix_sha256"]) else None))
    response = {"issue_id": issue_id, "round_no": round_no, "tasks": tasks, "status": "verifying"}
    if supplemental:
        response['reuse_regression'] = reuse
    return response

def pin_cases(store: Store, principal: Principal, issue_id: str, body: dict):
    """Lease holder (or admin) names must-run regression cases before regression starts (design 2.1)."""
    principal.require_write()
    keys, reason = body.get("case_keys"), body.get("reason")
    if not isinstance(keys, list) or not 1 <= len(keys) <= 200 or not all(isinstance(k, str) for k in keys):
        raise IssueError("invalid", "case_keys must be a list of 1..200 strings")
    if reason is not None and (not isinstance(reason, str) or len(reason) > 500):
        raise IssueError("invalid", "reason must be at most 500 chars")

    def action(conn):
        issue = read_db.fetch_one(conn, 'issues.action.2', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
        if issue is None:
            raise IssueError("not_found", "issue not found", 404)
        if principal.role != "admin":
            _holder(conn, principal, issue_id, body.get("lease_id"))
        if issue["frozen_at"] is not None or issue["status"] not in ("open", "claimed", "verifying"):
            raise IssueError("wrong_state", "regression set is frozen once regression starts", 409)
        ids = _case_ids(conn, keys)
        for case_id in ids:
            conn.execute("INSERT INTO regression_pins(scope, scope_value, case_id, added_by, reason, created_at) "
                         "VALUES('issue', ?,?,?,?,?)", (issue_id, case_id, principal.user_id, reason, now_ms()))
        event(conn, issue_id, principal.user_id, "regression_pinned", None, None, f"{len(ids)} cases")
        return {"issue_id": issue_id, "pinned": len(ids)}
    return idempotent(store, principal, f"pin:{issue_id}", body.pop("request_key", None), body, action)


def _case_ids(conn, keys):
    ids = []
    for key in dict.fromkeys(keys):
        row = read_db.fetch_one(conn, 'issues._case_ids.1', "SELECT case_id FROM cases WHERE case_key=?", (key,))
        if row is None:
            raise IssueError("not_found", f"unknown case {key[:64]}", 404)
        ids.append(row[0])
    return ids


def submit_knowledge(store: Store, principal: Principal, issue_id: str, body: dict):
    principal.require_write()
    from autofusex.server import knowledge
    fields = knowledge.validate(body.get("knowledge"))

    def action(conn):
        issue = _holder(conn, principal, issue_id, body.get("lease_id"))
        if issue["status"] != "summarizing":
            raise IssueError("wrong_state", f"knowledge needs status summarizing, issue is {issue['status']}", 409)
        knowledge_id = knowledge.create(conn, principal, fields, confidence="verified", status="published",
                                        agent_id=issue["agent_id"], issue=issue)
        _set_status(conn, issue, "resolved", principal.user_id, "resolved", knowledge_id, knowledge_id=knowledge_id,
                    resolved_at=now_ms(), lease_id=None, lease_expires_at=None)
        return {"issue_id": issue_id, "knowledge_id": knowledge_id, "status": "resolved"}
    return idempotent(store, principal, f"knowledge:{issue_id}", body.pop("request_key", None), body, action)


# -- admin --------------------------------------------------------------------------
def close(store: Store, principal: Principal, issue_id: str, body: dict):
    principal.require_admin()
    reason = body.get("reason")
    if not isinstance(reason, str) or not 1 <= len(reason) <= 500:
        raise IssueError("invalid", "reason is required (1..500 chars)")

    def action(conn):
        issue = read_db.fetch_one(conn, 'issues.action.3', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
        if issue is None:
            raise IssueError("not_found", "issue not found", 404)
        if issue["status"] in TERMINAL:
            raise IssueError("wrong_state", f"issue is already {issue['status']}", 409)
        _cancel_tasks(conn, issue_id)
        _set_status(conn, issue, "closed", principal.user_id, "closed", reason, close_reason=reason,
                    lease_id=None, lease_expires_at=None)
        return {"issue_id": issue_id, "status": "closed"}
    return idempotent(store, principal, f"close:{issue_id}", body.pop("request_key", None), body, action)


def merge(store: Store, principal: Principal, issue_id: str, body: dict):
    """Fold a too-fine cluster into another; its signature keeps routing to the target."""
    from autofusex.server import issue_reports
    import uuid
    issue_reports.require_login(principal)
    body = dict(body)
    target_id = body.get("into")

    def action(conn):
        source = read_db.fetch_one(conn, 'issues.action.4', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
        target = read_db.fetch_one(conn, 'issues.action.5', "SELECT * FROM issues WHERE issue_id=?", (target_id,))
        if source is None or target is None or source["issue_id"] == target["issue_id"]:
            raise IssueError("invalid", "source and target must be two existing issues", 400)
        if source['issue_type'] != target['issue_type']:
            raise IssueError('invalid', 'only identical issue types can merge', 400)
        if source['duplicate_of'] or target['duplicate_of']:
            raise IssueError('conflict', 'issue has already been merged', 409)
        operation_id = uuid.uuid4().hex
        stamp = now_ms()
        conn.execute('INSERT INTO issue_operations(operation_id,actor,kind,source_issue_id,target_issue_id,reason,at) '
                     'VALUES(?,?,?,?,?,?,?)', (operation_id, principal.user_id, 'issue_merge', issue_id,
                                               target_id, body.get('reason', ''), stamp))
        conn.execute("INSERT INTO issue_movements(operation_id,case_id,backend,npu_arch,from_issue_id,to_issue_id,exec_id,actor,source,at) "
                     "SELECT ?,case_id,backend,npu_arch,issue_id,?,exec_id,?,'issue_merge',? FROM issue_current WHERE issue_id=?",
                     (operation_id, target_id, principal.user_id, stamp, issue_id))
        reports = read_db.fetch_all(conn, 'issues.merge_reports',
            'SELECT report_id,issue_id,content FROM issue_report_versions WHERE report_id IN (?,?) '
            'ORDER BY CASE WHEN issue_id=? THEN 0 ELSE 1 END',
            (target['current_report_id'], source['current_report_id'], target_id))
        if source['current_report_id']:
            content = reports[0]['content'] if len(reports) == 1 else '\n\n'.join(
                '## ' + report['issue_id'] + '\n\n' + report['content'] for report in reports)
            issue_reports.append_report(conn, target_id, content, principal.user_id, operation_id,
                                        [report['report_id'] for report in reports])
        moved = conn.execute(
            "INSERT OR IGNORE INTO issue_cases(issue_id, case_id, role, npu_arch, case_revision, stale, first_exec_id, "
            "last_exec_id, added_at, backend) SELECT ?, case_id, role, npu_arch, case_revision, stale, first_exec_id, "
            "last_exec_id, added_at, backend FROM issue_cases WHERE issue_id=? AND role='affected'",
            (target_id, issue_id)).rowcount
        conn.execute("INSERT OR REPLACE INTO issue_signature_alias VALUES(?,?,?,?)",
                     (source["dimension"], "", source["signature"], target_id))
        conn.execute("UPDATE issue_signature_alias SET issue_id=? WHERE issue_id=?", (target_id, issue_id))
        conn.execute("UPDATE issue_current SET issue_id=? WHERE issue_id=?", (target_id,issue_id))
        conn.execute("UPDATE issue_manual_assignments SET issue_id=? WHERE issue_id=?", (target_id,issue_id))
        conn.execute("UPDATE issues SET case_count=(SELECT COUNT(DISTINCT case_id) FROM issue_cases WHERE issue_id=? "
                     "AND role='affected'), updated_at=? WHERE issue_id=?", (target_id,now_ms(),target_id))
        _cancel_tasks(conn, issue_id)
        _set_status(conn, source, "closed", principal.user_id, "merged", target_id, duplicate_of=target_id,
                    close_reason=f"merged into {target_id}", lease_id=None, lease_expires_at=None)
        conn.execute("UPDATE issues SET membership_status='merged' WHERE issue_id=?", (issue_id,))
        conn.execute("UPDATE issues SET membership_status=CASE WHEN EXISTS(SELECT 1 FROM issue_current WHERE issue_id=?) "
                     "THEN 'active' ELSE 'empty' END WHERE issue_id=?", (target_id, target_id))
        event(conn, target_id, principal.user_id, "merged_from", None, None, f"{issue_id} (+{moved} cases)")
        return {"issue_id": issue_id, "merged_into": target_id, "moved_cases": moved, "operation_id": operation_id}
    return idempotent(store, principal, f"merge:{issue_id}", body.pop("request_key", None), body, action)


def _cancel_tasks(conn, issue_id):
    conn.execute("UPDATE retest_tasks SET status='cancelled', finished_at=? WHERE issue_id=? "
                 "AND status IN ('pending','leased')", (now_ms(), issue_id))


# -- reads --------------------------------------------------------------------------

def affected_backends(conn, issue_id):
    from autofusex.server import issue_queries
    return issue_queries.affected_backends(conn, issue_id)


def issue_classifications(conn, issue_id):
    from autofusex.server import issue_queries
    return issue_queries.issue_classifications(conn, issue_id)


def set_pr(store, principal, issue_id, body):
    """Attach a PR URL and its all-cases verification result to a claimed issue."""
    principal.require_write()
    pr_url = body.get("pr_url")
    if not isinstance(pr_url, str) or not pr_url.startswith(("http://", "https://")) or len(pr_url) > 512:
        raise IssueError("invalid", "pr_url must be an http(s) URL of at most 512 chars")
    verification = body.get("verification")
    if not isinstance(verification, dict):
        raise IssueError("invalid", "verification is required for a PR")
    total, passed, failed = verification.get("total"), verification.get("passed"), verification.get("failed", 0)
    all_passed = verification.get("all_passed")
    commit_sha = verification.get("commit_sha")
    cases = verification.get("cases")
    if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{7,64}", commit_sha):
        raise IssueError("invalid", "verification.commit_sha is required")
    if (isinstance(total, bool) or not isinstance(total, int) or total < 1
            or isinstance(passed, bool) or not isinstance(passed, int)
            or isinstance(failed, bool) or not isinstance(failed, int)
            or passed != total or failed != 0 or all_passed is not True):
        raise IssueError("invalid", "PR verification must prove every failed case passed", 409)
    if not isinstance(cases, list) or not cases:
        raise IssueError("invalid", "verification.cases must list every verified case", 409)
    passed_keys = set()
    for item in cases:
        if (not isinstance(item, dict) or not isinstance(item.get("case_key"), str)
                or not item.get("case_key") or not isinstance(item.get("passed"), bool)):
            raise IssueError("invalid", "each verification case needs case_key and passed", 409)
        if item["passed"]:
            passed_keys.add(item["case_key"])

    def action(conn):
        row = read_db.fetch_one(conn, 'issues.pr.get', "SELECT issue_id, pr_url FROM issues WHERE issue_id=?", (issue_id,))
        if row is None:
            raise IssueError("not_found", "issue not found", 404)
        expected_keys = {row[0] for row in read_db.fetch_all(conn, 'issues.pr.case_keys',
            "SELECT DISTINCT c.case_key FROM issue_current ic JOIN cases c ON c.case_id=ic.case_id WHERE ic.issue_id=?",
            (issue_id,))}
        if expected_keys:
            missing = sorted(expected_keys - passed_keys)
            if missing:
                raise IssueError("invalid", f"PR verification does not cover all current failed cases; missing: {', '.join(missing[:5])}", 409)
            if total < len(expected_keys):
                raise IssueError("invalid", f"PR verification covers {total} cases, issue currently has {len(expected_keys)} failed cases", 409)
        payload = json.dumps(verification, ensure_ascii=False, sort_keys=True)[:8000]
        conn.execute("UPDATE issues SET pr_url=?, pr_verification=?, updated_at=? WHERE issue_id=?",
                     (pr_url, payload, now_ms(), issue_id))
        event(conn, issue_id, principal.user_id, "pr_linked", None, None,
              json.dumps({"pr_url": pr_url, "verification": verification}, ensure_ascii=False)[:1000])
        return {"issue_id": issue_id, "pr_url": pr_url, "verification": verification}
    return idempotent(store, principal, f"pr:{issue_id}", body.pop("request_key", None), body, action)


def report_repair_progress(store: Store, principal: Principal, issue_id: str, body: dict):
    """Upsert per-case repair verification progress for the current issue lease."""
    principal.require_write()
    status = body.get("status")
    if status not in {"pending", "running", "passed", "failed", "performance_failed", "unresolvable", "skipped"}:
        raise IssueError("invalid", "invalid repair progress status")
    reason = body.get("reason")
    if reason is not None and (not isinstance(reason, str) or len(reason) > 2000):
        raise IssueError("invalid", "reason must be at most 2000 chars")
    case_id = body.get("case_id")
    case_key = body.get("case_key")
    with store.write() as conn:
        _holder(conn, principal, issue_id, body.get("lease_id"))
        if case_id is None:
            if not isinstance(case_key, str) or not case_key:
                raise IssueError("invalid", "case_id or case_key is required")
            row = read_db.fetch_one(conn, 'issues.repair_progress.case_key',
                "SELECT ic.case_id FROM issue_cases ic JOIN cases c USING(case_id) "
                "WHERE ic.issue_id=? AND c.case_key=? LIMIT 1", (issue_id, case_key))
            if row is None:
                raise IssueError("not_found", "case is not associated with this issue", 404)
            case_id = row[0]
        elif not isinstance(case_id, int) or isinstance(case_id, bool) or not read_db.fetch_one(conn, 'issues.repair_progress.member',
                "SELECT 1 FROM issue_cases WHERE issue_id=? AND case_id=? LIMIT 1", (issue_id, case_id)):
            raise IssueError("not_found", "case is not associated with this issue", 404)
        conn.execute("INSERT INTO issue_repair_progress(issue_id,case_id,status,reason,updated_at) VALUES(?,?,?,?,?) "
                     "ON CONFLICT(issue_id,case_id) DO UPDATE SET status=excluded.status,reason=excluded.reason,updated_at=excluded.updated_at",
                     (issue_id, case_id, status, reason, now_ms()))
        return {"issue_id": issue_id, "case_id": case_id, "case_key": case_key, "status": status, "reason": reason}


def mark_unresolvable(store: Store, principal: Principal, issue_id: str, body: dict):
    """Record that automatic repair cannot fix this issue and release it to the next issue."""
    principal.require_write()
    reason = body.get("reason")
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 2000:
        raise IssueError("invalid", "reason is required (1..2000 chars)")

    def action(conn):
        issue = _holder(conn, principal, issue_id, body.get("lease_id"))
        try:
            attrs = json.loads(issue["attrs"] or "{}")
        except (TypeError, ValueError):
            attrs = {}
        if not isinstance(attrs, dict):
            attrs = {}
        attrs.update(auto_repair_note=reason.strip(), auto_repair_at=now_ms(),
                     auto_repair_agent=issue["agent_id"] or "")
        _set_status(conn, issue, "open", principal.user_id, "unresolvable", reason.strip(),
                    owner_user=None, agent_id=None, lease_id=None, lease_expires_at=None,
                    treatment="ignore", attrs=json.dumps(attrs, ensure_ascii=False))
        return {"issue_id": issue_id, "status": "open", "resolvable": False, "reason": reason.strip()}
    return idempotent(store, principal, f"unresolvable:{issue_id}", body.pop("request_key", None), body, action)


def set_treatment(store, principal, issue_id, body):
    principal.require_admin()
    treatment, reason = body.get("treatment"), body.get("reason", "")
    if treatment not in {"ignore", "low", "normal", "high"}:
        raise IssueError("invalid", "invalid treatment")
    if not isinstance(reason, str) or len(reason) > 500:
        raise IssueError("invalid", "reason must be at most 500 characters")
    def action(conn):
        row = read_db.fetch_one(conn, 'issues.action.6', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
        if row is None:
            raise IssueError("not_found", "issue not found", 404)
        # Ignoring explicitly withdraws work; stale workers cannot complete it.
        if treatment == "ignore" and row["status"] in ACTIVE:
            _cancel_tasks(conn, issue_id)
            conn.execute("UPDATE issue_rounds SET outcome='invalid',finished_at=? WHERE issue_id=? "
                         "AND finished_at IS NULL", (now_ms(), issue_id))
            _set_status(conn, row, "open", principal.user_id, "work_withdrawn", reason,
                        owner_user=None, agent_id=None, lease_id=None, lease_expires_at=None)
        conn.execute("UPDATE issues SET treatment=?,updated_at=? WHERE issue_id=?",
                     (treatment, now_ms(), issue_id))
        event(conn, issue_id, principal.user_id, "treatment_changed", None, None,
              json.dumps(dict(before=row["treatment"], after=treatment, reason=reason), ensure_ascii=False))
        return dict(issue_id=issue_id, treatment=treatment)
    return idempotent(store, principal, f"treatment:{issue_id}", body.pop("request_key", None), body, action)


def list_issues(store, *, dimension=None, backend=None, status=None, q=None, after=None,
                limit=50, page=None, results=None, selected_backends=None, chips=None,
                categories=None, treatment=None, scope="all", case_q=None, comparison_scope=None, issue_type=None,
                membership_status=None, current_case=None, mainline_status=None, view="full", associations=True, owner=None):
    from autofusex.server import issue_queries
    return issue_queries.list_issues(store, dimension=dimension, backend=backend, status=status,
        q=q, after=after, limit=limit, page=page, results=results, selected_backends=selected_backends,
        chips=chips, categories=categories, treatment=treatment, scope=scope, case_q=case_q,
        comparison_scope=comparison_scope, issue_type=issue_type, membership_status=membership_status,
        current_case=current_case, mainline_status=mainline_status, view=view, associations=associations, owner=owner)


def detail(conn, issue_id: str, *, repro: bool = False) -> dict:
    from autofusex.server import issue_queries
    return issue_queries.detail(conn, issue_id, repro=repro)


def _repro(conn, issue_id, backend):
    from autofusex.server import issue_queries
    return issue_queries._repro(conn, issue_id, backend)


def issue_detail(store: Store, issue_id: str, *, view="full") -> dict:
    from autofusex.server import issue_queries
    return issue_queries.issue_detail(store, issue_id, view=view)


def issue_cases(store, issue_id, role="affected", after=None, limit=100, scope='all', page=None):
    from autofusex.server import issue_queries
    return issue_queries.issue_cases(store, issue_id, role, after, limit, scope, page)


def refresh_classified_executions(conn, exec_ids):
    """Reconcile only changed current heads, in the caller's transaction."""
    cfg = config(conn)
    for exec_id in set(exec_ids):
        head = read_db.fetch_one(conn, 'issues.refresh_classified_executions.1', "SELECT case_id FROM execution_heads WHERE exec_id=?", (exec_id,))
        if head:
            on_head(conn, head[0], exec_id, cfg)


def set_status(store, principal, issue_id, body):
    """Administrative transition with task, lease and evidence invariants."""
    principal.require_admin()
    target, reason = body.get('status'), body.get('reason')
    if target not in ('open', 'claimed', 'verifying', 'regressing', 'summarizing', 'closed'):
        raise IssueError('invalid', 'invalid target status')
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
        raise IssueError('invalid', 'reason is required (1..500 chars)')

    def action(conn):
        from autofusex.server import retests, regression
        issue = read_db.fetch_one(conn, 'issues.action.7', 'SELECT * FROM issues WHERE issue_id=?', (issue_id,))
        if issue is None:
            raise IssueError('not_found', 'issue not found', 404)
        if issue['status'] != body.get('expected_status'):
            raise IssueError('conflict', 'issue status changed; refresh before retrying', 409)
        if target == issue['status'] or target == 'closed' and issue['status'] == 'resolved':
            return dict(issue_id=issue_id, status=issue['status'])
        if issue['duplicate_of']:
            raise IssueError('wrong_state', 'merged issues cannot change status; use the merge target', 409)
        if target in ('verifying', 'regressing', 'summarizing') and issue['treatment'] == 'ignore':
            raise IssueError('wrong_state', 'restore an ignored issue before starting work', 409)
        running = read_db.fetch_one(conn, 'issues.action.8', "SELECT 1 FROM retest_tasks WHERE issue_id=? AND status IN ('pending','leased')", (issue_id,))
        latest = read_db.fetch_one(conn, 'issues.action.9', 'SELECT * FROM issue_rounds WHERE issue_id=? ORDER BY round_no DESC LIMIT 1', (issue_id,))
        if target in ('verifying', 'regressing', 'summarizing') and (running or latest and latest['finished_at'] is None):
            raise IssueError('wrong_state', 'return to claimed or open to cancel the running round first', 409)
        if target in ('regressing', 'summarizing'):
            if not latest or latest['outcome'] != 'passed' or latest['fix_version'] != issue['fix_version'] or latest['fix_sha256'] != issue['fix_sha256']:
                raise IssueError('wrong_state', 'latest round must pass on the current candidate', 409)
        if target == 'summarizing' and latest['kind'] != 'regress' and not latest['reuse_regression']:
            # A passed verify only goes straight to summary when no regression was selected.
            if regression.round_plan(conn, issue, issue['round_no'] + 1):
                raise IssueError('wrong_state', 'regression candidates must be tested before summarizing', 409)
        if target == 'verifying':
            if issue['status'] != 'claimed' and issue['frozen_at'] is None:
                raise IssueError('wrong_state', 'claim the issue before verification', 409)
            result = _verify_action(conn, principal, issue_id, body, None, None, None)
            event(conn, issue_id, principal.user_id, 'admin_status_changed', issue['status'], target, reason)
            return result
        fields = {}
        if target in ('open', 'claimed', 'closed'):
            _cancel_tasks(conn, issue_id)
            conn.execute("UPDATE issue_rounds SET outcome='invalid',finished_at=? WHERE issue_id=? AND finished_at IS NULL", (now_ms(), issue_id))
            fields.update(lease_id=None, lease_expires_at=None)
            if target == 'claimed':
                fields.update(owner_user=issue['owner_user'] or principal.user_id,
                              agent_id=issue['agent_id'] or 'admin', claimed_at=now_ms())
            elif target == 'open':
                fields.update(owner_user=None, agent_id=None)
        if target == 'regressing':
            if latest['kind'] != 'verify':
                raise IssueError('wrong_state', 'submit verification before starting another regression', 409)
            number = issue['round_no'] + 1
            targets = [target for target, _ in regression.round_plan(conn, issue, number)]
            if not targets:
                raise IssueError('no_cases', 'no regression cases available', 409)
            conn.execute("INSERT INTO issue_rounds(issue_id,round_no,kind,fix_version,fix_sha256,started_at) VALUES(?,?,'regress',?,?,?)", (issue_id, number, issue['fix_version'], issue['fix_sha256'], now_ms()))
            _round_users(conn, principal, issue_id, number, body.get('user_ids'), inherit=latest['round_no'])
            retests.create_tasks(conn, issue, number, targets, issue['fix_version'], issue['fix_sha256'], role='regression')
            fields['round_no'] = number
        fields.update(close_reason=reason if target == 'closed' else None, resolved_at=None)
        _set_status(conn, issue, target, principal.user_id, 'admin_status_changed', reason, **fields)
        return dict(issue_id=issue_id, status=target)
    return idempotent(store, principal, f'status:{issue_id}', body.pop('request_key', None), body, action)
