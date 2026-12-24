"""Read models for the overview and the problem-discovery list (design 6.2, 6.3).

Overview queries only read stats.db aggregates, never scan executions.
"""
from __future__ import annotations

import json

from autofusex.server.aggregates import RATIO_BINS_PER_OCTAVE
from autofusex.server import db, search
from autofusex.server.case_queries import selection
from autofusex.server.store import Store, get_content

BASELINES = ("cpu", "eager-npu")
# Backend families share early stages in the overview pipeline (design 6.2 module 1).
FAMILIES = {"af-legacy": "af", "af-mlir": "af"}
SHARED_STAGES = {"af": ("schedule",)}
MAX_PAGE = 200
MAX_EXECUTIONS_PER_CASE = 10


class QueryError(ValueError):
    pass


def _arch_clause(arch):
    return ("", ()) if arch is None else (" AND npu_arch=?", (arch,))


def pipeline(store: Store, arch: str | None = None, q: str | None = None, results=None, selected_backends=None, chips=None) -> dict:
    conn = store.reader()
    query = search.visual_query(q, results, selected_backends, chips)
    if query is not None:
        rows = search.filtered_buckets(conn, query, arch=arch)
    else:
        clause, args = _arch_clause(arch)
        rows = db.fetch_all(conn, 'overview.buckets',
            "SELECT backend, function_status, fail_stage, accuracy_status, SUM(count) AS n FROM stats.stat_buckets "
            f"WHERE dim='all'{clause} GROUP BY 1,2,3,4", args)
    lanes = {}
    for row in rows:
        lane = lanes.setdefault(row["backend"], {"backend": row["backend"], "family": FAMILIES.get(row["backend"]),
                                                 "baseline": row["backend"] in BASELINES, "executed": 0, "invalid": 0,
                                                 "build_fail": 0, "compile_fail": 0, "runtime_fail": 0, "stage_fail": {}, "runtime_origin": {}, "function_fail": 0,
                                                 "accuracy_fail": 0, "unsupported": 0, "pass": 0})
        n = row["n"]
        lane["executed"] += n
        status = row["function_status"]
        if status == "invalid":
            lane["invalid"] += n
        elif status == "pass":
            lane["accuracy_fail" if row["accuracy_status"] == "fail" else "pass"] += n
        elif status in {"build_fail", "gen_fail", "ascgraph_fail"}:
            lane["build_fail"] += n
        elif status == "unsupported":
            lane["unsupported"] += n
        elif status == "compile_fail":
            lane["compile_fail"] += n
            lane["function_fail"] += n
            stage = row["fail_stage"] or "unknown"
            lane["stage_fail"][stage] = lane["stage_fail"].get(stage, 0) + n
        elif status == "runtime_fail":
            lane["runtime_fail"] += n
            lane["function_fail"] += n
            origin = "environment" if row["fail_stage"] == "environment" else "backend"
            lane["runtime_origin"][origin] = lane["runtime_origin"].get(origin, 0) + n
            stage = row["fail_stage"] or "unknown"
            lane["stage_fail"][stage] = lane["stage_fail"].get(stage, 0) + n
        else:
            lane["function_fail"] += n
            stage = row["fail_stage"] or "unknown"
            lane["stage_fail"][stage] = lane["stage_fail"].get(stage, 0) + n
    if query is not None:
        total = search.filtered_case_count(conn, query)
    elif arch:
        # Every case run on this chip has at least one head there; the busiest lane bounds it.
        total = max((lane["executed"] for lane in lanes.values()), default=0)
    else:
        total = int(db.fetch_one(conn, 'overview.total', "SELECT value FROM meta WHERE key='case_count'")[0])
    arches = [r[0] for r in db.fetch_all(conn, 'overview.arches',
        "SELECT DISTINCT npu_arch FROM stats.stat_buckets WHERE npu_arch<>'' ORDER BY npu_arch")]
    return {"total_cases": total, "npu_arch": arch, "arches": arches, "q": query.text if query else None, "shared_stages": {k: list(v) for k, v in SHARED_STAGES.items()},
            "lanes": sorted(lanes.values(), key=lambda lane: (not lane["baseline"], lane["backend"]))}


def backend_stats(store: Store, backend: str, dim: str = "all", arch: str | None = None,
                  q: str | None = None, results=None, selected_backends=None, chips=None) -> dict:
    conn = store.reader()
    query = search.visual_query(q, results, selected_backends, chips)
    if query is not None:
        rows = search.filtered_buckets(conn, query, backend=backend, arch=arch, dim=dim)
    else:
        clause, args = _arch_clause(arch)
        rows = db.fetch_all(conn, 'overview.backend_buckets',
            "SELECT dim_value, function_status, fail_stage, accuracy_status, SUM(count) AS n FROM stats.stat_buckets "
            f"WHERE backend=? AND dim=?{clause} GROUP BY 1,2,3,4", (backend, dim) + args)
    groups = {}
    for row in rows:
        group = groups.setdefault(row["dim_value"], {"value": row["dim_value"], "total": 0, "pass": 0,
                                                     "function_fail": 0, "accuracy_fail": 0, "unsupported": 0,
                                                     "stage_fail": {}, "results": {}})
        n = row["n"]
        group["total"] += n
        from autofusex.server.result_categories import category
        result = category(row["function_status"], row["fail_stage"], row["accuracy_status"])
        group["results"][result] = group["results"].get(result, 0) + n
        if row["function_status"] == "invalid":
            group["invalid"] = group.get("invalid", 0) + n
        elif row["function_status"] == "pass":
            group["accuracy_fail" if row["accuracy_status"] == "fail" else "pass"] += n
        elif row["function_status"] == "unsupported":
            group["unsupported"] += n
        else:
            group["function_fail"] += n
            stage = row["fail_stage"] or row["function_status"]
            group["stage_fail"][stage] = group["stage_fail"].get(stage, 0) + n
    for group in groups.values():
        group['invalid'] = group.get('invalid', 0)
        group['valid_total'] = group['total'] - group['invalid'] - group['unsupported']
    return {"backend": backend, "dim": dim, "npu_arch": arch,
            "groups": sorted(groups.values(), key=lambda g: -g["total"])}


def perf_pair(store: Store, x: str, y: str, dim: str = "all", arch: str | None = None, q=None, results=None, selected_backends=None, chips=None) -> dict:
    """x measured against baseline y; buckets are stored once per unordered pair."""
    if x == y:
        raise QueryError("x and y must differ")
    flip = x > y
    bx, by = (y, x) if flip else (x, y)
    conn = store.reader()
    clause, args = _arch_clause(arch)
    query = search.visual_query(q, results, selected_backends, chips)
    if query:
        rows = search.filtered_perf(conn, query, bx, by, dim, arch, store.setting(conn, "perf.tie_threshold"))
    else:
        rows = db.fetch_all(conn, 'overview.perf_buckets',
            "SELECT dim_value, verdict, ratio_bin, SUM(count) AS n, SUM(sum_log) AS s FROM stats.perf_pair_buckets "
            f"WHERE backend_x=? AND backend_y=? AND dim=?{clause} GROUP BY 1,2,3", (bx, by, dim) + args)
    swap = {"faster": "slower", "slower": "faster", "tie": "tie"}
    groups = {}
    for row in rows:
        verdict, rbin, s = row["verdict"], row["ratio_bin"], row["s"]
        if flip:
            verdict, rbin, s = swap[verdict], -rbin - 1, -s
        group = groups.setdefault(row["dim_value"], {"value": row["dim_value"], "total": 0, "faster": 0,
                                                     "tie": 0, "slower": 0, "_log": 0.0, "histogram": {}})
        group["total"] += row["n"]
        group[verdict] += row["n"]
        group["_log"] += s
        group["histogram"][rbin] = group["histogram"].get(rbin, 0) + row["n"]
    out = []
    for group in groups.values():
        group["geomean_ratio"] = 2 ** (group.pop("_log") / group["total"]) if group["total"] else None
        group["histogram"] = [{"bin": b, "log2_low": b / RATIO_BINS_PER_OCTAVE, "count": c}
                              for b, c in sorted(group["histogram"].items())]
        out.append(group)
    tie = store.setting(conn, "perf.tie_threshold")
    return {"x": x, "y": y, "dim": dim, "npu_arch": arch, "tie_threshold": tie,
            "verdict_rule": "ratio = kernel(x)/kernel(y); faster if ratio <= 1/(1+t), slower if >= 1+t",
            "groups": sorted(out, key=lambda g: -g["total"])}


def dims(store: Store) -> list:
    return ["all"] + [row[0] for row in db.fetch_all(store.reader(), 'overview.dimensions',
        "SELECT name FROM feature_registry WHERE groupable=1 ORDER BY name")]


_CASE_COLUMNS = ("case_id, case_key, case_source, case_revision, is_dynamic, shape_count, node_count, op_types, "
                 "dtypes, max_dim, max_numel, external_ref, first_seen_at, updated_at, "
                 "(SELECT group_concat(v.value, ',') FROM case_features f JOIN feature_registry r "
                 "ON r.feature_id=f.feature_id JOIN feature_values v ON v.value_id=f.value_id "
                 "WHERE f.case_id=cases.case_id AND r.name='op_display') AS op_display")
_EXEC_COLUMNS = ("e.exec_id, e.exec_uuid, e.case_revision, e.backend, e.npu_arch, e.user_id, e.client_id, "
                 "e.run_id, e.run_kind, e.invalid_reason, e.function_status, e.fail_stage, e.accuracy_status, e.accuracy_ref, "
                 "e.max_abs_err, e.max_rel_err, e.compile_ns, e.kernel_ns, e.e2e_ns, e.created_at, "
                 "(SELECT COALESCE(u.display_name, u.user_id) FROM users u WHERE u.user_id=e.user_id) AS user_name, "
                 "(SELECT c.display_name FROM clients c WHERE c.client_id=e.client_id) AS client_name, "
                 "(e.detail_content_id IS NOT NULL) AS has_detail")


def case_page(store: Store, *, after: int | None = None, limit: int = 50, backend: str | None = None,
              status: str | None = None, arch: str | None = None, case_key: str | None = None,
              case_id: int | None = None, q: str | None = None, results=None, selected_backends=None, chips=None,
              page: int | None = None, keys_only: bool = False, view="full") -> dict:
    """Case groups newest first, each with its latest executions (design 6.3)."""
    if not 1 <= limit <= MAX_PAGE:
        raise QueryError(f"limit must be 1..{MAX_PAGE}")
    if status is not None and status not in ("pass", "fail", "function_fail", "accuracy_fail"):
        raise QueryError("status must be pass, fail, function_fail or accuracy_fail")
    if status is not None and backend is None:
        raise QueryError("status filter requires backend")
    if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
        raise QueryError("page must be a positive integer")
    if page is not None and after is not None:
        raise QueryError("page and after cannot be combined")
    conn = store.reader()
    cursor = after if after is not None else 1 << 62
    query = search.visual_query(q, results, selected_backends, chips)
    if case_id is None and case_key is None:
        if query is not None and (backend is not None or status is not None):
            raise QueryError("combine backend/status into q, e.g. backend:af-mlir status:fail")
        if query is None and backend is not None:
            query = search.Query(head=[("e.backend=?", [backend])])
            if arch is not None:
                query.head.append(("e.npu_arch=?", [arch]))
            if status is not None:
                query.head.append((search.STATUS[status], []))
    if view not in {'full', 'rows', 'count'}:
        raise QueryError('invalid list view')
    cohort = selection(query, case_id=case_id, case_key=case_key)
    if view == 'count':
        total = cohort.count(conn)
        return dict(total=total, total_pages=(total + limit - 1) // limit)
    if keys_only:
        return {"case_keys": cohort.keys(conn)}
    has_next = None
    if page is not None and view == 'rows':
        ids = [r[0] for r in db.fetch_all(conn, 'cases.rows',
            f'{cohort.sql} ORDER BY 1 DESC LIMIT ? OFFSET ?',
            (*cohort.args, limit + 1, (page - 1) * limit))]
        has_next = len(ids) > limit
        ids = ids[:limit]
        total = total_pages = None
    elif page is None:
        ids = cohort.after(conn, cursor, limit)
    else:
        historical_batch = search.has_batch(q)
        ids, total, page, total_pages = cohort.page(
            conn, page, limit, count_cache=None if historical_batch else store.case_count_cache,
            selection_cache=None if historical_batch else store.case_selection_cache)
    groups = []
    if ids:
        placeholders = ','.join('?' for _ in ids)
        cases = {row['case_id']: dict(row) for row in db.fetch_all(conn, 'cases.details',
            f"SELECT {_CASE_COLUMNS} FROM cases WHERE case_id IN ({placeholders})", ids)}
        heads = {row[0] for row in db.fetch_all(conn, 'cases.heads',
            f"SELECT exec_id FROM execution_heads WHERE case_id IN ({placeholders})", ids)}
        comparisons = {}
        for row in db.fetch_all(conn, 'cases.comparisons',
                f"SELECT * FROM case_comparisons WHERE case_id IN ({placeholders})", ids):
            comparisons.setdefault(row['case_id'], []).append(dict(row))
        # Bounded index seeks per case avoid ranking its entire execution history.
        branch = (f"SELECT * FROM (SELECT {_EXEC_COLUMNS}, e.case_id FROM executions e "
                  "WHERE e.case_id=? ORDER BY e.created_at DESC, e.exec_id DESC LIMIT ?)")
        executions = {}
        for row in db.fetch_all(conn, 'cases.executions', ' UNION ALL '.join(branch for _ in ids),
                tuple(value for cid in ids for value in (cid, MAX_EXECUTIONS_PER_CASE + 1))):
            execution = dict(row)
            cid = execution.pop('case_id')
            execution['is_head'] = execution['exec_id'] in heads
            execution['stale_graph'] = execution['case_revision'] != cases[cid]['case_revision']
            executions.setdefault(cid, []).append(execution)
        from autofusex.server.plog_summary import attach_many
        attach_many(conn, [row for records in executions.values() for row in records], store.summary_cache)
        for cid in ids:
            records = executions.get(cid, [])
            groups.append({"case": cases[cid], "executions": records[:MAX_EXECUTIONS_PER_CASE],
                           "comparisons": comparisons.get(cid, []),
                           "more_executions": len(records) > MAX_EXECUTIONS_PER_CASE})
    next_cursor = ids[-1] if len(ids) == limit and case_key is None and case_id is None else None
    if page is not None:
        return {"groups": groups, "page": page, "page_size": limit,
                "total": total, "total_pages": total_pages, **({"has_next": has_next} if view == "rows" else {})}
    return {"groups": groups, "next_cursor": next_cursor}


def _environment_summary(env, detail):
    """Use the same saved values and context fallbacks as the case detail view."""
    out = {k: env[k] for k in env.keys() if k not in ("env_id", "env_hash")}
    contexts = (detail or {}).get("contexts")
    context = contexts.get("environment") if isinstance(contexts, dict) else None
    context = context if isinstance(context, dict) else {}
    for name, source in (("cann", "cann"), ("torch", "torch"), ("torch_npu", "torch_npu"),
                         ("python", "python"), ("afx", "package_version"), ("cpu_arch", "machine")):
        out[name] = out[name] or context.get(source)
    for name in ("autofuse_commit", "autofuse_binary", "triton", "device_model"):
        out[name] = context.get(name)
    return out


def execution_detail(store: Store, exec_uuid: str, *, log_limit: int = 64 * 1024, view="full") -> dict | None:
    if view not in {"full", "summary"}:
        raise QueryError("invalid execution view")
    conn = store.reader()
    row = db.fetch_one(conn, 'executions.detail',
        f"SELECT {_EXEC_COLUMNS}, e.case_id, e.env_id, e.log_content_id FROM executions e "
                       "WHERE e.exec_uuid=?", (exec_uuid,))
    if row is None:
        return None
    out = dict(row)
    fallback_summary = db.fetch_one(conn, 'executions.summary',
        'SELECT log_summary FROM executions WHERE exec_id=?', (out['exec_id'],))[0]
    env = db.fetch_one(conn, 'executions.environment',
        "SELECT * FROM environments WHERE env_id=?", (out.pop("env_id"),))
    out["case_key"] = db.fetch_one(conn, 'executions.case_key',
        "SELECT case_key FROM cases WHERE case_id=?", (out["case_id"],))[0]
    out["shapes"] = [dict(r) for r in db.fetch_all(conn, 'executions.shapes',
        "SELECT shape_index, function_status, accuracy_status, max_abs_err, max_rel_err, kernel_ns, e2e_ns "
        "FROM execution_shapes WHERE exec_id=? ORDER BY shape_index", (out["exec_id"],))]
    detail_id = db.fetch_one(conn, 'executions.detail_content',
        "SELECT detail_content_id FROM executions WHERE exec_id=?", (out["exec_id"],))[0]
    if detail_id is not None:
        data = get_content(conn, detail_id)
        out["detail"] = json.loads(data) if data is not None else None
    out["env"] = _environment_summary(env, out.get("detail"))
    log_id = out.pop("log_content_id")
    if view == "summary":
        out["logs_deferred"] = True
    if log_id is not None and view == "full":
        data = get_content(conn, log_id)
        if data is None:  # restored from a core snapshot newer than its content snapshot
            out["log_missing"] = True
        else:
            out["log"] = data[:log_limit].decode(errors="replace")
            out["log_truncated"] = len(data) > log_limit
    from autofusex.server.error_logs import presentation, summary
    out['diagnostics'] = presentation(out.get('detail'), out.get('log'), fallback_summary)
    out['log_summary'] = summary(out.get('detail'), out.get('log'), fallback_summary)
    return out


def case_history(store: Store, case_key: str, *, after=None, limit: int = 50, view="full") -> dict:
    """Every execution of one case, newest first, cursor = exec_id of the last row."""
    if not 1 <= limit <= 200:
        raise QueryError("limit must be 1..200")
    if view not in {"full", "rows"}:
        raise QueryError("invalid history view")
    conn = store.reader()
    case = db.fetch_one(conn, 'cases.history_detail',
        f"SELECT {_CASE_COLUMNS} FROM cases WHERE case_key=?", (case_key,))
    if case is None:
        raise QueryError("case not found")
    case = dict(case)
    case['coverage_exclusions'] = [dict(r) for r in db.fetch_all(conn, 'cases.coverage_exclusions',
        "SELECT o.backend,o.npu_arch,'no_autofuse_coverage' AS reason,o.task_id,o.installed,o.observed_at,"
        "o.environment_key,o.environment,o.evidence,o.case_revision,u.user_id,u.display_name AS user_name,"
        "cl.hostname AS client_name FROM coverage_observations o "
        "JOIN retest_tasks t ON t.task_id=o.task_id LEFT JOIN clients cl ON cl.client_id=t.client_id "
        "LEFT JOIN users u ON u.user_id=cl.user_id WHERE o.case_id=? AND o.case_revision=?", (case['case_id'], case['case_revision']))]
    for observation in case['coverage_exclusions']:
        observation['environment'] = json.loads(observation['environment'])
        observation['evidence'] = json.loads(observation['evidence'])
    rows = [dict(r) for r in db.fetch_all(conn, 'cases.history',
        f"SELECT {_EXEC_COLUMNS}, e.env_id, e.detail_content_id FROM executions e "
        "WHERE e.case_id=? AND e.exec_id<? ORDER BY e.exec_id DESC LIMIT ?", (case["case_id"], after if after is not None else 1 << 62, limit))]
    environments = {}
    if rows and view == "full":
        env_ids = tuple(dict.fromkeys(row["env_id"] for row in rows))
        marks = ",".join("?" for _ in env_ids)
        environments = {env["env_id"]: env for env in db.fetch_all(conn, 'cases.history_environments',
            f"SELECT * FROM environments WHERE env_id IN ({marks})", env_ids)}
    heads = {r[0] for r in db.fetch_all(conn, 'cases.history_heads',
        "SELECT exec_id FROM execution_heads WHERE case_id=?", (case["case_id"],))}
    for row in rows:
        detail_id = row.pop("detail_content_id")
        env_id = row.pop("env_id")
        if view == "full":
            data = get_content(conn, detail_id) if detail_id is not None else None
            row["env"] = _environment_summary(environments[env_id], json.loads(data) if data else None)
        row["is_head"] = row["exec_id"] in heads
        row["stale_graph"] = row["case_revision"] != case["case_revision"]
    from autofusex.server.plog_summary import attach_many
    attach_many(conn, rows, store.summary_cache)
    total = db.fetch_one(conn, 'cases.history_count',
        "SELECT COUNT(*) FROM executions WHERE case_id=?", (case["case_id"],))[0]
    return {"case": case, "executions": rows, "total": total,
            "next_cursor": rows[-1]["exec_id"] if len(rows) == limit else None}


def case_spec(store: Store, case_key: str) -> dict:
    """Graph metadata saved with the case (nodes with display names, shape variants, weights)."""
    conn = store.reader()
    row = db.fetch_one(conn, 'cases.spec', "SELECT spec_content_id FROM cases WHERE case_key=?", (case_key,))
    if row is None:
        raise QueryError("case not found")
    if row[0] is None:
        return {}
    data = get_content(conn, row[0])
    return json.loads(data) if data is not None else {}


def clients(store: Store) -> list:
    result = []
    for row in db.fetch_all(store.reader(), 'clients.list',
        "SELECT client_id, user_id, machine_id, display_name, hostname, npu_arch, afx_version, first_seen_at, "
        "last_seen_at, last_heartbeat_at, workload_states, target_afx_version, update_status, "
        "agent_capability, agent_capability_at "
        "FROM clients WHERE deleted_at IS NULL ORDER BY last_seen_at DESC"):
        item = dict(row)
        if isinstance(item.get("agent_capability"), str):
            try:
                item["agent_capability"] = json.loads(item["agent_capability"])
            except ValueError:
                item["agent_capability"] = None
        result.append(item)
    return result


def settings(store: Store) -> dict:
    return store.settings()


def as_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
