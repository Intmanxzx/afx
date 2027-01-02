"""Read models for issues, using the shared DB execution policy.

Lifecycle mutations remain in the business module. Public wrappers preserve
existing callers, including reads within an active write transaction.
"""
from __future__ import annotations

from autofusex.server import db
from autofusex.server.case_result_order import case_result_rank
from autofusex.server.store import Store
from autofusex.server.issues import IssueError, _display_issue, REPRO_LIMIT


_ISSUE_COLUMNS = ("issue_id, dimension, backend, category, title, log_summary, status, priority, case_count, "
                  "owner_user, previous_owner, agent_id, lease_expires_at, fix_version, fix_sha256, fix_ref, pr_url, pr_verification, knowledge_id, caused_by, "
                  "duplicate_of, close_reason, round_no, first_seen_at, last_seen_at, claimed_at, resolved_at, "
                  "updated_at, treatment, primary_category, cluster_generation, similar_to, frozen_at, comparison_scope, pair_no, issue_type, current_report_id, membership_status, "
                  "mainline_status, mainline_run_id, mainline_at, mainline_passed_cases, mainline_failed_cases, mainline_failure_reason, attrs")


_ISSUE_RANK = "CASE WHEN status IN ('claimed','verifying','regressing','summarizing') THEN 0 WHEN status='open' THEN 1 ELSE 2 END"


_ISSUE_ORDER = f"{_ISSUE_RANK} ASC, case_count DESC, issue_no DESC"


def affected_backends(conn, issue_id):
    return [r[0] for r in db.fetch_all(conn, 'issues.backends',
        "SELECT DISTINCT backend FROM issue_cases WHERE issue_id=? "
            "AND role='affected' ORDER BY backend", (issue_id,))]


def issue_classifications(conn, issue_id):
    # Current membership carries the same attribution shown in discovery. Older
    # issues may retain a stage-only category, so never parse it as an execution.
    rows = db.fetch_all(conn, 'issues.classifications',
        "SELECT DISTINCT e.function_status,e.fail_stage,e.accuracy_status,e.accuracy_ref,e.invalid_reason "
        "FROM issue_current ic JOIN executions e INDEXED BY executions_issue_classification ON e.exec_id=ic.exec_id WHERE ic.issue_id=? "
        "ORDER BY e.function_status,e.fail_stage", (issue_id,))
    return [dict(row) for row in rows]


def list_issues(store, *, dimension=None, backend=None, status=None, q=None, after=None,
                limit=50, page=None, results=None, selected_backends=None, chips=None,
                categories=None, treatment=None, scope="all", case_q=None, comparison_scope=None, issue_type=None,
                membership_status=None, current_case=None, mainline_status=None, view="full", associations=True, owner=None):
    from autofusex.server import search
    if view not in {"full", "rows", "count"}:
        raise IssueError("invalid", "invalid list view")
    if not 1 <= limit <= 200 or (page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1)):
        raise IssueError("invalid", "invalid page or limit")
    if page is not None and after is not None:
        raise IssueError("invalid", "page and after cannot be combined")
    if scope not in {"all", "current"}:
        raise IssueError("invalid", "scope must be all or current")
    # The issue page's single search box is also used to find a problem by a
    # full case key. Route the long generated key through the indexed case
    # membership query instead of applying a broad issue-text LIKE predicate
    # and then counting every related case.
    if case_q is None and search.is_long_case_key(q):
        case_q, q = q.strip(), None
    query = search.visual_query(case_q, results, selected_backends or backend, chips)
    if query and results and results != 'none':
        from autofusex.server.result_categories import filter_sql
        values = [v for v in results.split(',') if v != 'none']
        query.head[-1] = filter_sql(values)
    hs, ha = query.head_sql() if query else ("1", [])
    cs, ca = query.case_sql() if query else ("1", [])
    membership = ("FROM issue_cases ic JOIN cases c ON c.case_id=ic.case_id "
                  "CROSS JOIN executions e ON e.exec_id=COALESCE(ic.first_exec_id,ic.last_exec_id) ")
    match = "ic.issue_id=issues.issue_id AND ic.role='affected'"
    if scope == "current":
        membership = ("FROM issue_current ic JOIN cases c ON c.case_id=ic.case_id "
                      "JOIN executions e ON e.exec_id=ic.exec_id ")
        match = "ic.issue_id=issues.issue_id"
    match += f" AND ({hs}) AND ({cs})"
    membership = membership.replace('executions e', 'executions e INDEXED BY executions_filter') if scope == 'all' else membership.replace('executions e',
        'executions e INDEXED BY executions_result_filter'
        if '(CASE' in hs and 'case_comparisons' not in hs else search.execution_source(hs))
    if not query or not query.case:
        membership = membership.replace('JOIN cases c ON c.case_id=ic.case_id ', '')
    if scope == 'all' and 'case_comparisons' not in hs:
        # The trigger-maintained projection contains first-failure filter fields.
        # Avoid random lookups into the full execution history on every page.
        membership = ('FROM issue_case_evidence e ' +
                      ('JOIN cases c ON c.case_id=e.case_id ' if query and query.case else ''))
        match = match.replace('ic.', 'e.')
    match_args = [*ha, *ca]
    where, args = [], []
    if owner:
        where.append("issues.owner_user=?")
        args.append(owner)
    if issue_type:
        from autofusex.server.issue_assignment import TYPES
        types = issue_type.split(',')
        if not set(types) <= TYPES:
            raise IssueError('invalid', 'invalid issue type')
        where.append('issues.issue_type IN (' + ','.join('?' for _ in types) + ')')
        args.extend(types)
    if membership_status:
        if membership_status not in {'active', 'empty', 'merged'}:
            raise IssueError('invalid', 'invalid membership status')
        where.append('issues.membership_status=?')
        args.append(membership_status)
    if comparison_scope is not None:
        scopes = comparison_scope.split(',')
        if not set(scopes) <= {'general', 'mlir', 'none'}:
            raise IssueError('invalid', 'comparison_scope must be general or mlir')
        where.append('issues.comparison_scope IN (' + ','.join('?' for _ in scopes) + ')')
        args.extend(scopes)
    for column, value in (("dimension", dimension), ("status", status), ("treatment", treatment),
                          ("primary_category", categories)):
        if value:
            values = value.split(",")
            if len(values) > 20:
                raise IssueError("invalid", "too many filter values")
            where.append(f"issues.{column} IN ({','.join('?' for _ in values)})")
            args.extend(values)
    if q:
        if len(q) > 128:
            raise IssueError("invalid", "q must be at most 128 characters")
        where.append("(issue_id LIKE ? OR title LIKE ? OR log_summary LIKE ?)")
        args.extend(["%" + q + "%"] * 3)
    if current_case:
        if len(current_case) > 256:
            raise IssueError("invalid", "current_case must be at most 256 characters")
        pattern = "%" + current_case.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        where.append("EXISTS (SELECT 1 FROM issue_current cur JOIN cases cc ON cc.case_id=cur.case_id "
                     "WHERE cur.issue_id=issues.issue_id AND (cc.case_key LIKE ? ESCAPE '\\' "
                     "OR cc.external_ref LIKE ? ESCAPE '\\'))")
        args.extend([pattern, pattern])
    if mainline_status:
        values = mainline_status.split(",")
        if len(values) > 3 or not set(values) <= {"unverified", "pass", "fail"}:
            raise IssueError("invalid", "invalid mainline status")
        where.append("COALESCE(NULLIF(issues.mainline_status,''),'unverified') IN (" + ','.join('?' for _ in values) + ")")
        args.extend(values)
    # A plain current-scope page only needs to test issue_current and count
    # the issues on the selected page. Materializing every current member
    # before pagination makes the default page scan the whole execution set.
    filtered_membership = bool(query) and scope == 'current'
    cohort = ""
    if filtered_membership:
        # Build matching issue membership once, rather than probing executions
        # separately for every issue in both count and page queries.
        member_predicate = match.replace("ic.issue_id=issues.issue_id", "1")
        if where:
            member_predicate += " AND ic.issue_id IN (SELECT issue_id FROM issues WHERE " + " AND ".join(where) + ")"
            match_args.extend(args)
        cohort = (f"WITH matched AS MATERIALIZED (SELECT ic.issue_id, "
                  f"COUNT(DISTINCT ic.case_id) AS matched_case_count {membership} "
                  f"WHERE {member_predicate} GROUP BY ic.issue_id) ")
        where.append("issues.issue_id IN (SELECT issue_id FROM matched)")
    elif query:
        where.append(f"EXISTS (SELECT 1 {membership} WHERE {match})")
        args.extend(match_args)
    elif scope == "current":
        where.append("EXISTS (SELECT 1 FROM issue_current ic WHERE ic.issue_id=issues.issue_id)")
    offset = 0
    if after is not None:
        try:
            offset = int(after)
            if offset < 0: raise ValueError()
        except (ValueError, TypeError):
            raise IssueError("invalid", "after must be a nonnegative offset")
    clause = "WHERE " + " AND ".join(where) if where else ""
    conn = store.reader()
    with db.snapshot(conn):
        total = None if view == 'rows' else db.fetch_one(conn, 'issues.count', cohort + f"SELECT COUNT(*) FROM issues {clause}", [*(match_args if filtered_membership else []), *args])[0]
        if view == "count":
            return dict(total=total, total_pages=(total + limit - 1) // limit)
        pages = (total + limit - 1) // limit if total is not None else None
        if page is not None:
            page = min(page, max(1, pages)) if pages is not None else page; offset = (page - 1) * limit
        # Limit the issue cohort before counting its members. Otherwise SQLite
        # evaluates the correlated count for every issue before the sort/limit.
        matched_count = ("(SELECT matched_case_count FROM matched WHERE matched.issue_id=issues.issue_id)"
                         if filtered_membership else
                         f"(SELECT COUNT(DISTINCT {'e' if 'FROM issue_case_evidence' in membership else 'ic'}.case_id) {membership} WHERE {match})")
        rows = db.fetch_all(conn, 'issues.page', cohort + f"SELECT {_ISSUE_COLUMNS}, "
            f"{matched_count} AS matched_case_count "
            f"FROM (SELECT * FROM issues {clause} ORDER BY "
            "CASE WHEN owner_user IS NOT NULL AND lease_id IS NOT NULL THEN 0 ELSE 1 END, "
            "CASE treatment WHEN 'high' THEN 0 WHEN 'normal' THEN 1 WHEN 'low' THEN 2 ELSE 3 END, "
            f"{_ISSUE_RANK}, case_count DESC, issue_no DESC LIMIT ? OFFSET ?) AS issues "
            "ORDER BY CASE WHEN owner_user IS NOT NULL AND lease_id IS NOT NULL THEN 0 ELSE 1 END, "
            "CASE treatment WHEN 'high' THEN 0 WHEN 'normal' THEN 1 WHEN 'low' THEN 2 ELSE 3 END, "
            f"{_ISSUE_RANK}, case_count DESC, issue_no DESC",
            [*match_args, *args, limit + (view == "rows"), offset])
        has_next = len(rows) > limit if view == "rows" else offset + limit < total
        items = [_display_issue(row) for row in rows[:limit]]
        if associations:
            enrich_issues(conn, items)
    return dict(issues=items, page=page or offset // limit + 1, page_size=limit,
                total=total, total_pages=pages, next_cursor=str(offset + limit) if has_next else None, **({"has_next": has_next} if view == "rows" else {}))


def enrich_issues(conn, items):
    """Read the selected page's associations in three bounded queries."""
    if not items:
        return
    by_id = {item['issue_id']: item for item in items}
    ids = list(by_id)
    placeholders = ','.join('?' for _ in ids)
    for item in items:
        item.update(backends=[], classifications=[], current_case_count=0, latest_retest=None)
    for row in db.fetch_all(conn, 'issues.page_backends',
            f"SELECT DISTINCT issue_id,backend FROM issue_cases WHERE issue_id IN ({placeholders}) "
            "AND role='affected' ORDER BY issue_id,backend", ids):
        by_id[row['issue_id']]['backends'].append(row['backend'])
    for row in db.fetch_all(conn, 'issues.page_classifications',
            "SELECT DISTINCT ic.issue_id,e.function_status,e.fail_stage,e.accuracy_status,"
            "e.accuracy_ref,e.invalid_reason FROM issue_current ic "
            f"JOIN executions e INDEXED BY executions_issue_classification ON e.exec_id=ic.exec_id WHERE ic.issue_id IN ({placeholders}) "
            "ORDER BY ic.issue_id,e.function_status,e.fail_stage", ids):
        value = dict(row)
        by_id[value.pop('issue_id')]['classifications'].append(value)
    for row in db.fetch_all(conn, 'issues.page_current_counts',
            f"SELECT issue_id,COUNT(DISTINCT case_id) AS n FROM issue_current "
            f"WHERE issue_id IN ({placeholders}) GROUP BY issue_id", ids):
        by_id[row['issue_id']]['current_case_count'] = row['n']
    for issue_id in ids:
        row = db.fetch_one(conn, 'issues.page_latest_retest',
            "SELECT e.exec_id,e.exec_uuid,e.case_id,c.case_key,e.backend,e.npu_arch,"
            "e.function_status,e.fail_stage,e.accuracy_status,e.log_summary,e.created_at,e.run_id "
            "FROM issue_cases ic JOIN cases c ON c.case_id=ic.case_id "
            "JOIN executions e ON e.case_id=ic.case_id AND e.run_kind='retest' "
            "WHERE ic.issue_id=? AND ic.role='affected' "
            "ORDER BY e.created_at DESC,e.exec_id DESC LIMIT 1", (issue_id,))
        if row:
            value = dict(row)
            passed = value['function_status'] == 'pass' and value['accuracy_status'] in (None, 'pass')
            value['result'] = 'pass' if passed else 'fail'
            by_id[issue_id]['latest_retest'] = value


def _agent_clusters(conn, issue_id: str) -> list[dict]:
    clusters = []
    rows = db.fetch_all(conn, 'issues.agent_clusters',
        "SELECT cluster_id, dimension, root_cause_family, title, summary, status, confidence, updated_at "
        "FROM agent_clusters WHERE issue_id=? AND status<>'merged' ORDER BY updated_at DESC",
        (issue_id,))
    for row in rows:
        cluster = dict(row)
        cluster["member_count"] = db.fetch_one(conn, 'issues.agent_cluster_members',
            "SELECT COUNT(*) FROM agent_cluster_cases WHERE cluster_id=?", (row["cluster_id"],))[0]
        finding = db.fetch_one(conn, 'issues.agent_cluster_finding',
            "SELECT f.finding_json FROM agent_cluster_cases cc JOIN agent_findings f ON f.task_id=cc.analysis_task_id "
            "WHERE cc.cluster_id=? ORDER BY f.created_at DESC LIMIT 1", (row["cluster_id"],))
        if finding:
            try:
                import json
                value = json.loads(finding[0])
                if isinstance(value, dict):
                    cluster["representative_finding"] = {
                        key: value.get(key) for key in (
                            "primary_op", "summary", "root_cause_chain", "evidence", "ruled_out",
                            "missing_evidence", "suggested_fix", "verification_steps", "cause_code",
                            "root_cause_family", "failure_stage", "confidence")
                    }
            except (TypeError, ValueError):
                pass
        clusters.append(cluster)
    return clusters


def detail(conn, issue_id: str, *, repro: bool = False, view="full") -> dict:
    with db.snapshot(conn):
        row = db.fetch_one(conn, 'issues.detail', f"SELECT {_ISSUE_COLUMNS} FROM issues WHERE issue_id=?", (issue_id,))
        if row is None:
            raise IssueError("not_found", "issue not found", 404)
        out = _display_issue(row)
        if isinstance(out.get("attrs"), str):
            try:
                import json
                attrs = json.loads(out["attrs"])
                if isinstance(attrs, dict):
                    out["auto_repair_note"] = attrs.get("auto_repair_note")
                    out["auto_repair_at"] = attrs.get("auto_repair_at")
            except (TypeError, ValueError):
                pass
        out["agent_clusters"] = _agent_clusters(conn, issue_id)
        if view == "basic":
            return out
        if view not in {"full", "related"}:
            raise IssueError("invalid", "invalid detail view")
        pair = db.fetch_one(conn, 'issues.pair',
            'SELECT issue_id FROM issues WHERE dimension=? AND pair_no=? AND issue_id<>?', (out['dimension'], out['pair_no'], issue_id))
        out['paired_issue_id'] = pair[0] if pair else None
        out["backends"] = affected_backends(conn, issue_id)
        out["classifications"] = issue_classifications(conn, issue_id)
        out['current_case_count'] = db.fetch_one(conn, 'issues.current_count',
            'SELECT COUNT(DISTINCT case_id) FROM issue_current WHERE issue_id=?', (issue_id,))[0]
        out["rounds"] = [dict(r) for r in db.fetch_all(conn, 'issues.rounds',
            "SELECT round_no, kind, fix_version, fix_sha256, started_at, finished_at, outcome, pass_count, fail_count, "
            "invalid_count, (SELECT COUNT(*) FROM retest_tasks t WHERE t.issue_id=r.issue_id "
            "AND t.round_no=r.round_no) AS task_count, "
            "(SELECT COUNT(*) FROM retest_tasks t WHERE t.issue_id=r.issue_id "
            "AND t.round_no=r.round_no AND t.status='done' AND t.result IN ('skip','fail') "
            "AND t.detail='no_autofuse_coverage') AS no_autofuse_count, "
            "(SELECT COUNT(*) FROM retest_tasks t WHERE t.issue_id=r.issue_id AND t.round_no=r.round_no "
            "AND t.status IN ('pending','leased') AND t.retry_environment_key IS NOT NULL) AS retry_waiting "
            "FROM issue_rounds r WHERE issue_id=? ORDER BY round_no", (issue_id,))]
        from autofusex.server import environment_wait
        pinned = [dict(r) for r in db.fetch_all(conn, 'issues.round_pinned',
            "SELECT t.task_id, t.issue_id, t.round_no, t.status, t.assigned_user, t.retry_environment_key "
            "FROM retest_tasks t INDEXED BY retest_tasks_round WHERE t.issue_id=? AND t.status IN ('pending','leased') "
            "AND t.retry_environment_key IS NOT NULL", (issue_id,))]
        environment_wait.annotate(conn, pinned)
        for rnd in out["rounds"]:
            rnd["waiting_environment"] = sum(1 for t in pinned if t['round_no'] == rnd['round_no'] and t['waiting_environment'])
        out["events"] = [] if view == "related" else [dict(r) for r in db.fetch_all(conn, 'issues.events',
            "SELECT at, actor, kind, from_status, to_status, detail FROM issue_events WHERE issue_id=? "
            "ORDER BY event_id DESC LIMIT 50", (issue_id,))]
        out["arches"] = [r[0] for r in db.fetch_all(conn, 'issues.arches',
            "SELECT DISTINCT npu_arch FROM issue_cases WHERE issue_id=? AND role='affected' AND stale=0", (issue_id,))]
        if repro:
            out["repro"] = _repro(conn, issue_id, out["backend"])
            from autofusex.server import knowledge
            out["related_knowledge"] = knowledge.related(conn, out)
        return out


def _repro(conn, issue_id, backend):
    rows = db.fetch_all(conn, 'issues.repro',
        "SELECT c.case_key, c.case_source, ic.npu_arch, ic.backend, e.exec_uuid FROM issue_current ic "
        "JOIN cases c ON c.case_id=ic.case_id JOIN executions e ON e.exec_id=ic.exec_id "
        "WHERE ic.issue_id=? ORDER BY ic.exec_id DESC LIMIT ?", (issue_id, REPRO_LIMIT))
    cases = []
    for row in rows:
        command = (f"afx replay {row['case_key']} --backend {row['backend']}" if row["case_source"] == "nnsmith"
                   else None)
        cases.append({"case_key": row["case_key"], "case_source": row["case_source"], "npu_arch": row["npu_arch"],
                      "backend": row["backend"], "exec_uuid": row["exec_uuid"], "command": command})
    return {"cases": cases, "truncated": len(rows) == REPRO_LIMIT}


def issue_detail(store: Store, issue_id: str, *, view="full") -> dict:
    return detail(store.reader(), issue_id, view=view)


def issue_cases(store, issue_id, role="affected", after=None, limit=100, scope='all', page=None):
    if role not in {"affected", "regression"}:
        raise IssueError("invalid", "invalid role")
    if scope not in {'all', 'current', 'history'} or (role != 'affected' and scope != 'all'):
        raise IssueError('invalid', 'invalid case scope')
    if page is not None and after is not None:
        raise IssueError('invalid', 'page and after are mutually exclusive')
    if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
        raise IssueError('invalid', 'page must be positive')
    offset = int(after or 0)
    if not 0 <= offset or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise IssueError('invalid', 'invalid pagination')

    history = " AND (cur.issue_id IS NULL OR cur.issue_id<>ic.issue_id)" if scope == 'history' else ''
    conn = store.reader()
    with db.snapshot(conn):
        if scope == 'current':
            total = db.fetch_one(conn, 'issues.current_cases_count',
                "SELECT COUNT(*) FROM issue_current WHERE issue_id=?", (issue_id,))[0]
        else:
            total_sql = "SELECT COUNT(*) FROM issue_cases ic WHERE ic.issue_id=? AND ic.role=?"
            if scope == 'history':
                total_sql += (" AND NOT EXISTS(SELECT 1 FROM issue_current cur "
                              "WHERE cur.case_id=ic.case_id AND cur.npu_arch=ic.npu_arch "
                              "AND cur.backend=ic.backend AND cur.issue_id=ic.issue_id)")
            total = db.fetch_one(conn, 'issues.issue_cases_count', total_sql, (issue_id, role))[0]
        total_pages = (total + limit - 1) // limit
        if page is not None:
            page = min(page, total_pages) if total_pages else 1
            offset = (page - 1) * limit

        next_cursor = offset + limit
        if scope == 'current':
            rows = db.fetch_all(conn, 'issues.current_cases',
                "SELECT ic.case_id,c.case_key,c.external_ref,ic.npu_arch,ic.backend,e.exec_uuid,e.run_kind, "
                "e.function_status,e.fail_stage,e.accuracy_status,e.accuracy_ref,e.invalid_reason, "
                "ic.issue_id AS current_issue_id,1 AS is_current,NULL AS result, "
                "rp.status AS repair_status,rp.reason AS repair_reason,rp.updated_at AS repair_updated_at, "
                "he.function_status AS head_function_status,he.fail_stage AS head_fail_stage, "
                "he.accuracy_status AS head_accuracy_status,he.accuracy_ref AS head_accuracy_ref, "
                "he.invalid_reason AS head_invalid_reason,he.exec_uuid AS head_exec_uuid,he.run_kind AS head_run_kind "
                "FROM issue_current ic JOIN cases c USING(case_id) JOIN executions e ON e.exec_id=ic.exec_id "
                "LEFT JOIN issue_repair_progress rp ON rp.issue_id=ic.issue_id AND rp.case_id=ic.case_id "
                "LEFT JOIN executions he ON he.exec_id=(SELECT latest.exec_id FROM executions latest "
                "WHERE latest.case_id=c.case_id AND latest.case_revision=c.case_revision "
                "AND latest.backend=ic.backend AND latest.npu_arch=ic.npu_arch "
                "ORDER BY latest.created_at DESC,latest.exec_id DESC LIMIT 1) "
                f"WHERE ic.issue_id=? ORDER BY {case_result_rank('NULL', execution='he')}, "
                "ic.case_id,ic.npu_arch,ic.backend LIMIT ? OFFSET ?",
                (issue_id, limit, offset))
            rows = [dict(row) for row in rows]
            if rows:
                case_ids = list(dict.fromkeys(row['case_id'] for row in rows))
                placeholders = ','.join('?' for _ in case_ids)
                # Visit the sparse transfer table once for the page.
                transfers = db.fetch_all(conn, 'issues.current_case_transfers',
                    "SELECT t.case_id,t.npu_arch,t.required_backend,t.task_id,x.target_issue_id "
                    "FROM round_transfers x CROSS JOIN retest_tasks t ON t.task_id=x.task_id "
                    "JOIN cases c ON c.case_id=t.case_id AND c.case_revision=t.case_revision "
                    "WHERE t.issue_id=? AND t.detail='pending_issue_assignment' "
                    "AND EXISTS(SELECT 1 FROM issues WHERE issue_id=? AND status NOT IN ('closed','resolved')) "
                    f"AND t.case_id IN ({placeholders}) ORDER BY t.round_no DESC,t.task_id DESC",
                    (issue_id, issue_id, *case_ids))
                pending = {}
                for transfer in transfers:
                    pending.setdefault((transfer['case_id'], transfer['npu_arch'], transfer['required_backend']),
                                       (transfer['task_id'], transfer['target_issue_id']))
                for row in rows:
                    row['pending_task_id'], row['pending_target_issue_id'] = pending.get(
                        (row['case_id'], row['npu_arch'], row['backend']), (None, None))
        else:
            rows = db.fetch_all(conn, 'issues.history_cases',
                "SELECT task.task_id,task.detail,tr.target_issue_id, "
                "ic.case_id,c.case_key,c.external_ref,ic.npu_arch,ic.backend,ic.case_revision,ic.pick_reason,ic.stale,ic.round_no,ic.result,ic.added_at, "
                "rp.status AS repair_status,rp.reason AS repair_reason,rp.updated_at AS repair_updated_at, "
                "e.function_status,e.fail_stage,e.accuracy_status,e.accuracy_ref,e.invalid_reason,e.exec_uuid,e.run_kind, "
                "cur.issue_id AS current_issue_id,COALESCE(cur.issue_id=ic.issue_id,0) AS is_current, "
                "he.function_status AS head_function_status,he.fail_stage AS head_fail_stage, "
                "he.accuracy_status AS head_accuracy_status,he.accuracy_ref AS head_accuracy_ref,he.invalid_reason AS head_invalid_reason, "
                "he.exec_uuid AS head_exec_uuid,he.run_kind AS head_run_kind "
                "FROM issue_cases ic JOIN cases c USING(case_id) LEFT JOIN executions e ON e.exec_id=ic.last_exec_id "
                "LEFT JOIN issue_repair_progress rp ON rp.issue_id=ic.issue_id AND rp.case_id=ic.case_id "
                "LEFT JOIN retest_tasks task ON task.task_id=(SELECT t.task_id FROM retest_tasks t WHERE t.issue_id=ic.issue_id "
                "AND t.round_no=ic.round_no AND t.case_id=ic.case_id AND t.npu_arch=ic.npu_arch "
                "AND t.required_backend=ic.backend ORDER BY t.task_id DESC LIMIT 1) "
                "LEFT JOIN round_transfers tr ON tr.task_id=task.task_id "
                "LEFT JOIN issue_current cur ON cur.case_id=ic.case_id AND cur.npu_arch=ic.npu_arch "
                "LEFT JOIN executions he ON he.exec_id=(SELECT latest.exec_id FROM executions latest "
                "WHERE latest.case_id=c.case_id AND latest.case_revision=c.case_revision "
                "AND latest.backend=ic.backend AND latest.npu_arch=ic.npu_arch "
                "ORDER BY latest.created_at DESC,latest.exec_id DESC LIMIT 1) "
                "WHERE ic.issue_id=? AND ic.role=? " + history +
                f"ORDER BY {case_result_rank('ic.result', execution='he')}, "
                "ic.case_id,ic.npu_arch,ic.backend LIMIT ? OFFSET ?", (issue_id, role, limit, offset))
        if role == 'regression':
            from autofusex.server import regression
            rows = [dict(r, regression_exclusion=regression.exclusion(
                conn, issue_id, r['case_id'], r['npu_arch'], r['case_revision'])) for r in rows]
    return dict(cases=[dict(r) for r in rows],
                page=page if page is not None else offset // limit + 1,
                page_size=limit, total=total, total_pages=total_pages,
                next_cursor=next_cursor if len(rows) == limit and next_cursor < total else None)
