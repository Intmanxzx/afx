"""Regression case selection (design 2.1).

regression set = pinned cases (not counted in the budget) + four layers filled
in order with leftover quota rolling forward:
neighbor (shares features with the affected cases), sentinel (one per op
category x dtype), history (cases of resolved issues), stratified random.
Only cases whose current heads on both AF backends and the issue backends pass
on the same arch and current case revision are taken, including pinned cases.
The random seed is derived from issue and round so a
preview and the frozen selection agree.
"""
from __future__ import annotations
from autofusex.server import db as read_db

import hashlib
import random
import time

from autofusex.server.issues import _setting

RECENT_PER_VALUE = 3000
NEIGHBOR_WEIGHTS = {"op": 2, "op_category": 1, "dtype": 1}
LAYERS = ("neighbor", "sentinel", "history", "random")


def selection_seed(issue_id: str, round_no: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{issue_id}:{round_no}".encode()).digest()[:8], "big") >> 2


def exclusion(conn, issue_id, case_id, arch, revision):
    """Explain eligibility using committed ownership, pending marks and ordinary heads."""
    row = read_db.fetch_one(conn, 'regression.exclusion', """
        WITH required(backend) AS (
            SELECT backend FROM issue_cases WHERE issue_id=:issue AND role='affected' AND npu_arch=:arch
            UNION SELECT 'af-mlir' UNION SELECT 'af-legacy'
        )
        SELECT CASE
            WHEN :revision IS NOT NULL AND case_revision<>:revision THEN 'case_revision_changed'
            WHEN EXISTS (SELECT 1 FROM issue_current WHERE case_id=:cid AND npu_arch=:arch)
                THEN 'case_assigned'
            WHEN EXISTS (SELECT 1 FROM retest_tasks t JOIN issues i USING(issue_id)
                WHERE t.case_id=:cid AND t.npu_arch=:arch AND t.case_revision=cases.case_revision
                  AND t.detail='pending_issue_assignment' AND i.status NOT IN ('resolved','closed')
                  AND NOT EXISTS (SELECT 1 FROM retest_tasks newer WHERE newer.issue_id=t.issue_id
                      AND newer.case_id=t.case_id AND newer.case_revision=t.case_revision
                      AND newer.npu_arch=t.npu_arch AND newer.task_id>t.task_id
                      AND newer.status='done' AND newer.result IN ('pass','fail','skip')))
                THEN 'case_assignment_pending'
            WHEN EXISTS (SELECT 1 FROM required r WHERE NOT EXISTS (
                SELECT 1 FROM execution_heads h JOIN executions e USING(exec_id)
                WHERE h.case_id=:cid AND h.npu_arch=:arch AND h.backend=r.backend
                  AND e.case_revision=cases.case_revision AND e.function_status='pass' AND e.accuracy_status='pass'))
                THEN 'baseline_unavailable'
        END FROM cases WHERE case_id=:cid""", dict(issue=issue_id, cid=case_id, arch=arch, revision=revision))
    return row[0] if row else "case_missing"


def refresh(conn, case_id, arch=None):
    """Settle pending regression work. Keep leased work reportable until receipt or expiry."""
    from autofusex.server import retests
    from autofusex.server.store import now_ms
    tasks = read_db.fetch_all(conn, 'regression.pending_references', """
        SELECT t.* FROM issue_cases c CROSS JOIN issue_rounds r USING(issue_id,round_no)
        CROSS JOIN retest_tasks t USING(issue_id,round_no,case_id,npu_arch)
        WHERE c.case_id=? AND c.role='regression' AND r.kind='regress' AND r.finished_at IS NULL
          AND t.required_backend=c.backend AND t.status IN ('pending','leased') AND (? IS NULL OR c.npu_arch=?)""",
        (case_id, arch, arch))
    rounds = set()
    for task in tasks:
        reason = exclusion(conn, task['issue_id'], case_id, task['npu_arch'], task['case_revision'])
        if task['status'] == 'leased':
            conn.execute('UPDATE retest_tasks SET regression_exclusion=? WHERE task_id=?',
                         (reason, task['task_id']))
        elif reason:
            conn.execute("UPDATE retest_tasks SET status='done', result='skip', detail=?, finished_at=? WHERE task_id=?",
                         (reason, now_ms(), task['task_id']))
            retests.record_issue_result(conn, task, 'regression', 'skip')
            rounds.add((task['issue_id'], task['round_no']))
    for issue_id, number in sorted(rounds):
        retests._maybe_finish(conn, issue_id, number)


def round_plan(conn, issue, number):
    if issue['frozen_at'] is None:
        return [((cid, arch), reason) for cid, arch, reason in select(conn, issue, number)]
    rows = read_db.fetch_all(conn, 'regression.round_plan', """
        SELECT case_id,npu_arch,backend,case_revision,pick_reason FROM issue_cases c
        WHERE issue_id=? AND role='regression' AND stale=0 AND NOT EXISTS (
            SELECT 1 FROM issue_cases retired WHERE retired.issue_id=c.issue_id AND retired.role=c.role
              AND retired.case_id=c.case_id AND retired.npu_arch=c.npu_arch AND retired.pick_reason='transferred')
        ORDER BY case_id,npu_arch,backend""", (issue['issue_id'],))
    return [((r['case_id'], r['npu_arch'], r['backend']), r['pick_reason']) for r in rows
            if not exclusion(conn, issue['issue_id'], r['case_id'], r['npu_arch'], r['case_revision'])]


def select(conn, issue, round_no: int, budget: int | None = None):
    """Return [(case_id, npu_arch, reason)] for the regression round."""
    budget = budget if budget is not None else _setting(conn, "regression.budget")
    budget = min(budget, _setting(conn, "regression.max_budget"))
    shares = _setting(conn, "regression.shares")
    rng = random.Random(selection_seed(issue["issue_id"], round_no))
    arches = [r[0] for r in read_db.fetch_all(conn, 'regression.select.1', "SELECT DISTINCT npu_arch FROM issue_cases WHERE issue_id=? AND role='affected' AND stale=0", (issue["issue_id"],))]
    if not arches:
        return []
    affected = {r[0] for r in read_db.fetch_all(conn, 'regression.select.2', "SELECT case_id FROM issue_cases WHERE issue_id=? AND role='affected'", (issue["issue_id"],))}
    picked: dict = {}
    eligible_arches = {}

    def eligible_arch(case_id):
        if case_id not in eligible_arches:
            eligible_arches[case_id] = next((chip for chip in arches if not exclusion(
                conn, issue["issue_id"], case_id, chip, None)), None)
        return eligible_arches[case_id]

    def take(case_ids, reason, quota):
        taken = 0
        for case_id in case_ids:
            if taken >= quota:
                break
            if case_id in picked or case_id in affected:
                continue
            arch = eligible_arch(case_id)
            if arch is None:
                continue
            picked[case_id] = (arch, reason)
            taken += 1
        return taken

    for case_id in _pins(conn, issue["issue_id"], affected):
        take([case_id], "pinned", 1)

    def available(cid):
        return cid not in picked and cid not in affected and eligible_arch(cid) is not None

    candidates = {"neighbor": lambda: _neighbors(conn, issue, affected, rng),
                  "sentinel": lambda: _sentinels(conn, available),
                  "history": lambda: _history(conn, issue, affected, rng),
                  "random": lambda: _random(conn, rng, available)}
    leftover = 0
    for layer in LAYERS:
        quota = budget * shares[layer] // 100 + leftover
        if layer == LAYERS[-1]:
            quota = budget - sum(1 for _, reason in picked.values() if reason != "pinned")
        if quota > 0:
            leftover = quota - take(candidates[layer](), layer, quota)
    return [(case_id, arch, reason) for case_id, (arch, reason) in picked.items()]


def _pins(conn, issue_id, affected):
    feature_values = {f"{r[0]}={r[1]}" for r in read_db.fetch_all(conn, 'regression._pins.1', "SELECT DISTINCT fr.name, v.value FROM issue_cases ic JOIN case_features f ON f.case_id=ic.case_id "
        "JOIN feature_registry fr ON fr.feature_id=f.feature_id JOIN feature_values v ON v.value_id=f.value_id "
        "WHERE ic.issue_id=? AND ic.role='affected'", (issue_id,))}
    rows = read_db.fetch_all(conn, 'regression._pins.2', "SELECT scope, scope_value, case_id FROM regression_pins WHERE revoked_at IS NULL AND "
                        "(scope='global' OR (scope='issue' AND scope_value=?) OR scope='feature') ORDER BY pin_id", (issue_id,))
    return [r["case_id"] for r in rows if r["scope"] != "feature" or r["scope_value"] in feature_values]


def _recent(conn, value_id, limit=RECENT_PER_VALUE):
    return [r[0] for r in read_db.fetch_all(conn, 'regression._recent.1', "SELECT case_id FROM case_features WHERE value_id=? ORDER BY case_id DESC LIMIT ?", (value_id, limit))]


def _neighbors(conn, issue, affected, rng):
    weights = {}
    for row in read_db.fetch_all(conn, 'regression._neighbors.1', "SELECT f.value_id, fr.name, COUNT(*) FROM case_features f JOIN feature_registry fr USING(feature_id) "
            f"WHERE f.case_id IN ({','.join('?' * len(affected))}) AND fr.name IN ('op','op_category','dtype') "
            "GROUP BY 1, 2", tuple(affected)):
        weights[row[0]] = NEIGHBOR_WEIGHTS[row[1]]
    scores: dict = {}
    for value_id, weight in weights.items():
        for case_id in _recent(conn, value_id):
            scores[case_id] = scores.get(case_id, 0) + weight
    return sorted(scores, key=lambda c: (-scores[c], -c))


def _sentinels(conn, available):
    """One recent case per op_category x dtype combination."""
    categories = _values(conn, "op_category")
    dtypes = {value_id: set(_recent(conn, value_id)) for value_id in _values(conn, "dtype")}
    for category in categories:
        recent = _recent(conn, category)
        for members in dtypes.values():
            hit = next((c for c in recent if c in members and available(c)), None)
            if hit is not None:
                yield hit


def _values(conn, name):
    return [r[0] for r in read_db.fetch_all(conn, 'regression._values.1', "SELECT v.value_id FROM feature_values v JOIN feature_registry fr USING(feature_id) WHERE fr.name=? "
        "ORDER BY v.value_id", (name,))]


def _history(conn, issue, affected, rng):
    """Up to three representative cases per resolved issue, most recently resolved first."""
    per_issue_limit, seen, filtered = 3, {}, []
    for row in read_db.fetch_all(conn, 'regression._history.1', "SELECT ic.issue_id, ic.case_id FROM issues i JOIN issue_cases ic ON ic.issue_id=i.issue_id "
            "AND ic.role='affected' WHERE i.status='resolved' AND ic.backend IN (SELECT backend FROM issue_cases WHERE issue_id=?) AND i.issue_id<>? "
            "ORDER BY i.resolved_at DESC, ic.added_at LIMIT 3000", (issue["issue_id"], issue["issue_id"])):
        if seen.get(row[0], 0) < per_issue_limit:
            seen[row[0]] = seen.get(row[0], 0) + 1
            filtered.append(row[1])
    return filtered


def _random(conn, rng, available):
    """Round-robin over op categories, random order inside each category."""
    pools = []
    for category in _values(conn, "op_category"):
        pool = _recent(conn, category)
        rng.shuffle(pool)
        pools.append(pool)
    while any(pools):
        for pool in pools:
            while pool:
                candidate = pool.pop()
                if available(candidate):
                    yield candidate
                    break


def preview(store, issue_id: str) -> dict:
    conn = store.reader()
    with read_db.snapshot(conn):
        issue = read_db.fetch_one(conn, 'regression.preview.1', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
        if issue is None:
            from autofusex.server.issues import IssueError
            raise IssueError("not_found", "issue not found", 404)
        round_no = issue["round_no"] + (2 if issue["status"] in ("open", "claimed") else 1)
        picks = list(dict.fromkeys((target[0], target[1], reason) for target, reason in round_plan(conn, issue, round_no)))
        keys = {r[0]: r[1] for r in read_db.fetch_all(conn, 'regression.preview.2', f"SELECT case_id, case_key FROM cases WHERE case_id IN ({','.join('?' * len(picks))})", [p[0] for p in picks])} if picks else {}
        counts: dict = {}
        for _, _, reason in picks:
            counts[reason] = counts.get(reason, 0) + 1
        return {"issue_id": issue_id, "round_no": round_no, "budget": _setting(conn, "regression.budget"),
                "counts": counts,
                "cases": [{"case_key": keys[c], "npu_arch": a, "reason": r} for c, a, r in picks]}


# -- pins (admin) --------------------------------------------------------------
def list_pins(store, scope=None) -> list:
    where, args = "revoked_at IS NULL", ()
    if scope is not None:
        where += " AND p.scope=?"
        args = (scope,)
    return [dict(r) for r in read_db.fetch_all(store.reader(), 'regression.list_pins.1', "SELECT p.pin_id, p.scope, p.scope_value, c.case_key, p.added_by, p.reason, p.created_at "
        f"FROM regression_pins p JOIN cases c ON c.case_id=p.case_id WHERE {where} ORDER BY p.pin_id", args)]


def add_pins(store, principal, body: dict):
    from autofusex.server.issues import IssueError, _case_ids, idempotent
    from autofusex.server.store import now_ms
    principal.require_admin()
    scope, value, keys = body.get("scope"), body.get("scope_value", ""), body.get("case_keys")
    if scope not in ("global", "feature"):
        raise IssueError("invalid", "scope must be global or feature (issue pins go through the issue API)")
    if scope == "feature" and (not isinstance(value, str) or value.count("=") != 1 or len(value) > 128):
        raise IssueError("invalid", "feature scope_value must look like op_category=reduce")
    plan = body.get('plan_id')
    if plan and keys is not None:
        raise IssueError('invalid', 'choose one case source')
    if not plan and (not isinstance(keys, list) or not 1 <= len(keys) <= 200000 or not all(isinstance(k, str) for k in keys)):
        raise IssueError("invalid", "case_keys must be a list of 1..200000 strings")
    reason = body.get("reason") if isinstance(body.get("reason"), str) else None

    def action(conn):
        if plan:
            import json
            from autofusex.server import db
            if not db.scalar(conn, 'pins.plan', 'SELECT 1 FROM retest_plans WHERE plan_id=? AND owner=?',(plan,principal.user_id)):
                raise IssueError('not_found','unknown plan',404)
            count = conn.execute("INSERT INTO regression_pins(scope,scope_value,case_id,added_by,reason,created_at) "
                "SELECT ?,?,j.value,?,?,? FROM retest_plan_pages p JOIN json_each(p.ids) j WHERE p.plan_id=? "
                "AND j.value NOT IN (SELECT c.case_id FROM json_each(?) x JOIN cases c ON c.case_key=x.value)",
                (scope, value if scope=='feature' else '',principal.user_id,(reason or '')[:500] or None,now_ms(),plan,json.dumps(body.get('exclude',[])))).rowcount
            return {'pinned':count}
        ids = _case_ids(conn, keys)
        for case_id in ids:
            conn.execute("INSERT INTO regression_pins(scope, scope_value, case_id, added_by, reason, created_at) "
                         "VALUES(?,?,?,?,?,?)", (scope, value if scope == "feature" else "", case_id,
                                                 principal.user_id, (reason or "")[:500] or None, now_ms()))
        return {"pinned": len(ids)}
    return idempotent(store, principal, "pins-add", body.pop("request_key", None), body, action)


def revoke_pin(store, principal, pin_id: int, body: dict):
    from autofusex.server.issues import IssueError, idempotent
    from autofusex.server.store import now_ms
    principal.require_admin()

    def action(conn):
        if conn.execute("UPDATE regression_pins SET revoked_at=? WHERE pin_id=? AND revoked_at IS NULL",
                        (now_ms(), pin_id)).rowcount != 1:
            raise IssueError("not_found", "pin not found", 404)
        return {"pin_id": pin_id, "revoked": True}
    return idempotent(store, principal, f"pins-revoke:{pin_id}", body.pop("request_key", None), body, action)


def full_cases(store, issue_ids=None):
    conn = store.reader()
    if issue_ids:
        if not isinstance(issue_ids, list) or len(issue_ids) > 10000 or not all(isinstance(i, str) and i for i in issue_ids):
            raise IssueError('invalid', 'issue_ids must list issue ids')
        values = list(dict.fromkeys(issue_ids))
        marks = ','.join('?' for _ in values)
        return [r[0] for r in read_db.fetch_all(conn, 'regression.full_cases.selected', f"""
            SELECT DISTINCT c.case_key FROM issues i
            JOIN issue_cases ic ON ic.issue_id=i.issue_id AND ic.role='affected'
            JOIN cases c ON c.case_id=ic.case_id
            WHERE i.issue_id IN ({marks}) AND i.duplicate_of IS NULL
            ORDER BY c.case_key""", values)]
    return [r[0] for r in read_db.fetch_all(conn, 'regression.full_cases', """
        SELECT DISTINCT c.case_key FROM issues i
        JOIN issue_cases ic ON ic.issue_id=i.issue_id AND ic.role='affected'
        JOIN cases c ON c.case_id=ic.case_id
        WHERE i.status NOT IN ('resolved','closed') AND i.duplicate_of IS NULL
        ORDER BY c.case_key""")]


def full_regression(store, principal, body):
    """Queue a retest batch for all affected cases of active issues on the selected clients."""
    principal.require_write()
    client_ids = body.get('client_ids')
    if not isinstance(client_ids, list) or not 1 <= len(client_ids) <= 200 \
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in client_ids):
        raise IssueError('invalid', 'client_ids must list 1..200 client ids')
    from autofusex.server import retest_plans, retests
    conn = store.reader()
    marks = ','.join('?' for _ in client_ids)
    clients = read_db.fetch_all(conn, 'regression.full_clients',
        f'SELECT client_id,user_id,npu_arch,machine_id FROM clients WHERE deleted_at IS NULL AND client_id IN ({marks})', client_ids)
    if len({c['client_id'] for c in clients}) != len(set(client_ids)):
        raise IssueError('not_found', 'unknown client in selection', 404)
    issue_ids = body.get('issue_ids')
    update_packages = bool(body.get('update_packages', False))
    if update_packages:
        from autofusex.server import mainline
        created = mainline.create_for_clients(store, principal, client_ids=list(dict.fromkeys(client_ids)),
                                              issue_ids=issue_ids, label=f'全量回归 {time.strftime("%Y-%m-%d")}')
        runs = []
        for run_id in created:
            row = read_db.fetch_one(store.reader(), 'regression.full.mainline',
                'SELECT run_id, machine_id, client_id, label, status, update_packages FROM mainline_runs WHERE run_id=?', (run_id,))
            runs.append(dict(row) if row else {'run_id': run_id})
        return {'cases': 0, 'tasks': 0, 'mainline_runs': runs, 'update_packages': True,
                'backends': [], 'user_ids': [], 'npu_arch': None, 'testdev_run_id': None}
    cases = full_cases(store, issue_ids)
    if not cases:
        raise IssueError('invalid', '当前没有需要回归的问题用例', 400)
    backends = [r[0] for r in read_db.fetch_all(conn, 'regression.full_backends', """
        SELECT DISTINCT ic.backend FROM issues i
        JOIN issue_cases ic ON ic.issue_id=i.issue_id AND ic.role='affected'
        WHERE i.status NOT IN ('resolved','closed') AND i.duplicate_of IS NULL
          AND ic.backend IS NOT NULL AND ic.backend<>'cpu'
        ORDER BY ic.backend LIMIT 4""")]
    if not backends:
        backends = ['af-legacy']
    users = sorted({c['user_id'] for c in clients})
    active_users = [r[0] for r in read_db.fetch_all(conn, 'regression.full_users',
        "SELECT user_id FROM users WHERE status='active' AND role IN ('admin','developer') AND user_id IN (" + ','.join('?' for _ in users) + ')', users)] if users else []
    if not active_users:
        active_users = [principal.user_id]
    arches = {c['npu_arch'] for c in clients if c['npu_arch']}
    arch = next(iter(arches)) if len(arches) == 1 else None
    import re
    model_ids, other_cases = [], []
    for key in cases:
        match = re.fullmatch(r'M:testdev:(\d+)', key or '')
        if match:
            model_ids.append(int(match.group(1)))
        else:
            other_cases.append(key)
    request_key = body.get('request_key') or 'full-regression'
    testdev_result = None
    if model_ids:
        from autofusex.server import testdev
        testdev_result = testdev.create_run(store, principal, case_ids=list(dict.fromkeys(model_ids)),
            environments=[c['machine_id'] for c in clients],
            label=f'baize_全量回归_{time.strftime("%Y-%m-%d")}', run_kind="retest")
    if other_cases:
        plan = retest_plans.prepare(store, principal, {'cases': other_cases})
        result = retests.create_manual(store, principal, {
            'request_key': request_key, 'plan_id': plan['plan_id'], 'backends': backends,
            'user_ids': active_users, 'npu_arch': arch, 'update_latest_result': False})
    else:
        result = {'batch': None, 'cases': 0, 'tasks': 0, 'skipped_without_arch': 0, 'skipped_no_coverage': 0}
    return dict(result, cases=len(cases), tasks=(result.get('tasks') or 0) + ((testdev_result or {}).get('task_count') or 0),
                testdev_run_id=(testdev_result or {}).get('run', {}).get('run_id'),
                backends=backends, user_ids=active_users, npu_arch=arch)
