"""Verification and regression retest tasks pulled by clients (design 2).

A task is one case on one arch for one round. Clients declare the candidate
package they have installed; only matching tasks are handed out. Results are
uploaded as normal executions (run kind verify/regress, never current heads)
and bound to the task on completion. When every task of a round is terminal
the round is evaluated and the issue moves on.
"""
from __future__ import annotations
from autofusex.server import db as read_db

import json
import re
import secrets
from autofusex.contracts.coverage import environment_key

from autofusex.server.auth import Principal
from autofusex.server.issues import IssueError, _setting, event, idempotent
from autofusex.server.store import Store, get_content, now_ms

MAX_CLAIM = 20
# Failures caused by the test machine rather than the candidate package never count against a fix.
_INFRA = re.compile(r"device busy|owns this physical NPU|device lease|out of memory|ACL_ERROR_RT_MEMORY|"
                    r"No space left on device|Connection (?:reset|refused)|Too many open files", re.I)
MAX_ATTEMPTS = 3


def _normalize_seed_capabilities(value):
    from autofusex.server.seed_compat import normalize_capabilities
    try:
        return normalize_capabilities(value), None
    except ValueError as exc:
        return None, {'code': 'invalid_seed_capabilities', 'message': str(exc), 'executed': False, 'uploaded': False}


def _seed_compatibility(case, capabilities, capability_error):
    if case is None or case['case_source'] != 'nnsmith':
        return None
    from autofusex.server.seed_compat import classify_seed, check_compatibility
    from autofusex.contracts.profile import AB_STAGED_CAPABILITY
    try:
        requirement = classify_seed(case['case_key'])
    except ValueError:
        return {'code': 'invalid_seed', 'message': 'case has an invalid seed format', 'executed': False, 'uploaded': False}
    if error := capability_error or check_compatibility(requirement, capabilities):
        return error
    if requirement.protocol == 'AB' and capabilities['protocols'].get(AB_STAGED_CAPABILITY, 0) < 1:
        return {'code': 'unsupported_ab_staged', 'message': 'client cannot execute A/B in the platform queue',
                'executed': False, 'uploaded': False}
    return None


def create_tasks(conn, issue, round_no: int, targets, version: str, sha: str, role: str = "affected") -> int:
    now, count = now_ms(), 0
    for target in targets:
        case_id, arch = target[:2]
        candidates = [target[2]] if len(target) > 2 else [r[0] for r in read_db.fetch_all(conn, 'retests.create_tasks.1', "SELECT DISTINCT backend FROM issue_cases WHERE issue_id=? AND role='affected' AND npu_arch=?", (issue["issue_id"], arch))]
        for backend in candidates:
            backends = list(dict.fromkeys(["cpu", backend] + (
                [_setting(conn, "issue.perf_anchor")] if issue["dimension"] == "performance" else [])))
            conn.execute(
                "INSERT INTO retest_tasks(issue_id,round_no,case_id,npu_arch,backends,required_backend,"
                "required_version,required_sha256,status,created_at) VALUES(?,?,?,?,?,?,?,?,'pending',?)",
                (issue["issue_id"],round_no,case_id,arch,",".join(backends),backend,version,sha,now))
            conn.execute("UPDATE retest_tasks SET case_revision=(SELECT case_revision FROM cases WHERE case_id=?) "
                         "WHERE task_id=last_insert_rowid()", (case_id,))
            if role == "regression":
                conn.execute("INSERT OR IGNORE INTO issue_cases(issue_id,case_id,role,npu_arch,backend,case_revision,added_at) "
                             "SELECT ?,case_id,'regression',?,?,case_revision,? FROM cases WHERE case_id=?",
                             (issue["issue_id"],arch,backend,now,case_id))
            conn.execute("UPDATE issue_cases SET round_no=?,result=NULL WHERE issue_id=? AND role=? "
                         "AND case_id=? AND npu_arch=? AND backend=?",
                         (round_no,issue["issue_id"],role,case_id,arch,backend))
            count += 1
    return count


def _expire(conn) -> None:
    now = now_ms()
    expired = conn.execute("""
        UPDATE retest_tasks SET status='done',result='skip',detail=regression_exclusion,finished_at=?,
               lease_id=NULL,lease_expires_at=NULL WHERE status='leased' AND lease_expires_at<=?
               AND regression_exclusion IS NOT NULL RETURNING *""", (now, now)).fetchall()
    for task in expired:
        record_issue_result(conn, task, 'regression', 'skip')
    for issue_id, number in {(t['issue_id'], t['round_no']) for t in expired}:
        _maybe_finish(conn, issue_id, number)
    conn.execute("UPDATE retest_tasks SET status=CASE WHEN attempts>=? THEN 'invalid' ELSE 'pending' END, "
                 "result=CASE WHEN attempts>=? THEN 'invalid' ELSE result END, "
                 "detail=CASE WHEN attempts>=? THEN 'lease expired too often' ELSE detail END, "
                 "client_id=NULL, lease_id=NULL, lease_expires_at=NULL "
                 "WHERE status='leased' AND lease_expires_at<=?", (MAX_ATTEMPTS,) * 3 + (now,))
    conn.execute("UPDATE retest_tasks SET status='done',result='fail',finished_at=? "
                 "WHERE baseline_pass=1 AND status='invalid' AND detail='lease expired too often'", (now,))
    # Rounds whose last task just became invalid need evaluating too.
    for row in read_db.fetch_all(conn, 'retests._expire.1', "SELECT DISTINCT t.issue_id, t.round_no FROM retest_tasks t JOIN issue_rounds r "
                            "ON r.issue_id=t.issue_id AND r.round_no=t.round_no WHERE r.finished_at IS NULL "
                            "AND (t.status='invalid' OR (t.baseline_pass=1 AND t.status='done' AND t.result='fail'))"):
        _maybe_finish(conn, row["issue_id"], row["round_no"])


_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
_VERSION = re.compile(r"^[A-Za-z0-9_.+-]{1,64}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


def _installed(body) -> dict:
    installed = body.get("installed")
    if not isinstance(installed, dict) or not 1 <= len(installed) <= 16:
        raise IssueError("invalid", "installed must map backend -> {version, sha256}")
    out = {}
    for backend, info in installed.items():
        if not isinstance(backend, str) or not _NAME.match(backend) or not isinstance(info, dict):
            raise IssueError("invalid", "installed entries must be backend -> {version, sha256}")
        version, sha = info.get("version"), info.get("sha256")
        if not isinstance(version, str) or not _VERSION.match(version) or not isinstance(sha, str) \
                or not _SHA.match(sha):
            raise IssueError("invalid", f"installed.{backend} needs an exact version and sha256")
        out[backend] = (version, sha)
    return out


def coverage_context(body):
    environment = body.get('coverage_environment') or {}
    evidence = body.get('coverage_evidence') or []
    if not isinstance(environment, dict) or not isinstance(evidence, list) or not all(isinstance(e, dict) for e in evidence):
        raise IssueError('invalid', 'coverage environment/evidence must be an object/list of objects')
    if len(json.dumps([environment, evidence])) > 48000:
        raise IssueError('invalid', 'coverage evidence exceeds 48 KB')
    return environment, evidence


def reusable_coverage(conn, task, key):
    if key is None or task['force_coverage'] or task['issue_id'] or task['baseline_pass']:
        return None
    return read_db.fetch_one(conn, 'retests.reusable_coverage.1', "SELECT o.task_id FROM coverage_observations o WHERE o.case_id=? AND o.case_revision=? "
        "AND o.backend=? AND o.npu_arch=? AND o.environment_key=? AND NOT EXISTS ("
        "SELECT 1 FROM retest_tasks t WHERE t.case_id=o.case_id AND t.case_revision=o.case_revision "
        "AND t.required_backend=o.backend AND t.npu_arch=o.npu_arch AND t.coverage_environment_key=o.environment_key "
        "AND t.result IN ('pass','fail') AND t.finished_at>o.observed_at) ORDER BY o.observed_at DESC LIMIT 1", (task['case_id'], task['case_revision'], task['required_backend'], task['npu_arch'], key))


def claim(store: Store, principal: Principal, body: dict):
    principal.require_write()
    sources = body.get('case_sources', ['nnsmith'])
    if not isinstance(sources, list) or not sources or not set(sources) <= {'nnsmith', 'baize_torch'}:
        raise IssueError('invalid', 'unsupported retest case sources')
    machine_id, arch = body.get("machine_id"), body.get("npu_arch")
    if not isinstance(machine_id, str) or not 1 <= len(machine_id) <= 128:
        raise IssueError("invalid", "machine_id is required")
    if not isinstance(arch, str) or not 1 <= len(arch) <= 32:
        raise IssueError("invalid", "npu_arch is required")
    installed = _installed(body)
    seed_capabilities, capability_error = _normalize_seed_capabilities(body.get('seed_capabilities'))
    environment, _ = coverage_context(body)
    key = environment_key(environment)
    from autofusex.server.issue_retry import execution_key, legacy_execution_key
    execution_key_value = execution_key(environment)
    legacy_key_value = legacy_execution_key(environment)
    limit = body.get("limit", 5)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_CLAIM:
        raise IssueError("invalid", f"limit must be 1..{MAX_CLAIM}")

    def action(conn):
        from autofusex.server.ingest import upsert_client
        _expire(conn)
        client_id = upsert_client(conn, principal.user_id, {"machine_id": machine_id, "npu_arch": arch})
        from autofusex.server.agent_analysis import task_block_reason
        cap_row = read_db.fetch_one(conn, 'retests.claim.capability',
            "SELECT agent_capability FROM clients WHERE client_id=?", (client_id,))
        blocked = task_block_reason(cap_row['agent_capability'] if cap_row else None)
        if blocked:
            return {"tasks": [], "blocked": f"Agent 状态异常：{blocked}，禁止执行任务"}
        # Remember what this client can provide now, so tasks pinned to an older
        # environment can be reported instead of silently staying "pending".
        conn.execute("UPDATE clients SET execution_environment_key=?,legacy_environment_key=?,execution_environment=? "
                     "WHERE client_id=?", (execution_key_value, legacy_key_value,
                     json.dumps(environment, sort_keys=True) if environment else None, client_id))
        from autofusex.server.retest_plans import refill
        lease_ms = _setting(conn, "retest.lease_minutes") * 60_000
        from autofusex.contracts.priorities import DEFAULT_PRIORITIES, task_class
        priorities = {kind: _setting(conn, 'scheduling.priority.' + kind) for kind in DEFAULT_PRIORITIES}
        tasks = []
        candidates = []
        eligible = {}
        incompatible = {}
        for backend, (version, sha) in installed.items():
            rejected = read_db.fetch_one(conn, 'retests.action.4', 'SELECT version,sha256,rejected_at FROM retest_backend_rejections WHERE client_id=? AND backend=?', (client_id, backend))
            if rejected and (tuple(rejected)[:2] == (version, sha) or
                             (not rejected['version'] and now_ms() - rejected['rejected_at'] < 10 * 60_000)):
                continue
            if rejected:
                conn.execute('DELETE FROM retest_backend_rejections WHERE client_id=? AND backend=?', (client_id, backend))
            eligible[backend] = (version,sha)
        conn.execute('INSERT INTO retest_claim_demand VALUES(?,?,?,?,?) ON CONFLICT(client_id) DO UPDATE SET '
                     'claimed_at=excluded.claimed_at,capacity=excluded.capacity,backends=excluded.backends,sources=excluded.sources',
                     (client_id,now_ms(),limit,json.dumps(list(eligible)),json.dumps(sources)))
        refill(conn, principal.user_id, arch, eligible, sources)
        for backend, (version,sha) in eligible.items():
            # Resolve all reusable targets before applying the claim limit.
            # Cached passes must not hide abnormal cases behind empty client polls.
            if execution_key_value:
                from autofusex.server.issue_result_reuse import reuse_pending
                rounds = read_db.fetch_all(conn, 'retests.action.10', "SELECT DISTINCT t.issue_id,t.round_no FROM retest_tasks t "
                    "JOIN issue_round_users u USING(issue_id,round_no) "
                    "WHERE t.issue_id<>'' AND t.status='pending' AND u.user_id=? "
                    "AND t.npu_arch=? AND t.required_backend=? "
                    "AND t.required_version=? AND t.required_sha256=?", (principal.user_id, arch, backend, version, sha))
                for rnd in rounds:
                    reuse_pending(conn, rnd['issue_id'], rnd['round_no'], backend, arch,
                                  version, sha, execution_key_value, legacy_key_value)
            # Assignment is made only after capability matching. The requester
            # remains the batch owner; issue rounds retain exact package matching.
            rows = read_db.fetch_all(conn, 'retests.action.5', "SELECT t.*, c.case_key,c.case_source,c.case_revision AS current_case_revision,c.spec_content_id, "
                "COALESCE(r.kind, t.task_kind) AS kind FROM retest_tasks t JOIN cases c ON c.case_id=t.case_id LEFT JOIN issue_rounds r "
                "ON r.issue_id=t.issue_id AND r.round_no=t.round_no WHERE t.status='pending' AND t.npu_arch=? "
                "AND (t.lease_expires_at IS NULL OR t.lease_expires_at<=?) AND (t.retry_environment_key IS NULL OR t.retry_environment_key IN (?,?)) AND t.required_backend=? AND ((t.required_version=? AND t.required_sha256=?) "
                "OR t.required_version='*') AND ((t.issue_id<>'' AND (t.assigned_user=? OR (t.assigned_user IS NULL AND EXISTS (SELECT 1 FROM issue_round_users ru WHERE ru.issue_id=t.issue_id AND ru.round_no=t.round_no AND ru.user_id=?)))) OR (t.issue_id='' AND EXISTS (SELECT 1 FROM retest_batch_users u "
                "WHERE u.requested_by=t.requested_by AND u.batch=t.batch AND u.user_id=?) "
                "AND (NOT EXISTS (SELECT 1 FROM retest_batch_clients bc WHERE bc.requested_by=t.requested_by AND bc.batch=t.batch) "
                "OR EXISTS (SELECT 1 FROM retest_batch_clients bc WHERE bc.requested_by=t.requested_by AND bc.batch=t.batch AND bc.client_id=?)))) "
                "AND c.case_source IN (" + ','.join('?' for _ in sources) + ") "
                "ORDER BY CASE COALESCE(r.kind,t.task_kind) WHEN 'verify' THEN ? WHEN 'regress' THEN ? ELSE ? END DESC,t.task_id", (arch, now_ms(), execution_key_value, legacy_key_value, backend, version, sha, principal.user_id, principal.user_id, principal.user_id, client_id, *sources, priorities['verify'], priorities['regress'], priorities['retest']))
            candidates.extend(rows)
        compatibility_by_case = {}
        for row in sorted(candidates, key=lambda row: (-priorities[task_class(row['kind'])], row['task_id'])):
            case_id = row['case_id']
            if case_id not in compatibility_by_case:
                compatibility_by_case[case_id] = _seed_compatibility(row, seed_capabilities, capability_error)
            compatibility = compatibility_by_case[case_id]
            if compatibility:
                incompatible[compatibility['code']] = incompatible.get(compatibility['code'], 0) + 1
                continue
            if len(tasks) >= limit:
                break
            execution_group = None
            if body.get('group_case') and row['batch'] and not row['issue_id']:
                repetition = read_db.fetch_one(conn, 'retests.action.14', "SELECT COUNT(*) FROM retest_tasks WHERE requested_by=? AND batch=? AND case_id=? AND npu_arch=? AND required_backend=? AND task_id<=?", (row['requested_by'], row['batch'], row['case_id'], row['npu_arch'], row['required_backend'], row['task_id']))[0]
                execution_group = [row['batch'], row['case_id'], row['case_revision'], row['npu_arch'], repetition]
            cached = reusable_coverage(conn, row, key)
            if cached:
                conn.execute("UPDATE retest_tasks SET status='done',result='skip',detail=?,finished_at=?,coverage_environment_key=? WHERE task_id=?",
                             (f"no_autofuse_coverage: same environment, observation task {cached[0]}", now_ms(), key, row['task_id']))
                continue
            if not row['issue_id'] and row['assigned_user'] != principal.user_id:
                conn.execute('UPDATE retest_tasks SET assigned_user=? WHERE task_id=?', (principal.user_id, row['task_id']))
                conn.execute('INSERT INTO audit_log(at,actor,action,detail) VALUES(?,?,?,?)',
                             (now_ms(), principal.user_id, 'retest.reassign', json.dumps(dict(task_id=row['task_id'], previous_user=row['assigned_user'], user_id=principal.user_id))))
            lease_id = secrets.token_hex(16)
            conn.execute("UPDATE retest_tasks SET status='leased', client_id=?, lease_id=?, lease_expires_at=?, "
                         "attempts=attempts+1,execution_environment_key=? WHERE task_id=?",
                         (client_id, lease_id, now_ms() + lease_ms, execution_key_value, row["task_id"]))
            payload = _task_payload(conn, row, lease_id)
            if execution_group is not None:
                payload['execution_group'] = execution_group
            payload['priority'] = priorities[task_class(row['kind'])]
            tasks.append(payload)
        result = {"tasks": tasks, "priorities": priorities}
        if incompatible and not tasks:
            result["seed_compatibility"] = {
                "claimable": False,
                "rejected": incompatible,
                "message": "no compatible seed tasks are available for this client; upgrade the client or use a compatible seed profile",
            }
        return result
    return idempotent(store, principal, "retest-claim", body.pop("request_key", None), body, action)


def _task_payload(conn, row, lease_id):
    spec = None
    if row["case_source"] != "nnsmith" and row["spec_content_id"] is not None:
        data = get_content(conn, row["spec_content_id"])
        spec = json.loads(data) if data is not None else None
    return {"task_id": row["task_id"], "lease_id": lease_id, "issue_id": row["issue_id"], "round_no": row["round_no"],
            "run_kind": row["kind"],
            "run_uuid": (f"{row['issue_id']}-r{row['round_no']}-t{row['task_id']}" if row["issue_id"]
                         else f"retest-t{row['task_id']}"),
            "case_key": row["case_key"], "case_source": row["case_source"], "case_revision": row["current_case_revision"],
            "spec": spec, "npu_arch": row["npu_arch"], "backends": row["backends"].split(","),
            "required": {"backend": row["required_backend"], "version": row["required_version"],
                         "sha256": row["required_sha256"]}}


def record_issue_result(conn, task, role, result, exec_id=None):
    conn.execute("UPDATE issue_cases SET result=?,last_exec_id=COALESCE(?,last_exec_id) WHERE issue_id=? "
                 "AND role=? AND case_id=? AND npu_arch=? AND backend=? AND round_no=?",
                 (result, exec_id, task['issue_id'], role, task['case_id'], task['npu_arch'],
                  task['required_backend'], task['round_no']))


def finish_receipt(conn, task, result, detail, exec_id=None):
    from autofusex.server import regression
    if task['issue_id']:
        role = 'affected' if task['kind'] == 'verify' else 'regression'
        record_issue_result(conn, task, role, result, exec_id)
        regression.refresh(conn, task['case_id'], task['npu_arch'])
        _maybe_finish(conn, task['issue_id'], task['round_no'])
    return dict(task_id=task['task_id'], result=result, detail=detail)


def complete(store: Store, principal: Principal, task_id: int, body: dict):
    principal.require_write()
    terminal_reason = body.get("terminal_reason")
    if terminal_reason is not None and (not isinstance(terminal_reason, str) or not 1 <= len(terminal_reason) <= 500):
        raise IssueError("invalid", "terminal_reason must be 1..500 characters")
    exec_uuids = body.get("exec_uuids")
    if not isinstance(exec_uuids, list) or not (0 if terminal_reason else 1) <= len(exec_uuids) <= 8 \
            or not all(isinstance(u, str) and len(u) <= 64 for u in exec_uuids):
        raise IssueError("invalid", "exec_uuids must list 1..8 uploaded execution ids")
    installed = {} if terminal_reason == 'backend_unavailable' and body.get('installed') == {} else _installed(body)
    seed_capabilities, capability_error = _normalize_seed_capabilities(body.get('seed_capabilities'))
    environment, evidence = coverage_context(body)
    key = environment_key(environment)
    from autofusex.server.issue_retry import execution_key, legacy_execution_key
    execution_key_value = execution_key(environment)
    legacy_key_value = legacy_execution_key(environment)

    def action(conn):
        task = read_db.fetch_one(conn, 'retests.action.1', "SELECT t.*, COALESCE(r.kind, t.task_kind) AS kind FROM retest_tasks t "
                            "LEFT JOIN issue_rounds r ON r.issue_id=t.issue_id AND r.round_no=t.round_no "
                            "WHERE t.task_id=?", (task_id,))
        if task is None:
            raise IssueError("not_found", "task not found", 404)
        case = read_db.fetch_one(conn, 'retests.seed_compat.case',
                                 'SELECT case_key,case_source FROM cases WHERE case_id=?', (task['case_id'],))
        compatibility = _seed_compatibility(case, seed_capabilities, capability_error)
        if compatibility:
            raise IssueError(compatibility['code'], compatibility['message'], 409)
        client = read_db.fetch_one(conn, 'retests.action.2', "SELECT user_id FROM clients WHERE client_id=?", (task["client_id"],))
        if task["status"] != "leased" or task["lease_id"] != body.get("lease_id") or client is None \
                or client["user_id"] != principal.user_id:
            raise IssueError("lease_lost", "task lease is not held by this caller", 409)
        if task['retry_environment_key'] and task['retry_environment_key'] not in (execution_key_value, legacy_key_value):
            raise IssueError('environment_changed', 'retry requires the original execution environment', 409)
        conn.execute("UPDATE retest_tasks SET coverage_environment_key=?,execution_environment_key=? WHERE task_id=?", (key, execution_key_value, task_id))
        excluded = task['regression_exclusion']
        if terminal_reason:
            if exec_uuids:
                raise IssueError("invalid", "terminal_reason cannot accompany executions")
            if not excluded and re.search(r'device busy|owns this physical NPU', terminal_reason, re.I):
                conn.execute("UPDATE retest_tasks SET status='pending',result=NULL,detail='device busy: retry pending',"
                             "client_id=NULL,lease_id=NULL,lease_expires_at=?,finished_at=NULL,"
                             "attempts=MAX(0,attempts-1) WHERE task_id=?", (now_ms() + 30_000, task_id))
                return dict(task_id=task_id, result='requeued', detail='device_busy')
            if not excluded and terminal_reason == 'backend_unavailable':
                backend = task['required_backend']
                version, sha = installed.get(backend, ('', ''))
                conn.execute('INSERT OR REPLACE INTO retest_backend_rejections VALUES(?,?,?,?,?)',
                             (task['client_id'], backend, version, sha, now_ms()))
                conn.execute("UPDATE retest_tasks SET status='pending',result=NULL,detail='backend_unavailable: awaiting reassignment',"
                             "client_id=NULL,lease_id=NULL,lease_expires_at=NULL,finished_at=NULL,"
                             "assigned_user=CASE WHEN issue_id='' THEN NULL ELSE assigned_user END,attempts=MAX(0,attempts-1) WHERE task_id=?", (task_id,))
                return dict(task_id=task_id, result='requeued', detail=terminal_reason)
            result = {'reference_worker_failed': 'unknown', 'no_autofuse_coverage': 'skip'}.get(terminal_reason, 'invalid')
            if task['issue_id'] and terminal_reason == 'no_autofuse_coverage':
                result = 'fail'
            if task['baseline_pass'] and terminal_reason != 'environment_changed':
                result = 'fail'
            detail = terminal_reason
            if excluded and terminal_reason != 'environment_changed':
                result, detail = 'skip', excluded
            conn.execute("UPDATE retest_tasks SET status=?,result=?,detail=?,finished_at=?, "
                         "lease_id=NULL,lease_expires_at=NULL WHERE task_id=?",
                         ('invalid' if result == 'invalid' else 'done', result, detail, now_ms(), task_id))
            if terminal_reason == 'no_autofuse_coverage' and task['required_backend'] in {'af-mlir', 'af-legacy'} and task['case_revision'] is not None:
                # A receipt is a new observation, never a rewrite of an execution.
                proven = any(isinstance(e.get('autofuse_coverage'), dict)
                             and e.get('backend') == task['required_backend']
                             and environment_key(e.get('environment')) == key and key is not None
                             and e.get('autofuse_coverage', {}).get('installed') is True
                             and e['autofuse_coverage'].get('no_coverage') is True
                             and e['autofuse_coverage'].get('candidates') == 0
                             and e['autofuse_coverage'].get('scheduler_codegen_succeeded', 0) > 0
                             for e in evidence)
                from autofusex.execution.environment import autofuse_mlir_sha256
                installed_sha = installed.get(task['required_backend'], ('', ''))[1]
                reusable_key = key if proven and autofuse_mlir_sha256(environment) == installed_sha else None
                conn.execute("INSERT INTO coverage_observations VALUES(?,?,?,?,?,?,?,?,?,?)",
                             (task_id, task['case_id'], task['case_revision'], task['required_backend'], task['npu_arch'],
                              reusable_key, json.dumps(environment, sort_keys=True), json.dumps(installed, sort_keys=True),
                              json.dumps(evidence), now_ms()))
                from autofusex.server.coverage_results import record
                finished = dict(task, finished_at=read_db.fetch_one(conn, 'retests.coverage_finished', 'SELECT finished_at FROM retest_tasks WHERE task_id=?', (task_id,))[0])
                record(conn, finished, environment, evidence)

            if task["issue_id"]:
                if terminal_reason == 'environment_changed':
                    conn.execute("UPDATE retest_tasks SET status='invalid',result='invalid',detail=?,finished_at=?, "
                                 "lease_id=NULL,lease_expires_at=NULL WHERE issue_id=? AND round_no=? "
                                 "AND status IN ('pending','leased')",
                                 (terminal_reason, now_ms(), task['issue_id'], task['round_no']))
                    event(conn, task['issue_id'], principal.user_id, 'environment_changed', None, None,
                          f"round {task['round_no']}: remaining tasks invalidated; submit a new verification")
            return finish_receipt(conn, task, result, detail)
        rows = []
        for exec_uuid in dict.fromkeys(exec_uuids):
            row = read_db.fetch_one(conn, 'retests.action.6', "SELECT * FROM executions WHERE exec_uuid=?", (exec_uuid,))
            if row is None or row["user_id"] != principal.user_id:
                raise IssueError("not_found", f"execution {exec_uuid[:64]} not uploaded by this user", 404)
            if (row["case_id"], row["run_kind"]) != (task["case_id"], task["kind"]) or \
                    row["backend"] not in task["backends"].split(",") or \
                    (row["backend"] != "cpu" and row["npu_arch"] != task["npu_arch"]):
                raise IssueError("mismatch", f"execution {exec_uuid[:64]} does not belong to this task", 409)
            expected_run = (f"{task['issue_id']}-r{task['round_no']}-t{task_id}" if task["issue_id"]
                            else f"retest-t{task_id}")
            run = read_db.fetch_one(conn, 'retests.action.11', "SELECT run_uuid FROM runs WHERE run_id=?", (row["run_id"],))[0]
            if run != expected_run:
                raise IssueError("mismatch", "execution belongs to another retest run", 409)
            rows.append(row)
        current_revision = read_db.fetch_one(conn, 'retests.action.7', "SELECT case_revision FROM cases WHERE case_id=?", (task["case_id"],))[0]
        if any(r["case_revision"] != current_revision for r in rows) and not excluded:
            raise IssueError("mismatch", "execution uses an obsolete case revision", 409)
        result, detail = _judge(conn, task, rows, installed)
        target = next((r for r in rows if r["backend"] == task["required_backend"]), None)
        if task['kind'] == 'verify' and result != 'invalid' and target is not None:
            from autofusex.server.issues import verification_error_changed
            anchor = next((r for r in rows if r["backend"] == _setting(conn, "issue.perf_anchor")), None)
            if verification_error_changed(conn, task['issue_id'], target, anchor):
                result, detail = 'skip', 'verification_error_changed'

        if task['kind'] == 'verify' and target is not None and result in ('fail', 'skip'):
            from autofusex.server.issue_assignment import inherit_transfer
            if inherit_transfer(conn, task, current_revision, result, detail):
                result, detail = 'skip', 'pending_issue_assignment'

        if task['baseline_pass'] and result not in ('pass', 'skip'):
            result = 'fail'
        if excluded:
            result, detail = 'skip', excluded
        conn.execute("UPDATE retest_tasks SET status=?, result=?, detail=?, finished_at=?, lease_id=NULL, "
                     "lease_expires_at=NULL WHERE task_id=?",
                     ("invalid" if result == "invalid" else "done", result, detail, now_ms(), task_id))
        conn.executemany("INSERT OR IGNORE INTO retest_task_execs VALUES(?,?)", [(task_id, r["exec_id"]) for r in rows])
        return finish_receipt(conn, task, result, detail, target['exec_id'] if target else None)
    return idempotent(store, principal, f"retest-complete:{task_id}", body.pop("request_key", None), body, action)


def _judge(conn, task, rows, installed):
    """pass / fail / invalid for one task. Invalid never counts as a failure of the fix."""
    required = (task["required_version"], task["required_sha256"])
    if task["required_version"] != "*" and installed.get(task["required_backend"]) != required:
        return "invalid", "installed package does not match the version under test"
    by_backend = {r["backend"]: r for r in rows}
    target = by_backend.get(task["required_backend"])
    if target is None:
        return "invalid", f"no {task['required_backend']} result"
    if target["function_status"] != "pass" and _INFRA.search(target["log_summary"] or ""):
        return "invalid", f"environment problem, not the fix: {(target['log_summary'] or '')[:160]}"
    from autofusex.server.comparisons import accuracy_pass
    ok = accuracy_pass(target)
    issue = read_db.fetch_one(conn, 'retests._judge.1', "SELECT dimension FROM issues WHERE issue_id=?", (task["issue_id"],))
    if not ok:
        return "fail", f"{target['function_status']}/{target['accuracy_status']}"
    if issue is not None and issue["dimension"] == "performance" and task["kind"] == "verify":
        anchor = by_backend.get(_setting(conn, "issue.perf_anchor"))
        if not accuracy_pass(anchor) or not anchor["kernel_ns"] or not target["kernel_ns"]:
            return "invalid", "performance verification needs kernel time of both backends"
        ratio = target["kernel_ns"] / anchor["kernel_ns"]
        if ratio >= _setting(conn, "issue.perf_slowdown"):
            return "fail", f"still {ratio:.2f}x slower"
        return "pass", f"{ratio:.2f}x"
    return "pass", None


def _maybe_finish(conn, issue_id, round_no) -> None:
    rnd = read_db.fetch_one(conn, 'retests._maybe_finish.2', "SELECT * FROM issue_rounds WHERE issue_id=? AND round_no=?", (issue_id, round_no))
    if rnd is None or rnd["finished_at"] is not None:
        return
    counts = {row[0]: row[1] for row in read_db.fetch_all(conn, 'retests._maybe_finish.1', "SELECT COALESCE(result, status), COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? "
        "AND status<>'cancelled' GROUP BY 1", (issue_id, round_no))}
    if counts.get("pending") or counts.get("leased"):
        return
    passed, failed, invalid = counts.get("pass", 0), counts.get("fail", 0), counts.get("invalid", 0) + counts.get("unknown", 0)
    skipped = counts.get("skip", 0)
    no_af = read_db.fetch_one(conn, 'retests._maybe_finish.4', "SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? "
                         "AND status='done' AND result IN ('skip','fail') AND detail='no_autofuse_coverage'", (issue_id, round_no))[0]
    # Cancelled targets never count as passing: a round that lost tasks is not a fix.
    cancelled = read_db.fetch_one(conn, 'retests._maybe_finish.cancelled', "SELECT COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? "
                         "AND status='cancelled'", (issue_id, round_no))[0]
    outcome = "failed" if failed else ("invalid" if invalid or cancelled else "passed")
    conn.execute("UPDATE issue_rounds SET finished_at=?, outcome=?, pass_count=?, fail_count=?, invalid_count=? "
                 "WHERE issue_id=? AND round_no=?", (now_ms(), outcome, passed, failed, invalid, issue_id, round_no))
    issue = read_db.fetch_one(conn, 'retests._maybe_finish.3', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
    detail = f"round {round_no} {rnd['kind']}: {passed} pass, {failed} fail, {invalid} invalid, {skipped} skip, {no_af} 无AF融合"
    if cancelled:
        detail += f", {cancelled} cancelled"
    if outcome != "passed":
        # Back to the developer; without a live lease the issue returns to the pool.
        to_status = "claimed" if issue["lease_id"] else "open"
        _move(conn, issue, to_status, f"{rnd['kind']}_{outcome}", detail)
        return
    _finish_passed(conn, issue, rnd, detail)


def _reject_baseline_regressions(conn, issue_id, round_no):
    """Historically passing targets must pass, regardless of task kind."""
    conn.execute("UPDATE retest_tasks SET status='done',result='fail' WHERE issue_id=? AND round_no=? "
                 "AND baseline_pass=1 AND status IN ('done','invalid') AND COALESCE(result,'') NOT IN ('pass','fail')", (issue_id, round_no))
    targets = read_db.fetch_all(conn, 'retests.reject_baseline.targets',
        "SELECT DISTINCT case_id,npu_arch,required_backend FROM retest_tasks WHERE issue_id=? AND round_no=? "
        "AND baseline_pass=1 AND status='done' AND result='fail'", (issue_id, round_no))
    conn.executemany("UPDATE issue_cases SET result='fail' WHERE issue_id=? AND round_no=? "
                     "AND case_id=? AND npu_arch=? AND backend=? AND COALESCE(result,'')<>'fail'",
                     [(issue_id, round_no, *row) for row in targets])


def repair_baseline_regressions(conn):
    """Correct old verdicts; undo only the latest automatic regression transition."""
    rounds = read_db.fetch_all(conn, 'retests.repair_baseline_regressions.rounds',
        "SELECT r.* FROM issue_rounds r WHERE EXISTS ("
        "SELECT 1 FROM retest_tasks t WHERE t.issue_id=r.issue_id AND t.round_no=r.round_no "
        "AND t.baseline_pass=1 AND t.status IN ('done','invalid') AND COALESCE(t.result,'') NOT IN ('pass','fail')) ORDER BY r.issue_id,r.round_no")
    manual = read_db.fetch_all(conn, 'retests.repair_baseline_regressions.manual',
        "SELECT task_id FROM retest_tasks WHERE issue_id='' AND baseline_pass=1 "
        "AND status IN ('done','invalid') AND COALESCE(result,'') NOT IN ('pass','fail')")
    conn.executemany("UPDATE retest_tasks SET status='done',result='fail' WHERE task_id=?",
                     [(row[0],) for row in manual])
    for rnd in rounds:
        issue_id, number = rnd['issue_id'], rnd['round_no']
        _reject_baseline_regressions(conn, issue_id, number)
        if rnd['finished_at'] is None:
            _maybe_finish(conn, issue_id, number)
            continue
        counts = {r[0]: r[1] for r in read_db.fetch_all(conn, 'retests.repair_baseline_regressions.counts',
            "SELECT COALESCE(result,status),COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? "
            "AND status<>'cancelled' GROUP BY 1", (issue_id, number))}
        passed, failed = counts.get('pass', 0), counts.get('fail', 0)
        invalid = counts.get('invalid', 0) + counts.get('unknown', 0)
        conn.execute("UPDATE issue_rounds SET outcome='failed',pass_count=?,fail_count=?,invalid_count=? "
                     "WHERE issue_id=? AND round_no=?", (passed, failed, invalid, issue_id, number))
        detail = f"round {number} {rnd['kind']}: {passed} pass, {failed} fail, {invalid} invalid; historically passing targets must pass"
        issue = read_db.fetch_one(conn, 'retests.repair_baseline_regressions.issue',
                                 'SELECT * FROM issues WHERE issue_id=?', (issue_id,))
        last = read_db.fetch_one(conn, 'retests.repair_baseline_regressions.event',
            "SELECT * FROM issue_events WHERE issue_id=? AND to_status IS NOT NULL ORDER BY event_id DESC LIMIT 1", (issue_id,))
        latest = read_db.fetch_one(conn, 'retests.repair_baseline_regressions.latest',
                                  'SELECT MAX(round_no) FROM issue_rounds WHERE issue_id=?', (issue_id,))[0]
        event(conn, issue_id, 'system', 'baseline_regressions_corrected', None, None, detail)
        if (rnd['outcome'] == 'passed' and issue['status'] == 'summarizing'
                and issue['round_no'] == number == latest and not issue['duplicate_of']
                and (issue['fix_version'], issue['fix_sha256']) == (rnd['fix_version'], rnd['fix_sha256'])
                and last is not None and last['kind'] == f"{rnd['kind']}_passed"
                and last['to_status'] == issue['status']):
            _move(conn, issue, 'claimed' if issue['lease_id'] else 'open', f"{rnd['kind']}_failed", detail)


def repair_coverage_rounds(conn):
    """Rejudge finished coverage-skip rounds; resume only their unchanged workflow."""
    rounds = read_db.fetch_all(conn, 'retests.repair_coverage_rounds.1', "SELECT r.* FROM issue_rounds r WHERE r.finished_at IS NOT NULL AND r.outcome='invalid' "
        "AND EXISTS(SELECT 1 FROM retest_tasks t WHERE t.issue_id=r.issue_id AND t.round_no=r.round_no "
        "AND t.status='done' AND t.result='skip' AND t.detail='no_autofuse_coverage') "
        "ORDER BY r.issue_id,r.round_no")
    for rnd in rounds:
        issue_id, number = rnd['issue_id'], rnd['round_no']
        counts = {r[0]: r[1] for r in read_db.fetch_all(conn, 'retests.repair_coverage_rounds.2', "SELECT COALESCE(result,status),COUNT(*) FROM retest_tasks WHERE issue_id=? AND round_no=? GROUP BY 1", (issue_id, number))}
        # An interrupted or manually cancelled round is not a completed validation.
        if (set(counts) - {'pass', 'fail', 'invalid', 'unknown', 'skip'} or read_db.fetch_one(conn, 'retests.repair_coverage_rounds.5', "SELECT 1 FROM retest_tasks WHERE issue_id=? AND round_no=? AND status NOT IN ('done','invalid')", (issue_id, number))):
            continue
        passed, failed = counts.get('pass', 0), counts.get('fail', 0)
        invalid = counts.get('invalid', 0) + counts.get('unknown', 0)
        outcome = 'failed' if failed else ('invalid' if invalid else 'passed')
        conn.execute("UPDATE issue_rounds SET outcome=?,pass_count=?,fail_count=?,invalid_count=? "
                     "WHERE issue_id=? AND round_no=?", (outcome, passed, failed, invalid, issue_id, number))
        if outcome == rnd['outcome']:
            continue
        detail = (f"round {number} {rnd['kind']}: {passed} pass, {failed} fail, {invalid} invalid, "
                  f"{counts.get('skip', 0)} skip; no_autofuse_coverage corrected from invalid to skip")
        issue = read_db.fetch_one(conn, 'retests.repair_coverage_rounds.3', "SELECT * FROM issues WHERE issue_id=?", (issue_id,))
        last = read_db.fetch_one(conn, 'retests.repair_coverage_rounds.4', "SELECT * FROM issue_events WHERE issue_id=? AND to_status IS NOT NULL "
                            "ORDER BY event_id DESC LIMIT 1", (issue_id,))
        latest = read_db.fetch_one(conn, 'retests.repair_coverage_rounds.6', "SELECT MAX(round_no) FROM issue_rounds WHERE issue_id=?", (issue_id,))[0]
        resume = (outcome == 'passed' and issue['status'] in {'open', 'claimed'}
                  and issue['round_no'] == number == latest and not issue['duplicate_of']
                  and issue['treatment'] != 'ignore'
                  and (issue['fix_version'], issue['fix_sha256']) == (rnd['fix_version'], rnd['fix_sha256'])
                  and last is not None and last['kind'] == f"{rnd['kind']}_invalid"
                  and last['to_status'] == issue['status']
                  and (last['detail'] or '').startswith(f"round {number} {rnd['kind']}:")
                  and not read_db.fetch_one(conn, 'retests.repair_coverage_rounds.7', "SELECT 1 FROM retest_tasks WHERE issue_id=? AND status IN ('pending','leased')", (issue_id,)))
        event(conn, issue_id, 'system', 'coverage_round_recalculated', None, None, detail)
        if resume:
            _finish_passed(conn, issue, rnd, detail)


def _finish_passed(conn, issue, rnd, detail):
    """Advance a passed round, also used when repairing migrated coverage skips."""
    issue_id, round_no = issue['issue_id'], rnd['round_no']
    if rnd["kind"] == "regress":
        _move(conn, issue, "summarizing", "regress_passed", detail)
        return
    from autofusex.server import regression
    plan = regression.round_plan(conn, issue, round_no + 1)
    if not plan:
        _move(conn, issue, "summarizing", "verify_passed", detail + "; no regression candidates")
        return
    conn.execute("INSERT INTO issue_rounds(issue_id, round_no, kind, fix_version, fix_sha256, selection_seed, "
                 "started_at) VALUES(?,?, 'regress', ?,?,?,?)",
                 (issue_id, round_no + 1, rnd["fix_version"], rnd["fix_sha256"],
                  regression.selection_seed(issue_id, round_no + 1), now_ms()))
    conn.execute('INSERT INTO issue_round_users SELECT issue_id,?,user_id FROM issue_round_users WHERE issue_id=? AND round_no=?',
                 (round_no + 1, issue_id, round_no))
    create_tasks(conn, issue, round_no + 1, [target for target, _ in plan], rnd["fix_version"], rnd["fix_sha256"],
                 role="regression")
    for target, reason in plan:
        conn.execute("UPDATE issue_cases SET pick_reason=? WHERE issue_id=? AND role='regression' AND case_id=? AND npu_arch=?",
                     (reason, issue_id, *target[:2]))
    conn.execute("UPDATE issues SET round_no=? WHERE issue_id=?", (round_no + 1, issue_id))
    _move(conn, issue, "regressing", "verify_passed", f"{detail}; regression round {round_no + 1} "
                                                      f"with {len(plan)} cases")


def _move(conn, issue, to_status, kind, detail):
    conn.execute("UPDATE issues SET status=?, updated_at=? WHERE issue_id=?", (to_status, now_ms(), issue["issue_id"]))
    event(conn, issue["issue_id"], "system", kind, issue["status"], to_status, detail)


def round_tasks(store: Store, issue_id: str, round_no: int) -> list:
    from autofusex.server import retest_queries
    return retest_queries.round_tasks(store, issue_id, round_no)


def round_task_page(store: Store, issue_id: str, round_no: int, page: int = 1,
                    limit: int = 20) -> dict:
    from autofusex.server import retest_queries
    return retest_queries.round_task_page(store, issue_id, round_no, page, limit)


# -- manual retests from the discovery page (design 6.3) -------------------------
def failed_selection(store: Store) -> dict:
    from autofusex.server import retest_queries
    return retest_queries.failed_selection(store)


def create_manual(store: Store, principal: Principal, body: dict):
    """Queue cases for capable clients within the selected user scope."""
    principal.require_write()
    from autofusex.server import retest_plans
    backends, plan = body.get('backends'), body.get('plan_id')
    if not isinstance(backends, list) or not 1 <= len(backends) <= 4 \
            or not all(isinstance(b, str) and _NAME.match(b) and b != "cpu" for b in backends):
        raise IssueError("invalid", "backends must list 1..4 NPU backends")
    arch = body.get("npu_arch")
    if arch is not None and (not isinstance(arch, str) or not 1 <= len(arch) <= 32):
        raise IssueError("invalid", "npu_arch must be a short string")
    repetitions = body.get("repetitions", 1)
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or not 1 <= repetitions <= 5:
        raise IssueError("invalid", "repetitions must be 1..5")
    if type(body.get("force", False)) is not bool:
        raise IssueError("invalid", "force must be boolean")
    if type(body.get("update_latest_result", False)) is not bool:
        raise IssueError("invalid", "update_latest_result must be boolean")
    users = body.get("user_ids")
    if users is not None:
        if not isinstance(users, list) or not users or not all(isinstance(u, str) for u in users):
            raise IssueError("invalid", "user_ids must be a nonempty user list")
        users = list(dict.fromkeys(users))
    else:
        users = [principal.user_id]
    client_ids = body.get("client_ids")
    if client_ids is not None:
        if not isinstance(client_ids, list) or not 1 <= len(client_ids) <= 200 \
                or not all(isinstance(i, int) and not isinstance(i, bool) for i in client_ids):
            raise IssueError("invalid", "client_ids must list 1..200 client ids")
        client_ids = list(dict.fromkeys(client_ids))
    request_key = body.get("request_key")

    def action(conn):
        for user in users:
            if not read_db.fetch_one(conn, 'retests.action.12', "SELECT 1 FROM users WHERE user_id=? AND status='active' AND role IN ('admin','developer')", (user,)):
                raise IssueError("invalid", f"inactive or unknown user: {user}")
        conn.executemany('INSERT OR IGNORE INTO retest_batch_users VALUES(?,?,?)',
                         [(principal.user_id, request_key, user) for user in users])
        if client_ids:
            marks = ','.join('?' for _ in client_ids)
            known = {r[0] for r in read_db.fetch_all(conn, 'retests.action.15',
                f"SELECT client_id FROM clients WHERE deleted_at IS NULL AND client_id IN ({marks})", client_ids)}
            if len(known) != len(client_ids):
                raise IssueError('not_found', 'unknown client in selection', 404)
            conn.executemany('INSERT OR IGNORE INTO retest_batch_clients VALUES(?,?,?)',
                             [(principal.user_id, request_key, client_id) for client_id in client_ids])
        total = read_db.scalar(conn, 'retests.plan_owner', 'SELECT cases FROM retest_plans WHERE plan_id=? AND owner=?', (plan, principal.user_id))
        if not total:
            raise IssueError('invalid', 'empty, expired or unknown retest plan')
        options = dict(body, backends=list(dict.fromkeys(backends)))
        conn.execute('INSERT INTO retest_producers(owner,batch,plan_id,options) VALUES(?,?,?,?)',
                     (principal.user_id,request_key,plan,json.dumps({k:v for k,v in options.items() if k != 'exclude'})))
        if options.get('exclude'):
            conn.execute('INSERT OR IGNORE INTO retest_exclusions SELECT ?,?,c.case_id FROM json_each(?) j JOIN cases c ON c.case_key=j.value',
                         (principal.user_id,request_key,json.dumps(options['exclude'])))
        conn.execute('INSERT INTO retest_batch_totals VALUES(?,?,?,?,0,0,0,0,0,0,0,0)',
                     (principal.user_id,request_key,now_ms(),read_db.scalar(conn,'retests.latest_task','SELECT COALESCE(MAX(task_id),0)+1 FROM retest_tasks')))
        capacity = retest_plans.demand(conn, principal.user_id, request_key, backends, arch)
        initial = min(retest_plans.MAX_READY_TARGET, 4 * (capacity or MAX_CLAIM))
        created, skipped = retest_plans.fill(conn, principal.user_id, request_key, options, initial)
        return dict(batch=request_key,cases=total,tasks=created,skipped_without_arch=skipped,skipped_no_coverage=0)
    return idempotent(store, principal, "retest-manual", body.pop("request_key", None), body, action)


def manual_configuration(store: Store, principal: Principal, batch: str) -> dict:
    from autofusex.server import retest_queries
    return retest_queries.manual_configuration(store, principal, batch)


def cancel_manual(store: Store, principal: Principal, batch: str, body: dict) -> dict:
    principal.require_write()

    def action(conn):
        stopped = conn.execute("UPDATE retest_producers SET state='cancelled' WHERE owner=? AND batch=?", (principal.user_id,batch)).rowcount
        if not stopped and not read_db.fetch_one(conn, 'retests.action.8', "SELECT 1 FROM retest_batch_totals WHERE requested_by=? AND batch=?", (principal.user_id, batch)):
            raise IssueError('not_found', 'retest batch not found', 404)
        cancelled = conn.execute(
            "UPDATE retest_tasks SET status='cancelled',result=NULL,detail='cancelled by requester',"
            "finished_at=?,lease_id=NULL,lease_expires_at=NULL WHERE requested_by=? AND batch=? "
            "AND issue_id='' AND status IN ('pending','leased')",
            (now_ms(), principal.user_id, batch)).rowcount
        conn.execute('INSERT INTO audit_log(at,actor,action,detail) VALUES(?,?,?,?)',
                     (now_ms(), principal.user_id, 'retest.cancel', json.dumps(dict(batch=batch, cancelled=cancelled))))
        return dict(batch=batch, cancelled=cancelled)

    return idempotent(store, principal, f'retest-cancel:{batch}', body.pop('request_key', None), body, action)


def add_manual_participants(store: Store, principal: Principal, batch: str, body: dict) -> dict:
    """Extend an owned batch's claim scope without changing its tasks or leases."""
    principal.require_write()
    users = body.get('user_ids')
    if not isinstance(users, list) or not users or not all(isinstance(u, str) for u in users):
        raise IssueError('invalid', 'user_ids must be a nonempty user list')
    users = list(dict.fromkeys(users))

    def action(conn):
        if not read_db.fetch_one(conn, 'retests.action.9', "SELECT 1 FROM retest_batch_totals WHERE requested_by=? AND batch=?", (principal.user_id, batch)):
            raise IssueError('not_found', 'retest batch not found', 404)
        for user in users:
            if not read_db.fetch_one(conn, 'retests.action.13', "SELECT 1 FROM users WHERE user_id=? AND status='active' AND role IN ('admin','developer')", (user,)):
                raise IssueError('invalid', f'inactive or unknown user: {user}')
        before = conn.total_changes
        conn.executemany('INSERT OR IGNORE INTO retest_batch_users VALUES(?,?,?)',
                         [(principal.user_id, batch, user) for user in users])
        added = conn.total_changes - before
        participants = [r[0] for r in read_db.fetch_all(conn, 'retests.action.3', 'SELECT user_id FROM retest_batch_users WHERE requested_by=? AND batch=? ORDER BY user_id', (principal.user_id, batch))]
        conn.execute('INSERT INTO audit_log(at,actor,action,detail) VALUES(?,?,?,?)',
                     (now_ms(), principal.user_id, 'retest.participants.add',
                      json.dumps(dict(batch=batch, user_ids=users, added=added))))
        return dict(batch=batch, added=added, participants=participants)

    return idempotent(store, principal, f'retest-participants:{batch}', body.pop('request_key', None), body, action)


def _retest_executions(conn, tasks: list[dict]) -> None:
    from autofusex.server import retest_queries
    return retest_queries._retest_executions(conn, tasks)


def list_manual(store: Store, principal: Principal, limit: int = 50) -> list:
    from autofusex.server import retest_queries
    return retest_queries.list_manual(store, principal, limit)


def list_manual_batch(store: Store, principal: Principal, batch: str, page: int = 1, limit: int = 100, requested_by: str | None = None) -> dict:
    from autofusex.server import retest_queries
    return retest_queries.list_manual_batch(store, principal, batch, page, limit, requested_by)
