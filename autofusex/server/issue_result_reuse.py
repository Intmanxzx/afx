"""Reuse completed issue targets after the claiming client proves its runtime."""
from autofusex.server import db as read_db
import re

from autofusex.server.store import now_ms


def reuse_pending(conn, issue_id, round_no, backend, arch, version, sha, environment_key, legacy_key=None):
    if not environment_key:
        return 0
    # Match the latest terminal evidence for each exact target. Do not search
    # past a newer failure to find an older pass. Explicit retries must execute.
    rows = read_db.fetch_all(conn, 'issue_result_reuse.reuse_pending.1', "SELECT t.*, r.kind, p.task_id AS previous_id, p.result AS previous_result, "
        "p.status AS previous_status, p.detail AS previous_detail, p.issue_id AS previous_issue_id, "
        "p.coverage_environment_key AS previous_coverage_key "
        "FROM retest_tasks t JOIN issue_rounds r USING(issue_id,round_no) "
        "JOIN issues i ON i.issue_id=t.issue_id "
        "JOIN cases c ON c.case_id=t.case_id AND c.case_revision=t.case_revision "
        "JOIN retest_tasks p ON p.task_id=(SELECT MAX(old.task_id) FROM retest_tasks old "
        "WHERE old.task_id<t.task_id "
        "AND old.case_id=t.case_id AND old.case_revision=t.case_revision "
        "AND old.npu_arch=t.npu_arch AND old.required_backend=t.required_backend "
        "AND old.required_version=t.required_version AND old.required_sha256=t.required_sha256 "
        "AND old.execution_environment_key IN (?,?) AND old.status IN ('done','invalid')) "
        "WHERE t.issue_id=? AND t.round_no=? AND t.required_backend=? AND t.npu_arch=? "
        "AND t.required_version=? AND t.required_sha256=? AND t.status='pending' "
        "AND t.retry_environment_key IS NULL "
        "AND (r.kind<>'verify' OR i.dimension<>'performance' OR p.issue_id=t.issue_id)",
        (environment_key, legacy_key, issue_id, round_no, backend, arch, version, sha))
    reused = 0
    for row in rows:
        result, detail = row['previous_result'], row['previous_detail']
        # A transfer to another issue is a completed classification, not an
        # infrastructure failure. Retain it without treating it as a pass.
        transferred = (row['previous_issue_id'] == issue_id and result == 'skip'
                       and re.match(r'^→ *[A-Z]+[0-9]+(?:$|;)', detail or ''))
        if row['baseline_pass'] and transferred:
            continue
        if row['previous_status'] != 'done' or not (result == 'pass' or transferred):
            continue
        note = f"reused {result} from task {row['previous_id']}"
        conn.execute(
            "UPDATE retest_tasks SET status='done',result=?,finished_at=?,detail=?,"
            "execution_environment_key=?,coverage_environment_key=? WHERE task_id=?",
            (result, now_ms(), f"{detail}; {note}" if transferred else note,
             environment_key, row['previous_coverage_key'], row['task_id']))
        conn.execute('INSERT INTO retest_task_execs SELECT ?,exec_id FROM retest_task_execs WHERE task_id=?',
                     (row['task_id'], row['previous_id']))
        role = 'affected' if row['kind'] == 'verify' else 'regression'
        conn.execute(
            "UPDATE issue_cases SET result=? WHERE issue_id=? AND round_no=? AND role=? "
            "AND case_id=? AND npu_arch=? AND backend=?",
            (result, issue_id, round_no, role, row['case_id'], arch, backend))
        reused += 1
    if reused:
        from autofusex.server.retests import _maybe_finish
        _maybe_finish(conn, issue_id, round_no)
    return reused
