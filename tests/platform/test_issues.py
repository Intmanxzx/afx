import re
import json
import threading
import http.client as httpclient

def _short(n):
    digits, alphabet = "", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    while n:
        n, d = divmod(n, 36)
        digits = alphabet[d] + digits
    return "E" + (digits or "0").zfill(26)


import pytest

from autofusex.server import auth
from autofusex.server import issues, issue_queries
from autofusex.server import knowledge
from autofusex.server import regression
from autofusex.server import retests
from autofusex.server.ingest import Ingestor
from autofusex.server.issues import IssueError
from autofusex.server.server import PlatformServer
from autofusex.server.store import Store

ENV = {"cann": "8.2", "backend_version": "0.3.0"}
FIX = {"fix_version": "0.3.1+fix1", "fix_sha256": "a" * 64}
INSTALLED = {"af-mlir": {"version": FIX["fix_version"], "sha256": FIX["fix_sha256"]}}


def seed(n):
    return _short(n)


def case(n, category="elementwise", ops=("add", "mul"), dtypes=("float16",), nodes=6):
    return {"case_key": seed(n), "case_source": "nnsmith", "is_dynamic": False, "shape_count": 1,
            "node_count": nodes, "op_types": list(ops), "dtypes": list(dtypes), "max_numel": 4096,
            "features": {"op_category": [category]}}


def item(uuid, n, backend="af-mlir", status="pass", accuracy="pass", summary=None, created=1000, **extra):
    out = {"exec_uuid": uuid, "case": extra.pop("c", None) or case(n), "backend": backend,
           "npu_arch": "" if backend == "cpu" else "910b", "env": ENV, "function_status": status,
           "accuracy_status": accuracy if status == "pass" else None, "e2e_ns": 10, "created_at": created,
           "log_summary": summary}
    out.update(extra)
    return out


class World:
    def __init__(self, tmp_path):
        self.store = Store(tmp_path / "data")
        auth.add_user(self.store, "dev", "developer")
        auth.add_user(self.store, "root", "admin")
        self.client = self.agent = self._principal("dev")  # one token per user, used for everything
        self.admin = self._principal("root")
        self.ingestor = Ingestor(self.store)
        self.keys = 0

    def _principal(self, user):
        return auth.authenticate(self.store, "Bearer " + auth.issue_token(self.store, user))

    def key(self):
        self.keys += 1
        return f"k{self.keys:05d}"

    def upload(self, items, kind="fuzz", run=None):
        body = {"request_key": self.key(), "client": {"machine_id": "m1", "npu_arch": "910b"},
                "run": {"run_uuid": run or self.key(), "kind": kind}, "items": items}
        result = self.ingestor.upload(self.client, body, json.dumps(body).encode())
        assert all(r["status"] == "accepted" for r in result["results"]), result
        return result

    def claim_tasks(self, installed=INSTALLED, limit=20):
        return retests.claim(self.store, self.client, {"request_key": self.key(), "machine_id": "m1",
                                                       "npu_arch": "910b", "installed": installed,
                                                       "limit": limit})["tasks"]

    def run_tasks(self, tasks, outcome, installed=INSTALLED):
        """Upload a result for each task and complete it. outcome(case_key) -> function_status."""
        results = []
        for task in tasks:
            n = int(task["case_key"][1:], 36)
            status = outcome(task["case_key"])
            uuid = f"t{task['task_id']:06d}x{self.keys}"
            self.upload([item(uuid, n, status=status, summary="Schedule failed at 0x1f tile 32" if status != "pass" else None,
                              created=5000, fail_stage="schedule" if status != "pass" else None)], kind=task["run_kind"], run=task["run_uuid"])
            results.append(retests.complete(self.store, self.client, task["task_id"], {
                "request_key": self.key(), "lease_id": task["lease_id"], "exec_uuids": [uuid],
                "installed": installed}))
        return results

    def issue(self, issue_id):
        return issues.issue_detail(self.store, issue_id)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_unclaimed_issue_closes_when_last_current_target_leaves(world):
    world.upload([item('auto-fail-1', 901, status='compile_fail', fail_stage='schedule', summary='Schedule failed'),
                  item('auto-fail-2', 902, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    world.upload([item('auto-pass-1', 901, created=2000)], kind='retest')
    assert world.issue(issue_id)['status'] == 'open'
    world.upload([item('auto-fuzz-2', 902, created=2000)])
    assert world.issue(issue_id)['status'] == 'closed'
    world.upload([item('auto-pass-2', 902, created=3000)], kind='retest')
    issue = world.issue(issue_id)
    assert issue['status'] == 'closed'
    assert issue['close_reason'] and issue['frozen_at'] and issue['resolved_at']
    assert issue['current_case_count'] == 0
    assert sum(e['kind'] == 'auto_closed_empty' for e in issue['events']) == 1
    assert len(issues.list_issues(world.store, scope='all', results='schedule', status='closed')['issues']) == 1
    assert not issues.list_issues(world.store, scope='all', status='open')['issues']


@pytest.mark.parametrize('status', ['claimed', 'verifying', 'regressing', 'summarizing', 'resolved', 'closed'])
def test_empty_workflow_issue_remains_searchable_in_rows_and_count(world, status):
    world.upload([item('visible-fail', 951, status='compile_fail', fail_stage='mlir', summary='error: index cast')])
    with world.store.write() as conn:
        conn.execute("UPDATE executions SET fail_stage='mlir' WHERE exec_uuid='visible-fail'")
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='visibility'))
    with world.store.write() as conn:
        conn.execute('UPDATE issues SET status=? WHERE issue_id=?', (status, issue_id))
    world.upload([item('visible-pass', 951, created=2000)], kind='retest')
    detail = world.issue(issue_id)
    assert detail['membership_status'] == 'empty'
    assert detail['current_case_count'] == 0
    assert detail['case_count'] == 1
    query = dict(scope='all', results='mlir,fused_kernel', selected_backends='af-legacy,af-mlir',
                 treatment='low,normal,high', status='resolved,closed' if status in {'resolved', 'closed'} else status)
    for search in [None, issue_id]:
        for view in ['full', 'rows', 'count']:
            page = issues.list_issues(world.store, **query, q=search, view=view)
            if view != 'rows':
                assert page['total'] == 1
            if view != 'count':
                assert [row['issue_id'] for row in page['issues']] == [issue_id]
    assert issues.list_issues(world.store, **query, membership_status='active')['total'] == 0


def test_issue_evidence_projection_tracks_reclassification_and_membership(world):
    world.upload([item('projection-fail', 950, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        conn.execute("UPDATE executions SET fail_stage='mlir' WHERE exec_uuid='projection-fail'")
    assert issues.list_issues(world.store, results='mlir')['total'] == 1
    assert issues.list_issues(world.store, results='schedule')['total'] == 0
    world.upload([item('projection-pass', 950, created=2000)], kind='retest')
    assert issues.list_issues(world.store, results='mlir')['total'] == 1
    with world.store.write() as conn:
        conn.execute("DELETE FROM issue_cases WHERE issue_id=?", (issue_id,))
    assert not world.store.reader().execute('SELECT 1 FROM issue_case_evidence').fetchone()


def test_empty_issue_catchup_is_idempotent_and_preserves_evidence(world):
    world.upload([item('catchup-fail', 952, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        evidence = [tuple(r) for r in conn.execute('SELECT * FROM issue_cases')]
        conn.execute('DELETE FROM issue_current WHERE issue_id=?', (issue_id,))
        assert issues.close_unclaimed_empty(conn) == [issue_id]
        assert issues.close_unclaimed_empty(conn) == []
        assert [tuple(r) for r in conn.execute('SELECT * FROM issue_cases')] == evidence
    detail = world.issue(issue_id)
    assert detail['status'] == 'closed'
    assert detail['membership_status'] == 'empty'
    assert detail['frozen_at'] and detail['resolved_at']
    assert sum(e['kind'] == 'auto_closed_empty' for e in detail['events']) == 1


def test_empty_issue_catchup_preview_rolls_back(world):
    from tools.close_empty_issues import run
    world.upload([item('preview-fail', 954, status='compile_fail', summary='failure')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        conn.execute('DELETE FROM issue_current WHERE issue_id=?', (issue_id,))
    assert run(world.store)['issue_ids'] == [issue_id]
    assert world.issue(issue_id)['status'] == 'open'
    assert not any(e['kind'] == 'auto_closed_empty' for e in world.issue(issue_id)['events'])
    assert run(world.store, apply=True)['issue_ids'] == [issue_id]
    assert world.issue(issue_id)['status'] == 'closed'
    assert run(world.store, apply=True)['count'] == 0


def test_empty_issue_closure_does_not_discard_new_failure(world):
    world.upload([item('old-failure', 953, status='compile_fail', summary='old failure')])
    old = issues.list_issues(world.store)['issues'][0]['issue_id']
    world.upload([item('new-failure', 953, status='runtime_fail', summary='new failure', created=2000)], kind='retest')
    assert world.issue(old)['status'] == 'closed'
    current = world.store.reader().execute('SELECT issue_id FROM issue_current').fetchone()[0]
    assert current != old
    assert world.issue(current)['status'] == 'open'
    assert world.issue(current)['current_case_count'] == 1


@pytest.mark.parametrize('state', ['claimed', 'released', 'summarizing', 'transferred', 'unchecked', 'unsupported'])
def test_auto_close_preserves_workflow_and_ignores_historical_results(world, state):
    world.upload([item('guard-fail', 903, status='compile_fail', fail_stage='schedule', summary='Schedule failed')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    if state in {'claimed', 'released', 'summarizing'}:
        lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='guard'))
        if state == 'released':
            issues.release(world.store, world.agent, issue_id, dict(request_key=world.key(), lease_id=lease['lease_id']))
        elif state == 'summarizing':
            with world.store.write() as conn:
                conn.execute("UPDATE issues SET status='summarizing' WHERE issue_id=?", (issue_id,))
    extra = dict(status='compile_fail', fail_stage='mlir', summary='different failure') if state == 'transferred' else {}
    if state == 'unchecked':
        extra['accuracy'] = None
    if state == 'unsupported':
        extra['status'] = 'unsupported'
    world.upload([item('guard-retest', 903, created=2000, **extra)], kind='retest')
    assert (world.issue(issue_id)['status'] == 'closed') == (state in {'transferred', 'unchecked', 'unsupported'})
    rows = issues.list_issues(world.store, scope='all', results='schedule', q=issue_id)['issues']
    assert len(rows) == 1


def test_verify_covers_all_members_before_regression(world):
    world.upload([item(f'full-{n:04d}', n, status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed at 0x1f tile 32') for n in range(1, 107)])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        conn.execute("UPDATE platform_settings SET value='100' WHERE key='verify.max_cases'")
        # Historical members must not be queued.
        conn.execute('DELETE FROM issue_current WHERE issue_id=? AND case_id=(SELECT MAX(case_id) FROM cases)', (issue_id,))
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='full'))
    result = issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease['lease_id']))
    assert result['tasks'] == 105
    assert not world.store.reader().execute('SELECT 1 FROM retest_tasks WHERE case_id=(SELECT MAX(case_id) FROM cases)').fetchone()
    for _ in range(5):
        world.run_tasks(world.claim_tasks(), lambda key: 'pass')
    assert world.issue(issue_id)['status'] == 'verifying'
    assert world.issue(issue_id)['rounds'][0]['finished_at'] is None
    remaining = world.claim_tasks()
    assert len(remaining) == 5
    # A failure outside the former 100-case limit must fail verification.
    world.run_tasks(remaining, lambda key: 'compile_fail')
    assert world.issue(issue_id)['status'] == 'claimed'
    assert world.issue(issue_id)['rounds'][0]['outcome'] == 'failed'
    assert len(world.issue(issue_id)['rounds']) == 1


@pytest.mark.parametrize('change', ['same', 'sha', 'revision', 'environment', 'skip', 'fail', 'invalid'])
def test_issue_pass_reuse_is_per_target(world, change):
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='reuse'))
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease['lease_id']))
    task = world.claim_tasks()[0]
    world.run_tasks([task], lambda key: 'pass')
    from autofusex.server.issue_retry import execution_key
    environment = dict(torch='2.9', torch_npu='2.9', cann='9.2', autofuse_binary='a'*64, codegen_binary='c'*64)
    with world.store.write() as conn:
        conn.execute('UPDATE retest_tasks SET execution_environment_key=? WHERE task_id=?', (execution_key(environment), task['task_id']))
        if change in ('skip', 'fail', 'invalid'):
            conn.execute('UPDATE retest_tasks SET result=? WHERE task_id=?', (change, task['task_id']))
        if change == 'revision':
            conn.execute('UPDATE cases SET case_revision=case_revision+1 WHERE case_key=?', (task['case_key'],))
        old = conn.execute('SELECT * FROM retest_tasks WHERE task_id=?', (task['task_id'],)).fetchone()
        issue = conn.execute('SELECT * FROM issues WHERE issue_id=?', (issue_id,)).fetchone()
        retests.create_tasks(conn, issue, 1, [(old['case_id'],old['npu_arch'],old['required_backend'])],
                             FIX['fix_version'], 'b'*64 if change == 'sha' else FIX['fix_sha256'])
        duplicate = conn.execute('SELECT MAX(task_id) FROM retest_tasks').fetchone()[0]
    if change == 'environment':
        environment['torch_npu'] = 'different'
    installed = {'af-mlir': dict(version=FIX['fix_version'], sha256='b'*64 if change == 'sha' else FIX['fix_sha256'])}
    claimed = retests.claim(world.store, world.client, dict(request_key=world.key(), machine_id='m1', npu_arch='910b',
                           installed=installed, limit=20, coverage_environment=environment))['tasks']
    saved = world.store.reader().execute('SELECT status,result,detail FROM retest_tasks WHERE task_id=?', (duplicate,)).fetchone()
    if change == 'same':
        assert saved['result'] == 'pass' and 'reused pass' in saved['detail']
        assert duplicate not in {t['task_id'] for t in claimed}
    else:
        assert saved['status'] == 'leased' and duplicate in {t['task_id'] for t in claimed}


def seed_failures(world):
    """Two cases share one schedule bug, one case has another bug, eight cases pass."""
    world.upload([
        item("exec-0001", 1, status="compile_fail", fail_stage="schedule", summary="Schedule failed at 0x1f tile 32"),
        item("exec-0002", 2, status="compile_fail", fail_stage="schedule", summary="Schedule failed at 0x2a tile 32"),
        item("exec-0003", 3, status="runtime_fail", summary="aclrtSynchronize failed", c=case(3, "reduce")),
        *[item(f"exec-1{n:03d}", n) for n in range(10, 18)],
        *[item(f"legacy-1{n:03d}", n, backend='af-legacy') for n in range(10, 18)],
        *[item(f"exec-2{n:03d}", n, backend="cpu") for n in range(1, 4)],
    ])
    listed = issues.list_issues(world.store)["issues"]
    return {i["category"].split(":")[-1]: i for i in listed}


def test_issue_search_routes_full_case_key_through_case_membership(world):
    seed_failures(world)
    rows = issues.list_issues(world.store, q=seed(1), scope="current")["issues"]
    assert rows
    assert rows[0]["current_case_count"] >= 1


def test_issue_search_routes_full_f_case_key_through_case_membership(world):
    f_case = case(999)
    f_case["case_key"] = "F" + "0" * 26
    world.upload([item("exec-fcase-0001", 999, status="compile_fail", fail_stage="schedule",
                       summary="Schedule failed at 0x1f tile 32", c=f_case)])
    rows = issues.list_issues(world.store, q=f_case["case_key"], scope="current")["issues"]
    assert rows
    assert rows[0]["current_case_count"] == 1


def test_issue_id_search_is_not_reinterpreted_as_case_key(world):
    seed_failures(world)
    issue_id = issues.list_issues(world.store)["issues"][0]["issue_id"]
    rows = issues.list_issues(world.store, q=issue_id)["issues"]
    assert [row["issue_id"] for row in rows] == [issue_id]


def test_clustering_groups_same_normalized_error(world):
    by_category = seed_failures(world)
    assert set(by_category) == {"schedule", "unknown_retest"}
    schedule = by_category["schedule"]
    assert schedule["case_count"] == 2 and schedule["status"] == "open" and re.fullmatch(r"F\d+", schedule["issue_id"])
    assert schedule["dimension"] == "function" and schedule["backend"] == "af-mlir"
    assert issues.normalize("Error at 0x1F in /usr/lib/x.so: shape [3, 4] 'foo'") == \
        "Error at <address> in /usr/lib/x.so: shape [3, 4] 'foo'"


def test_function_clustering_ignores_graph_primary_category(world):
    summary = "error: 'afir.minimum' op has no supported Ascend implementation"
    world.upload([item(f'minimum-{n}', n, status='compile_fail', fail_stage='mlir',
                       summary=summary, c=case(n, category=category))
                  for n, category in enumerate(['View', 'Elementwise', 'Transpose', 'Reduce'], 401)])
    rows = issues.list_issues(world.store, scope='current')['issues']
    assert len(rows) == 1 and rows[0]['current_case_count'] == 4
    assert rows[0]['primary_category'] == 'View'
    # Different failures and stages still have their own signatures.
    execution = dict(function_status='compile_fail', fail_stage='mlir', log_summary=summary)
    sig = issues.function_signature(execution, {'primary': 'Reduce', 'case_source': 'nnsmith'})[0]
    assert sig != issues.function_signature(dict(execution, fail_stage='schedule'), {'primary': 'Reduce', 'case_source': 'nnsmith'})[0]
    assert sig != issues.function_signature(dict(execution, log_summary=summary.replace('minimum', 'maximum')),
                                            {'primary': 'Reduce', 'case_source': 'nnsmith'})[0]


@pytest.mark.parametrize('dimension', ['function', 'accuracy', 'performance'])
def test_clustering_separates_case_sources(world, dimension):
    summary = "error: 'afir.minimum' op has no supported Ascend implementation"
    opts = {'function': dict(status='compile_fail', fail_stage='mlir', summary=summary),
            'accuracy': dict(accuracy='fail'), 'performance': dict(kernel_ns=300)}[dimension]
    sources = [case(450, category='Reduce'),
               dict(case(451, category='Reduce'), case_key='B:451',
                    case_source='baize_torch', graph_fingerprint='a'*64)]
    for n, source in enumerate(sources, 450):
        world.upload([item(f'source-target-{n}', n, c=source, **opts),
                      item(f'source-anchor-{n}', n, c=source, backend='triton-npu', kernel_ns=100)])
    rows = issues.list_issues(world.store, scope='current')['issues']
    assert len(rows) == 2
    assert {row['dimension'] for row in rows} == {dimension}
    assert {row['case_count'] for row in rows} == {1}
    assert not issues.same_function_issue(world.store.reader(), rows[0]['issue_id'], rows[1]['issue_id'])
    for query in ['source:nnsmith', 'source:baize']:
        assert len(issues.list_issues(world.store, scope='current', case_q=query)['issues']) == 1
    # Repeated uploads and scope pairing must retain the source partition.
    for n, source in enumerate(sources, 450):
        world.upload([item(f'source-repeat-{n}', n, c=source, created=2000, **opts),
                      item(f'source-legacy-{n}', n, c=source, backend='af-legacy', kernel_ns=100)])
    current = issues.list_issues(world.store, scope='current')['issues']
    assert len(current) == 2
    assert {row['paired_issue_id'] for row in map(world.issue, [r['issue_id'] for r in current])} == {
        r['issue_id'] for r in rows}


def test_function_signature_migration_preserves_repair_and_evidence(world, monkeypatch):
    from autofusex.server.issue_signatures import migrate
    current_signature = issues.function_signature

    def old_signature(execution, traits):
        _, attribution, title = current_signature(execution, traits)
        return issues._digest('function', attribution, issues.normalize(execution['log_summary']),
                              traits['primary']), attribution, title

    with monkeypatch.context() as patch:
        patch.setattr(issues, 'function_signature', old_signature)
        world.upload([item(f'old-minimum-{n}', n, status='compile_fail', fail_stage='mlir',
                           summary="error: 'afir.minimum' op has no supported Ascend implementation",
                           c=case(n, category=category))
                      for n, category in enumerate(['View', 'Elementwise', 'Reduce'], 501)])
    rows = issues.list_issues(world.store)['issues']
    target = next(r for r in rows if r['primary_category'] == 'Reduce')['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=target,
                                                       agent_id='repair-minimum'))
    before = world.issue(target)
    # The claimed Reduce issue is preserved. Only the two open issues may
    # merge into one another.
    assert len(migrate(world.store)['merged']) == 1
    assert len(issues.list_issues(world.store, scope='current')['issues']) == 3
    report = migrate(world.store, apply=True)
    assert len(report['merged']) == 1
    assert any(entry['issue_id'] == target for entry in report['deferred'])
    current = issues.list_issues(world.store, scope='current')['issues']
    assert len(current) == 2
    assert world.issue(target)['status'] == 'claimed'
    after = world.issue(target)
    assert after['status'] == 'claimed' and after['agent_id'] == before['agent_id']
    assert after['lease_expires_at'] == before['lease_expires_at']
    assert sum(world.issue(r['issue_id'])['duplicate_of'] == target for r in rows if r['issue_id'] != target) == 0
    assert migrate(world.store, apply=True)['merged'] == []
    assert migrate(world.store)['updated'] == 0
    world.upload([item('new-minimum', 504, status='compile_fail', fail_stage='mlir',
                       summary=after['log_summary'], c=case(504, category='Transpose'))])
    assert world.issue(target)['case_count'] == 4
    issues.release(world.store, world.agent, target,
                   dict(request_key=world.key(), lease_id=lease['lease_id']))


@pytest.mark.parametrize('status', ['verifying', 'regressing', 'summarizing'])
def test_function_migration_leaves_verification_group_untouched(world, monkeypatch, status):
    from autofusex.server.issue_signatures import migrate
    current_signature = issues.function_signature

    def old_signature(execution, traits):
        _, attribution, title = current_signature(execution, traits)
        return issues._digest('function', attribution, issues.normalize(execution['log_summary']),
                              traits['primary']), attribution, title

    with monkeypatch.context() as patch:
        patch.setattr(issues, 'function_signature', old_signature)
        world.upload([item(f'frozen-{n}', n, status='compile_fail', fail_stage='mlir',
                           summary="error: 'afir.minimum' op has no supported Ascend implementation",
                           c=case(n, category=category))
                      for n, category in enumerate(['View', 'Reduce'], 601)])
    conn = world.store.reader()
    target = conn.execute("SELECT issue_id FROM issues WHERE primary_category='Reduce'").fetchone()[0]
    with world.store.write() as writer:
        writer.execute('UPDATE issues SET status=? WHERE issue_id=?', (status, target))
    tables = ['issues', 'issue_cases', 'issue_current', 'executions', 'issue_rounds',
              'issue_events', 'issue_signature_alias', 'retest_tasks']
    before = {table: [tuple(r) for r in conn.execute(f'SELECT * FROM {table}')] for table in tables}
    before_title = conn.execute('SELECT title FROM issues WHERE issue_id=?', (target,)).fetchone()[0]
    report = migrate(world.store, apply=True)
    assert not report['merged'] and report['updated'] == 0
    assert report['deferred'][0]['reason'].startswith('claimed or frozen issue')
    after_tables = {table: [tuple(r) for r in conn.execute(f'SELECT * FROM {table}')] for table in tables}
    assert before['issues'] != after_tables['issues']
    assert before_title != conn.execute('SELECT title FROM issues WHERE issue_id=?', (target,)).fetchone()[0]
    for table in tables:
        if table != 'issues':
            assert before[table] == after_tables[table]
    # A same-error candidate failure stays a failure of the frozen issue, not a skip/new cluster.
    with world.store.write() as writer:
        execution = writer.execute("SELECT * FROM executions WHERE case_id=(SELECT case_id FROM "
                                   "issue_cases WHERE issue_id=? LIMIT 1)", (target,)).fetchone()
        assert not issues.verification_error_changed(writer, target, execution)
        assert writer.execute('SELECT COUNT(*) FROM issues').fetchone()[0] == 2


def test_function_title_new_and_legacy(world):
    summary = ('[ERROR] GE(12345,python):2026-11-20-18:00:00.123.456 '
               '[./autofuse/lowering/view.cpp:812]12345 Operator Reshape failed: shape [3, 4], axis 2')
    world.upload([item('exec-title', 301, status='compile_fail', fail_stage='lowering',
                       summary=summary, c=case(301, 'view'))])
    row = issues.list_issues(world.store)['issues'][0]
    assert 'Operator Reshape failed: shape [3, 4], axis 2' in row['title']
    assert row['log_summary'] == summary
    assert row['category'] == 'compile_fail:unknown_retest'
    assert row['primary_category'] == 'View'


def test_function_title_plain_missing_and_long_summary():
    assert issues.function_title('af-mlir', 'lowering', 'Mismatch: expected 32, got 64', 'view') == (
        '[af-mlir] lowering: Mismatch: expected 32, got 64 (view)')
    assert issues.function_title('af-mlir', 'lowering', None, 'view') == (
        '[af-mlir] lowering: lowering (view)')
    assert len(issues.function_title('af-mlir', 'lowering', 'x' * 500, 'view')) == 300


@pytest.mark.parametrize('legacy', ['af_fronted', 'graph_check', 'lowering'])
def test_issue_classification_comes_from_execution_not_legacy_category(world, legacy):
    world.upload([item('legacy-label', 302, status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        conn.execute('UPDATE issues SET category=? WHERE issue_id=?', (legacy, issue_id))
    expected = dict(function_status='compile_fail', fail_stage='schedule',
                    accuracy_status=None, accuracy_ref=None, invalid_reason=None)
    assert issues.list_issues(world.store)['issues'][0]['classifications'] == [expected]
    assert world.issue(issue_id)['classifications'] == [expected]
    row = issues.issue_cases(world.store, issue_id)['cases'][0]
    assert {key: row[key] for key in expected} == expected
    with world.store.write() as conn:
        conn.execute('DELETE FROM issue_current WHERE issue_id=?', (issue_id,))
    assert world.issue(issue_id)['classifications'] == []
    assert world.issue(issue_id)['current_case_count'] == 0
    assert issues.issue_cases(world.store, issue_id, scope='history')['cases']


def test_current_membership_backfill_preserves_candidate_evidence(world):
    from autofusex.server.issue_memberships import backfill
    world.upload([item('head-before-migration', 901, status='compile_fail', fail_stage='mlir',
                       summary='ERROR old lowering')])
    original = issues.list_issues(world.store)['issues'][0]['issue_id']
    world.upload([item('candidate-before-migration', 901)], kind='verify')
    with world.store.write() as conn:
        candidate = conn.execute("SELECT exec_id FROM executions WHERE exec_uuid='candidate-before-migration'").fetchone()[0]
        conn.execute("UPDATE issue_cases SET last_exec_id=?,result='pass',round_no=1 WHERE issue_id=?", (candidate, original))
        conn.execute("UPDATE issues SET cluster_generation=1,signature='legacy' WHERE issue_id=?", (original,))
        conn.execute('DELETE FROM issue_current')
    conn = world.store.reader()
    evidence = [tuple(r) for r in conn.execute('SELECT * FROM issue_cases')]
    before = [tuple(r) for r in conn.execute('SELECT * FROM issues')]
    preview = backfill(world.store)
    assert preview['counts'] == {'linked': 1} and preview['new_issues'] == 1
    assert before == [tuple(r) for r in conn.execute('SELECT * FROM issues')]
    assert not conn.execute('SELECT * FROM issue_current').fetchall()
    assert backfill(world.store, apply=True)['counts'] == {'linked': 1}
    assert evidence == [tuple(r) for r in conn.execute('SELECT * FROM issue_cases WHERE issue_id=?', (original,))]
    historical = issues.issue_cases(world.store, original, scope='history')['cases'][0]
    assert historical['run_kind'] == 'verify' and historical['function_status'] == 'pass'
    assert historical['head_function_status'] == 'pass'
    assert historical['current_issue_id'] != original and historical['result'] == 'pass'
    target = historical['current_issue_id']
    current = issues.issue_cases(world.store, target, scope='current')['cases'][0]
    assert current['exec_uuid'] == 'head-before-migration' and current['function_status'] == 'compile_fail'
    assert world.issue(original)['classifications'] == []
    assert world.issue(target)['current_case_count'] == 1
    assert backfill(world.store, apply=True)['candidates'] == 0


@pytest.mark.parametrize('status', ['verifying', 'regressing', 'summarizing'])
def test_current_membership_backfill_freezes_members_and_error_groups(world, status):
    from autofusex.server.issue_memberships import backfill
    world.upload([item('frozen-member', 902, status='compile_fail', fail_stage='mlir', summary='ERROR frozen'),
                  item('same-error-new-member', 903, status='compile_fail', fail_stage='mlir', summary='ERROR frozen')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        conn.execute('DELETE FROM issue_current')
        conn.execute('DELETE FROM issue_cases WHERE case_id=(SELECT case_id FROM cases WHERE case_key=?)', (seed(903),))
        conn.execute('UPDATE issues SET status=? WHERE issue_id=?', (status, issue_id))
    conn = world.store.reader()
    tables = ['issues','issue_cases','executions','execution_heads','issue_rounds','issue_events','retest_tasks','issue_signature_alias']
    before = {t: [tuple(r) for r in conn.execute(f'SELECT * FROM {t}')] for t in tables}
    report = backfill(world.store, apply=True)
    assert report['counts'] == {'frozen_members': 1, 'frozen_signatures': 1}
    assert before == {t: [tuple(r) for r in conn.execute(f'SELECT * FROM {t}')] for t in tables}
    assert not conn.execute('SELECT * FROM issue_current').fetchall()


def test_ingest_current_membership_tracks_head_separately_from_candidate(world):
    world.upload([item('initial-mlir', 904, status='compile_fail', fail_stage='mlir', summary='ERROR one'),
                  item('initial-legacy', 904, backend='af-legacy', status='compile_fail', fail_stage='mlir', summary='ERROR one')])
    original = issues.list_issues(world.store)['issues'][0]['issue_id']
    world.upload([item('candidate-pass', 904)], kind='verify')
    assert len(issues.issue_cases(world.store, original, scope='current')['cases']) == 1
    world.upload([item('head-pass', 904)])
    current = issues.issue_cases(world.store, original, scope='current')['cases']
    assert len(current) == 1 and current[0]['backend'] == 'af-legacy'
    history = issues.issue_cases(world.store, original, scope='all')['cases']
    assert next(r for r in history if r['backend'] == 'af-mlir')['head_function_status'] == 'pass'
    world.upload([item('head-different-failure', 904, status='runtime_fail', fail_stage='fused_kernel', summary='ERROR two')])
    history = issues.issue_cases(world.store, original, scope='history')['cases'][0]
    target = history['current_issue_id']
    assert target and target != original
    assert issues.issue_cases(world.store, target, scope='current')['cases'][0]['exec_uuid'] == 'head-different-failure'
    assert len(issues.issue_cases(world.store, original)['cases']) == 2
    for kwargs in [dict(scope='bad'), dict(role='regression', scope='current'), dict(after=-1),
                   dict(limit=0), dict(page=0), dict(after=0, page=1)]:
        with pytest.raises(IssueError):
            issues.issue_cases(world.store, original, **kwargs)


def test_issue_classification_uses_canonical_owner_and_preserves_secondary_execution(world):
    world.upload([item('case-mlir', 303, status='compile_fail', fail_stage='schedule', summary='Schedule failed'),
                  item('case-legacy', 303, backend='af-legacy', status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed'), item('case-regression', 304)])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        legacy_id = conn.execute("SELECT exec_id FROM executions WHERE exec_uuid='case-legacy'").fetchone()[0]
        conn.execute("UPDATE executions SET function_status='runtime_fail',fail_stage='aclnn' WHERE exec_id=?",
                     (legacy_id,))
        regression_id = conn.execute('SELECT case_id FROM cases WHERE case_key=?', (seed(304),)).fetchone()[0]
        retests.create_tasks(conn, dict(issue_id=issue_id, dimension='function'), 1,
                            [(regression_id, '910b', 'af-mlir')], FIX['fix_version'], FIX['fix_sha256'], 'regression')
    rows = {row['backend']: row for row in issues.issue_cases(world.store, issue_id)['cases']}
    assert rows['af-mlir']['fail_stage'] == 'schedule'
    assert set(rows) == {'af-mlir'}
    assert len(world.issue(issue_id)['classifications']) == 1
    from autofusex.server import queries
    secondary = next(e for e in queries.case_history(world.store, seed(303))['executions'] if e['backend'] == 'af-legacy')
    assert (secondary['function_status'], secondary['fail_stage']) == ('runtime_fail', 'aclnn')
    regression_row = issues.issue_cases(world.store, issue_id, role='regression')['cases'][0]
    assert regression_row['case_key'] == seed(304) and regression_row['function_status'] is None


def test_reclassifies_case_when_failure_dimension_changes(world):
    world.upload([item("exec-reclass-f", 101, status="compile_fail", fail_stage="schedule",
                        summary="schedule failure")])
    function_issue = issues.list_issues(world.store)["issues"][0]
    world.upload([item("exec-reclass-a", 101, status="pass", accuracy="fail",
                        max_abs_err=2.0, max_rel_err=2.0, summary="accuracy failure")])
    listed = {row["issue_id"]: row for row in issues.list_issues(world.store)["issues"]}
    assert listed[function_issue["issue_id"]]["case_count"] == 1
    old = issues.issue_cases(world.store, function_issue["issue_id"])["cases"][0]
    assert old["stale"] == 0 and old["result"] == "skip"
    assert any(row["dimension"] == "accuracy" and row["case_count"] == 1 for row in listed.values())


def test_claimed_issues_are_listed_before_open_issues(world):
    world.upload([item("exec-order-1", 201, status="compile_fail", fail_stage="schedule", summary="one"),
                  item("exec-order-2", 202, status="compile_fail", fail_stage="tiling", summary="two")])
    rows = issues.list_issues(world.store)["issues"]
    claimed = issues.claim(world.store, world.agent, {"request_key": "order-claim", "agent_id": "order-agent",
                                                       "issue_id": rows[-1]["issue_id"]})
    ordered = issues.list_issues(world.store)["issues"]
    assert ordered[0]["issue_id"] == claimed["issue_id"]


def test_accuracy_and_performance_issues(world):
    world.upload([
        item("exec-0001", 1, accuracy="fail", accuracy_ref="eager-npu", max_rel_err=3.0, nodes=2,
             c=case(1, ops=("div",), nodes=2)),
        item("exec-0002", 2, kernel_ns=300),
        item("exec-0003", 2, backend="triton-npu", kernel_ns=100),
        item("exec-0004", 3, kernel_ns=110),
        item("exec-0005", 3, backend="triton-npu", kernel_ns=100),
    ])
    by_dim = {i["dimension"]: i for i in issues.list_issues(world.store)["issues"]}
    assert set(by_dim) == {"accuracy", "performance"}
    assert by_dim["accuracy"]["category"] == "Elementwise"
    assert by_dim["performance"]["category"] == "Elementwise" and by_dim["performance"]["case_count"] == 1


def test_full_lifecycle(world):
    schedule = seed_failures(world)["schedule"]
    issue_id = schedule["issue_id"]
    world.upload([item("exec-3001", 30, c=case(30, "reduce")),
                  item("legacy-3001", 30, backend='af-legacy', c=case(30, "reduce"))])
    regression.add_pins(world.store, world.admin, {"request_key": world.key(), "scope": "global",
                                                   "case_keys": [seed(30)], "reason": "key reduce graph"})

    claim_body = {"request_key": "claim-1", "agent_id": "agent-1"}
    claimed = issues.claim(world.store, world.agent, dict(claim_body))
    assert claimed["issue_id"] == issue_id and claimed["status"] == "claimed"
    assert claimed["repro"]["cases"][0]["command"].startswith("afx replay E")
    assert issues.claim(world.store, world.agent, dict(claim_body)) == claimed  # retry is idempotent
    with pytest.raises(IssueError) as busy:
        issues.claim(world.store, world.agent, {"request_key": "claim-2", "agent_id": "agent-1"})
    assert busy.value.code == "agent_busy"
    lease = claimed["lease_id"]

    # round 1: one case still fails -> back to claimed
    out = issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease))
    assert out == {"issue_id": issue_id, "round_no": 1, "tasks": 2, "status": "verifying"}
    wrong = {"af-mlir": {"version": "0.3.0", "sha256": "b" * 64}}
    assert world.claim_tasks(installed=wrong) == []
    tasks = world.claim_tasks()
    assert len(tasks) == 2 and tasks[0]["run_kind"] == "verify" and tasks[0]["backends"] == ["cpu", "af-mlir"]
    world.run_tasks(tasks, lambda key: "compile_fail" if key == seed(2) else "pass")
    detail = world.issue(issue_id)
    assert detail["status"] == "claimed" and detail["rounds"][0]["outcome"] == "failed"
    assert detail["rounds"][0]["pass_count"] == 1 and detail["rounds"][0]["fail_count"] == 1

    # verify-run results never become current heads
    assert world.store.reader().execute(
        "SELECT COUNT(*) FROM execution_heads h JOIN executions e USING(exec_id) WHERE e.run_kind='verify'"
    ).fetchone()[0] == 0

    # round 2 passes -> regression round with the pinned case first
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease))
    world.run_tasks(world.claim_tasks(), lambda key: "pass")
    detail = world.issue(issue_id)
    assert detail["status"] == "regressing" and detail["round_no"] == 3
    picks = issues.issue_cases(world.store, issue_id, "regression")["cases"]
    reasons = {c["case_key"]: c["pick_reason"] for c in picks}
    assert reasons[seed(30)] == "pinned" and seed(1) not in reasons
    assert set(reasons.values()) <= {"pinned", "neighbor", "sentinel", "history", "random"}
    assert len(picks) == 9  # 8 passing elementwise cases + pinned reduce case; the failing reduce case excluded

    # regression passes -> summarizing -> knowledge -> resolved
    regress_tasks = world.claim_tasks()
    assert {t["run_kind"] for t in regress_tasks} == {"regress"}
    world.run_tasks(regress_tasks, lambda key: "pass")
    assert world.issue(issue_id)["status"] == "summarizing"
    with pytest.raises(IssueError):
        issues.submit_knowledge(world.store, world.agent, issue_id, {
            "request_key": world.key(), "lease_id": "wrong", "knowledge": {}})
    kb = issues.submit_knowledge(world.store, world.agent, issue_id, {
        "request_key": world.key(), "lease_id": lease, "knowledge": {
            "kind": "bugfix_function", "title": "schedule tiling 轴不匹配 导致融合失败",
            "keywords": ["schedule", "tiling", "融合"], "ops": ["add", "mul"], "dtypes": ["float16"],
            "symptom": "compile fails at schedule", "root_cause": "tile axis not aligned",
            "solution": "align tile axis with broadcast dim", "fix_ref": "https://example.invalid/mr/1"}})
    detail = world.issue(issue_id)
    assert detail["status"] == "resolved" and detail["knowledge_id"] == kb["knowledge_id"]
    assert (detail['owner_user'], detail['agent_id']) == ('dev', 'agent-1')
    row = world.store.reader().execute('SELECT lease_id,lease_expires_at FROM issues WHERE issue_id=?', (issue_id,)).fetchone()
    assert tuple(row) == (None, None)
    listed = next(i for i in issues.list_issues(world.store)['issues'] if i['issue_id'] == issue_id)
    assert (listed['owner_user'], listed['agent_id']) == ('dev', 'agent-1')
    with pytest.raises(IssueError):
        issues.renew(world.store, world.agent, issue_id, dict(request_key=world.key(), lease_id=lease))
    assert [e["kind"] for e in reversed(detail["events"])][:3] == ["created", "claimed", "verify_submitted"]

    conn = world.store.reader()
    entry = knowledge.get(conn, kb["knowledge_id"])
    assert entry["confidence"] == "verified" and entry["evidence"]["issue_id"] == issue_id
    assert entry["version_range"] == ">=0.3.1+fix1" and entry["backends"] == ["af-mlir"]
    assert [i["knowledge_id"] for i in knowledge.search(conn, q="tiling")["items"]] == [kb["knowledge_id"]]
    assert knowledge.search(conn, q="融合")["items"]  # two-char term via LIKE
    assert knowledge.search(conn, q="schedule", op="add", backend="af-mlir")["items"]
    assert not knowledge.search(conn, q="schedule", op="sub")["items"]
    assert not knowledge.search(conn, q="%")["items"]
    lines = list(knowledge.export_jsonl(conn))
    assert len(lines) == 1 and json.loads(lines[0])["knowledge_id"] == kb["knowledge_id"]

    # the old, still-unmerged version keeps failing: expected, the issue stays resolved
    later = 10**13
    world.upload([item("exec-9001", 40, status="compile_fail", fail_stage="schedule", summary="Schedule failed at 0x99 tile 32",
                       created=later)])
    assert world.issue(issue_id)["status"] == "resolved"
    # Later failures share a new high-priority issue; the completed issue stays sealed.
    world.upload([item("exec-9002", 41, status="compile_fail", fail_stage="schedule", summary="Schedule failed at 0x98 tile 32",
                       created=later, env={"cann": "8.2", "backend_version": "0.3.2"})])
    detail = world.issue(issue_id)
    assert detail["status"] == "resolved" and detail["case_count"] == 2
    successor = next(i for i in issues.list_issues(world.store)['issues'] if i['similar_to'] == issue_id)
    assert successor['treatment'] == 'high' and successor['case_count'] == 2
    related = issues.claim(world.store, world.agent, {"request_key": world.key(), "agent_id": "agent-1",
                                                     "issue_id": successor['issue_id']})["related_knowledge"]
    assert related[0]["knowledge_id"] == kb["knowledge_id"]


@pytest.mark.parametrize('kind', ['verify', 'regress'])
def test_no_coverage_blocks_issue_round_until_marked(world, kind):
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='noaf'))
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease['lease_id']))
    if kind == 'regress':
        with world.store.write() as conn:
            conn.execute("UPDATE issue_rounds SET kind='regress' WHERE issue_id=?", (issue_id,))
            conn.execute("UPDATE issue_cases SET role='regression' WHERE issue_id=?", (issue_id,))
    tasks = world.claim_tasks()
    for task in tasks:
        result = retests.complete(world.store, world.client, task['task_id'], dict(request_key=world.key(),
            lease_id=task['lease_id'], installed=INSTALLED, exec_uuids=[],
            terminal_reason='no_autofuse_coverage'))
        assert result['result'] == 'fail'
    detail = world.issue(issue_id)
    assert detail['rounds'][0]['outcome'] == 'failed'
    assert detail['rounds'][0]['no_autofuse_count'] == len(tasks) > 0
    assert detail['rounds'][0]['pass_count'] == detail['rounds'][0]['invalid_count'] == 0
    rows = world.store.reader().execute("SELECT result FROM issue_cases WHERE issue_id=? AND role=?",
        (issue_id, 'affected' if kind == 'verify' else 'regression')).fetchall()
    assert rows and {row[0] for row in rows} == {'fail'}


def test_invalid_results_do_not_count_as_failures(world):
    issue_id = seed_failures(world)["schedule"]["issue_id"]
    lease = issues.claim(world.store, world.agent, {"request_key": "c1", "agent_id": "a"})["lease_id"]
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key="v1", lease_id=lease))
    tasks = world.claim_tasks()
    # client claims with the right package but reports a different one at completion
    other = {"af-mlir": {"version": FIX["fix_version"], "sha256": "c" * 64}}
    results = world.run_tasks(tasks, lambda key: "pass", installed=other)
    assert {r["result"] for r in results} == {"invalid"}
    detail = world.issue(issue_id)
    assert detail["status"] == "claimed" and detail["rounds"][0]["outcome"] == "invalid"


def test_lease_expiry_and_takeover(world):
    issue_id = seed_failures(world)["schedule"]["issue_id"]
    first = issues.claim(world.store, world.agent, {"request_key": "c1", "agent_id": "a"})
    with world.store.write() as conn:
        conn.execute("UPDATE issues SET lease_expires_at=1 WHERE issue_id=?", (issue_id,))
    second = issues.claim(world.store, world.agent, {"request_key": "c2", "agent_id": "b", "issue_id": issue_id})
    assert second["lease_id"] != first["lease_id"]
    with pytest.raises(IssueError) as lost:
        issues.renew(world.store, world.agent, issue_id, {"request_key": "r1", "lease_id": first["lease_id"]})
    assert lost.value.code == "lease_lost"
    kinds = [e["kind"] for e in world.issue(issue_id)["events"]]
    assert "lease_expired" in kinds
    released = issues.release(world.store, world.agent, issue_id, {"request_key": "r2",
                                                                  "lease_id": second["lease_id"]})
    assert released["status"] == "open"


def test_request_key_reuse_with_other_body_conflicts(world):
    seed_failures(world)
    issues.claim(world.store, world.agent, {"request_key": "same", "agent_id": "a"})
    with pytest.raises(IssueError) as conflict:
        issues.claim(world.store, world.agent, {"request_key": "same", "agent_id": "b"})
    assert conflict.value.status == 409


def test_admin_merge_and_close(world):
    world.upload([
        item("exec-0001", 1, status="compile_fail", fail_stage="schedule", summary="axis mismatch"),
        item("exec-0002", 2, status="compile_fail", fail_stage="schedule", summary="axis not aligned"),
    ])
    a, b = [i["issue_id"] for i in issues.list_issues(world.store)["issues"]]
    with pytest.raises(auth.AuthError):
        issues.merge(world.store, auth.ANONYMOUS, a, {"request_key": "m0", "into": b})
    merged = issues.merge(world.store, world.agent, a, {"request_key": "m1", "into": b})
    assert merged["moved_cases"] == 1
    assert world.issue(a)["status"] == "closed" and world.issue(b)["case_count"] == 2
    # the merged signature now routes new cases to the target
    world.upload([item("exec-0003", 3, status="compile_fail", fail_stage="schedule", summary="axis mismatch")])
    assert world.issue(b)["case_count"] == 3
    issues.close(world.store, world.admin, b, {"request_key": "x1", "reason": "won't fix: unsupported pattern"})
    assert world.issue(b)["status"] == "closed"


def test_pinning_frozen_after_regression_starts(world):
    issue_id = seed_failures(world)["schedule"]["issue_id"]
    lease = issues.claim(world.store, world.agent, {"request_key": "c1", "agent_id": "a"})["lease_id"]
    pinned = issues.pin_cases(world.store, world.agent, issue_id, {"request_key": "p1", "lease_id": lease,
                                                                  "case_keys": [seed(10)]})
    assert pinned["pinned"] == 1
    preview = regression.preview(world.store, issue_id)
    assert preview["cases"][0] == {"case_key": seed(10), "npu_arch": "910b", "reason": "pinned"}
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key="v1", lease_id=lease))
    world.run_tasks(world.claim_tasks(), lambda key: "pass")
    with pytest.raises(IssueError) as frozen:
        issues.pin_cases(world.store, world.agent, issue_id, {"request_key": "p2", "lease_id": lease,
                                                             "case_keys": [seed(11)]})
    assert frozen.value.code == "wrong_state"


def test_regression_budget_respected(world):
    world.upload([item(f"exec-{n:04d}", n, c=case(n, ["elementwise", "reduce", "view"][n % 3])) for n in range(10, 60)])
    world.upload([item(f"legacy-{n:04d}", n, backend='af-legacy', c=case(n, ["elementwise", "reduce", "view"][n % 3])) for n in range(10, 60)])
    world.upload([item("exec-0001", 1, status="compile_fail", fail_stage="schedule", summary="x")])
    issue = world.store.reader().execute("SELECT * FROM issues").fetchone()
    picks = regression.select(world.store.reader(), issue, 2, budget=10)
    assert len(picks) == 10 and len({p[0] for p in picks}) == 10
    assert picks == regression.select(world.store.reader(), issue, 2, budget=10)  # deterministic


# -- HTTP ----------------------------------------------------------------------
def test_numbered_pages(world):
    seed_failures(world)
    rows = issues.list_issues(world.store)['issues']
    issues.claim(world.store, world.agent, {'request_key': 'page-claim', 'agent_id': 'p',
                                          'issue_id': rows[-1]['issue_id']})
    expected = issues.list_issues(world.store)['issues']
    first = issues.list_issues(world.store, page=1, limit=1)
    second = issues.list_issues(world.store, page=2, limit=1)
    assert first == dict(issues=expected[:1], page=1, page_size=1, total=2, total_pages=2, next_cursor="1")
    assert second['issues'] == expected[1:]
    assert issues.list_issues(world.store, page=10**30, limit=1) == second
    cursor = issues.list_issues(world.store, limit=1)['next_cursor']
    assert issues.list_issues(world.store, after=cursor, limit=1)['issues'] == second['issues']
    filtered = issues.list_issues(world.store, page=2, limit=1, dimension='function',
                                  backend='af-mlir', status='claimed', q=expected[0]['issue_id'])
    assert filtered['total'] == filtered['total_pages'] == filtered['page'] == 1
    assert filtered['issues'] == expected[:1]
    assert issues.list_issues(world.store, page=5, q='no matching issue') == dict(
        issues=[], page=1, page_size=50, total=0, total_pages=0, next_cursor=None)
    with world.store.write() as conn:
        conn.execute("UPDATE issues SET status='closed' WHERE issue_id=?", (expected[1]['issue_id'],))
    shrunk = issues.list_issues(world.store, page=2, limit=1, status='claimed')
    assert shrunk['page'] == shrunk['total_pages'] == shrunk['total'] == 1


def test_default_current_issue_page_does_not_materialize_all_members(monkeypatch, world):
    from autofusex.server import db
    seed_failures(world)
    sqls = []
    original_one, original_all = db.fetch_one, db.fetch_all

    def capture_one(conn, name, sql, parameters=(), **kwargs):
        if name in {'issues.count', 'issues.page'}:
            sqls.append(sql)
        return original_one(conn, name, sql, parameters, **kwargs)

    def capture_all(conn, name, sql, parameters=(), **kwargs):
        if name in {'issues.count', 'issues.page'}:
            sqls.append(sql)
        return original_all(conn, name, sql, parameters, **kwargs)

    monkeypatch.setattr(db, 'fetch_one', capture_one)
    monkeypatch.setattr(db, 'fetch_all', capture_all)
    issues.list_issues(world.store, scope='current')
    assert sqls and all('WITH matched AS MATERIALIZED' not in sql for sql in sqls)


@pytest.mark.parametrize('kwargs', [dict(page=0), dict(page=-1), dict(page=1.5),
                                    dict(page=True), dict(page=1, after='1:1:1'),
                                    dict(page=1, limit=201)])
def test_invalid_numbered_pages(world, kwargs):
    with pytest.raises(IssueError):
        issues.list_issues(world.store, **kwargs)


def test_page_id_query_uses_ordered_indexes(world):
    conn = world.store.reader()
    for clause, args, index in [('', [], 'issues_page'),
                                ('WHERE dimension=?', ['function'], 'issues_page_dimension'),
                                ('WHERE dimension=? AND status=?', ['function', 'open'], 'issues_page_status')]:
        plan = ' '.join(row[3] for row in conn.execute(
            f'EXPLAIN QUERY PLAN SELECT issue_no FROM issues {clause} '
            f'ORDER BY {issue_queries._ISSUE_ORDER} LIMIT ? OFFSET ?', args + [50, 10000]))
        assert index in plan
        assert 'TEMP B-TREE' not in plan


def test_http_issue_flow(world):
    server = PlatformServer(world.store, ("127.0.0.1", 0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    agent_token = client_token = auth.issue_token(world.store, "dev")

    def call(method, path, payload=None, token=agent_token):
        conn = httpclient.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        data = json.dumps(payload).encode() if payload is not None else None
        conn.request(method, path, body=data, headers={"Authorization": "Bearer " + token,
                                                       "Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        return response.status, (json.loads(raw) if response.getheader("Content-Type").startswith(
            "application/json") else raw)

    try:
        seed_failures(world)
        status, listed = call("GET", "/api/issues?dimension=function")
        assert status == 200 and len(listed["data"]["issues"]) == 2
        status, paged = call("GET", "/api/issues?dimension=function&page=2&limit=1")
        assert status == 200 and paged['data']['page'] == 2 and paged['data']['total_pages'] == 2
        assert call("GET", "/api/issues?page=0")[0] == 400
        assert call("GET", "/api/issues?page=abc")[0] == 400
        status, claimed = call("POST", "/api/issues/claim", {"request_key": "h1", "agent_id": "a"})
        issue_id, lease = claimed["data"]["issue_id"], claimed["data"]["lease_id"]
        status, current = call('GET', f'/api/issues/{issue_id}/cases?scope=current&limit=1')
        assert status == 200 and len(current['data']['cases']) == 1
        assert current['data']['cases'][0]['is_current'] == 1
        assert current['data']['next_cursor'] == 1
        assert current['data']['page'] == 1 and current['data']['total_pages'] >= 2
        assert current['data']['total'] >= 2 and current['data']['page_size'] == 1
        status, second = call('GET', f'/api/issues/{issue_id}/cases?scope=current&page=2&limit=1')
        assert status == 200 and second['data']['page'] == 2 and len(second['data']['cases']) == 1
        assert call('GET', f'/api/issues/{issue_id}/cases?scope=history')[1]['data']['cases'] == []
        assert call('GET', f'/api/issues/{issue_id}/cases?scope=current&page=1&after=0')[0] == 400
        assert call('GET', f'/api/issues/{issue_id}/cases?scope=bad')[0] == 400
        assert call('GET', f'/api/issues/{issue_id}/cases?limit=0')[0] == 400
        status, verify = call("POST", f"/api/issues/{issue_id}/verify",
                              dict(FIX, request_key="h2", lease_id=lease))
        assert status == 200 and verify["data"]["status"] == "verifying"
        # a developer token may upload (an empty body is rejected as invalid, not forbidden)
        status, _ = call("POST", "/api/client/executions", {"request_key": "x"}, token=agent_token)
        assert status != 403
        status, tasks = call("POST", "/api/client/retests/claim", {"request_key": "h3", "machine_id": "m1",
                                                                   "npu_arch": "910b", "installed": INSTALLED},
                             token=client_token)
        assert status == 200 and len(tasks["data"]["tasks"]) == 2
        status, rounds = call("GET", f"/api/issues/{issue_id}/rounds/1/tasks")
        assert {t["status"] for t in rounds["data"]} == {"leased"}
        assert call("GET", "/api/issues/F999999")[0] == 404
        assert call("POST", f"/api/admin/issues/{issue_id}/close", {"request_key": "h4", "reason": "x"})[0] == 403
        status, search = call("GET", "/api/knowledge/search?q=%E8%9E%8D%E5%90%88")
        assert status == 200 and search["data"]["items"] == []
        status, raw = call("GET", "/api/knowledge/export")
        assert status == 200 and raw == b""
    finally:
        server.shutdown()
        server.server_close()


def test_http_release_returns_claim_to_queue(world):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app

    issue_id = seed_failures(world)["schedule"]["issue_id"]
    headers = {"Authorization": "Bearer " + auth.issue_token(world.store, "dev")}
    auth.add_user(world.store, "other", "developer")
    other = {"Authorization": "Bearer " + auth.issue_token(world.store, "other")}
    with TestClient(create_app(world.store)) as client:
        claimed = client.post("/api/issues/claim", headers=headers, json={
            "request_key": "release-claim", "agent_id": "a", "issue_id": issue_id})
        assert claimed.status_code == 200, claimed.text
        lease = claimed.json()["data"]["lease_id"]
        path = f"/api/issues/{issue_id}/release"
        payload = {"request_key": "release-1", "lease_id": lease}
        assert client.post(path, json=payload).status_code == 401
        assert client.post(path, headers=headers, json={"request_key": "missing-lease"}).status_code == 400
        assert client.post("/api/issues/F999999/release", headers=headers, json=payload).status_code == 404
        denied = client.post(path, headers=other, json=payload)
        assert denied.status_code == 409 and denied.json()["error"]["code"] == "lease_lost"
        denied = client.post(path, headers=headers, json={**payload, "lease_id": "wrong"})
        assert denied.status_code == 409 and denied.json()["error"]["code"] == "lease_lost"
        assert world.issue(issue_id)["owner_user"] == "dev"

        released = client.post(path, headers=headers, json=payload)
        assert released.status_code == 200, released.text
        assert released.json()["data"] == {"issue_id": issue_id, "status": "open"}
        row = world.store.reader().execute("SELECT owner_user, agent_id, lease_id, lease_expires_at FROM issues "
                                           "WHERE issue_id=?", (issue_id,)).fetchone()
        assert all(value is None for value in row)
        queued = client.get("/api/issues", params={"status": "open", "scope": "current"}).json()["data"]["issues"]
        assert issue_id in {row["issue_id"] for row in queued}
        # The former agent is free to work on another issue.
        next_issue = client.post("/api/issues/claim", headers=headers, json={
            "request_key": "release-next", "agent_id": "a"})
        assert next_issue.status_code == 200 and next_issue.json()["data"] is not None
        returned = client.post(f"/api/issues/{next_issue.json()['data']['issue_id']}/release", headers=headers,
                               json={"request_key": "release-next-return", "lease_id": next_issue.json()["data"]["lease_id"]})
        assert returned.status_code == 200, returned.text
        taken = client.post("/api/issues/claim", headers=other, json={
            "request_key": "release-takeover", "agent_id": "b"})
        assert taken.status_code == 200 and taken.json()["data"]["issue_id"] == issue_id
        assert taken.json()["data"]["lease_id"] != lease
        # Retrying the old successful request must not release the new holder.
        assert client.post(path, headers=headers, json=payload).json() == released.json()
        assert world.issue(issue_id)["owner_user"] == "other"
        stale = client.post(path, headers=headers, json={**payload, "request_key": "release-stale"})
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "lease_lost"
        conflict = client.post(path, headers=headers, json={**payload, "lease_id": "different"})
        assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "conflict"
        assert sum(event["kind"] == "released" for event in world.issue(issue_id)["events"]) == 2


def test_device_busy_is_invalid_not_failure(world):
    issue_id = seed_failures(world)["schedule"]["issue_id"]
    lease = issues.claim(world.store, world.agent, {"request_key": "c1", "agent_id": "a"})["lease_id"]
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key="v1", lease_id=lease))
    tasks = world.claim_tasks()
    for task in tasks:
        n = int(task["case_key"][1:], 36)
        uuid = f"busy{task['task_id']:06d}"
        world.upload([item(uuid, n, status="runtime_fail", fail_stage="capability",
                           summary="ValueError: device busy: another managed test owns this physical NPU",
                           created=5000)], kind="verify", run=task["run_uuid"])
        result = retests.complete(world.store, world.client, task["task_id"], {
            "request_key": world.key(), "lease_id": task["lease_id"], "exec_uuids": [uuid], "installed": INSTALLED})
        assert result["result"] == "invalid"
    detail = world.issue(issue_id)
    assert detail["rounds"][0]["outcome"] == "invalid" and detail["status"] == "claimed"


def test_short_id_migration_renames_everywhere(tmp_path):
    import sqlite3
    from autofusex.server import schema
    store = Store(tmp_path / "data")
    with store.write() as conn:
        conn.execute("INSERT INTO issues(issue_id, dimension, backend, signature, category, title, status, first_seen_at, "
                     "last_seen_at, updated_at, knowledge_id) VALUES('ISS-F-000254','function','af-mlir',x'01','c','t',"
                     "'resolved',0,0,0,'KB-000012')")
        conn.execute("INSERT INTO issue_cases(issue_id, case_id, role, npu_arch, case_revision, added_at) "
                     "VALUES('ISS-F-000254', 1, 'affected', 'a', 1, 0)")
        conn.execute("INSERT INTO knowledge_links VALUES('KB-000012','issue','ISS-F-000254')")
        conn.execute("DELETE FROM schema_migrations WHERE version=5")
    with store.connect(readonly=False) as conn:
        schema.apply(conn, "main", schema.CORE)
    r = store.reader()
    assert r.execute("SELECT issue_id, knowledge_id FROM issues").fetchone()[:] == ("F254", "K12")
    assert r.execute("SELECT issue_id FROM issue_cases").fetchone()[0] == "F254"
    assert r.execute("SELECT knowledge_id, target_id FROM knowledge_links").fetchone()[:] == ("K12", "F254")


@pytest.mark.parametrize('destination', ['function', 'accuracy', 'performance', 'pass'])
def test_verified_result_reclassifies_original_issue(world, destination):
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), agent_id='a', issue_id=issue_id))['lease_id']
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease))
    tasks = world.claim_tasks()
    conn = world.store.reader()
    def memberships():
        return [list(map(tuple, conn.execute(query))) for query in (
            'SELECT * FROM issue_current ORDER BY case_id,npu_arch',
            'SELECT issue_id,case_id,backend,npu_arch FROM issue_cases WHERE role="affected" ORDER BY 1,2,3,4',
            'SELECT issue_id FROM issues ORDER BY issue_id',
            'SELECT * FROM round_transfers ORDER BY task_id',
        )]
    before = memberships()
    for task in tasks:
        n = int(task['case_key'][1:], 36)
        extra = {
            'function': dict(status='runtime_fail', summary='another failure'),
            'accuracy': dict(accuracy='fail'),
            'performance': dict(kernel_ns=1000),
            'pass': {},
        }[destination]
        uuid = f'verified-{task["task_id"]}'
        world.upload([item(uuid, n, **extra)], kind=task['run_kind'], run=task['run_uuid'])
        # Include the benchmark in this same verified run, never a historical head.
        if destination == 'performance':
            world.upload([item(uuid+'-anchor', n, backend='triton-npu', kernel_ns=100)],
                         kind=task['run_kind'], run=task['run_uuid'])
            with world.store.write() as conn:
                conn.execute("UPDATE retest_tasks SET backends=backends || ',triton-npu' WHERE task_id=?", (task['task_id'],))
        ids = [uuid] + ([uuid+'-anchor'] if destination == 'performance' else [])
        result = retests.complete(world.store, world.client, task['task_id'], dict(
            request_key=world.key(), lease_id=task['lease_id'], exec_uuids=ids, installed=INSTALLED))
        assert result['result'] == ('pass' if destination == 'pass' else 'skip')
    members = issues.issue_cases(world.store, issue_id)['cases']
    assert {r['result'] for r in members} == ({'pass'} if destination == 'pass' else {'skip'})
    assert not any(r['stale'] for r in members)
    assert world.issue(issue_id)['rounds'][0]['outcome'] == 'passed'
    assert memberships() == before
    if destination != 'pass':
        assert all(r['detail'] == 'verification_error_changed' for r in members)


def test_shared_case_has_one_current_owner_and_verification_task(world):
    world.upload([item('cross-aa', 501, status='compile_fail', fail_stage='schedule', summary='Schedule failed tile 32'),
                  item('cross-bb', 501, backend='af-legacy', status='compile_fail', fail_stage='schedule', summary='Schedule failed tile 32'),
                  item('cross-cc', 502, status='runtime_fail', summary='another failure')])
    rows = issues.list_issues(world.store, results='schedule', selected_backends='af-mlir', scope='current')['issues']
    assert len(rows) == 1
    assert rows[0]['backends'] == ['af-mlir']
    assert rows[0]['case_count'] == rows[0]['matched_case_count'] == 1
    assert len(issues.issue_cases(world.store, rows[0]['issue_id'])['cases']) == 1
    assert not issues.list_issues(world.store, results='runtime_unknown', selected_backends='af-mlir', scope='current')['issues']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(),agent_id='cross',issue_id=rows[0]['issue_id']))
    result = issues.verify(world.store,world.agent,rows[0]['issue_id'],dict(FIX,request_key=world.key(),lease_id=lease['lease_id']))
    assert result['tasks'] == 1
    tasks = world.store.reader().execute('SELECT required_backend FROM retest_tasks').fetchall()
    assert {r[0] for r in tasks} == {'af-mlir'}


def test_classification_change_moves_current_membership_with_active_lease(world):
    world.upload([item('change-a', 601, status='compile_fail', fail_stage='schedule', summary='ERROR lowering')])
    old = issues.list_issues(world.store)['issues'][0]
    lease = issues.claim(world.store,world.agent,dict(request_key=world.key(),agent_id='change'))
    with world.store.write() as conn:
        exec_id = conn.execute("SELECT exec_id FROM executions WHERE exec_uuid='change-a'").fetchone()[0]
        conn.execute("UPDATE executions SET fail_stage='mlir' WHERE exec_id=?", (exec_id,))
        issues.refresh_classified_executions(conn,[exec_id])
    rows = issues.list_issues(world.store,scope='current')['issues']
    assert len(rows) == 1 and rows[0]['issue_id'] != old['issue_id']
    assert rows[0]['category'] == 'compile_fail:mlir'
    assert world.issue(old['issue_id'])['status'] == 'claimed'
    assert not issues.list_issues(world.store,scope='current',results='schedule')['issues']
    # Frozen evidence remains available, while current filtering follows classification.
    assert issues.issue_cases(world.store,old['issue_id'])['cases']


def test_treatment_permissions_idempotency_and_reactivation(world):
    seed_failures(world)
    row=issues.list_issues(world.store)['issues'][0]
    body=dict(request_key=world.key(),treatment='ignore',reason='out of scope')
    with pytest.raises(auth.AuthError):
        issues.set_treatment(world.store,world.agent,row['issue_id'],dict(body))
    first=issues.set_treatment(world.store,world.admin,row['issue_id'],dict(body))
    assert issues.set_treatment(world.store,world.admin,row['issue_id'],dict(body)) == first
    with pytest.raises(IssueError):
        issues.claim(world.store,world.agent,dict(request_key=world.key(),agent_id='ignore',issue_id=row['issue_id']))
    issues.set_treatment(world.store,world.admin,row['issue_id'],dict(request_key=world.key(),treatment='high'))
    assert issues.claim(world.store,world.agent,dict(request_key=world.key(),agent_id='high'))['issue_id'] == row['issue_id']


def test_rebuild_preview_and_apply_keep_executions(world):
    from autofusex.server.issue_rebuild import rebuild
    seed_failures(world)
    before=[dict(r) for r in world.store.reader().execute('SELECT * FROM executions')]
    old={r['issue_id'] for r in issues.list_issues(world.store)['issues']}
    assert rebuild(world.store)['applied'] is False
    assert {r['issue_id'] for r in issues.list_issues(world.store)['issues']} == old
    assert rebuild(world.store,apply=True)['new_issues']['function'] == 2
    assert not old & {r['issue_id'] for r in issues.list_issues(world.store)['issues']}
    assert before == [dict(r) for r in world.store.reader().execute('SELECT * FROM executions')]


def test_accuracy_evidence_clusters_by_strength_not_dtype_or_reference(world):
    def detail(strength):
        return {'accuracy_evidence': {'version': 1, 'final_basis': 'eager-npu',
            'comparisons': [{'reference': 'eager-npu', 'passed': False, 'shapes': [
                {'metrics': {'outputs': [{'output_index': 0, 'mismatches': 1,
                    'mismatch_ratio': .01, 'tolerance_ratio_max': strength,
                    'spatial_pattern': 'contiguous'}]}}]}]}}
    world.upload([
        item('strength-low1', 901, accuracy='fail', accuracy_ref='cpu', detail=detail(1.5)),
        item('strength-low2', 902, backend='af-legacy', accuracy='fail', accuracy_ref='eager-npu',
             c=case(902, dtypes=('float32',)), detail=detail(1.5)),
        item('strength-high', 903, accuracy='fail', detail=detail(200)),
        item('rechecked-pass', 904, accuracy='pass', accuracy_ref='eager-npu', detail=detail(1.5)),
    ])
    rows = issues.list_issues(world.store)['issues']
    assert len(rows) == 2
    assert sorted(row['case_count'] for row in rows) == [1, 2]
    assert any('1-2x' in row['category'] for row in rows)
    assert any('>100x' in row['category'] for row in rows)
    from autofusex.server.queries import execution_detail
    shown = execution_detail(world.store, 'rechecked-pass')
    assert shown['accuracy_ref'] == 'eager-npu'
    assert shown['detail']['accuracy_evidence'] == detail(1.5)['accuracy_evidence']


def test_shared_primary_category_only_accuracy_and_performance(world):
    world.upload([item('acc-one1',701,accuracy='fail',max_rel_err=.01,c=case(701,category='Reduce',ops=('sum',),dtypes=('float32',))),
                  item('acc-two2',702,backend='af-legacy',accuracy='fail',max_rel_err=10,c=case(702,category='Reduce',ops=('mean',))),
                  item('perf-one',703,kernel_ns=200,c=case(703,category='Reduce')),
                  item('perf-ref',703,backend='triton-npu',kernel_ns=100,c=case(703,category='Reduce')),
                  item('perf-two',704,backend='af-legacy',kernel_ns=900,c=case(704,category='Reduce')),
                  item('perf-ref2',704,backend='triton-npu',kernel_ns=100,c=case(704,category='Reduce'))])
    rows=issues.list_issues(world.store)['issues']
    assert len(rows)==2
    assert {r['dimension'] for r in rows}=={'accuracy','performance'}
    assert all(r['case_count']==2 for r in rows)
    assert issues.primary_category(['Elementwise','Broadcast','Reshape','View','Scatter','Gather','Split','Concat','Transpose','Reduce'])=='Reduce'


def test_treatment_http_and_openapi(world):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    seed_failures(world)
    issue_id=issues.list_issues(world.store)['issues'][0]['issue_id']
    with TestClient(create_app(world.store)) as client:
        path=f'/api/admin/issues/{issue_id}/treatment'
        body=dict(request_key='http-label',treatment='ignore')
        assert client.post(path,json=body,headers={'Authorization':'Bearer '+auth.issue_token(world.store,'dev')}).status_code==403
        token=auth.issue_token(world.store,'root')
        assert client.post(path,json=body,headers={'Authorization':'Bearer '+token}).status_code==200
        assert client.get('/api/issues?treatment=ignore').json()['data']['issues'][0]['issue_id']==issue_id
        assert '/api/admin/issues/{issue_id}/treatment' in client.get('/openapi.json').json()['paths']
        assert client.get('/api/issues?treatment=low,normal,high&categories=Reduce,Elementwise&selected_backends=af-mlir,af-legacy').status_code == 200


def test_issue_log_preserves_operator_dtype_and_error_code():
    from autofusex.server.error_logs import issue_summary
    line='Cast: Check dtype failed input_dtypes: [DT_INT64], output_dtypes: [DT_FLOAT]'
    assert issue_summary(None,None,line)==line
    assert issues.normalize(line)==line
    assert issues.normalize('ERROR code 161002') != issues.normalize('ERROR code 161003')
    assert issue_summary(None,None,'deprecated old API','timeout')=='Execution timed out'


def test_normalize_ascend_kernel_build_command_discards_attempt_identity():
    first = ("torch._inductor.exc.InductorError: RuntimeError: Failed to build ascend kernel, "
             "trigger bug by following command: '/venv/python /runtime-a/autofused_add_123/"
             "static_kernel/a/asc_kernel.py'")
    second = ("RuntimeError: Failed to build ascend kernel, trigger bug by following command: "
              "'/other/python /runtime-b/autofused_mul_456/static_kernel/b/asc_kernel.py'")
    expected = "RuntimeError: Failed to build ascend kernel"
    assert issues.normalize(first) == expected
    assert issues.normalize(second) == expected
    # A concrete compiler diagnostic remains distinct from the build wrapper.
    assert issues.normalize("error: redefinition of 'v121_reduce_shape'") != expected


def test_clustering_groups_ascend_kernel_build_attempts(world):
    summaries = [
        "RuntimeError: Failed to build ascend kernel, trigger bug by following command: '/venv/python /run-a/asc_kernel.py'",
        "RuntimeError: Failed to build ascend kernel, trigger bug by following command: '/venv/python /run-b/asc_kernel.py'",
    ]
    world.upload([item(f'kernel-build-{n}', 800+n, status='compile_fail', fail_stage='fused_kernel',
                       summary=summary) for n, summary in enumerate(summaries)])
    rows = issues.list_issues(world.store, scope='current')['issues']
    assert len(rows) == 1
    assert rows[0]['current_case_count'] == 2
    assert 'Failed to build ascend kernel' in rows[0]['title']


def test_normalize_generated_tiling_member_diagnostic():
    line = (
        "/home/worker/autofused_sub_414b983a93c297343a6ff4e31a865f9a/"
        "b6a34e1b74aca98e3bbb97aeca9d6358/.build/2594386_816eeb6df6334e3eb7e6ce9b400ae922/"
        "af_build/host/autofused_sub_414b983a93c297343a6ff4e31a865f9a_tiling_func.cpp:10690:151: "
        "error: no member named 'get_ks1' in 'AscGraph0ScheduleResult0G0TilingData'; did you mean 'get_ks0'?"
    )
    assert issues.normalize(line) == (
        "tiling_func.cpp: error: no member named 'xxx' in "
        "'AscGraphxxxTilingData'; did you mean 'xxx'?"
    )
    title = issues.function_title('af-mlir', 'compile', line, 'Elementwise')
    assert "tiling_func.cpp: error" in title
    assert "AscGraphxxxTilingData" in title


def test_classification_rollback_refreshes_issue_without_new_upload(world):
    from autofusex.server.reclassification import rollback, FIELDS
    world.upload([item('rollback-issue',801,status='compile_fail',fail_stage='schedule',summary='Schedule failed')])
    with world.store.write() as conn:
        row=conn.execute("SELECT * FROM executions WHERE exec_uuid='rollback-issue'").fetchone()
        before=[row[k] for k in FIELDS]
        after=[row['function_status'],'mlir','mlir',999]
        conn.execute('INSERT INTO classification_changes VALUES(?,?,?,?)',('issue-test',row['exec_id'],json.dumps(before),json.dumps(after)))
        conn.execute('UPDATE executions SET function_status=?,fail_stage=?,failure_owner=?,classifier_version=? WHERE exec_id=?',(*after,row['exec_id']))
        issues.refresh_classified_executions(conn,[row['exec_id']])
    assert issues.list_issues(world.store,scope='current')['issues'][0]['category']=='compile_fail:mlir'
    rollback(world.store,'issue-test')
    rows=issues.list_issues(world.store,scope='current')['issues']
    assert len(rows)==1 and rows[0]['category']=='compile_fail:schedule'


@pytest.mark.parametrize('status', ['regressing', 'summarizing', 'resolved', 'closed'])
def test_sealed_issue_routes_new_failures_to_high_priority_successor(world, status):
    original = seed_failures(world)['schedule']['issue_id']
    with world.store.write() as conn:
        conn.execute('UPDATE issues SET status=? WHERE issue_id=?', (status, original))
    conn = world.store.reader()
    before = [tuple(r) for r in conn.execute('SELECT * FROM issue_cases WHERE issue_id=?', (original,))]
    world.upload([item('sealed-new', 801, status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed at 0x1f tile 32', created=2000)])
    successor = issues.list_issues(world.store)['issues'][0]
    assert successor['similar_to'] == original and successor['treatment'] == 'high'
    world.upload([item('sealed-repeat', 802, status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed at 0x1f tile 32', created=2001)])
    world.upload([item('sealed-reclassify', 1, status='compile_fail', fail_stage='mlir',
                       summary='different error', created=2002)])
    assert [tuple(r) for r in conn.execute('SELECT * FROM issue_cases WHERE issue_id=?', (original,))] == before
    assert world.issue(original)['case_count'] == 2
    assert world.issue(successor['issue_id'])['case_count'] == 2
    # A second completed occurrence can itself have a successor.
    with world.store.write() as writer:
        writer.execute("UPDATE issues SET status='closed' WHERE issue_id=?", (successor['issue_id'],))
    world.upload([item('sealed-third', 803, status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed at 0x1f tile 32', created=2003)])
    latest = issues.list_issues(world.store)['issues'][0]
    assert latest['similar_to'] == successor['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=latest['issue_id'], agent_id='verify-similar'))
    verified = issues.verify(world.store, world.agent, latest['issue_id'], dict(request_key=world.key(), lease_id=lease['lease_id'], **FIX))
    assert verified['tasks'] == 1


@pytest.mark.parametrize('caller', ['admin', 'holder'])
@pytest.mark.parametrize('changed', [False, True])
def test_http_reverify_current_cases_and_full_regression(world, changed, caller):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='supplement'))['lease_id']
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease))
    world.run_tasks(world.claim_tasks(), lambda key: 'pass')
    world.run_tasks(world.claim_tasks(), lambda key: 'pass')
    assert world.issue(issue_id)['status'] == 'summarizing'
    before_round = world.issue(issue_id)['round_no']
    conn = world.store.reader()
    membership = [tuple(r) for r in conn.execute('SELECT case_id,role,npu_arch,backend FROM issue_cases WHERE issue_id=?', (issue_id,))]
    with world.store.write() as writer:
        writer.execute("UPDATE platform_settings SET value='1' WHERE key IN ('regression.budget','regression.max_budget')")
    headers = {'Authorization': 'Bearer ' + auth.issue_token(world.store, 'root')}
    dev = {'Authorization': 'Bearer ' + auth.issue_token(world.store, 'dev')}
    candidate = dict(FIX, fix_sha256='b'*64) if changed else FIX
    with TestClient(create_app(world.store)) as client:
        path = f'/api/issues/{issue_id}/verify'
        body = dict(request_key=world.key(), **candidate)
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, headers=dev, json=body).status_code == 409
        if caller == 'holder':
            headers = dev
            body['lease_id'] = lease
        response = client.post(path, headers=headers, json=body)
        assert response.status_code == 200, response.text
        data = response.json()['data']
        assert data['tasks'] == 2 and data['reuse_regression'] is False
        assert data['round_no'] == before_round + 1
        assert client.post(path, headers=headers, json=body).json() == response.json()
        assert client.post(path, headers=headers, json=dict(body, request_key=world.key())).status_code == 409
    # Reauthenticate after the HTTP token rotation.
    world.client = world.agent = world._principal('dev')
    installed = {'af-mlir': {'version': candidate['fix_version'], 'sha256': candidate['fix_sha256']}}
    world.run_tasks(world.claim_tasks(installed=installed), lambda key: 'pass', installed=installed)
    assert world.issue(issue_id)['status'] == 'regressing'
    assert world.issue(issue_id)['round_no'] == before_round + 2
    expected = {tuple(r) for r in conn.execute(
        "SELECT case_id,npu_arch,backend FROM issue_cases WHERE issue_id=? AND role='regression'", (issue_id,))}
    actual = {tuple(r) for r in conn.execute(
        'SELECT case_id,npu_arch,required_backend FROM retest_tasks WHERE issue_id=? AND round_no=?',
        (issue_id, before_round + 2))}
    assert actual == expected
    assert [tuple(r) for r in conn.execute('SELECT case_id,role,npu_arch,backend FROM issue_cases WHERE issue_id=?', (issue_id,))] == membership


def test_admin_status_cancels_tasks_and_preserves_evidence(world):
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='a'))['lease_id']
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease))
    def change(status, expected):
        return issues.set_status(world.store, world.admin, issue_id, dict(request_key=world.key(),status=status,expected_status=expected,reason='admin correction'))
    with pytest.raises(IssueError): change('summarizing','verifying')
    before = issues.issue_cases(world.store, issue_id)['cases']
    change('claimed','verifying')
    assert world.issue(issue_id)['rounds'][0]['outcome'] == 'invalid'
    assert not world.claim_tasks()
    assert issues.issue_cases(world.store, issue_id)['cases'] == before
    with pytest.raises(IssueError): change('open','verifying')
    change('verifying','claimed')
    assert len(world.claim_tasks()) == 2
    change('closed','verifying')
    assert (world.issue(issue_id)['owner_user'], world.issue(issue_id)['agent_id']) == ('dev', 'a')
    assert world.issue(issue_id)['lease_expires_at'] is None
    assert world.issue(issue_id)['frozen_at'] is not None
    change('open','closed')
    assert world.issue(issue_id)['frozen_at'] is not None
    assert world.issue(issue_id)['owner_user'] is None


@pytest.mark.parametrize('claimed', [False, True])
def test_admin_close_preserves_holder_and_frees_agent(world, claimed):
    issue_id = seed_failures(world)['schedule']['issue_id']
    if claimed:
        lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='closer'))['lease_id']
    issues.close(world.store, world.admin, issue_id, dict(request_key=world.key(), reason='done'))
    detail = world.issue(issue_id)
    assert (detail['owner_user'], detail['agent_id']) == (('dev', 'closer') if claimed else (None, None))
    assert tuple(world.store.reader().execute('SELECT lease_id,lease_expires_at FROM issues WHERE issue_id=?', (issue_id,)).fetchone()) == (None, None)
    if claimed:
        with pytest.raises(IssueError):
            issues.renew(world.store, world.agent, issue_id, dict(request_key=world.key(), lease_id=lease))
        assert issues.claim(world.store, world.agent, dict(request_key=world.key(), agent_id='closer'))['issue_id'] != issue_id


@pytest.mark.parametrize('terminal', ['resolved', 'closed'])
@pytest.mark.parametrize('last_event', ['claimed', 'released', 'lease_expired', 'work_withdrawn', 'admin_open', 'admin_claimed', 'reclaimed', 'none'])
def test_completed_owner_migration_uses_confirmed_claim(world, terminal, last_event):
    from autofusex.server import schema
    issue_id = seed_failures(world)['schedule']['issue_id']
    if last_event != 'none':
        issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='old-agent'))
    with world.store.write() as conn:
        if last_event in ('released', 'lease_expired', 'work_withdrawn'):
            issues.event(conn, issue_id, 'system', last_event, 'claimed', 'open')
        elif last_event.startswith('admin_'):
            issues.event(conn, issue_id, 'root', 'admin_status_changed', 'claimed', last_event[6:])
        elif last_event == 'reclaimed':
            issues.event(conn, issue_id, 'system', 'lease_expired', 'claimed', 'open')
            issues.event(conn, issue_id, 'root', 'claimed', 'open', 'claimed', 'new-agent')
        issues.event(conn, issue_id, 'root', terminal, 'summarizing', terminal)
        conn.execute('UPDATE issues SET status=?,owner_user=NULL,agent_id=NULL,lease_id=NULL,lease_expires_at=NULL WHERE issue_id=?', (terminal, issue_id))
        conn.execute('DELETE FROM schema_migrations WHERE version=32')
    before = world.issue(issue_id)
    with world.store.connect(readonly=False) as conn:
        schema.apply(conn, 'main', schema.CORE)
        schema.apply(conn, 'main', schema.CORE)
    detail = world.issue(issue_id)
    expected = ('dev', 'old-agent') if last_event == 'claimed' else ('root', 'new-agent') if last_event == 'reclaimed' else (None, None)
    assert (detail['owner_user'], detail['agent_id']) == expected
    assert (detail['status'], detail['updated_at'], detail['lease_expires_at']) == (terminal, before['updated_at'], None)
    assert sum(e['kind'] == 'owner_restored' for e in detail['events']) == (expected[0] is not None)


def test_admin_status_http_permissions_and_idempotency(world):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    issue_id = seed_failures(world)['schedule']['issue_id']
    admin = {'Authorization':'Bearer '+auth.issue_token(world.store,'root')}
    dev = {'Authorization':'Bearer '+auth.issue_token(world.store,'dev')}
    payload = dict(request_key=world.key(),status='claimed',expected_status='open',reason='take ownership')
    with TestClient(create_app(world.store)) as client:
        path = f'/api/admin/issues/{issue_id}/status'
        assert client.post(path,json=payload).status_code == 401
        assert client.post(path,headers=dev,json=payload).status_code == 403
        response = client.post(path,headers=admin,json=payload)
        assert response.status_code == 200, response.text
        assert client.post(path,headers=admin,json=payload).json() == response.json()
        assert world.issue(issue_id)['owner_user'] == 'root'
        assert client.post(path,headers=admin,json=dict(payload,request_key=world.key(),status='summarizing',expected_status='claimed')).status_code == 409
        assert client.post(path,headers=admin,json=dict(payload,request_key=world.key(),status='verifying',expected_status='claimed')).status_code == 400
        assert world.issue(issue_id)['status'] == 'claimed'


def test_changed_candidate_requires_explicit_submission(world):
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='a'))['lease_id']
    issues.verify(world.store, world.agent, issue_id, dict(FIX, fix_ref='old-ref', request_key=world.key(), lease_id=lease))
    new = {'af-mlir': dict(version=FIX['fix_version'], sha256='b'*64)}
    assert not world.claim_tasks(new)
    issues.set_status(world.store, world.admin, issue_id, dict(request_key=world.key(), status='claimed', expected_status='verifying', reason='package changed'))
    with pytest.raises(IssueError):
        issues.verify(world.store, world.admin, issue_id, dict(request_key=world.key()))
    issues.verify(world.store, world.admin, issue_id, dict(FIX, fix_sha256='b'*64, request_key=world.key()))
    tasks = world.claim_tasks(new)
    assert len(tasks) == 2
    assert all(t['round_no'] == 2 and t['required']['sha256'] == 'b'*64 for t in tasks)
    assert world.issue(issue_id)['fix_ref'] is None


@pytest.mark.parametrize('limit', [1, 20])
def test_environment_change_invalidates_remaining_round_and_leases(world, limit):
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='a'))['lease_id']
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease))
    tasks = world.claim_tasks(limit=limit)
    body = dict(request_key=world.key(), lease_id=tasks[0]['lease_id'], installed=INSTALLED,
                exec_uuids=[], terminal_reason='environment_changed')
    assert retests.complete(world.store, world.client, tasks[0]['task_id'], body.copy())['result'] == 'invalid'
    assert retests.complete(world.store, world.client, tasks[0]['task_id'], body.copy())['result'] == 'invalid'
    rows = world.store.reader().execute('SELECT status,lease_id FROM retest_tasks WHERE issue_id=?', (issue_id,)).fetchall()
    assert all(r['status'] == 'invalid' and r['lease_id'] is None for r in rows)
    assert world.issue(issue_id)['rounds'][0]['outcome'] == 'invalid'
    assert not world.claim_tasks()
    if len(tasks) > 1:
        with pytest.raises(IssueError, match='lease'):
            retests.complete(world.store, world.client, tasks[1]['task_id'], dict(body, request_key=world.key(), lease_id=tasks[1]['lease_id']))


def test_accuracy_signature_ignores_features():
    base = dict(anomaly='finite', severity='2-10x', ratio='<=1%', pattern='contiguous')
    left = issues.accuracy_signature({'accuracy_classification':dict(base, features=['static'])}, {'primary':'Reduce', 'case_source':'nnsmith'})
    right = issues.accuracy_signature({'accuracy_classification':dict(base, features=['dynamic','elementwise'])}, {'primary':'Reduce', 'case_source':'nnsmith'})
    assert left == right
    assert left[1] == 'Reduce · finite · 2-10x · <=1% · contiguous'


def test_signatures_partition_by_case_source():
    execution = {'function_status': 'compile_fail', 'fail_stage': 'mlir',
                 'log_summary': 'same failure'}
    nn = {'primary': 'Reduce', 'case_source': 'nnsmith'}
    bz = {'primary': 'Reduce', 'case_source': 'baize_torch'}
    assert issues.function_signature(execution, nn)[0] != issues.function_signature(execution, bz)[0]
    accuracy = {'accuracy_classification': {'anomaly': 'nan', 'severity': 'high',
                                             'ratio': 'all', 'pattern': 'scattered'}}
    assert issues.accuracy_signature(accuracy, nn)[0] != issues.accuracy_signature(accuracy, bz)[0]
    assert (issues.performance_signature('af-mlir', 'af-legacy', 2.0, nn)[0] !=
            issues.performance_signature('af-mlir', 'af-legacy', 2.0, bz)[0])
    assert issues.function_signature(execution, nn)[0] == issues._digest(
        'function', 'compile_fail:mlir', 'same failure')
    assert issues.accuracy_signature(accuracy, nn)[0] == issues._digest(
        'accuracy-v3', 'Reduce', 'nan', 'high', 'all', 'scattered')
    assert issues.accuracy_signature({}, nn)[0] == issues._digest('accuracy', 'Reduce')
    assert issues.performance_signature('af-mlir', 'af-legacy', 2.0, nn)[0] == issues._digest(
        'performance', 'Reduce')


@pytest.mark.parametrize('status', ['open', 'claimed', 'verifying', 'regressing', 'summarizing', 'resolved', 'closed'])
def test_baize_upload_does_not_modify_existing_nnsmith_issue(world, status):
    opts = dict(status='compile_fail', fail_stage='mlir', summary='ERROR source isolation')
    world.upload([item('existing-nnsmith', 9800, **opts)])
    original = issues.list_issues(world.store)['issues'][0]['issue_id']
    with world.store.write() as conn:
        conn.execute('UPDATE issues SET status=? WHERE issue_id=?', (status, original))
    conn = world.store.reader()
    tables = ['issues', 'issue_cases', 'issue_current', 'issue_events', 'issue_rounds', 'retest_tasks']
    def snapshot():
        return {t: list(map(tuple, conn.execute(f'SELECT * FROM {t} WHERE issue_id=?', (original,)))) for t in tables}
    before = snapshot()
    world.upload([item('new-baize-issue', 9801, c=dict(case(9801), case_key='B:9801',
                       case_source='baize_torch', graph_fingerprint='c'*64), **opts)])
    assert snapshot() == before
    rows = issues.list_issues(world.store, case_q='source:baize')['issues']
    assert len(rows) == 1 and rows[0]['issue_id'] != original
    assert rows[0]['similar_to'] is None


def test_accuracy_signature_migration_preview_and_merge(world):
    from autofusex.server.issue_accuracy_signatures import migrate
    world.upload([item('acc-feature-one', 9901, accuracy='fail'), item('acc-feature-two', 9902, accuracy='fail', c=case(9902, category='Transpose'))])
    rows = issues.list_issues(world.store, dimension='accuracy')['issues']
    with world.store.write() as conn:
        for index,row in enumerate(rows):
            conn.execute('UPDATE issues SET category=?,signature=? WHERE issue_id=?',
                         ('Reduce · finite · 2-10x · <=1% · contiguous · '+str(index), bytes([index])*16, row['issue_id']))
    preview = migrate(world.store)
    assert len(preview['merged']) == 1
    assert len(issues.list_issues(world.store, dimension='accuracy', status='open')['issues']) == 2
    report = migrate(world.store, apply=True)
    assert len(report['merged']) == 1
    assert not migrate(world.store, apply=True)['merged']
    remaining = issues.list_issues(world.store, dimension='accuracy', status='open')['issues']
    assert len(remaining) == 1 and remaining[0]['case_count'] == 2


def test_verify_and_automatic_regression_share_selected_users(world):
    issue_id = seed_failures(world)['schedule']['issue_id']
    issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='scope'))
    issues.verify(world.store, world.admin, issue_id, dict(FIX, request_key=world.key(), user_ids=['dev']))
    def outside():
        return retests.claim(world.store, world.admin, dict(request_key=world.key(), machine_id='outside', npu_arch='910b', installed=INSTALLED))['tasks']
    assert outside() == []
    tasks = world.claim_tasks()
    assert tasks
    world.run_tasks(tasks, lambda _: 'pass')
    assert world.issue(issue_id)['status'] == 'regressing'
    assert outside() == []
    assert world.claim_tasks()
    rows = world.store.reader().execute('SELECT round_no,user_id FROM issue_round_users WHERE issue_id=? ORDER BY round_no', (issue_id,)).fetchall()
    assert [tuple(r) for r in rows] == [(1, 'dev'), (2, 'dev')]


def test_claimed_issues_precede_unclaimed_high_priority(world):
    world.upload([item('sort-owned-'+str(n), 800+n, status='compile_fail', fail_stage='mlir',
                       summary='ERROR unique-sort-'+str(n)) for n in range(3)])
    ids = [r['issue_id'] for r in issues.list_issues(world.store)['issues']]
    with world.store.write() as conn:
        for issue_id, priority in zip(ids, ['low', 'normal', 'high']):
            conn.execute('UPDATE issues SET treatment=? WHERE issue_id=?', (priority, issue_id))
    for n, issue_id in enumerate(ids[:2]):
        issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='sort-'+str(n)))
    rows = issues.list_issues(world.store, page=1, limit=2)['issues']
    assert [r['issue_id'] for r in rows] == [ids[1], ids[0]]
    assert issues.list_issues(world.store, page=2, limit=2)['issues'][0]['issue_id'] == ids[2]


@pytest.mark.parametrize('scope', ['current', 'history', 'regression'])
def test_issue_case_latest_includes_candidate_runs_in_time_order(world, scope):
    world.upload([item('latest-initial', 980, status='compile_fail', fail_stage='mlir', summary='ERROR latest')])
    issue_id = issues.list_issues(world.store)['issues'][0]['issue_id']
    if scope != 'current':
        with world.store.write() as conn:
            if scope == 'history':
                conn.execute('DELETE FROM issue_current WHERE issue_id=?', (issue_id,))
            else:
                conn.execute("UPDATE issue_cases SET role='regression' WHERE issue_id=?", (issue_id,))
    kwargs = dict(role='regression') if scope == 'regression' else dict(scope=scope)

    def latest():
        return issues.issue_cases(world.store, issue_id, **kwargs)['cases'][0]

    world.upload([item('latest-verify', 980, created=4000)], kind='verify')
    assert latest()['head_exec_uuid'] == 'latest-verify'
    assert latest()['head_run_kind'] == 'verify'
    assert latest()['head_function_status'] == 'pass'
    assert latest()['exec_uuid'] == 'latest-initial'  # historical evidence stays intact
    world.upload([item('late-arrival', 980, created=2000)], kind='regress')
    world.upload([item('other-backend', 980, backend='af-legacy', created=9000),
                  item('other-chip', 980, npu_arch='other', created=9000)], kind='verify')
    assert latest()['head_exec_uuid'] == 'latest-verify'
    world.upload([item('latest-regress', 980, status='runtime_fail', created=4000)], kind='regress')
    assert latest()['head_exec_uuid'] == 'latest-regress'  # tie breaks by exec_id, never prefers pass
    with world.store.write() as conn:
        conn.execute('UPDATE cases SET case_revision=case_revision+1 WHERE case_key=?', (seed(980),))
    assert latest()['head_exec_uuid'] is None
    assert latest()['function_status'] == 'compile_fail'


@pytest.mark.parametrize('scenario', ['regress', 'verify', 'historical', 'admin', 'candidate', 'invalid', 'fail', 'cancelled'])
def test_migration_repairs_finished_coverage_rounds_without_overriding_workflow(world, scenario):
    from autofusex.server import schema
    issue_id = seed_failures(world)['schedule']['issue_id']
    lease = issues.claim(world.store, world.agent, dict(request_key=world.key(), issue_id=issue_id, agent_id='repair'))
    issues.verify(world.store, world.agent, issue_id, dict(FIX, request_key=world.key(), lease_id=lease['lease_id']))
    with world.store.write() as conn:
        if scenario != 'verify':
            conn.execute("UPDATE issue_rounds SET kind='regress' WHERE issue_id=?", (issue_id,))
        conn.execute("UPDATE retest_tasks SET status='invalid',result='invalid',detail='no_autofuse_coverage',finished_at=1234 WHERE issue_id=?", (issue_id,))
        retests._maybe_finish(conn, issue_id, 1)
        finished = conn.execute('SELECT finished_at FROM issue_rounds WHERE issue_id=?', (issue_id,)).fetchone()[0]
        if scenario == 'historical':
            conn.execute('UPDATE issues SET round_no=2 WHERE issue_id=?', (issue_id,))
            conn.execute("INSERT INTO issue_rounds(issue_id,round_no,kind,started_at,fix_version,fix_sha256) VALUES(?,2,'verify',1235,?,?)", (issue_id,FIX['fix_version'],FIX['fix_sha256']))
        elif scenario == 'admin':
            issues.event(conn, issue_id, 'root', 'admin_status_changed', 'claimed', 'claimed', 'keep here')
        elif scenario == 'candidate':
            conn.execute("UPDATE issues SET fix_sha256=? WHERE issue_id=?", ('b'*64, issue_id))
        elif scenario in {'invalid', 'fail', 'cancelled'}:
            state = 'invalid' if scenario == 'invalid' else ('done' if scenario == 'fail' else 'cancelled')
            result = 'fail' if scenario == 'fail' else 'invalid'
            conn.execute("UPDATE retest_tasks SET status=?,result=?,detail='other reason' WHERE task_id=(SELECT MIN(task_id) FROM retest_tasks WHERE issue_id=?)", (state,result,issue_id))
        conn.execute('DELETE FROM schema_migrations WHERE version IN (45,46)')
    # Exercise the actual startup migration, including old invalid -> skip conversion.
    import sqlite3
    with sqlite3.connect(world.store.core_path, isolation_level=None) as migration_conn:
        schema.apply(migration_conn, 'main', schema.CORE)
    rnd = world.store.reader().execute('SELECT * FROM issue_rounds WHERE issue_id=? AND round_no=1', (issue_id,)).fetchone()
    assert rnd['finished_at'] == finished
    expected = {'invalid':'invalid', 'fail':'failed', 'cancelled':'invalid'}.get(scenario, 'passed')
    assert rnd['outcome'] == expected
    state = world.issue(issue_id)['status']
    if scenario == 'regress':
        assert state == 'summarizing'
    elif scenario == 'verify':
        assert state == 'regressing'
        assert world.issue(issue_id)['round_no'] == 2
    else:
        assert state == 'claimed'
    before = [tuple(r) for r in world.store.reader().execute('SELECT * FROM issue_rounds')]
    with world.store.write() as conn:
        retests.repair_coverage_rounds(conn)
    assert before == [tuple(r) for r in world.store.reader().execute('SELECT * FROM issue_rounds')]


def test_signature_target_ignores_orphan_alias(world):
    world.upload([item('orphan-a', 501, status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed at 0x1f tile 32')])
    issue = issues.list_issues(world.store)['issues'][0]
    with world.store.write() as conn:
        row = conn.execute("SELECT dimension, signature FROM issues WHERE issue_id=?",
                           (issue['issue_id'],)).fetchone()
        conn.execute("INSERT OR REPLACE INTO issue_signature_alias VALUES(?,?,?,?)",
                     (row['dimension'], '', row['signature'], 'F999999'))
    world.upload([item('orphan-b', 502, status='compile_fail', fail_stage='schedule',
                       summary='Schedule failed at 0x1f tile 32')])
    listed = issues.list_issues(world.store)['issues']
    assert [entry['issue_id'] for entry in listed] == [issue['issue_id']]
