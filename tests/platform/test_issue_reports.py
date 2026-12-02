import pytest

from autofusex.server import issue_reports, issues
from autofusex.server.auth import ANONYMOUS, AuthError
from tests.platform.test_issues import World, item


@pytest.mark.parametrize("source_text,target_text", [(None,None), ("source",None), (None,"target")])
def test_merge_report_defaults_preserve_available_analysis(tmp_path, source_text, target_text):
    w = World(tmp_path)
    w.upload([item("report-source", 1, status="compile_fail", fail_stage="mlir", summary="source"),
              item("report-target", 2, status="compile_fail", fail_stage="mlir", summary="target")])
    source, target = [row["issue_id"] for row in issues.list_issues(w.store)["issues"]]
    original = {}
    for identity, text in [(source, source_text), (target, target_text)]:
        if text:
            original[identity] = issue_reports.edit(w.store, w.client, identity,
                dict(request_key=w.key(), content=text))["report_id"]
    issues.merge(w.store, w.client, source, dict(request_key=w.key(), into=target))
    result = issue_reports.read(w.store, target)
    if source_text is None and target_text is None:
        assert result["current_report_id"] is None and result["reports"] == []
    else:
        assert result["reports"][0]["content"] == (target_text or source_text)
        if target_text:
            assert result["current_report_id"] == original[target]
        else:
            assert result["reports"][0]["source_report_ids"] == [original[source]]
            assert issue_reports.read(w.store, source)["reports"][0]["content"] == source_text


def test_report_versions_conflicts_and_retry(tmp_path):
    w = World(tmp_path)
    w.upload([item('report-failure', 1, status='compile_fail', summary='report failure', fail_stage='mlir')])
    issue = issues.list_issues(w.store)['issues'][0]
    assert issue['issue_type'] == 'F'
    identity = issue['issue_id']
    body = dict(request_key=w.key(), content='first analysis', expected_report_id=None)
    first = issue_reports.edit(w.store, w.client, identity, body)
    assert issue_reports.edit(w.store, w.client, identity, body) == first
    with pytest.raises(issues.IssueError, match='report changed'):
        issue_reports.edit(w.store, w.client, identity,
                           dict(request_key=w.key(), content='stale', expected_report_id=None))
    second = issue_reports.edit(w.store, w.client, identity,
        dict(request_key=w.key(), content='revised analysis', expected_report_id=first['report_id']))
    page = issue_reports.read(w.store, identity, limit=1)
    assert page['current_report_id'] == second['report_id']
    assert page['reports'][0]['source_report_ids'] == [first['report_id']]
    previous = issue_reports.read(w.store, identity, before=page['next_cursor'])
    assert previous['reports'][0]['content'] == 'first analysis'
    with pytest.raises(AuthError):
        issue_reports.edit(w.store, ANONYMOUS, identity, body)
    with pytest.raises(issues.IssueError):
        issue_reports.edit(w.store, w.client, identity, dict(request_key=w.key(), content=' '))
    assert len(issue_reports.read(w.store, identity)['reports']) == 2


def test_basic_issue_detail_excludes_association_queries(tmp_path, monkeypatch):
    from autofusex.server import issue_queries, db
    w = World(tmp_path)
    w.upload([item('basic-detail', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    identity = issues.list_issues(w.store)['issues'][0]['issue_id']
    names = []
    fetch = db.fetch_one
    def track(conn, name, sql, parameters=(), **kwargs):
        names.append(name)
        return fetch(conn, name, sql, parameters, **kwargs)
    monkeypatch.setattr(db, 'fetch_one', track)
    basic = issue_queries.issue_detail(w.store, identity, view='basic')
    assert basic['issue_id'] == identity
    assert 'rounds' not in basic and 'current_case_count' not in basic
    assert names == ['issues.detail']


def test_related_detail_skips_events_and_event_api_paginates(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    from autofusex.server import db
    w = World(tmp_path)
    w.upload([item('event-detail', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    identity = issues.list_issues(w.store)['issues'][0]['issue_id']
    with w.store.write() as conn:
        for n in range(25):
            conn.execute('INSERT INTO issue_events(issue_id,at,actor,kind,detail) VALUES(?,?,?,?,?)',
                         (identity, n, 'dev', 'test_event', str(n)))
    calls = []
    original = db.fetch_all
    def track(conn, name, *args, **kwargs):
        calls.append(name)
        return original(conn, name, *args, **kwargs)
    monkeypatch.setattr(db, 'fetch_all', track)
    assert issues.issue_detail(w.store, identity, view='related')['events'] == []
    assert 'issues.events' not in calls
    expected = issues.issue_detail(w.store, identity)['events']
    with TestClient(create_app(w.store)) as client:
        first = client.get(f'/api/issues/{identity}/events?limit=20').json()['data']
        second = client.get(f'/api/issues/{identity}/events', params={'before':first['next_cursor']}).json()['data']
        combined = first['events'] + second['events']
        assert [{k:v for k,v in row.items() if k != 'event_id'} for row in combined] == expected
        assert len({r['event_id'] for r in combined}) == len(combined)
        assert second['next_cursor'] is None


def test_concurrent_report_edits_have_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    w = World(tmp_path)
    w.upload([item('concurrent-report', 1, status='compile_fail', fail_stage='mlir', summary='one')])
    identity = issues.list_issues(w.store)['issues'][0]['issue_id']
    ready = Barrier(2)
    def edit(n):
        ready.wait()
        try:
            return issue_reports.edit(w.store, w.client, identity,
                dict(request_key='concurrent-'+str(n), content=str(n), expected_report_id=None))
        except issues.IssueError as error:
            return error
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(edit, [1,2]))
    assert sum(isinstance(value, dict) for value in results) == 1
    assert sum(isinstance(value, issues.IssueError) and value.status == 409 for value in results) == 1
    assert len(issue_reports.read(w.store, identity)['reports']) == 1
