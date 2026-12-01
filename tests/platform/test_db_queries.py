"""Read policy, transaction ownership, and query-cohort consistency."""
import logging
import pickle
import sqlite3

import pytest

from autofusex.server import db, queries, search
from autofusex.server.case_queries import selection
from test_platform import env, upload, body, item, case, SEED_A, SEED_B, FP1

EXPENSIVE = 'WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT COUNT(*) FROM n'


def test_timeout_restores_connection_and_preserves_outer_deadline():
    conn = sqlite3.connect(':memory:')
    try:
        with pytest.raises(db.QueryTimeout):
            db.scalar(conn, 'test.timeout', EXPENSIVE, timeout=0)
        assert db.scalar(conn, 'test.recovered', 'SELECT 42') == 42
        with db.time_limit(conn, 0):
            assert db.scalar(conn, 'test.nested_short', 'SELECT 1') == 1
            with pytest.raises(db.QueryTimeout):
                db.scalar(conn, 'test.outer_deadline', EXPENSIVE, timeout=60)
        assert db.scalar(conn, 'test.recovered_again', 'SELECT 42') == 42
        error = pickle.loads(pickle.dumps(db.QueryTimeout()))
        assert (error.status, error.code) == (408, 'query_timeout')
    finally:
        conn.close()


def test_reads_leave_write_transaction_to_caller_and_log_templates(caplog):
    conn = sqlite3.connect(':memory:')
    try:
        conn.execute('CREATE TABLE items(value TEXT)')
        conn.execute('BEGIN')
        conn.execute('INSERT INTO items VALUES (?)', ('private-token',))
        with caplog.at_level(logging.DEBUG, logger='autofusex.server.db'):
            with db.snapshot(conn):
                assert db.fetch_all(conn, 'items.list', 'SELECT value FROM items WHERE value=?',
                                    ('private-token',)) == [('private-token',)]
                assert db.fetch_one(conn, 'items.absent', 'SELECT value FROM items WHERE 0') is None
        assert conn.in_transaction
        conn.rollback()
        assert db.scalar(conn, 'items.count', 'SELECT COUNT(*) FROM items') == 0
        assert 'private-token' not in caplog.text
        assert 'query=items.list' in caplog.text and 'rows=1 outcome=ok' in caplog.text
        with pytest.raises(sqlite3.OperationalError):
            db.scalar(conn, 'items.invalid', 'SELECT missing FROM items')
        assert db.scalar(conn, 'items.after_error', 'SELECT 1') == 1
        with pytest.raises(RuntimeError):
            with db.snapshot(conn):
                raise RuntimeError('abort')
        assert not conn.in_transaction
    finally:
        conn.close()


@pytest.mark.parametrize('filters', [
    {}, {'q': 'source:nnsmith'}, {'q': '-source:nnsmith'}, {'q': 'source:baize'},
    {'q': 'source:nnsmith,baize_torch'}, {'q': 'source:nnsmith dtype:float16'},
    {'chips': 'a2a3', 'selected_backends': 'af-mlir'},
    {'q': 'source:nnsmith', 'chips': 'a5', 'results': 'pass'},
    {'q': 'source:nnsmith', 'chips': 'a2a3', 'results': 'pass'},
    {'q': 'tag:FBothPass', 'chips': 'a2a3'}, {'results': 'none'},
])
def test_count_cursor_pages_and_selection_share_cohort(env, filters):
    store, ingestor, principal = env
    payload = [item('cohort-a'), item('cohort-a-legacy', backend='af-legacy'),
               item('cohort-b', c=case(SEED_B), npu_arch='950'),
               item('cohort-baize', c=case('B:torch/cohort', source='baize_torch', fingerprint=FP1))]
    assert upload(ingestor, principal, body(payload))['accepted'] == 4
    conn = store.reader()
    query = search.visual_query(**filters)
    plan = selection(query)
    expected = [g['case']['case_id'] for g in queries.case_page(store, **filters)['groups']]
    assert plan.count(conn) == len(expected)
    assert len(plan.keys(conn)) == len(expected)
    cursor, actual = 1 << 62, []
    while True:
        ids = plan.after(conn, cursor, 1)
        if not ids:
            break
        actual.extend(ids)
        cursor = ids[-1]
    assert actual == expected
    for page in range(1, len(expected) + 2):
        ids, total, actual_page, pages = plan.page(conn, page, 1)
        assert total == len(expected)
        assert pages == len(expected)
        assert ids == expected[actual_page - 1:actual_page]
    if query:
        assert search.filtered_case_count(conn, query) == len(expected)
        assert search.filtered_cases(conn, query, 1 << 62, 50) == expected


def test_query_timeout_http_contract(env, monkeypatch):
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    store, _, _ = env
    def timeout(*args, **kwargs):
        raise db.QueryTimeout()
    monkeypatch.setattr(queries, 'case_page', timeout)
    response = TestClient(create_app(store)).get('/api/cases')
    assert response.status_code == 408
    assert response.json()['error']['code'] == 'query_timeout'


def test_case_plan_keeps_source_index_and_heads_only_path(env):
    store, _, _ = env
    conn = store.reader()
    source = selection(search.visual_query('source:nnsmith', results='pass', chips='a2a3'))
    plan = ' '.join(row[3] for row in conn.execute(
        'EXPLAIN QUERY PLAN ' + source.sql + ' ORDER BY 1 DESC LIMIT 30', source.args))
    assert 'cases_source' in plan
    assert 'TEMP B-TREE' not in plan
    heads = selection(search.visual_query(chips='a2a3', selected_backends='af-mlir'))
    plan = ' '.join(row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + heads.sql, heads.args))
    assert 'executions' not in plan


def test_timeout_covers_fetch_and_slow_reads_are_logged(caplog, monkeypatch):
    conn = sqlite3.connect(':memory:')
    try:
        # execute can return the first row quickly; most work happens in fetch.
        sql = 'WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT x FROM n'
        with pytest.raises(db.QueryTimeout):
            db.fetch_all(conn, 'test.fetch_timeout', sql, timeout=0)
        monkeypatch.setattr(db, 'SLOW_SECONDS', 0)
        with caplog.at_level(logging.WARNING, logger='autofusex.server.db'):
            assert db.scalar(conn, 'test.slow', 'SELECT 1') == 1
        assert 'query=test.slow' in caplog.text
        assert 'outcome=timeout' in caplog.text
    finally:
        conn.close()


def test_scan_batches_cancel_close_and_keep_transaction():
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE items(id INTEGER)')
    conn.executemany('INSERT INTO items VALUES (?)', [(i,) for i in range(12)])
    cancel = False
    with db.scan(conn, 'scan.cancel', 'SELECT id FROM items', batch_size=3,
                 cancelled=lambda: cancel) as rows:
        assert [next(rows) for _ in range(3)] == [(0,), (1,), (2,)]
        cancel = True
        with pytest.raises(db.QueryCancelled):
            next(rows)
    assert conn.in_transaction
    conn.rollback()
    with db.scan(conn, 'scan.early', 'SELECT 1 UNION ALL SELECT 2', batch_size=1) as rows:
        assert next(rows) == (1,)
    assert list(rows) == []
    with pytest.raises(db.QueryTimeout):
        with db.scan(conn, 'scan.timeout', EXPENSIVE, timeout=0) as rows:
            list(rows)
    assert db.scalar(conn, 'scan.recovered', 'SELECT 42') == 42
    conn.close()


def test_source_chip_selector_does_not_join_execution_details(env):
    store, _, _ = env
    plan = selection(search.visual_query('source:nnsmith,baize', chips='a2a3'))
    assert 'JOIN executions' not in plan.sql
    assert 'execution_heads' in plan.sql
    assert 'cases_source' in ' '.join(r[3] for r in store.reader().execute(
        'EXPLAIN QUERY PLAN '+plan.sql, plan.args))


def test_manual_summary_has_covering_index(env):
    store, _, _ = env
    plan = ' '.join(r[3] for r in store.reader().execute(
        "EXPLAIN QUERY PLAN SELECT requested_by,batch,MIN(created_at),COUNT(*),SUM(status='pending') "
        "FROM retest_tasks INDEXED BY retest_manual_summary "
        "WHERE issue_id='' AND batch IS NOT NULL GROUP BY requested_by,batch"))
    assert 'COVERING INDEX retest_manual_summary' in plan


def test_direct_result_filters_match_category_for_all_combinations():
    from autofusex.server.result_categories import filter_sql, category
    import itertools
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE executions(function_status,fail_stage,accuracy_status)')
    values=['pass','accuracy_fail','ascgraph_fail','schedule','legacy_codegen','mlir','triton_ascend','af_common','fused_kernel']
    rows=list(itertools.product(['invalid','pass','unsupported','timeout','ascgraph_fail','compile_fail','runtime_fail','gen_fail'],
        [None,'unknown_retest','environment','mlir','fused_kernel','schedule','legacy_codegen','triton_ascend','af_common'],[None,'pass','fail']))
    conn.executemany('INSERT INTO executions VALUES(?,?,?)',rows)
    for value in values:
        sql,args=filter_sql([value])
        actual=list(conn.execute('SELECT * FROM executions e WHERE '+sql,args))
        assert actual==[r for r in rows if category(*r)==value]
    conn.close()


def test_count_cache_reuses_pages_and_invalidates_on_data_change(env, monkeypatch):
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('cache-exec-a')]))
    calls=[]
    original=db.scalar
    def scalar(conn,name,*args,**kwargs):
        if name=='cases.count':calls.append(name)
        return original(conn,name,*args,**kwargs)
    monkeypatch.setattr(db,'scalar',scalar)
    assert queries.case_page(store,page=1,limit=1)['total']==1
    assert queries.case_page(store,page=2,limit=1)['total']==1
    assert len(calls)==1
    upload(ingestor,principal,body([item('cache-exec-b',c=case(SEED_B))], key='cache-request-2'))
    assert queries.case_page(store,page=1,limit=1)['total']==2
    assert len(calls)==2
