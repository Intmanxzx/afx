"""Current-head projection and cached pagination remain transactionally exact."""
import pytest
from autofusex.server import db, queries, search
from autofusex.server.case_queries import selection
from test_platform import env, upload, body, item, case, SEED_B


def test_projection_tracks_head_switch_classification_and_rollback(env, monkeypatch):
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('projection-a'), item('projection-legacy', backend='af-legacy', npu_arch='950')]))
    calls=[]
    original=db.fetch_all
    def fetch(conn,name,*args,**kwargs):
        if name=='cases.matched_ids': calls.append(1)
        return original(conn,name,*args,**kwargs)
    monkeypatch.setattr(db,'fetch_all',fetch)
    filters=dict(results='pass',selected_backends='af-mlir',chips='a2a3',limit=1)
    assert queries.case_page(store,page=1,**filters)['total']==1
    assert queries.case_page(store,page=999,**filters)['page']==1
    assert len(calls)==1
    with store.write() as conn:
        conn.execute("UPDATE users SET display_name='renamed'")
        conn.execute("UPDATE issues SET updated_at=updated_at+1")
        conn.execute("UPDATE executions SET issue_signature=NULL")
    assert queries.case_page(store,page=1,**filters)['total']==1
    assert len(calls)==1
    with pytest.raises(RuntimeError):
        with store.write() as conn:
            conn.execute("UPDATE executions SET accuracy_status='fail' WHERE backend='af-mlir'")
            raise RuntimeError('rollback')
    assert queries.case_page(store,page=1,**filters)['total']==1
    assert len(calls)==1
    with store.write() as conn:
        conn.execute("UPDATE executions SET accuracy_status='fail' WHERE backend='af-mlir'")
    assert queries.case_page(store,page=1,**filters)['total']==0
    assert len(calls)==2
    # The other backend/chip's pass cannot satisfy the same execution predicate.
    assert queries.case_page(store,page=1,**{**filters,'results':'accuracy_fail'})['total']==1
    upload(ingestor,principal,body([item('projection-new',created=2000),item('projection-b',c=case(SEED_B))],key='new-head',run='new-head'))
    assert queries.case_page(store,page=1,**filters)['total']==2
    with store.write() as conn:
        conn.execute("DELETE FROM execution_heads WHERE backend='af-mlir'")
    assert queries.case_page(store,page=1,**filters)['total']==0


def test_projection_matches_original_head_join_across_filters(env):
    store, ingestor, principal=env
    upload(ingestor,principal,body([item('p-a'),item('p-b',c=case(SEED_B),accuracy='fail'),item('p-l',backend='af-legacy',npu_arch='950')]))
    for results in ('pass','accuracy_fail','pass,accuracy_fail','none','mlir'):
        for chips in ('a2a3','a5','a2a3,a5'):
            query=search.visual_query(results=results,chips=chips,selected_backends='af-mlir,af-legacy')
            plan=selection(query)
            sql,args=query.head_sql()
            expected=[r[0] for r in store.reader().execute('SELECT DISTINCT e.case_id FROM execution_heads h JOIN executions e ON e.exec_id=h.exec_id WHERE '+sql+' ORDER BY e.case_id DESC',args)]
            assert plan.after(store.reader(),1<<62,50)==expected
            assert plan.count(store.reader())==len(expected)
            actual=queries.case_page(store,results=results,chips=chips,selected_backends='af-mlir,af-legacy',page=999,limit=1)
            assert actual['total']==len(expected)
            assert [g['case']['case_id'] for g in actual['groups']]==expected[-1:]


def test_default_filter_uses_partial_index_and_snapshot_cache(env):
    store, ingestor, principal=env
    upload(ingestor,principal,body([item('default-a')]))
    filters=dict(results='ascgraph_fail,schedule,legacy_codegen,mlir,triton_ascend,af_common,fused_kernel,pass,accuracy_fail',selected_backends='af-legacy,af-mlir,triton-npu',chips='a2a3')
    cohort=selection(search.visual_query(**filters))
    plan=' '.join(r[3] for r in store.reader().execute('EXPLAIN QUERY PLAN '+cohort.sql+' ORDER BY 1 DESC',cohort.args))
    assert 'head_filters_default' in plan
    assert 'TEMP B-TREE' not in plan
    with db.snapshot(store.reader()):
        assert queries.case_page(store,page=1,**filters)['total']==1
        upload(ingestor,principal,body([item('default-b',c=case(SEED_B))],key='default-second',run='default-second'))
        assert queries.case_page(store,page=1,**filters)['total']==1
    assert queries.case_page(store,page=1,**filters)['total']==2
