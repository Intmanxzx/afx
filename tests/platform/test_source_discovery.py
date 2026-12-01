"""Source selection keeps pagination and head predicates on the same case."""
from test_platform import env, upload, body, item, case, SEED_A, SEED_B, FP1
from autofusex.server import queries, search


def test_source_discovery_pagination_and_head_intersection(env):
    store, ingestor, principal = env
    assert upload(ingestor, principal, body([
        item('source-a', status='compile_fail', fail_stage='mlir'),
        item('source-a-other', backend='af-legacy', npu_arch='950'),
        item('source-b', c=case(SEED_B)),
        item('source-baize', c=case('B:torch/source-filter', source='baize_torch', fingerprint=FP1)),
    ]))['accepted'] == 4
    with store.write() as conn:
        conn.execute("UPDATE executions SET function_status='compile_fail',fail_stage='mlir' WHERE exec_uuid='source-a'")
    filters = dict(q='source:nnsmith', selected_backends='af-mlir', chips='a2a3')
    first = queries.case_page(store, page=1, limit=1, **filters)
    second = queries.case_page(store, page=2, limit=1, **filters)
    assert first['total'] == second['total'] == 2
    assert [first['groups'][0]['case']['case_key'], second['groups'][0]['case']['case_key']] == [SEED_B, SEED_A]
    assert queries.case_page(store, page=1, results='mlir', **filters)['total'] == 1
    assert queries.case_page(store, page=1, results='pass', q='source:nnsmith', selected_backends='af-mlir', chips='a5')['total'] == 0
    assert queries.case_page(store, keys_only=True, q='-source:nnsmith')['case_keys'] == ['B:torch/source-filter']
    assert queries.case_page(store, page=1, q='source:baize', selected_backends='af-mlir', chips='a2a3')['total'] == 1
    assert queries.pipeline(store, **filters)['total_cases'] == 2
    assert search.source_case_selector(search.visual_query('source:nnsmith dtype:float16')) is None
    query = search.visual_query(**{k:v for k,v in filters.items() if k!='page'})
    selector, args = search.source_case_selector(query)
    plan = ' '.join(row[3] for row in store.reader().execute('EXPLAIN QUERY PLAN '+selector, args))
    assert 'cases_source' in plan
    assert 'TEMP B-TREE' not in plan
