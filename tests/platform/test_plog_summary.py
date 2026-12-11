from autofusex.server.plog_summary import extract
from test_platform import env, body, item, upload
from autofusex.server import queries


def test_summary_includes_python_and_native_errors():
    assert extract(log='RuntimeError: bad') == 'RuntimeError: bad'
    assert extract({'error':'[ERROR] Python failure'}) == '[ERROR] Python failure'
    assert extract({'plog_errors':['[INFO] ignored','[ERROR] CANN first','[ERROR] second']})=='[ERROR] CANN first'
    assert extract(log=chr(10).join(['InductorError: wrapper','','# CANN plog (ERROR)','[ERROR] historical']))=='[ERROR] historical'


def test_discovery_and_history_include_all_error_sources(env):
    store, ingestor, principal=env
    upload(ingestor,principal,body([
        item('summary-one',status='compile_fail',log_summary='Python wrapper',detail={'plog_errors':['[ERROR] original CANN line']}),
        item('summary-two',status='runtime_fail',log_summary='RuntimeError: not plog'),
    ]))
    group=queries.case_page(store)['groups'][0]
    rows={r['exec_uuid']:r for r in group['executions']}
    assert rows['summary-one']['log_summary']=='[ERROR] original CANN line'
    assert rows['summary-two']['log_summary'] == 'RuntimeError: not plog'
    history=queries.case_history(store,group['case']['case_key'])
    assert {r['exec_uuid']:r['log_summary'] for r in history['executions']}=={'summary-one':'[ERROR] original CANN line','summary-two':'RuntimeError: not plog'}


def test_historical_cann_summary_replaces_the_old_cached_wrapper(env):
    from autofusex.server.classification_rules import plan
    from autofusex.server.plog_summary import EXTRACTOR_VERSION
    from tools.backfill_error_summaries import backfill

    store, ingestor, principal = env
    wrapper = '[ERROR] (PID:17, Device:0, RankID:-1) ERR00100 PTA call acl api failed'
    reason = '[Error]: The vector core execution is abnormal.'
    diagnostic = f'{wrapper}\n{reason}'
    uuid = 'historical-cann-reason'
    upload(ingestor, principal, body([item(uuid, status='runtime_fail', log_summary=wrapper,
                                           detail={'error_summary': diagnostic}, log=diagnostic)]))
    with store.write() as conn:
        conn.execute('UPDATE execution_error_summaries SET extractor_version=1, summary=?', (wrapper,))
        conn.execute("UPDATE executions SET fail_stage='unknown_retest', failure_owner=NULL")

    group = queries.case_page(store)['groups'][0]
    assert group['executions'][0]['log_summary'] == reason
    history = queries.case_history(store, group['case']['case_key'], view='rows')
    assert history['executions'][0]['log_summary'] == reason
    assert queries.execution_detail(store, uuid, view='summary')['log_summary'] == reason
    full = queries.execution_detail(store, uuid)
    assert (full['log_summary'], full['log']) == (reason, diagnostic)
    assert [change['rule_id'] for change in plan(store, [])] == ['mlir-vector-core']
    assert backfill(store, pause=0) == 1
    conn = store.reader()
    assert tuple(conn.execute('SELECT extractor_version, summary FROM execution_error_summaries').fetchone()) == (EXTRACTOR_VERSION, reason)
    assert conn.execute('SELECT log_summary FROM executions').fetchone()[0] == wrapper
