import hashlib
import json
import zlib

import pytest

from test_platform import env, item, body, upload
from autofusex.server.store import canonical_json, get_content, put_content, put_raw_upload


def test_upload_preserves_original_and_detail(env):
    store, ingestor, principal = env
    original = item('refs-upload-001', detail={'text': '中文' * 1000}, log=('error' + chr(10)) * 1000,
                    extra_unknown={'preserve': True})
    original['case']['spec'] = {'original': [1, None, False]}
    assert upload(ingestor, principal, body([original]))['accepted'] == 1
    row = store.reader().execute('SELECT * FROM executions').fetchone()
    assert get_content(store.reader(), row['raw_upload_content_id']) == canonical_json(original)
    assert get_content(store.reader(), row['detail_content_id']) == canonical_json(original['detail'])
    stored = store.reader().execute('SELECT * FROM content.contents WHERE content_id=?',
                                    (row['raw_upload_content_id'],)).fetchone()
    assert stored['codec'] == 'upload-refs-v1'
    manifest = json.loads(zlib.decompress(stored['data']))
    assert dict((tuple(p), i) for p, i in manifest['refs'])[('detail',)] == row['detail_content_id']
    # Updating the current case must not mutate the historical original.
    with store.write() as conn:
        conn.execute('UPDATE cases SET spec_content_id=NULL')
    assert get_content(store.reader(), row['raw_upload_content_id']) == canonical_json(original)
    assert hashlib.sha256(canonical_json(original)).digest() == row['content_hash']


def test_success_upload_stores_compact_detail_without_log(env):
    store, ingestor, principal = env
    detail = {
        'contexts': {'execution': {
            'ascir_sources': '[{"shape_index": 0, "source": "large"}]',
            'diagnostics': json.dumps({'error': 'verbose', 'shapes': {'0': {'error': 'verbose'}}}),
        }},
        'shape_views': {'0': {'shape_log': 'verbose'}},
        'diagnostic_view': {'shape_log': 'verbose'},
        'stage_timeline': [{'state': 'finished'}],
        'lifecycle': [{'event': 'started'}],
        'plog_errors': ['[ERROR] verbose'],
    }
    upload(ingestor, principal, body([item('compact-success-001', detail=detail,
                                            log='verbose log', log_summary='[ERROR] verbose')]))
    row = store.reader().execute('SELECT detail_content_id,log_content_id FROM executions').fetchone()
    saved = json.loads(get_content(store.reader(), row['detail_content_id']))
    assert 'shape_views' not in saved and 'diagnostic_view' not in saved
    assert 'stage_timeline' not in saved and 'lifecycle' not in saved
    assert 'plog_errors' not in saved
    assert 'ascir_sources' not in saved['contexts']['execution']


def test_historical_compaction_is_dry_run_first_and_updates_summary(env):
    from autofusex.server.data_optimization import compact_success_details
    store, ingestor, principal = env
    detail = {'contexts': {'execution': {'ascir_sources': '[{"source": "large"}]'}},
              'stage_timeline': [{'state': 'finished'}]}
    upload(ingestor, principal, body([item('compact-history-001', detail=detail)]))
    before = compact_success_details(store)
    assert before['apply'] is False and before['candidates'] == 0
    # The new-upload path already compacted this record. The command remains
    # idempotent and reports no work on a second run.
    result = compact_success_details(store, apply=True)
    assert result['changed'] == 0
    with store.write() as conn:
        old = put_content(conn, canonical_json(detail))
        conn.execute('UPDATE executions SET detail_content_id=?', (old,))
    assert compact_success_details(store)['candidates'] == 1
    result = compact_success_details(store, apply=True)
    assert result['changed'] == 1
    assert compact_success_details(store)['candidates'] == 0


def test_detach_upload_preserves_refresh_inputs(env):
    from autofusex.server.data_optimization import detach_redundant_uploads
    from autofusex.server.reclassification import refresh
    store, ingestor, principal = env
    original = item('detach-original-001', status='runtime_fail',
        fail_stage='first_call_combined', log_summary='aclnnSign failed')
    upload(ingestor, principal, body([original]))
    with store.write() as conn:
        raw_id = put_raw_upload(conn, canonical_json(original))
        conn.execute('UPDATE executions SET raw_upload_content_id=?', (raw_id,))
        conn.execute('UPDATE executions SET classifier_version=1')
    before = refresh(store, 'before')
    assert detach_redundant_uploads(store)['eligible'] == 1
    assert detach_redundant_uploads(store, apply=True)['changed'] == 1
    assert refresh(store, 'after') == before
    assert detach_redundant_uploads(store)['scanned'] == 0


@pytest.mark.parametrize('payload', [{}, {'log': '', 'detail': {}, 'case': {'spec': {}}},
                                     {'log': None, 'detail': None, 'case': {'spec': None}},
                                     {'detail': {'refs': [], 'payload': 'literal'}}])
def test_roundtrip_and_dedup(env, payload):
    store, _, _ = env
    raw = canonical_json(payload)
    with store.write() as conn:
        ref = put_raw_upload(conn, raw)
        assert get_content(conn, ref) == raw
        assert put_raw_upload(conn, raw) == ref
        assert put_content(conn, raw) == ref


def test_legacy_and_missing_reference(env):
    store, _, _ = env
    with store.write() as conn:
        legacy = canonical_json({'detail': {'old': True}})
        ref = put_content(conn, legacy)
        assert put_raw_upload(conn, legacy) == ref
        raw = canonical_json({'detail': {'new': True}})
        ref = put_raw_upload(conn, raw)
        manifest = json.loads(zlib.decompress(conn.execute(
            'SELECT data FROM content.contents WHERE content_id=?', (ref,)).fetchone()[0]))
        conn.execute('DELETE FROM content.contents WHERE content_id=?', (manifest['refs'][0][1],))
        with pytest.raises(ValueError, match='missing or invalid'):
            get_content(conn, ref)


def test_corrupt_reference_fails_hash_check(env):
    store, _, _ = env
    with store.write() as conn:
        ref = put_raw_upload(conn, canonical_json({'log': 'original'}))
        row = conn.execute('SELECT data FROM content.contents WHERE content_id=?', (ref,)).fetchone()
        manifest = json.loads(zlib.decompress(row[0]))
        manifest['refs'][0][1] = put_content(conn, b'different')
        conn.execute('UPDATE content.contents SET data=? WHERE content_id=?',
                     (zlib.compress(canonical_json(manifest)), ref))
        with pytest.raises(ValueError, match='integrity'):
            get_content(conn, ref)


def test_chip_count_does_not_read_execution_rows(env):
    from autofusex.server import search
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('chip-count-001'), item('chip-count-002', backend='af-legacy')]))
    conn = store.reader()
    import sqlite3
    def deny_execution_reads(action, table, column, database, trigger):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == 'executions' else sqlite3.SQLITE_OK
    conn.set_authorizer(deny_execution_reads)
    try:
        assert search.filtered_case_count(conn, search.visual_query(chips='a2a3')) == 1
        assert search.filtered_case_count(conn, search.visual_query(chips='a5')) == 0
    finally:
        conn.set_authorizer(None)


def test_gc_traverses_upload_manifest(env):
    from autofusex.server.content_gc import audit
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('gc-manifest-001', detail={'text': 'keep'}, extra_unknown=True)]))
    with store.write() as conn:
        orphan = put_content(conn, b'unreferenced object')
    report, dead = audit(store.reader())
    assert orphan in dead
    row = store.reader().execute('SELECT raw_upload_content_id FROM executions').fetchone()
    assert row[0] not in dead
    assert get_content(store.reader(), row[0])
    assert report['unreferenced'] == 1


def test_gc_collection_is_transactional(env):
    from autofusex.server.content_gc import collect
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('gc-collect-001', detail={'text': 'keep'})]))
    with store.write() as conn:
        orphan = put_content(conn, b'orphan for rollback')
    with pytest.raises(ValueError):
        collect(store.reader())
    with pytest.raises(RuntimeError):
        with store.write() as conn:
            assert collect(conn)['unreferenced'] == 1
            assert get_content(conn, orphan) is None
            raise RuntimeError('interrupted maintenance')
    assert get_content(store.reader(), orphan) == b'orphan for rollback'
    with store.write() as conn:
        assert collect(conn)['unreferenced'] == 1
    assert get_content(store.reader(), orphan) is None


def test_detach_keeps_only_copy_of_historical_graph(env):
    from autofusex.server.data_optimization import detach_redundant_uploads
    store, ingestor, principal = env
    original = item('historical-spec-001', detail={'text': 'keep'}, extra_unknown=True)
    original['case']['spec'] = {'graph': {'nodes': [{'name': 'old'}]}}
    upload(ingestor, principal, body([original]))
    with store.write() as conn:
        replacement = put_content(conn, canonical_json({'graph': {'nodes': [{'name': 'new'}]}}))
        conn.execute('UPDATE cases SET spec_content_id=?', (replacement,))
    assert detach_redundant_uploads(store, apply=True)['changed'] == 0
    raw_id = store.reader().execute('SELECT raw_upload_content_id FROM executions').fetchone()[0]
    assert json.loads(get_content(store.reader(), raw_id))['case']['spec'] == original['case']['spec']


def test_compaction_promotes_nested_evidence_and_keeps_comparison_basis():
    from autofusex.server.ingest import compact_detail_for_storage
    evidence = {'version': 1, 'final_basis': 'cpu', 'comparisons': [{'passed': False}]}
    original = {'seed': 'reproduction-seed', 'contexts': {'environment': {'autofuse_commit': 'abc'},
        'evaluation': {'correctness': True}, 'execution': {'diagnostics': json.dumps({
            'accuracy_evidence': evidence, 'shapes': {'0': {'basis': 'cpu', 'mismatches': 3}}})}}}
    out = json.loads(compact_detail_for_storage(canonical_json(original), function_status='pass', accuracy_status='pass'))
    assert out['accuracy_evidence'] == evidence
    assert out['seed'] == original['seed']
    assert out['contexts']['environment'] == original['contexts']['environment']
    diag = json.loads(out['contexts']['execution']['diagnostics'])
    assert 'accuracy_evidence' not in diag
    assert diag['shapes']['0']['basis'] == 'cpu'


def test_accuracy_failure_keeps_complete_diagnostic_evidence():
    from autofusex.server.ingest import compact_detail_for_storage
    original = canonical_json({
        'stage_timeline': [{'stage': 'compare', 'pid': 123}],
        'plog_errors': ['comparison failed'],
        'shape_views': {'0': {'shape_log': 'mismatch'}},
        'contexts': {'execution': {'ascir_sources': 'source',
            'diagnostics': {'error': 'mismatch', 'shapes': {'0': {'error': 'evidence'}}}}},
    })
    assert compact_detail_for_storage(original, function_status='pass', accuracy_status='fail') == original


def test_case_spec_history_survives_current_spec_replacement_and_gc(env):
    from autofusex.server.content_gc import collect
    store, ingestor, principal = env
    original = item('durable-spec-001')
    original['case']['spec'] = {'graph': {'nodes': [{'name': 'historic'}]}}
    upload(ingestor, principal, body([original]))
    with store.write() as conn:
        old = conn.execute('SELECT spec_content_id FROM cases').fetchone()[0]
        new = put_content(conn, canonical_json({'graph': {'nodes': [{'name': 'replacement'}]}}))
        conn.execute('UPDATE executions SET raw_upload_content_id=NULL')
        conn.execute('UPDATE cases SET spec_content_id=?,case_revision=case_revision+1', (new,))
        collect(conn)
        assert json.loads(get_content(conn, old)) == original['case']['spec']
        assert conn.execute('SELECT revision FROM case_spec_history WHERE spec_content_id=?', (old,)).fetchone()[0] == 1


def test_historical_detach_preserves_unknown_extension_fields(env):
    from autofusex.server.data_optimization import detach_redundant_uploads
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('unknown-history-001', extra_unknown={'replay': 42})]))
    assert detach_redundant_uploads(store, apply=True)['changed'] == 0
    row = store.reader().execute('SELECT raw_upload_content_id FROM executions').fetchone()
    assert json.loads(get_content(store.reader(), row[0]))['extra_unknown'] == {'replay': 42}


def test_migration_pages_use_sparse_execution_indexes(env):
    store, _, _ = env
    conn = store.reader()
    for predicate, index in [
        ('raw_upload_content_id IS NOT NULL', 'executions_raw_upload_pending'),
        ("function_status='pass' AND detail_content_id IS NOT NULL", 'executions_success_detail_pending'),
    ]:
        plan = conn.execute('EXPLAIN QUERY PLAN SELECT * FROM executions WHERE exec_id>? AND '
                            + predicate + ' ORDER BY exec_id LIMIT ?', (0, 200)).fetchall()
        assert any(index in row[3] for row in plan), plan


def test_historical_compaction_rejects_changed_classification(env, monkeypatch):
    from autofusex.server.data_optimization import compact_success_details
    from autofusex.server import failure_attribution
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('classification-parity-001')]))
    original = canonical_json({'stage_timeline': [{'state': 'finished'}]})
    with store.write() as conn:
        old_id = put_content(conn, original)
        conn.execute('UPDATE executions SET detail_content_id=?', (old_id,))
    def classify(**inputs):
        return ('runtime_fail' if 'stage_timeline' in json.loads(inputs['detail']) else 'pass', None, None, 13)
    monkeypatch.setattr(failure_attribution, 'classify', classify)
    assert compact_success_details(store, apply=True)['changed'] == 0
    assert store.reader().execute('SELECT detail_content_id FROM executions').fetchone()[0] == old_id


def test_compaction_keeps_conflicting_accuracy_evidence():
    from autofusex.server.ingest import compact_detail_for_storage
    detail = {'accuracy_evidence': {'basis': 'cpu'}, 'contexts': {'execution': {
        'diagnostics': {'accuracy_evidence': {'basis': 'eager-npu'}}}}}
    result = json.loads(compact_detail_for_storage(canonical_json(detail), function_status='pass', accuracy_status='pass'))
    assert result['accuracy_evidence'] == {'basis': 'cpu'}
    assert json.loads(result['contexts']['execution']['diagnostics'])['accuracy_evidence'] == {'basis': 'eager-npu'}


def test_compacted_success_does_not_retain_original_payload(env):
    store, ingestor, principal = env
    original = item('compact-no-raw-001', detail={
        'seed': 'replay', 'contexts': {'environment': {'cann': 'saved'},
        'execution': {'ascir_sources': 'large source', 'diagnostics': {'shapes': {}}}},
        'stage_timeline': [{'state': 'finished'}]})
    request = body([original])
    assert upload(ingestor, principal, request)['accepted'] == 1
    row = store.reader().execute('SELECT * FROM executions').fetchone()
    assert row['raw_upload_content_id'] is None
    saved = json.loads(get_content(store.reader(), row['detail_content_id']))
    assert saved['seed'] == 'replay'
    assert saved['contexts']['environment']['cann'] == 'saved'
    assert 'stage_timeline' not in saved
    upload(ingestor, principal, request)
    assert store.reader().execute('SELECT count(*) FROM executions').fetchone()[0] == 1


def test_timing_cleanup_keeps_worker_attribution_and_performance_metrics():
    from autofusex.server.ingest import compact_timing_detail
    from autofusex.server.native_runtime_attribution import native_runtime_failure
    d = {'error_stage': 'worker', 'shape_results': [], 'kernel_ns': 123,
         'contexts': {'execution': {'telemetry': '{"stages":{"compile":42}}'}},
         'lifecycle': [{'event': 'finished'}], 'end_to_end_ns': 456,
         'stage_timeline': [{'state': 'failed', 'worker_pid': 123,
                             'lease': {'device_uuid': 'npu-0'}, 'started': 1, 'finished': 2}],
         'plog_errors': ['[ERROR] RUNTIME(123,worker): aicpu execute failed']}
    before = native_runtime_failure(d, 'af-mlir')
    assert before == ('runtime_fail', 'aicpu', 'npu_runtime')
    saved = json.loads(compact_timing_detail(canonical_json(d)))
    assert native_runtime_failure(saved, 'af-mlir') == before
    assert saved['kernel_ns'] == 123 and saved['plog_errors'] == d['plog_errors']
    assert 'telemetry' not in saved['contexts']['execution']
    assert 'lifecycle' not in saved and 'end_to_end_ns' not in saved
    assert 'started' not in saved['stage_timeline'][0]
    assert compact_timing_detail(canonical_json(saved)) == canonical_json(saved)


def test_failed_upload_does_not_retain_display_timing_in_raw(env):
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('failed-timing-001', status='runtime_fail',
        detail={'contexts': {'execution': {'telemetry': '{"stages":{"run":10}}'}},
                'stage_timeline': [{'state': 'failed', 'worker_pid': 7, 'started': 1,
                                    'lease': {'device_uuid': 'npu'}}]}, log='failure evidence')]))
    row = store.reader().execute('SELECT * FROM executions').fetchone()
    assert row['raw_upload_content_id'] is None
    saved = json.loads(get_content(store.reader(), row['detail_content_id']))
    assert saved['stage_timeline'][0]['worker_pid'] == 7
    assert 'started' not in saved['stage_timeline'][0]
    assert get_content(store.reader(), row['log_content_id']) == b'failure evidence'
