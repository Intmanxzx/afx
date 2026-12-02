"""Shared retention never treats result/outbox presence as delivery proof."""
import json
import os
import sqlite3
import time

import pytest

from autofusex.client.cleanup import sweep
from autofusex.client.store import Store
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger

NOW = time.time()


def setup(tmp_path, state='completed', delivered=True):
    store = Store(tmp_path)
    ledger = TaskLedger(tmp_path / 'retest/shared/tasks.sqlite')
    identity = ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu', 'cpu'), EvaluationConfig())
    if state != 'pending':
        task = ledger.claim(identity)
        if state == 'completed':
            ledger.complete(identity, task['claim'])
        elif state == 'interrupted':
            ledger.interrupt(identity, task['claim'])
    record = tmp_path / 'retest/task-1.json'
    record.write_text(json.dumps(dict(delivered=delivered, queue=str(ledger.path),
                                     database=str(ledger.path.parent / 'results.sqlite'), task_ids=[identity])))
    os.utime(record, (NOW - 4*86400, NOW - 4*86400))
    return store, ledger, identity, record


def test_incremental_preserves_pending_and_all_results(tmp_path):
    store, ledger, identity, record = setup(tmp_path)
    pending = ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu', 'cpu'), EvaluationConfig())
    database, attempt = result_window(ledger, record)
    report = sweep(store, NOW)
    assert report['state'] == 'ok'
    assert report['retest_tasks_removed'] == 1
    assert not record.exists()
    assert ledger.get(pending)['state'] == 'pending'
    assert report['retest_results_removed'] == 2
    with ledger._connection() as db:
        for table in ('tasks', 'task_priority', 'task_class', 'task_admission', 'task_tries_v1'):
            column = 'id' if table == 'tasks' else 'task_id'
            assert not db.execute('SELECT 1 FROM '+table+' WHERE '+column+'=?', (identity,)).fetchone()


@pytest.mark.parametrize('state,delivered', [('pending', True), ('running', True), ('interrupted', True), ('completed', False), ('completed', 1)])
def test_incomplete_or_unacknowledged_preserved(tmp_path, state, delivered):
    store, ledger, identity, record = setup(tmp_path, state, delivered)
    sweep(store, NOW)
    assert record.exists() and ledger.get(identity)


@pytest.mark.parametrize('protection', ['claim', 'recent', 'disabled', 'owner', 'duplicate'])
def test_fences(tmp_path, protection):
    store, ledger, identity, record = setup(tmp_path)
    if protection == 'claim':
        (record.parent / 'claims.json').write_text(json.dumps(dict(tasks=[dict(task_id=1)])))
    elif protection == 'recent':
        os.utime(record, (NOW, NOW))
    elif protection == 'disabled':
        (tmp_path / 'task.json').write_text(json.dumps(dict(cleanup=dict(runs_days=0))))
    elif protection == 'duplicate':
        saved = json.loads(record.read_text()); saved['delivered'] = False
        (record.parent / 'task-2.json').write_text(json.dumps(saved))
    if protection == 'owner':
        from autofusex.execution.scheduling.ownership import own_queue
        with own_queue(ledger):
            assert sweep(store, NOW)['lock_busy'] == 1
    else:
        sweep(store, NOW)
    assert record.exists() and ledger.get(identity)


def test_bounded_and_retry_after_committed_rows(tmp_path):
    from autofusex.client.shared_retest_retention import sweep_shared
    from autofusex.client.cleanup import retest_access
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger, record)
    saved = json.loads(record.read_text())
    report = dict(retest_receipts_removed=0, bytes_removed=0)
    with retest_access(tmp_path, exclusive=True):
        sweep_shared(record.parent, [(record, saved, True)], report, task_limit=0, cutoff=NOW-2*86400)
        assert record.exists() and ledger.get(identity)
        sweep_shared(record.parent, [(record, saved, True)], report, cutoff=NOW-2*86400)
    assert not record.exists()
    assert report['retest_tasks_removed'] == 1


def test_transaction_failure_keeps_receipt_and_metadata(tmp_path):
    store, ledger, identity, record = setup(tmp_path)
    result_window(ledger, record)
    with ledger._connection() as db:
        db.execute("CREATE TRIGGER prevent_delete BEFORE DELETE ON tasks BEGIN SELECT RAISE(ABORT, 'injected'); END")
    report = sweep(store, NOW)
    assert report['artifacts_skipped'] == 1
    assert record.exists() and ledger.get(identity)
    with ledger._connection() as db:
        assert db.execute('SELECT 1 FROM task_priority WHERE task_id=?', (identity,)).fetchone()


def test_malformed_other_receipt_fails_closed(tmp_path):
    store, ledger, identity, record = setup(tmp_path)
    (record.parent / 'task-2.json').write_text('{broken')
    assert sweep(store, NOW)['state'] == 'error'
    assert record.exists() and ledger.get(identity)


def test_unknown_task_metadata_defers(tmp_path):
    store, ledger, identity, record = setup(tmp_path)
    with ledger._connection() as db:
        db.execute('CREATE TABLE future_metadata(task_id TEXT)')
    sweep(store, NOW)
    assert record.exists() and ledger.get(identity)


def result_window(ledger, record):
    from autofusex.execution.storage.repository import _initialize
    from autofusex.execution.storage.stage_facts import initialize
    from datetime import datetime, timezone
    saved = json.loads(record.read_text())
    attempt = ledger.get(saved['task_ids'][0])['attempt_id']
    database = ledger.path.parent / 'results.sqlite'
    with sqlite3.connect(database) as db:
        _initialize(db)
        initialize(db)
        db.execute('CREATE TABLE window_aggregate_ack_v1(window_id TEXT PRIMARY KEY,payload TEXT,at REAL)')
        for identity, diagnostics in [(attempt, {'baseline_exec_uuid':'aux'}), ('aux', {})]:
            for kind in ('execution', 'environment', 'evaluation'):
                db.execute('INSERT INTO contexts VALUES (?,?,?)', (identity+kind, kind, json.dumps(dict(diagnostics=json.dumps(diagnostics))) if kind=='execution' else '{}'))
            db.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       (identity,'seed','workload','oracle','cpu','ok','old',identity+'execution',identity+'evaluation',identity+'environment',0,None,None,'hash'))
            db.execute('INSERT INTO stage_attempts_v1 VALUES (?,?,?)', (identity,'case','window'))
        finished = datetime.fromtimestamp(NOW-4*86400, timezone.utc).isoformat()
        db.execute('INSERT INTO stage_windows_v1 VALUES (?,?)', ('window', json.dumps(dict(finished=dict(wall_time=finished)))))
        db.execute("INSERT INTO stage_window_aggregates_v1 VALUES ('window','[]')")
        db.execute("INSERT INTO window_aggregate_ack_v1 VALUES ('window','[]',0)")
    saved['delivered_exec_uuids'] = [attempt,'aux']
    record.write_text(json.dumps(saved)); os.utime(record,(NOW-4*86400,)*2)
    return database, attempt


def test_complete_window_prunes_targets_aux_and_receipt(tmp_path):
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger, record)
    report = sweep(store, NOW)
    assert report['state'] == 'ok'
    assert report['retest_results_removed'] == 2
    assert report['retest_windows_removed'] == 1
    assert not record.exists()
    with sqlite3.connect(database) as db:
        for table in ('attempts','contexts','stage_attempts_v1','stage_windows_v1','stage_window_aggregates_v1','window_aggregate_ack_v1'):
            assert db.execute('SELECT count(*) FROM '+table).fetchone()[0] == 0
        assert db.execute('PRAGMA foreign_key_check').fetchall() == []


@pytest.mark.parametrize('block', ['legacy','aux_ack','changed_ack','unfinished','recent','claim','active','cross_window','external_reference','unknown_table'])
def test_whole_window_protection(tmp_path, block):
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger, record)
    saved = json.loads(record.read_text())
    if block == 'legacy':
        del saved['delivered_exec_uuids']
    if block == 'aux_ack':
        saved['delivered_exec_uuids'] = [attempt]
    record.write_text(json.dumps(saved)); os.utime(record,(NOW-4*86400,)*2)
    with sqlite3.connect(database) as db:
        if block == 'changed_ack': db.execute("UPDATE window_aggregate_ack_v1 SET payload='[1]'")
        if block == 'unfinished': db.execute("UPDATE stage_windows_v1 SET payload='{}'")
        if block == 'recent':
            from datetime import datetime, timezone
            db.execute('UPDATE stage_windows_v1 SET payload=?',(json.dumps(dict(finished=dict(wall_time=datetime.fromtimestamp(NOW,timezone.utc).isoformat()))),))
        if block == 'cross_window': db.execute("UPDATE stage_attempts_v1 SET window_id='other' WHERE attempt_id='aux'")
        if block == 'external_reference':
            db.execute("INSERT INTO contexts VALUES ('external','execution',?)", (json.dumps(dict(diagnostics=json.dumps(dict(baseline_exec_uuid='aux')))),))
            db.execute("INSERT INTO attempts SELECT 'external',seed,workload_id,oracle_id,backend,status,created_at,'external',evaluation_id,environment_id,prepare_ns,error_stage,error_summary,result_hash FROM attempts WHERE id='aux'")
        if block == 'unknown_table': db.execute('CREATE TABLE future_extension(attempt_id TEXT)')
    if block == 'claim': (record.parent/'claims.json').write_text(json.dumps(dict(tasks=[dict(task_id=1)])))
    if block == 'active':
        with ledger._connection() as db: db.execute("UPDATE tasks SET state='running',claim='live'")
    report = sweep(store,NOW)
    assert record.exists() and ledger.get(identity)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT 1 FROM attempts WHERE id=?',(attempt,)).fetchone()
        assert db.execute("SELECT 1 FROM attempts WHERE id='aux'").fetchone()
        assert db.execute('SELECT 1 FROM stage_windows_v1').fetchone()


def test_result_transaction_rolls_back(tmp_path):
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger, record)
    with sqlite3.connect(database) as db:
        db.execute("CREATE TRIGGER fail BEFORE DELETE ON attempts BEGIN SELECT RAISE(ABORT,'test'); END")
    assert sweep(store,NOW)['artifacts_skipped'] == 1
    assert record.exists()
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0] == 2
        assert db.execute('SELECT count(*) FROM stage_attempts_v1').fetchone()[0] == 2


def test_canonical_commit_queue_failure_retries(tmp_path):
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger, record)
    with ledger._connection() as db:
        db.execute("CREATE TRIGGER fail BEFORE DELETE ON tasks BEGIN SELECT RAISE(ABORT,'test'); END")
    sweep(store,NOW)
    assert record.exists()
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0] == 0
    with ledger._connection() as db: db.execute('DROP TRIGGER fail')
    sweep(store,NOW)
    assert not record.exists()
    sweep(store,NOW)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM shared_pruned_attempts_v1').fetchone()[0] == 0


@pytest.mark.parametrize('block', ['cross_case', 'dependency', 'stage_active', 'raw_pending', 'skipped_audit'])
def test_stage_and_pending_evidence_preserves_whole_window(tmp_path, block):
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger, record)
    with sqlite3.connect(database) as db:
        db.execute('INSERT INTO stage_facts_v1 VALUES (?,?,?,?,?,?)', ('s','window','case',None,attempt,json.dumps(dict(state='succeeded',dependencies=[]))))
        if block == 'cross_case':
            db.execute('INSERT INTO stage_facts_v1 VALUES (?,?,?,?,?,?)', ('other','other','case',None,None,json.dumps(dict(state='succeeded'))))
        if block == 'dependency':
            db.execute('INSERT INTO stage_facts_v1 VALUES (?,?,?,?,?,?)', ('other','other','other-case',None,None,json.dumps(dict(state='succeeded',dependencies=['s']))))
        if block == 'stage_active': db.execute('UPDATE stage_facts_v1 SET payload=?',(json.dumps(dict(state='running')),))
        if block == 'raw_pending': db.execute("INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES ('window','window','{}')")
        if block == 'skipped_audit': db.execute("INSERT INTO skipped_cases_v1 VALUES ('skip','window','seed','reason','{}')")
    # Exercise retention before the separate migration retires raw envelopes.
    from autofusex.client.retention_artifacts import sweep_artifacts
    sweep_artifacts(store,2,NOW,dict(bytes_removed=0,retest_receipts_removed=0,retest_queues_removed=0,artifacts_skipped=0,lock_busy=0))
    assert record.exists()
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0] == 2


def test_window_exceeding_batch_limit_is_not_partially_deleted(tmp_path):
    from autofusex.client.shared_retest_retention import sweep_shared
    from autofusex.client.cleanup import retest_access
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger,record)
    report = dict(bytes_removed=0,retest_receipts_removed=0)
    records = [(record,json.loads(record.read_text()),True)]
    with retest_access(tmp_path,exclusive=True):
        sweep_shared(record.parent,records,report,task_limit=1,cutoff=NOW-2*86400)
    assert record.exists()
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0] == 2
    assert sweep(store,NOW)['retest_results_removed'] == 2


def hard_fixture(tmp_path, days=8):
    from datetime import datetime, timezone
    store, ledger, identity, record = setup(tmp_path)
    database, attempt = result_window(ledger,record)
    old = datetime.fromtimestamp(NOW-days*86400,timezone.utc).isoformat()
    with sqlite3.connect(database) as db:
        db.execute('UPDATE attempts SET created_at=?',(old,))
        db.execute('UPDATE stage_windows_v1 SET payload=?',(json.dumps(dict(finished=dict(wall_time=old))),))
        db.execute('DROP TABLE window_aggregate_ack_v1')
    saved=json.loads(record.read_text());saved.pop('delivered_exec_uuids');saved.update(delivered=False,lease_id='lease',created_at=NOW)
    record.write_text(json.dumps(saved))
    (tmp_path/'task.json').write_text(json.dumps(dict(cleanup=dict(runs_days=0))))
    return store,ledger,identity,record,database,attempt


def test_hard_expiry_without_proof_or_ack_recent_receipt_disabled_policy(tmp_path):
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path)
    (record.parent/'claims.json').write_text(json.dumps(dict(tasks=[dict(task_id=1,lease_id='lease',claimed_at=NOW-8*86400,case_source='nnsmith',large_payload='x'*100)])))
    report=sweep(store,NOW)
    assert report['state']=='ok'
    assert report['retest_hard_results_removed']==2
    assert report['migration_pending']
    assert not record.exists()
    claim=json.loads((record.parent/'claims.json').read_text())['tasks'][0]
    assert claim['expired'] and 'large_payload' not in claim
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0]==0
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='window_aggregate_ack_v1'").fetchone()
        assert db.execute('SELECT count(*) FROM shared_hard_tasks_v1').fetchone()[0]==0


@pytest.mark.parametrize('guard',['young','active','owner','recent_reference','unknown_time'])
def test_hard_expiry_preserves_needed_data(tmp_path,guard):
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path,6 if guard=='young' else 8)
    if guard=='active':
        with ledger._connection() as db: db.execute("UPDATE tasks SET state='running',claim='active'")
    if guard=='recent_reference':
        with sqlite3.connect(database) as db:
            db.execute("INSERT INTO contexts VALUES ('ref','execution',?)",(json.dumps(dict(diagnostics=json.dumps(dict(baseline_exec_uuid=attempt)))),))
            db.execute("INSERT INTO attempts SELECT 'recent',seed,workload_id,oracle_id,backend,status,created_at,'ref',evaluation_id,environment_id,prepare_ns,error_stage,error_summary,result_hash FROM attempts WHERE id=?",(attempt,))
            from datetime import datetime, timezone
            db.execute("UPDATE attempts SET created_at=? WHERE id='recent'",(datetime.fromtimestamp(NOW,timezone.utc).isoformat(),))
    if guard=='unknown_time':
        with sqlite3.connect(database) as db: db.execute("UPDATE attempts SET created_at='unknown'")
    if guard=='owner':
        from autofusex.execution.scheduling.ownership import own_queue
        with own_queue(ledger): sweep(store,NOW)
    else: sweep(store,NOW)
    if guard=='recent_reference':
        assert not record.exists()
        with sqlite3.connect(database) as db:
            assert not db.execute('SELECT 1 FROM attempts WHERE id=?',(attempt,)).fetchone()
            assert db.execute('SELECT reason FROM retention_expired_attempts_v1 WHERE attempt_id=?',(attempt,)).fetchone()[0]=='local_retention_expired'
            assert db.execute("SELECT 1 FROM attempts WHERE id='recent'").fetchone()
        return
    assert record.exists()
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT 1 FROM attempts WHERE id=?',(attempt,)).fetchone()


def test_hard_batch_and_rowid_highwater(tmp_path):
    from autofusex.client.shared_retest_retention import sweep_shared
    from autofusex.client.cleanup import retest_access
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path)
    report=dict(bytes_removed=0,retest_receipts_removed=0)
    with retest_access(tmp_path,exclusive=True):
        sweep_shared(record.parent,[(record,json.loads(record.read_text()),False)],report,now=NOW,task_limit=1)
    assert report['migration_pending']
    sweep(store,NOW)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0]==0
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='retention_rowid_v1'").fetchone()


def test_independent_hard_expiry_uses_same_row_cleanup(tmp_path):
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path)
    directory=ledger.path.parent
    moved=directory.with_name('group-old');directory.rename(moved)
    saved=json.loads(record.read_text());saved['queue']=str(moved/'tasks.sqlite');saved['database']=str(moved/'results.sqlite')
    record.write_text(json.dumps(saved))
    report=sweep(store,NOW)
    assert report['retest_hard_results_removed']==2
    assert not record.exists() and moved.exists()
    with sqlite3.connect(moved/'results.sqlite') as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0]==0


def test_old_cross_window_reference_reclaimed_in_safe_order(tmp_path):
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path)
    with sqlite3.connect(database) as db:
        payload=db.execute('SELECT payload FROM stage_windows_v1').fetchone()[0]
        db.execute("INSERT INTO stage_windows_v1 VALUES ('aux-window',?)",(payload,))
        db.execute("UPDATE stage_attempts_v1 SET window_id='aux-window' WHERE attempt_id='aux'")
    for _ in range(2): sweep(store,NOW)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0]==0
        assert db.execute('SELECT count(*) FROM stage_windows_v1').fetchone()[0]==0


def test_hard_oversized_window_makes_bounded_progress(tmp_path):
    from autofusex.client.shared_retest_retention import sweep_shared
    from autofusex.client.cleanup import retest_access
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path)
    records=[(record,json.loads(record.read_text()),False)]
    report=dict(bytes_removed=0,retest_receipts_removed=0)
    with retest_access(tmp_path,exclusive=True):
        sweep_shared(record.parent,records,report,now=NOW,task_limit=1)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0]==1
        assert db.execute('SELECT count(*) FROM stage_windows_v1').fetchone()[0]==1
    assert report['migration_pending']
    sweep(store,NOW)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0]==0
        assert db.execute('SELECT count(*) FROM stage_windows_v1').fetchone()[0]==0


def test_hard_old_only_cyclic_references_do_not_block(tmp_path):
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path)
    with sqlite3.connect(database) as db:
        payload=db.execute('SELECT payload FROM stage_windows_v1').fetchone()[0]
        db.execute("INSERT INTO stage_windows_v1 VALUES ('aux-window',?)",(payload,))
        db.execute("UPDATE stage_attempts_v1 SET window_id='aux-window' WHERE attempt_id='aux'")
        db.execute("UPDATE contexts SET payload=? WHERE id='auxexecution'",(json.dumps(dict(diagnostics=json.dumps(dict(baseline_exec_uuid=attempt)))),))
    sweep(store,NOW)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0]==0


@pytest.mark.parametrize('finished',[True,False])
def test_hard_mixed_window_expires_by_attempt_age(tmp_path,finished):
    from datetime import datetime,timezone
    store,ledger,identity,record,database,attempt=hard_fixture(tmp_path)
    recent=datetime.fromtimestamp(NOW-86400,timezone.utc).isoformat()
    with sqlite3.connect(database) as db:
        db.execute("UPDATE attempts SET created_at=? WHERE id='aux'",(recent,))
        db.execute('UPDATE stage_windows_v1 SET payload=?',(json.dumps(dict(finished=dict(wall_time=recent) if finished else None)),))
        db.execute("INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES ('window','window','{}')")
    report=sweep(store,NOW)
    assert report['retest_hard_results_removed']==1
    with sqlite3.connect(database) as db:
        assert not db.execute('SELECT 1 FROM attempts WHERE id=?',(attempt,)).fetchone()
        assert db.execute("SELECT 1 FROM attempts WHERE id='aux'").fetchone()
        assert db.execute("SELECT 1 FROM stage_attempts_v1 WHERE attempt_id='aux'").fetchone()
        assert db.execute('SELECT 1 FROM stage_windows_v1').fetchone()
        assert db.execute('SELECT 1 FROM stage_window_aggregates_v1').fetchone()
