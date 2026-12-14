"""Retention tests use private synthetic trees, never an installation's data."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import time
from zoneinfo import ZoneInfo

import pytest
from autofusex.client.cleanup import sweep, access, debug_worker
from autofusex.client.store import Store

NOW = time.time()
OLD = NOW - 4 * 86400
SHANGHAI = ZoneInfo('Asia/Shanghai')


@pytest.mark.parametrize(('now','expected'), [
    (datetime(2026,12,14,11,59,59,tzinfo=SHANGHAI), datetime(2026,12,14,12,tzinfo=SHANGHAI)),
    (datetime(2026,12,14,12,tzinfo=SHANGHAI), datetime(2026,12,15,12,tzinfo=SHANGHAI)),
    (datetime(2026,12,14,13,tzinfo=SHANGHAI), datetime(2026,12,15,12,tzinfo=SHANGHAI)),
])
def test_next_cleanup_is_beijing_noon(now,expected):
    from autofusex.client.daemon import _next_cleanup_noon
    result=datetime.fromtimestamp(_next_cleanup_noon(now.timestamp()),SHANGHAI)
    assert result == expected


def age(root, timestamp=OLD):
    for base, dirs, files in os.walk(root, topdown=False):
        for name in files + dirs:
            path = Path(base) / name
            if not path.is_symlink(): os.utime(path, (timestamp,timestamp))
    os.utime(root,(timestamp,timestamp))


def run(store, identity='one', state='completed', upload=False):
    directory=store.home/'runs'/identity;directory.mkdir(parents=True)
    (directory/'execution.log').write_text('log')
    spec=dict(spec=dict(kind='fuzz_task',results=dict(upload=upload)))
    with sqlite3.connect(directory/'results.sqlite') as db:
        db.execute('CREATE TABLE attempts(id TEXT,seed TEXT)')
        db.execute("INSERT INTO attempts VALUES ('attempt','seed')")
    with store.connect() as db:
        db.execute('INSERT INTO runs VALUES (?,?,?,?,?)',(identity,json.dumps(spec),state,None,json.dumps(dict(state=state,ended_at=OLD))))
    age(directory)
    return directory


def test_expired_run_preserves_history_and_count(tmp_path):
    store=Store(tmp_path);directory=run(store)
    result=sweep(store,NOW)
    assert result['runs_removed']==1 and result['bytes_removed']>0
    assert not directory.exists()
    with store.connect() as db: row=db.execute('SELECT * FROM runs').fetchone()
    summary=json.loads(row['result'])
    assert row['state']=='completed' and summary['result_count']==1
    assert summary['cleanup']['state']=='cleaned'


@pytest.mark.parametrize('state',['running','preparing','paused','draining','interrupted','needs_attention'])
def test_resumable_states_never_deleted(tmp_path,state):
    store=Store(tmp_path);directory=run(store,state=state)
    sweep(store,NOW)
    assert directory.exists()


def test_newest_file_and_end_time_protect_run(tmp_path):
    store=Store(tmp_path);directory=run(store)
    # Background uploader bookkeeping must not extend retention.
    (directory/'execution.log').touch()
    with store.connect() as db:
        db.execute('UPDATE runs SET result=?',(json.dumps(dict(ended_at=NOW)),))
    sweep(store,NOW);assert directory.exists()


def test_zero_disabled_invalid_fails_closed_and_independent_days(tmp_path):
    store=Store(tmp_path);directory=run(store)
    debug=store.home/'debug'/'autofuse_compile'/'old.txt';debug.parent.mkdir(parents=True);debug.write_text('dump');age(debug.parent)
    config=store.home/'task.json'
    config.write_text(json.dumps(dict(cleanup=dict(debug_days=0,runs_days=5))))
    sweep(store,NOW);assert directory.exists() and debug.exists()
    config.write_text(json.dumps(dict(cleanup=dict(debug_days=-1,runs_days=1))))
    assert sweep(store,NOW)['state']=='error';assert directory.exists()
    config.write_text(json.dumps(dict(cleanup=dict(debug_days=1,runs_days=0))))
    sweep(store,NOW);assert directory.exists() and not debug.exists()


def test_pending_and_rejected_uploads(tmp_path):
    store=Store(tmp_path);directory=run(store,upload=True)
    sweep(store,NOW);assert directory.exists()
    from autofusex.client.platform_transport import State
    state=State(directory/'upload.sqlite');state.set('fuzz:cursor',0);state.conn.close();age(directory)
    sweep(store,NOW);assert directory.exists()
    state=State(directory/'upload.sqlite');state.set('fuzz:cursor',1)
    state.conn.execute("INSERT INTO rejected VALUES ('attempt','map: failed',0)");state.conn.close();age(directory)
    sweep(store,NOW);assert directory.exists()
    state=State(directory/'upload.sqlite');state.conn.execute("UPDATE rejected SET reason='environment: unsupported'");state.conn.close();age(directory)
    sweep(store,NOW);assert not directory.exists()


def test_deferred_case_counts_as_pending_and_prevents_cleanup(tmp_path):
    from autofusex.client.platform_transport import State
    from autofusex.client.platform_sync import pending_uploads
    store=Store(tmp_path);directory=run(store,upload=True)
    state=State(directory/'upload.sqlite');state.set('fuzz:cursor',1)
    state.conn.execute("INSERT INTO deferred_uploads VALUES ('fuzz','attempt',?)",(NOW,))
    assert pending_uploads(store) == 1
    age(directory)
    sweep(store,NOW);assert directory.exists()
    state.conn.execute('DELETE FROM deferred_uploads')
    state.conn.close()
    assert pending_uploads(store) == 0
    age(directory)
    sweep(store,NOW);assert not directory.exists()


@pytest.mark.parametrize('reference',['upgrade','retest','source'])
def test_unfinished_delivery_and_upgrade_references(tmp_path,reference):
    store=Store(tmp_path);directory=run(store)
    if reference=='upgrade':store.put('client_switch',dict(state='stage_failed',old_runs=['one']))
    elif reference=='retest':
        records=store.home/'retest';records.mkdir()
        (records/'task-1.json').write_text(json.dumps(dict(queue=str(directory/'tasks.sqlite'),database=str(directory/'results.sqlite'))))
    else:
        op=store.submit('task.submit',{},'source');store.state(op['id'],'succeeded',dict(run_id='one'))
        store.put('source_job',dict(operation_id=op['id']))
    sweep(store,NOW);assert directory.exists()


def test_shared_reader_and_live_queue_protect_run(tmp_path):
    store=Store(tmp_path);directory=run(store)
    with access(store.home):
        sweep(store,NOW);assert directory.exists()
    queue=directory/'tasks.sqlite';queue.touch();age(directory)
    lockpath=Path(str(queue)+'.owner.lock') if __import__('sys').platform=='darwin' else queue
    with lockpath.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        sweep(store,NOW);assert directory.exists()


def test_active_debug_lease_and_symlink_safety(tmp_path):
    store=Store(tmp_path/'home');directory,lease=debug_worker(store.home)
    (directory/'dump.txt').write_text('active');age(directory)
    sweep(store,NOW);assert directory.exists()
    lease.close();sweep(store,NOW);assert not directory.exists()
    outside=tmp_path/'outside';outside.mkdir();(outside/'keep').write_text('safe');age(outside)
    debug=store.home/'debug'/'autofuse_compile';debug.mkdir(parents=True,exist_ok=True)
    (debug/'external').symlink_to(outside,target_is_directory=True)
    candidate=run(store);(candidate/'external').symlink_to(outside,target_is_directory=True);age(candidate)
    sweep(store,NOW)
    assert candidate.exists() and (outside/'keep').read_text()=='safe'


def test_detached_deletion_recovers_after_crash(tmp_path):
    store=Store(tmp_path);directory=run(store)
    summary=dict(result_count=1,cleanup=dict(state='deleting',at=OLD,bytes=3))
    with store.connect() as db:db.execute('UPDATE runs SET result=?',(json.dumps(summary),))
    trash=directory.with_name('.cleanup-one');directory.rename(trash)
    sweep(store,NOW)
    assert not trash.exists()
    with store.connect() as db:assert json.loads(db.execute('SELECT result FROM runs').fetchone()[0])['cleanup']['state']=='cleaned'


def test_legacy_run_gets_conservative_completion_floor(tmp_path):
    store=Store(tmp_path);directory=run(store)
    with store.connect() as db:db.execute("UPDATE runs SET result='{}'")
    sweep(store,NOW);assert directory.exists()
    sweep(store,NOW+3*86400);assert not directory.exists()


def test_worker_inherits_debug_lock_after_parent_releases(tmp_path):
    import subprocess,sys
    store=Store(tmp_path);directory,lease=debug_worker(store.home)
    (directory/'dump.txt').write_text('dump');age(directory)
    child=subprocess.Popen([sys.executable,'-c','import sys; sys.stdin.read()'],stdin=subprocess.PIPE,pass_fds=(lease.fileno(),))
    lease.close()
    try:
        sweep(store,NOW);assert directory.exists()
    finally:
        child.communicate(timeout=10)
    sweep(store,NOW);assert not directory.exists()


def test_background_sweep_keeps_ipc_responsive(tmp_path,monkeypatch):
    import threading
    from autofusex.client.daemon import Manager,request
    import autofusex.client.cleanup as cleanup
    entered=threading.Event();release=threading.Event()
    original=cleanup.sweep
    def slow(store):
        entered.set();release.wait(10)
        return original(store)
    monkeypatch.setattr(cleanup,'sweep',slow)
    manager=Manager(tmp_path)
    thread=threading.Thread(target=manager.run);thread.start()
    try:
        # Retention is scheduled for Beijing noon, never on daemon startup.
        assert not entered.wait(.5)
        started=time.monotonic()
        assert request(tmp_path,dict(action='status'))['protocol']==1
        assert time.monotonic()-started<2
        request(tmp_path,dict(action='shutdown'))
    finally:
        release.set();manager.stop.set();thread.join(10)
    assert not thread.is_alive()


def test_cleaned_results_report_retention_status(tmp_path):
    from autofusex.client.results import read
    store=Store(tmp_path);run(store)
    sweep(store,NOW)
    with store.connect() as db:row=dict(db.execute('SELECT * FROM runs').fetchone())
    row['spec']=json.loads(row['spec']);row['result']=json.loads(row['result'])
    result=read(tmp_path,row)
    assert not result['available'] and result['cleanup']['state']=='cleaned'
    assert result['items']==[]


def test_legacy_debug_is_reclaimed_under_existing_policy(tmp_path):
    store = Store(tmp_path)
    legacy = tmp_path/'autofuse_compile_debug'/'old'
    legacy.mkdir(parents=True)
    (legacy/'dump').write_text('old')
    age(legacy.parent)
    report = sweep(store, NOW)
    assert report['debug_files_removed'] == 1
    assert not (tmp_path/'autofuse_compile_debug').exists()


def test_upgrade_retention_protects_current_rollback_and_active_stage(tmp_path):
    store = Store(tmp_path)
    root = tmp_path/'update-artifacts'
    for name in ['obsolete', 'current', 'recent']:
        d = root/name/'previous';d.mkdir(parents=True);(d/'package.whl').write_text('wheel')
    age(root/'obsolete');age(root/'current')
    store.put('client_switch', dict(state='staging'))
    sweep(store, NOW)
    assert (root/'obsolete').exists()
    store.put('client_switch', dict(state='succeeded', previous=dict(wheels=str(root/'current'/'previous'))))
    report = sweep(store, NOW)
    assert report['update_artifacts_removed'] == 1
    assert (root/'current').exists() and (root/'recent').exists()


def test_retest_retention_requires_all_receipts_and_idle_queue(tmp_path):
    from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
    from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
    store = Store(tmp_path)
    root = tmp_path/'retest';root.mkdir()
    directory = root/'shared-group-test'
    ledger = TaskLedger(directory/'tasks.sqlite')
    identity = ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu','cpu'), EvaluationConfig())
    task = ledger.claim(identity);ledger.complete(identity, task['claim'])
    with sqlite3.connect(directory/'results.sqlite') as db:
        db.execute('CREATE TABLE attempts(id TEXT, execution_id TEXT)')
        db.execute('CREATE TABLE contexts(id TEXT, payload TEXT)')
        db.execute('INSERT INTO attempts VALUES (?,?)', (task['attempt_id'], 'context'))
        db.execute("INSERT INTO contexts VALUES ('context','{}')")
    for i, delivered in [(1, True), (2, False)]:
        (root/f'task-{i}.json').write_text(json.dumps(dict(delivered=delivered, delivered_exec_uuids=[task['attempt_id']], task_ids=[identity], queue=str(ledger.path), database=str(directory/'results.sqlite'))))
    age(root)
    sweep(store, NOW)
    assert directory.exists() and (root/'task-1.json').exists()
    p = root/'task-2.json';v=json.loads(p.read_text());v['delivered']=True;p.write_text(json.dumps(v));age(root)
    (root/'claims.json').write_text(json.dumps(dict(tasks=[dict(task_id=2)])))
    sweep(store, NOW);assert directory.exists()
    (root/'claims.json').write_text(json.dumps(dict(tasks=[])))
    age(directory)
    from autofusex.execution.scheduling.ownership import own_queue
    with own_queue(ledger):
        sweep(store, NOW)
        assert directory.exists() and (root/'task-1.json').exists()
    age(directory)
    report = sweep(store, NOW)
    assert report['retest_queues_removed'] == 1 and report['retest_receipts_removed'] == 2
    assert not directory.exists()


def test_global_reader_does_not_block_unrelated_artifacts(tmp_path):
    store=Store(tmp_path)
    old=tmp_path/'update-artifacts'/'obsolete';old.mkdir(parents=True)
    (old/'package.whl').write_text('wheel');age(old)
    records=tmp_path/'retest';records.mkdir()
    receipt=records/'task-1.json'
    receipt.write_text(json.dumps(dict(delivered=True,queue=str(records/'queue-old'/'tasks.sqlite'),database=str(records/'queue-old'/'results.sqlite'))))
    age(records)
    with access(tmp_path):
        report=sweep(store,NOW)
    assert report['update_artifacts_removed']==1
    assert report['retest_receipts_removed']==0
    assert not old.exists() and receipt.exists()


def test_retest_contention_retries_without_blocking_upgrade_cleanup(tmp_path):
    from autofusex.client.cleanup import retest_access, retry_delay
    store=Store(tmp_path)
    old=tmp_path/'update-artifacts'/'obsolete';old.mkdir(parents=True)
    (old/'package.whl').write_text('wheel');age(old)
    with retest_access(tmp_path):
        report=sweep(store,NOW)
    assert report['lock_busy']==1 and retry_delay(report)==30
    assert report['update_artifacts_removed']==1
    assert retry_delay(sweep(store,NOW))==3600


def test_case_log_retention_protects_writers_and_recent_files(tmp_path):
    from autofusex.client.cleanup import case_log_lease
    store = Store(tmp_path)
    old = store.home / 'cases' / 'seed' / 'old'
    active = old.with_name('active')
    recent = old.with_name('recent')
    for directory in (old, active, recent):
        with case_log_lease(directory):
            (directory / 'worker.log').write_text('crash stack')
        age(directory)
    (recent / 'worker.log').touch()
    with case_log_lease(active):
        age(active)
        result = sweep(store, NOW + 1)
        assert not old.exists()
        assert active.exists() and recent.exists()
        assert result['case_logs_removed'] == 1
        assert result['case_logs_active'] == 1
    result = sweep(store, NOW + 1)
    assert not active.exists() and recent.exists()
    assert result['case_logs_removed'] == 1


def test_case_log_cleanup_disabled_and_symlinks_preserved(tmp_path):
    from autofusex.client.cleanup import case_log_lease
    store = Store(tmp_path)
    directory = store.home / 'cases' / 'seed' / 'old'
    with case_log_lease(directory):
        (directory / 'worker.log').write_text('log')
    age(directory)
    (store.home / 'task.json').write_text(json.dumps({'cleanup': {'debug_days': 0}}))
    assert sweep(store, NOW)['case_logs_removed'] == 0
    assert directory.exists()
    (store.home / 'task.json').unlink()
    target = tmp_path / 'outside'
    target.write_text('keep')
    (directory / 'linked').symlink_to(target)
    result = sweep(store, NOW)
    assert directory.exists() and target.read_text() == 'keep'
    assert result['case_logs_skipped'] == 1


@pytest.mark.parametrize('prefix', ['queue-', 'group-', 'shared-group-'])
@pytest.mark.parametrize('proof', ['legacy', 'upload_failed', 'lease_lost', 'empty', 'partial', 'complete'])
def test_independent_retention_requires_all_result_upload_proof(tmp_path, prefix, proof):
    from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
    from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
    store = Store(tmp_path)
    root = tmp_path/'retest'
    directory = root/(prefix+'old')
    ledger = TaskLedger(directory/'tasks.sqlite')
    identity = ledger.enqueue('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu','cpu'), EvaluationConfig())
    task = ledger.claim(identity); ledger.complete(identity, task['claim'])
    with sqlite3.connect(directory/'results.sqlite') as db:
        db.execute('CREATE TABLE attempts(id TEXT, execution_id TEXT)')
        db.execute('CREATE TABLE contexts(id TEXT, payload TEXT)')
        db.executemany('INSERT INTO attempts VALUES (?,?)', [(task['attempt_id'],'target'),('aux','aux')])
        db.execute('INSERT INTO contexts VALUES (?,?)', ('target',json.dumps(dict(diagnostics=json.dumps(dict(baseline_exec_uuid='aux'))))))
        db.execute("INSERT INTO contexts VALUES ('aux','{}')")
    receipt = root/'task-1.json'
    saved = dict(delivered=True,task_ids=[identity],queue=str(ledger.path),database=str(directory/'results.sqlite'))
    if proof in ('upload_failed','lease_lost'): saved['completion_state'] = proof
    if proof == 'empty': saved['delivered_exec_uuids'] = []
    if proof == 'partial': saved['delivered_exec_uuids'] = [task['attempt_id']]
    if proof == 'complete': saved['delivered_exec_uuids'] = [task['attempt_id'],'aux']
    receipt.write_text(json.dumps(saved)); age(root)
    report = sweep(store,NOW)
    assert report['state'] == 'ok'
    assert directory.exists() == (proof != 'complete')
    assert receipt.exists() == (proof != 'complete')
    assert report['retest_queues_removed'] == (proof == 'complete')
