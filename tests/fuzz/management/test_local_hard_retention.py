"""Seven-day expiry uses private synthetic installations only."""
from contextlib import closing
from datetime import datetime, timezone
import os
import fcntl
import json
import os
import sqlite3
import time

from autofusex.client.store import Store
from autofusex.client.local_hard_retention import sweep
from autofusex.execution.storage import ResultRepository

NOW = time.time()
OLD = NOW - 8 * 86400


def result(store, old=True):
    path = store.home / 'results' / 'results.sqlite'
    repo = ResultRepository(path)
    identity = repo.save(dict(seed='14615016373650978276328604632813839116929039597610',
        workload_id='a'*64, oracle_id='ref/1', backend='cpu', status='ok', shape_results=[]))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('UPDATE attempts SET created_at=? WHERE id=?',
                   (datetime.fromtimestamp(OLD if old else NOW, timezone.utc).isoformat(), identity))
    return path, identity


def run(store, state='completed', origin=OLD):
    directory = store.home / 'runs' / 'run'; directory.mkdir(parents=True)
    (directory / 'spec.json').write_text('{}')
    (directory / 'data').write_text('private')
    with store.connect() as db:
        db.execute('INSERT INTO runs VALUES (?,?,?,?,?)', ('run','{}',state,12345,json.dumps({'ended_at':origin}) if origin else '{}'))
    if origin is not None:
        op = store.submit('task.submit', {}, 'submit')
        store.state(op['id'], 'succeeded', {'run_id':'run'})
        with store.connect() as db:
            db.execute('UPDATE operations SET created=?', (origin,))
    for entry in directory.iterdir():
        os.utime(entry, (OLD, OLD))
    return directory


def test_unuploaded_results_expire_using_creation_and_rowid_stays_above_cursor(tmp_path):
    store = Store(tmp_path)
    path, identity = result(store)
    with closing(sqlite3.connect(path)) as db:
        maximum = db.execute('SELECT max(rowid) FROM attempts').fetchone()[0]
    report = {}; sweep(store, NOW, report)
    assert report['hard_expiry_results_removed'] == 1
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0] == 0
        assert db.execute('SELECT count(*) FROM lifecycle_v1').fetchone()[0] == 0
    _, fresh = result(store, old=False)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT rowid FROM attempts WHERE id=?', (fresh,)).fetchone()[0] > maximum
    sweep(store, NOW, {})
    assert ResultRepository(path).detail(fresh)


def test_hard_expiry_runs_when_regular_ttl_disabled_preserves_config_identity_shared(tmp_path):
    from autofusex.client.cleanup import sweep as cleanup
    store = Store(tmp_path)
    directory = run(store)
    (tmp_path/'task.json').write_text(json.dumps({'cleanup':{'runs_days':0,'debug_days':0}}))
    (tmp_path/'client.json').write_text('identity')
    shared = tmp_path/'retest'/'shared'; shared.mkdir(parents=True)
    (shared/'sentinel').write_text('shared')
    report = cleanup(store, NOW)
    assert report['state'] == 'ok'
    assert not directory.exists()
    assert (tmp_path/'client.json').read_text() == 'identity'
    assert (shared/'sentinel').read_text() == 'shared'
    assert (tmp_path/'task.json').exists()


def test_long_running_campaign_is_not_stopped_or_removed(tmp_path):
    store = Store(tmp_path)
    directory = run(store, state='running')
    with (tmp_path/'managed-task.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sweep(store, NOW, {})
    sweep(store, NOW, {})
    assert (directory/'data').exists()
    assert not (directory/'control.json').exists()
    with store.connect() as db:
        assert db.execute('SELECT state FROM runs').fetchone()[0] == 'running'


def test_missing_end_and_recent_outputs_protect_directory(tmp_path):
    store = Store(tmp_path)
    directory = run(store, origin=None)
    sweep(store, NOW, {})
    assert directory.exists()
    with store.connect() as db:
        db.execute('UPDATE runs SET result=?', (json.dumps({'ended_at':OLD}),))
    (directory/'data').write_text('recent')
    sweep(store, NOW, {})
    assert directory.exists()


def test_bounded_detach_cleanup_resumes(tmp_path, monkeypatch):
    import autofusex.client.local_hard_retention as module
    store = Store(tmp_path)
    directory = run(store)
    for i in range(8):
        path = directory/str(i)
        path.write_text('data')
        os.utime(path, (OLD, OLD))
    monkeypatch.setattr(module, 'FILE_LIMIT', 3)
    report = {}; sweep(store, NOW, report)
    assert report['hard_expiry_files_removed'] <= 3
    assert report['migration_pending']
    for _ in range(8):
        sweep(store, NOW, {})
    assert not (tmp_path/'runs'/'.hard-expiry-run').exists()


def test_bounded_upload_history_preserves_progress(tmp_path):
    store = Store(tmp_path)
    result(store)
    path = tmp_path/'sync'/'platform-sync.sqlite'; path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript('CREATE TABLE rejected(attempt_id TEXT, reason TEXT, at INTEGER); CREATE TABLE sent_windows(window_id TEXT, at INTEGER); CREATE TABLE progress(key TEXT, value INTEGER);')
        db.executemany('INSERT INTO rejected VALUES (?,NULL,?)', [(str(i), OLD) for i in range(300)])
        db.execute("INSERT INTO progress VALUES ('fuzz:cursor',999)")
        db.execute("INSERT INTO sent_windows VALUES ('fresh',?)", (NOW,))
    sweep(store, NOW, {})
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM rejected').fetchone()[0] == 44
        assert db.execute('SELECT value FROM progress').fetchone()[0] == 999
        assert db.execute('SELECT count(*) FROM sent_windows').fetchone()[0] == 1


def test_symlink_result_database_is_never_followed(tmp_path):
    store = Store(tmp_path/'home')
    external = Store(tmp_path/'external')
    path, identity = result(external)
    (store.home/'results').mkdir()
    (store.home/'results'/'results.sqlite').symlink_to(path)
    sweep(store, NOW, {})
    assert ResultRepository(path).detail(identity)


def test_run_results_expire_by_record_age_not_campaign_age(tmp_path):
    store = Store(tmp_path)
    directory = run(store)
    path, old = result(store)
    _, fresh = result(store, old=False)
    path.rename(directory/'results.sqlite')
    sweep(store, NOW, {})
    assert directory.exists()
    with closing(sqlite3.connect(directory/'results.sqlite')) as db:
        assert db.execute('SELECT id FROM attempts').fetchall() == [(fresh,)]


def test_queue_owner_defers_result_pruning(tmp_path):
    import sys
    store = Store(tmp_path)
    path, identity = result(store)
    queue = tmp_path/'tasks'/'tasks.sqlite'; queue.parent.mkdir(); queue.touch()
    lockpath = queue.with_name(queue.name+'.owner.lock') if sys.platform == 'darwin' else queue
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = {}; sweep(store, NOW, report)
        assert report['lock_busy'] == 1
        assert ResultRepository(path).detail(identity)
    sweep(store, NOW, {})
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0] == 0


def test_result_batch_bound_resumes(tmp_path, monkeypatch):
    import autofusex.client.local_hard_retention as module
    store = Store(tmp_path)
    path, _ = result(store)
    result(store); result(store)
    monkeypatch.setattr(module, 'ROW_LIMIT', 2)
    report = {}; sweep(store, NOW, report)
    assert report['hard_expiry_results_removed'] == 2
    assert report['migration_pending']
    sweep(store, NOW, {})
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM attempts').fetchone()[0] == 0
