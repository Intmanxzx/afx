import json
import sqlite3
from contextlib import closing

from autofusex.client.window_sync import pending, acknowledge
from autofusex.execution.storage.stage_facts import initialize


def database(tmp_path, count=3):
    path = tmp_path / 'results.sqlite'
    with closing(sqlite3.connect(path)) as db, db:
        initialize(db)
        for i in range(count):
            key = str(i)
            db.execute('INSERT INTO stage_window_aggregates_v1 VALUES (?,?)', (key, json.dumps([{'completed': i}])))
            db.execute('INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES (?,?,?)', ('window', key, '{}'))
        db.execute("INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES ('stage','raw','{}')")
    return path


def test_partial_ack_retry_preserves_unaccepted_and_raw_facts(tmp_path):
    path = database(tmp_path)
    sent = pending(path)
    acknowledge(path, sent, ['1', 'unknown'])
    assert [w['window_id'] for w in pending(path)] == ['0', '2']
    acknowledge(path, sent, ['1'])
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT ack FROM fact_ack_v1').fetchone()[0] == 0
        assert db.execute('SELECT kind,identity FROM fact_outbox_v1 ORDER BY revision').fetchall() == [('window','0'),('window','2'),('stage','raw')]
    # No accepted IDs means no change; network failures never call acknowledge.
    acknowledge(path, sent, [])
    assert len(pending(path)) == 2


def test_old_backlog_does_not_fall_outside_recent_200(tmp_path):
    path = database(tmp_path, 205)
    seen = []
    while batch := pending(path):
        seen.extend(w['window_id'] for w in batch)
        acknowledge(path, batch, [w['window_id'] for w in batch])
    assert seen == [str(i) for i in range(205)]


def test_changed_payload_requires_new_acceptance(tmp_path):
    path = database(tmp_path, 1)
    sent = pending(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('UPDATE stage_window_aggregates_v1 SET payload=?', (json.dumps([{'completed': 99}]),))
    acknowledge(path, sent, ['0'])
    assert pending(path)[0]['rows'] == [{'completed': 99}]
    sent = pending(path)
    acknowledge(path, sent, ['0'])
    assert pending(path) == []


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path/'missing.sqlite'
    assert pending(path) == []
    assert not path.exists()


def test_aggregate_ack_does_not_allow_unacked_raw_retention(tmp_path):
    from autofusex.execution.storage.stage_facts import retain
    path = database(tmp_path, 1)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO stage_windows_v1 VALUES ('0','{}')")
        db.execute("INSERT INTO stage_facts_v1 VALUES ('raw','0','case',NULL,NULL,'{}')")
    sent = pending(path)
    acknowledge(path, sent, ['0'])
    with closing(sqlite3.connect(path)) as db, db:
        retain(db, max_windows=0)
        assert db.execute('SELECT count(*) FROM stage_facts_v1').fetchone()[0] == 1
