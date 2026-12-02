"""Retiring delivery bookkeeping preserves canonical data and real ACK state."""
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from autofusex.execution.storage import ResultRepository, stage_facts, lifecycle
from autofusex.client.window_sync import pending
from test_fuzz_shape_cases import record


def seed(database):
    identity = ResultRepository(database).save(record('af-mlir', ['pass']))
    with closing(sqlite3.connect(database)) as conn, conn:
        stage_facts.initialize(conn)
        conn.execute("INSERT INTO stage_attempts_v1 VALUES (?, 'case', 'old')", (identity,))
        conn.execute("INSERT INTO stage_facts_v1 VALUES ('stage','old','case',NULL,?,'{}')", (identity,))
        conn.execute('INSERT INTO stage_windows_v1 VALUES (?,?)', ('old', json.dumps({'finished': {'wall_time': 'done'}})))
        conn.execute("INSERT INTO stage_window_aggregates_v1 VALUES ('old','[]')")
    return identity


def canonical(conn):
    tables = ('attempts', 'shapes', 'contexts', 'lifecycle_v1', 'stage_facts_v1',
              'stage_attempts_v1', 'stage_windows_v1', 'stage_window_aggregates_v1')
    return {t: conn.execute('SELECT * FROM ' + t + ' ORDER BY rowid').fetchall() for t in tables}


def test_idle_migration_is_bounded_restartable_and_preserves_canonical_data(tmp_path):
    database = tmp_path / 'db'
    seed(database)
    with closing(sqlite3.connect(database)) as conn, conn:
        before = canonical(conn)
        conn.execute('UPDATE fact_ack_v1 SET ack=42')
        for i in range(7):
            conn.execute('INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES (?,?,?)', ('stage', str(i), '{}'))
            conn.execute('INSERT INTO fact_published_v1 VALUES (?,?)', ('stage', str(i)))
    counts = []
    for _ in range(6):
        counts.append(stage_facts.retire_raw_fact_outbox(database, batch_size=3))
        with closing(sqlite3.connect(database)) as conn:
            assert canonical(conn) == before
            assert conn.execute('SELECT ack FROM fact_ack_v1').fetchone() == (42,)
            assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='window_aggregate_ack_v1'").fetchone()
    assert counts == [3, 3, 3, 3, 2, 0]
    assert stage_facts.retire_raw_fact_outbox(database) == 0
    assert pending(database) == [{'window_id': 'old', 'rows': []}]


def test_missing_database_and_invalid_limits(tmp_path):
    database = tmp_path / 'missing'
    assert stage_facts.retire_raw_fact_outbox(database) == 0
    assert not database.exists()
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            stage_facts.retire_raw_fact_outbox(database, limit)


def test_save_and_finalize_do_not_emit_duplicate_delivery_rows(tmp_path):
    database = tmp_path / 'db'
    identity = ResultRepository(database).save(record('af-mlir', ['pass']))
    start = lifecycle.stamp()
    task = dict(attempt_id=identity, execution=json.dumps(dict(save_results=True)))
    stage = SimpleNamespace(identity='stage', attempt_id=identity, session_id=None,
                            kind=SimpleNamespace(value='record'), state='done', dependencies=[], facts={})
    case = SimpleNamespace(tasks=[task], identity='case', skip_reason=None,
                           stages={'stage': stage}, admitted=start)
    pool = SimpleNamespace(cpu_capacity=1, devices=[])
    stage_facts.save_case(database, case, {}, 'window', start, pool)
    stage_facts.finish_window(database, 'window', start, pool)
    lifecycle.append(database, identity, 'finished', start)
    lifecycle.append(database, identity, 'finished', start)
    with closing(sqlite3.connect(database)) as conn:
        for kind in ('attempt', 'stage', 'lifecycle', 'window'):
            stage_facts.publish(conn, kind, 'ignored', {})
        assert conn.execute('SELECT count(*) FROM fact_outbox_v1').fetchone() == (0,)
        assert conn.execute('SELECT count(*) FROM fact_published_v1').fetchone() == (0,)
        assert conn.execute('SELECT count(*) FROM stage_facts_v1').fetchone() == (1,)
        assert conn.execute('SELECT count(*) FROM stage_window_aggregates_v1').fetchone() == (1,)
        assert len(lifecycle.read(conn, identity)) == 2


def test_retention_ignores_remaining_legacy_rows_and_preserves_pending_aggregates(tmp_path):
    database = tmp_path / 'db'
    seed(database)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executemany("INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES ('stage',?,'{}')", [(str(i),) for i in range(600)])
        for name, finished, aggregate in [('open', None, True), ('incomplete', 'done', False), ('recent', 'done', True)]:
            conn.execute('INSERT INTO stage_windows_v1 VALUES (?,?)', (name, json.dumps({'finished': finished})))
            conn.execute('INSERT INTO stage_facts_v1 VALUES (?,?,?,NULL,NULL,?)', (name, name, name, '{}'))
            if aggregate:
                conn.execute('INSERT INTO stage_window_aggregates_v1 VALUES (?,?)', (name, '[]'))
        before = canonical(conn)
        stage_facts.retain(conn, max_windows=1)
        assert conn.execute('SELECT count(*) FROM fact_outbox_v1').fetchone()[0] > 0
        assert canonical(conn) == before
    assert {r['window_id'] for r in pending(database)} == {'old', 'open', 'recent'}


def test_retirement_does_not_require_optional_tables(tmp_path):
    database = tmp_path / 'db'
    ResultRepository(database).save(record('af-mlir', ['pass']))
    assert stage_facts.retire_raw_fact_outbox(database) == 0


@pytest.mark.parametrize('aggregate_acked', [False, True])
def test_offline_over_256_windows_preserves_undelivered_detail(tmp_path, aggregate_acked):
    database = tmp_path / 'db'
    identity = seed(database)
    repo = ResultRepository(database)
    detail = repo.detail(identity)
    assert detail['lifecycle']
    with closing(sqlite3.connect(database)) as conn, conn:
        for i in range(300):
            name = str(i)
            conn.execute('INSERT INTO stage_windows_v1 VALUES (?,?)', (name, '{"finished":"done"}'))
            conn.execute('INSERT INTO stage_window_aggregates_v1 VALUES (?,?)', (name, '[]'))
            conn.execute('INSERT INTO stage_facts_v1 VALUES (?,?,?,NULL,NULL,?)', (name, name, name, '{}'))
        if aggregate_acked:
            conn.execute('CREATE TABLE window_aggregate_ack_v1(window_id TEXT PRIMARY KEY,payload TEXT NOT NULL,at REAL NOT NULL)')
            conn.execute("INSERT INTO window_aggregate_ack_v1 VALUES ('old','[]',1)")
        before = canonical(conn)
        timeline = stage_facts.timeline(conn, identity)
        assert timeline
        stage_facts.retain(conn)
        stage_facts.retain(conn, max_windows=0)
        assert canonical(conn) == before
        assert stage_facts.timeline(conn, identity) == timeline
    assert repo.detail(identity) == detail
    assert len(pending(database, limit=400)) == (300 if aggregate_acked else 301)


def test_initialization_migration_is_bounded_and_transactional(tmp_path):
    database = tmp_path / 'db'
    seed(database)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executemany("INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES ('window',?,'{}')", [(str(i),) for i in range(300)])
        conn.execute("INSERT INTO fact_published_v1 VALUES ('window','old')")
        before = canonical(conn)
    with closing(sqlite3.connect(database)) as conn:
        conn.execute('BEGIN')
        stage_facts.initialize(conn)
        assert conn.execute('SELECT count(*) FROM fact_outbox_v1').fetchone() == (44,)
        assert conn.execute('SELECT count(*) FROM fact_published_v1').fetchone() == (1,)
        assert canonical(conn) == before
        conn.rollback()
        assert conn.execute('SELECT count(*) FROM fact_outbox_v1').fetchone() == (300,)
    # Window envelopes can disappear without accepting or losing the aggregate.
    assert stage_facts.retire_raw_fact_outbox(database, batch_size=4096) == 301
    assert pending(database) == [{'window_id': 'old', 'rows': []}]
    with closing(sqlite3.connect(database)) as conn:
        assert canonical(conn) == before
        assert conn.execute('SELECT ack FROM fact_ack_v1').fetchone() == (0,)


def test_migration_rolls_back_if_second_table_cleanup_fails(tmp_path):
    database = tmp_path / 'db'
    seed(database)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES ('stage','stage','{}')")
        conn.execute("INSERT INTO fact_published_v1 VALUES ('stage','stage')")
        conn.execute("CREATE TRIGGER prevent_delete BEFORE DELETE ON fact_published_v1 BEGIN SELECT RAISE(ABORT, 'blocked'); END")
    with pytest.raises(sqlite3.IntegrityError):
        stage_facts.retire_raw_fact_outbox(database)
    with closing(sqlite3.connect(database)) as conn:
        assert conn.execute('SELECT count(*) FROM fact_outbox_v1').fetchone() == (1,)
        assert conn.execute('SELECT count(*) FROM fact_published_v1').fetchone() == (1,)
