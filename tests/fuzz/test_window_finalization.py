"""Window rollover must not recalculate historical execution statistics."""
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

from autofusex.execution.reporting.efficiency import statistics
from autofusex.execution.storage import ResultRepository, stage_facts
from test_fuzz_shape_cases import record


def test_finalize_only_current_window_preserves_aggregate(tmp_path, monkeypatch):
    database = tmp_path / 'results.sqlite'
    identity = ResultRepository(database).save(record('af-mlir', ['pass', 'error']))
    start = dict(domain='test', monotonic_ns=0, wall_time='start')
    end = dict(domain='test', monotonic_ns=1000, wall_time='end')
    window = dict(start=start, finished=end, devices=[], cpu_tokens=8)
    with closing(sqlite3.connect(database)) as conn, conn:
        stage_facts.initialize(conn)
        for name in ('history', 'current'):
            conn.execute('INSERT INTO stage_windows_v1 VALUES (?,?)',
                         (name, json.dumps(window)))
        conn.execute('INSERT INTO stage_attempts_v1 VALUES (?,?,?)',
                     (identity, 'case', 'current'))
        conn.execute('INSERT INTO stage_facts_v1 VALUES (?,?,?,?,?,?)',
                     ('stage', 'current', 'case', None, identity,
                      json.dumps(dict(kind='record', retry_index=0))))
        expected = statistics(conn, window_id='current')
        assert expected and sum(row['completed'] for row in expected) == 2

    # Observe the real query path, not a mocked statistics implementation.
    decoded_windows = []
    original_loads = json.loads

    def loads(payload, *args, **kwargs):
        if isinstance(payload, str) and payload == json.dumps(window):
            decoded_windows.append('history')
        return original_loads(payload, *args, **kwargs)

    monkeypatch.setattr(json, 'loads', loads)
    monkeypatch.setattr(stage_facts, 'stamp', lambda: end)
    stage_facts.finish_window(database, 'current', start,
                            SimpleNamespace(cpu_capacity=8, devices=[]))
    assert not decoded_windows, 'finalizing current decoded an unrelated historical window'
    with closing(sqlite3.connect(database)) as conn:
        actual = original_loads(conn.execute(
            'SELECT payload FROM stage_window_aggregates_v1 WHERE window_id=?',
            ('current',)).fetchone()[0])
    assert actual == expected
