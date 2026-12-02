"""Upload completed window aggregates; raw fact delivery has a separate contract."""
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path


def pending(database, limit=10):
    database = Path(database)
    if not database.exists():
        return []
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'stage_window_aggregates_v1' not in tables:
            return []
        acknowledged = 'window_aggregate_ack_v1' in tables
        query = 'SELECT a.window_id,a.payload FROM stage_window_aggregates_v1 a'
        if acknowledged:
            query += ' LEFT JOIN window_aggregate_ack_v1 k ON k.window_id=a.window_id AND k.payload=a.payload WHERE k.window_id IS NULL'
        query += ' ORDER BY a.rowid LIMIT ?'
        result = []
        for identity, payload in db.execute(query, (limit,)):
            rows = json.loads(payload)
            item = dict(window_id=identity, rows=rows)
            if len(json.dumps(result + [item]).encode()) > 400 * 1024:
                break
            result.append(item)
        return result


def acknowledge(database, sent, accepted):
    """Only acknowledge the exact aggregate sent and explicitly accepted.

    Never advance fact_ack_v1 or discard stage/lifecycle outbox entries: the
    heartbeat endpoint accepts aggregates, not those raw observations.
    """
    accepted = set(accepted)
    with closing(sqlite3.connect(database, timeout=30)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS window_aggregate_ack_v1(window_id TEXT PRIMARY KEY,payload TEXT NOT NULL,at REAL NOT NULL)')
        for item in sent:
            identity = item['window_id']
            if identity not in accepted:
                continue
            row = db.execute('SELECT payload FROM stage_window_aggregates_v1 WHERE window_id=?', (identity,)).fetchone()
            if row is None or json.loads(row[0]) != item['rows']:
                continue
            db.execute('INSERT OR REPLACE INTO window_aggregate_ack_v1 VALUES (?,?,?)', (identity, row[0], time.time()))
            # Only the window envelope is superseded by the accepted aggregate.
            db.execute("DELETE FROM fact_outbox_v1 WHERE kind='window' AND identity=?", (identity,))
