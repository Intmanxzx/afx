"""Read-only legacy outbox inventory, suitable for running on any client.

Usage: python tools/maintenance/audit_fact_outbox.py /absolute/results.sqlite
Does not open platform credentials or modify/upload any data.
"""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def audit(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'fact_outbox_v1' not in tables:
            return {'has_outbox': False}
        counts = Counter()
        windows = Counter()
        missing = Counter()
        unknown = Counter()
        bytes_total = 0
        for kind, identity, payload in db.execute('SELECT kind,identity,payload FROM fact_outbox_v1'):
            counts[kind] += 1
            bytes_total += len(payload.encode())
            value = json.loads(payload)
            window = value.get('window_id')
            if kind == 'window':
                window = identity
            elif kind == 'lifecycle':
                attempt, _, event = identity.rpartition(':')
                row = db.execute('SELECT window_id FROM stage_attempts_v1 WHERE attempt_id=?', (attempt,)).fetchone()
                window = row[0] if row else None
                if not window:
                    row = db.execute('SELECT backend FROM attempts WHERE id=?', (attempt,)).fetchone()
                    missing[row[0] if row else 'missing_attempt'] += 1
            if window:
                windows[window] += 1
            else:
                unknown[kind] += 1
        details = []
        for identity, count in sorted(windows.items()):
            row = db.execute('SELECT payload FROM stage_windows_v1 WHERE window_id=?', (identity,)).fetchone()
            value = json.loads(row[0]) if row else {}
            acknowledged = False
            if 'window_aggregate_ack_v1' in tables:
                acknowledged = bool(db.execute('SELECT 1 FROM window_aggregate_ack_v1 k JOIN stage_window_aggregates_v1 a ON a.window_id=k.window_id AND a.payload=k.payload WHERE k.window_id=?', (identity,)).fetchone())
            details.append(dict(window_id=identity, events=count, start=value.get('start'),
                                finished=value.get('finished'), aggregate_acknowledged=acknowledged))
        return dict(has_outbox=True, counts=dict(counts), payload_bytes=bytes_total,
                    unmapped=dict(unknown), unmapped_lifecycle_backends=dict(missing), windows=details,
                    note='An aggregate ACK is not proof that every raw event was uploaded. No deletion performed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database')
    args = parser.parse_args()
    print(json.dumps(audit(args.database), ensure_ascii=False, indent=2))
