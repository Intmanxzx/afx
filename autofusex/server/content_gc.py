"""Offline content reachability audit, including immutable upload manifests.

Caller must stop all database writers and backups before collection. This
module never replaces database files or assumes that direct references alone
are sufficient.
"""
import json
import zlib
from collections import deque
from .db import fetch_all, fetch_one


def reachable(conn):
    roots = set()
    tables = fetch_all(conn, 'gc.tables', "SELECT name FROM main.sqlite_master WHERE type='table'")
    for (table,) in tables:
        quoted = '"' + table.replace('"', '""') + '"'
        columns = fetch_all(conn, 'gc.columns', f'PRAGMA main.table_info({quoted})')
        for column in columns:
            name = column[1]
            if name != 'content_id' and not name.endswith('_content_id'):
                continue
            field = '"' + name.replace('"', '""') + '"'
            rows = fetch_all(conn, 'gc.roots',
                f'SELECT DISTINCT {field} FROM main.{quoted} WHERE {field} IS NOT NULL', timeout=120)
            roots.update(row[0] for row in rows)
    pending, seen = deque(roots), set()
    while pending:
        batch = [pending.popleft() for _ in range(min(500, len(pending)))]
        unseen = set(batch) - seen
        if not unseen:
            continue
        marks = ','.join('?' for _ in unseen)
        rows = fetch_all(conn, 'gc.children',
            f"SELECT content_id,codec,CASE WHEN codec='upload-refs-v1' THEN data END "
            f'FROM content.contents WHERE content_id IN ({marks})', tuple(unseen), timeout=30)
        found = {r[0] for r in rows}
        if found != unseen:
            raise ValueError(f'missing referenced content: {sorted(unseen-found)[:10]}')
        seen.update(found)
        for _, codec, data in rows:
            if codec == 'upload-refs-v1':
                manifest = json.loads(zlib.decompress(data))
                pending.extend(ref for _, ref in manifest['refs'] if ref not in seen)
            elif codec not in ('raw', 'zlib'):
                raise ValueError(f'unknown content codec: {codec}')
    return seen


def audit(conn):
    live = reachable(conn)
    rows = fetch_all(conn, 'gc.inventory',
        'SELECT content_id,length(data) FROM content.contents', timeout=120)
    dead = [(cid, size) for cid, size in rows if cid not in live]
    return {'live': len(live), 'unreferenced': len(dead),
            'stored_bytes': sum(size for _, size in dead)}, [cid for cid, _ in dead]


def collect(conn, *, batch_size=500):
    """Collect under a writer transaction; caller also excludes backup jobs.

    The caller owns BEGIN IMMEDIATE/COMMIT so reachability cannot change between
    audit and deletion. A failure rolls back every deletion in that transaction.
    """
    if not conn.in_transaction:
        raise ValueError('collection requires an exclusive maintenance writer transaction')
    if not 1 <= batch_size <= 5000:
        raise ValueError('invalid collection batch size')
    report, dead = audit(conn)
    for offset in range(0, len(dead), batch_size):
        conn.executemany('DELETE FROM content.contents WHERE content_id=?',
                         ((cid,) for cid in dead[offset:offset + batch_size]))
    return report
