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
