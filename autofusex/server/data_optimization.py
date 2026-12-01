"""Dry-run-first historical detail compaction.

The command only rewrites immutable content blobs and execution references. It
does not delete blobs; garbage collection is a separate operation after a
backup and a full reference audit.
"""
from __future__ import annotations

import json

from .db import fetch_all, fetch_one
from .ingest import compact_detail_for_storage
from .plog_summary import persist
from .store import get_content, put_content
from .error_logs import summary


def _content_refs(conn, content_id: int) -> int:
    """Count direct references in every current core table that has content_id."""
    total = 0
    tables = fetch_all(conn, "SELECT name FROM sqlite_master WHERE type='table'")
    for row in tables:
        table = row[0]
        columns = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
        for column in columns & {'content_id', 'detail_content_id', 'log_content_id',
                                 'raw_upload_content_id', 'spec_content_id', 'config_content_id'}:
            total += fetch_one(conn, f'SELECT count(*) FROM "{table}" WHERE "{column}"=?',
                               (content_id,))[0]
    return total


def compact_success_details(store, *, apply: bool = False, batch_size: int = 200) -> dict:
    """Compact successful execution details and return an auditable report."""
    if batch_size < 1 or batch_size > 5000:
        raise ValueError('batch_size must be between 1 and 5000')
    planned = []
    with store.connect(readonly=True) as conn:
        rows = conn.execute(
            "SELECT exec_id,detail_content_id,log_content_id,log_summary,accuracy_status "
            "FROM executions WHERE function_status='pass' AND detail_content_id IS NOT NULL "
            "ORDER BY exec_id").fetchall()
        for row in rows:
            raw = get_content(conn, row['detail_content_id'])
            if not raw:
                continue
            compact = compact_detail_for_storage(raw, function_status='pass',
                                                 accuracy_status=row['accuracy_status'])
            if compact == raw:
                continue
            planned.append({'exec_id': row['exec_id'], 'old_id': row['detail_content_id'],
                            'old_size': len(raw), 'new_size': len(compact),
                            'log_id': row['log_content_id'], 'fallback': row['log_summary'],
                            'compact': compact})
    if not apply:
        return {'apply': False, 'candidates': len(planned),
                'raw_bytes': sum(x['old_size'] for x in planned),
                'compact_bytes': sum(x['new_size'] for x in planned),
                'reclaimable_content': 0}
    changed = 0
    for start in range(0, len(planned), batch_size):
        with store.write() as conn:
            for item in planned[start:start + batch_size]:
                current = fetch_one(conn, 'SELECT detail_content_id,log_content_id,log_summary FROM executions WHERE exec_id=?',
                                    (item['exec_id'],))
                if current is None or current[0] != item['old_id']:
                    raise ValueError(f'execution changed during migration: {item["exec_id"]}')
                new_id = put_content(conn, item['compact'])
                conn.execute('UPDATE executions SET detail_content_id=? WHERE exec_id=?',
                             (new_id, item['exec_id']))
                detail = json.loads(item['compact'])
                log = get_content(conn, item['log_id']) if item['log_id'] else None
                value = summary(detail, log.decode(errors='replace') if log else None,
                                item['fallback'])
                persist(conn, item['exec_id'], new_id, item['log_id'], item['fallback'], value)
                changed += 1
    reclaimable = sum(1 for x in planned if _content_refs(store.reader(), x['old_id']) == 0)
    return {'apply': True, 'candidates': len(planned), 'changed': changed,
            'raw_bytes': sum(x['old_size'] for x in planned),
            'compact_bytes': sum(x['new_size'] for x in planned),
            'reclaimable_content': reclaimable}
